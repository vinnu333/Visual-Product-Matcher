from flask import Flask, render_template, request, jsonify
import os, io, pickle, numpy as np
from PIL import Image
import torch
from torchvision import models, transforms
import argparse

app = Flask(__name__)

# Simple utils (local)
def load_image_pil(pil_img, size=224):
    transform = transforms.Compose([
        transforms.Resize((size,size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return transform(pil_img)

def build_model(device):
    model = models.resnet50(pretrained=True)
    layers = list(model.children())[:-1]
    feat_extractor = torch.nn.Sequential(*layers)
    feat_extractor.eval()
    feat_extractor.to(device)
    return feat_extractor

# Load index (sklearn pickle created by indexer.py)
INDEX_PATH = os.path.join(os.path.dirname(__file__), 'embeddings', 'index.pkl')
model = None
index_data = None
device = torch.device('cpu')

def load_index():
    global index_data
    if os.path.exists(INDEX_PATH):
        with open(INDEX_PATH, 'rb') as f:
            index_data = pickle.load(f)
    else:
        index_data = None

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    if 'image' not in request.files:
        return jsonify({'error':'no image uploaded'}), 400
    file = request.files['image']
    try:
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
    except Exception as e:
        return jsonify({'error':'invalid image'}), 400
    # compute embedding
    global model, index_data, device
    if model is None:
        model = build_model(device)
    x = load_image_pil(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model(x)
        feat = feat.view(feat.size(0), -1)
        feat = feat / feat.norm(p=2, dim=1, keepdim=True)
        q = feat.cpu().numpy()
    if index_data is None:
        return jsonify({'error':'index not found. Run extract_embeddings.py and indexer.py first.'}), 500
    nn = index_data['nn']
    paths = index_data['paths']
    dists, idxs = nn.kneighbors(q, n_neighbors=min(10, len(paths)))
    results = []
    for j, idx in enumerate(idxs[0]):
        results.append({
            'image': os.path.basename(paths[idx]),
            'score': float(dists[0][j])
        })
    return jsonify({'results': results})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = parser.parse_args()
    device = torch.device('cuda' if args.device=='cuda' and torch.cuda.is_available() else 'cpu')
    load_index()
    app.run(host=args.host, port=args.port)
