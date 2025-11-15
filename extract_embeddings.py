import os, argparse, pickle
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path

class SimpleDataset(Dataset):
    def __init__(self, paths, size=224):
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize((size,size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert('RGB')
        return self.transform(img), str(p)

def build_model(device):
    model = models.resnet50(pretrained=True)
    layers = list(model.children())[:-1]
    feat_extractor = nn.Sequential(*layers)
    feat_extractor.eval()
    feat_extractor.to(device)
    return feat_extractor

def extract(args):
    os.makedirs(args.out_dir, exist_ok=True)
    p = Path(args.data_dir)
    exts = {'.jpg','.jpeg','.png','.bmp'}
    paths = [str(x) for x in p.iterdir() if x.suffix.lower() in exts]
    if len(paths)==0:
        print('No images found in', args.data_dir)
        return
    ds = SimpleDataset(paths, size=args.size)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=0)
    device = torch.device('cuda' if args.device=='cuda' and torch.cuda.is_available() else 'cpu')
    model = build_model(device)
    embs = []
    all_paths = []
    with torch.no_grad():
        for batch, batch_paths in tqdm(dl):
            batch = batch.to(device)
            feat = model(batch)
            feat = feat.view(feat.size(0), -1)
            feat = feat / feat.norm(p=2, dim=1, keepdim=True)
            embs.append(feat.cpu().numpy())
            all_paths.extend(batch_paths)
    embs = np.vstack(embs)
    np.save(os.path.join(args.out_dir, 'embeddings.npy'), embs)
    with open(os.path.join(args.out_dir, 'paths.pkl'),'wb') as f:
        pickle.dump(all_paths,f)
    print('Saved embeddings to', args.out_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = parser.parse_args()
    extract(args)
