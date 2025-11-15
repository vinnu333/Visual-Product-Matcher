import os, argparse, pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors

def build_index(emb_dir, index_path, n_neighbors=10):
    emb_path = os.path.join(emb_dir, 'embeddings.npy')
    paths_p = os.path.join(emb_dir, 'paths.pkl')
    if not os.path.exists(emb_path) or not os.path.exists(paths_p):
        print('embeddings.npy or paths.pkl not found in', emb_dir)
        return
    embeddings = np.load(emb_path)
    with open(paths_p,'rb') as f:
        paths = pickle.load(f)
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
    nn.fit(embeddings)
    with open(index_path, 'wb') as f:
        pickle.dump({'nn': nn, 'paths': paths, 'embeddings': embeddings}, f)
    print('Saved index to', index_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--emb-dir', required=True)
    parser.add_argument('--index-path', required=True)
    parser.add_argument('--n-neighbors', type=int, default=10)
    args = parser.parse_args()
    build_index(args.emb_dir, args.index_path, n_neighbors=args.n_neighbors)
