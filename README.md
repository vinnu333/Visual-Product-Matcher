# Visual Product Matcher (Basic Flask + HTML)

## What this contains
- Flask backend (`app.py`) serving a basic upload form and a `/search` endpoint.
- Embedding extraction (`extract_embeddings.py`) using pretrained ResNet50.
- Indexing script (`indexer.py`) to build a NearestNeighbors index (saved as `embeddings/index.pkl`).
- Simple static frontend (templates) to upload an image and view results (JSON).

## Quick start (local)
1. Create virtualenv and activate:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or .\venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Add at least 50 images into `data/images/` (jpg/png).
3. Extract embeddings:
   ```bash
   python extract_embeddings.py --data-dir data/images --out-dir embeddings
   ```
4. Build index:
   ```bash
   python indexer.py --emb-dir embeddings --index-path embeddings/index.pkl
   ```
5. Run the app:
   ```bash
   python app.py
   ```
6. Open browser to `http://localhost:5000` and upload an image.

## Submission
- Push this folder to GitHub and deploy (Render / Hugging Face / Railway).
- Include a 200-word write-up in README or separate file.
