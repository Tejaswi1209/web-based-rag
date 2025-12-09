# utils/embedder.py
import os, json
import numpy as np
import faiss
from typing import List, Dict, Tuple
from dotenv import load_dotenv
import openai

load_dotenv()

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
AZURE_EMB_DEPLOY = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "faiss_index")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

if AZURE_ENDPOINT and AZURE_EMB_DEPLOY:
    openai.api_type = "azure"
    openai.api_base = AZURE_ENDPOINT
    openai.api_version = AZURE_VERSION or "2024-06-01-preview"
    openai.api_key = OPENAI_API_KEY
    EMB_MODEL = AZURE_EMB_DEPLOY
else:
    openai.api_key = OPENAI_API_KEY
    EMB_MODEL = OPENAI_EMBED_MODEL

def _get_embeddings(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    # openai>=1.0.0 uses openai.embeddings.create
    # Azure: model param is deployment name
    resp = openai.embeddings.create(model=EMB_MODEL, input=texts)
    # resp.data is a list of objects with .embedding
    return [d.embedding for d in resp.data]

def _ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def build_faiss_from_chunks(chunks: List[Dict], index_dir: str = INDEX_DIR) -> None:
    _ensure_dir(index_dir)
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c.get("meta", {}) for c in chunks]
    embs = _get_embeddings(texts)
    if not embs:
        raise RuntimeError("No embeddings produced.")
    arr = np.array(embs).astype("float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms==0] = 1.0
    arr = arr / norms
    dim = arr.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(arr)
    faiss.write_index(index, f"{index_dir}/index.faiss")
    meta = {"ids": ids, "metadatas": metadatas}
    with open(f"{index_dir}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

def load_faiss(index_dir: str = INDEX_DIR) -> Tuple[faiss.IndexFlatIP, Dict]:
    idx_path = f"{index_dir}/index.faiss"
    meta_path = f"{index_dir}/meta.json"
    if not (os.path.exists(idx_path) and os.path.exists(meta_path)):
        raise FileNotFoundError("FAISS index or metadata not found.")
    index = faiss.read_index(idx_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta

def query_faiss(query: str, k: int = 4, index_dir: str = INDEX_DIR) -> List[Dict]:
    idx, meta = load_faiss(index_dir)
    q_emb = _get_embeddings([query])[0]
    q = np.array(q_emb).astype("float32")
    q = q / (np.linalg.norm(q) or 1.0)
    q = np.expand_dims(q, axis=0)
    scores, inds = idx.search(q, k)
    hits = []
    for score, ind in zip(scores[0], inds[0]):
        if ind < 0 or ind >= len(meta["ids"]):
            continue
        hit_id = meta["ids"][ind]
        hit_meta = meta["metadatas"][ind]
        hits.append({"id": hit_id, "score": float(score), "meta": hit_meta})
    return hits
 