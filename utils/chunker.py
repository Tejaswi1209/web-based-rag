# utils/chunker.py
from typing import List, Dict
from pathlib import Path
from .extractor import extract_text

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def chunk_file(file_path: str, chunk_size: int = 1000, overlap: int = 200, max_chunks: int = None) -> List[Dict]:
    text = extract_text(file_path)
    pieces = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if max_chunks:
        pieces = pieces[:max_chunks]
    out = []
    fname = Path(file_path).name
    for i, p in enumerate(pieces):
        out.append({
            "id": f"{fname}__{i}",
            "text": p,
            "source": file_path,
            "meta": {"chunk_index": i, "filename": fname, "text": p}
        })
    return out
 