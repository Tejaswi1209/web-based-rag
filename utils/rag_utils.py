# utils/rag_utils.py
import os
from typing import List, Dict
from dotenv import load_dotenv
from duckduckgo_search import DDGS
from .embedder import query_faiss

load_dotenv()
TOP_K = int(os.getenv("RAG_TOP_K", "4"))
LOCAL_THRESHOLD = float(os.getenv("LOCAL_SIMILARITY_THRESHOLD", "0.70"))

def ddg_search(query: str, max_results: int = 5) -> List[Dict]:
    try:
        with DDGS() as ddgs:
            rows = [r for r in ddgs.text(query, max_results=max_results)]
    except Exception:
        return []
    out = []
    for r in rows:
        out.append({"title": r.get("title") or "", "snippet": r.get("body") or r.get("snippet") or "", "url": r.get("url") or ""})
    return out

def local_search(query: str, top_k: int = TOP_K):
    try:
        hits = query_faiss(query, k=top_k)
    except Exception:
        hits = []
    return hits

def decide_use_web(local_hits: List[Dict], threshold: float = LOCAL_THRESHOLD) -> bool:
    if not local_hits:
        return True
    top_score = max([h["score"] for h in local_hits]) if local_hits else 0.0
    return top_score < threshold

def build_prompt(query: str, local_hits: List[Dict], web_hits: List[Dict]) -> str:
    parts = [f"User question: {query}\n"]
    if local_hits:
        parts.append("Local document snippets (top results):\n")
        for i, h in enumerate(local_hits, 1):
            meta = h.get("meta", {})
            src = meta.get("filename") or meta.get("source") or h.get("id")
            snippet = meta.get("text", "")[:800]
            parts.append(f"[LOCAL-{i}] (score={h['score']:.3f}) source={src}\n{snippet}\n")
    if web_hits:
        parts.append("Web search results:\n")
        for i, w in enumerate(web_hits, 1):
            parts.append(f"[WEB-{i}] {w.get('title')}\n{w.get('snippet')}\nURL: {w.get('url')}\n")
    parts.append("\nProvide a concise answer using above context and include a SOURCES section listing which [LOCAL-i] or [WEB-i] were used.")
    return "\n".join(parts)
 