# app.py
import os
import json
import tempfile
import logging
import requests
from pathlib import Path
import chainlit as cl
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings

import faiss
import numpy as np
import mimetypes
from docx import Document as DocxDocument

from utils.rag_utils import ddg_search, decide_use_web, build_prompt
from utils.extractor import extract_text

load_dotenv()
logger = logging.getLogger("app")
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

# Azure OpenAI (we use REST to avoid openai-python version issues)
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")  # e.g. https://my-resource.openai.azure.com
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01-preview")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")  # model/deployment name
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")  # your Azure OpenAI key


INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "faiss_index")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
TOP_K = int(os.getenv("RAG_TOP_K", 4))

# LangChain Embeddings
embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=AZURE_ENDPOINT,
    api_version=AZURE_API_VERSION,
    openai_api_key=AZURE_API_KEY,
    deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
)

# Global FAISS index
faiss_index = None
stored_chunks = []

# --------- LangChain helpers ----------
def chunk_text(text: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_text(text)
    # Return list of dicts with 'text' and 'meta' for compatibility with build_prompt
    return [{"text": chunk, "meta": {"text": chunk}} for chunk in chunks]

def embed_chunks(chunks):
    # Accepts list of dicts, extracts text for embedding
    texts = [c["text"] if isinstance(c, dict) else c for c in chunks]
    vectors = embeddings.embed_documents(texts)
    return np.array(vectors).astype("float32")

def build_faiss_index(chunks):
    global faiss_index, stored_chunks
    stored_chunks = chunks
    vectors = embed_chunks(chunks)
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    faiss_index = index

def search_local(query: str, top_k=TOP_K):
    if faiss_index is None:
        return []
    q_vec = embeddings.embed_query(query)
    q_vec = np.array(q_vec).astype("float32").reshape(1, -1)
    scores, idxs = faiss_index.search(q_vec, top_k)
    results = []
    for score, i in zip(scores[0], idxs[0]):
        if i < len(stored_chunks):
            chunk = stored_chunks[i]
            # Ensure score is at top level for build_prompt compatibility
            if isinstance(chunk, dict):
                result = {"text": chunk["text"], "meta": chunk.get("meta", {}), "score": float(score)}
            else:
                result = {"text": chunk, "meta": {"text": chunk}, "score": float(score)}
            results.append(result)
    return results

# --------- Helpers ----------
def _azure_chat_complete(prompt: str, max_tokens: int = 800, temperature: float = 0.2) -> str:
    """
    Call Azure OpenAI Chat Completions REST API and return assistant text.
    """
    if not (AZURE_ENDPOINT and AZURE_DEPLOYMENT and AZURE_API_KEY):
        raise RuntimeError("Azure OpenAI variables missing in .env (AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT_NAME, AZURE_OPENAI_API_KEY).")

    url = f"{AZURE_ENDPOINT.rstrip('/')}/openai/deployments/{AZURE_DEPLOYMENT}/chat/completions?api-version={AZURE_API_VERSION}"
    headers = {
        "Content-Type": "application/json",
        "api-key": AZURE_API_KEY,
    }
    body = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    resp = requests.post(url, headers=headers, json=body, timeout=60)
    if not resp.ok:
        logger.error("Azure chat error: %s %s", resp.status_code, resp.text)
        raise RuntimeError(f"Azure Chat API error {resp.status_code}: {resp.text}")
    j = resp.json()
    # Azure returns choices[0].message.content
    try:
        return j["choices"][0]["message"]["content"]
    except Exception:
        logger.error("Unexpected Azure response shape: %s", j)
        raise RuntimeError("Unexpected Azure chat response")

def _save_uploaded_temp_file(element) -> str:
    """
    Accepts a Chainlit upload element (various shapes) and writes to a temp file; returns path.
    """
    tmp_dir = tempfile.gettempdir()
    # try common attributes
    name = getattr(element, "name", None) or getattr(element, "filename", None) or getattr(element, "path", None) or "uploaded"
    content = getattr(element, "content", None)
    # if element has .file (file-like)
    if content is None and hasattr(element, "file"):
        try:
            element.file.seek(0)
            content = element.file.read()
        except Exception:
            content = None
    # if path attribute exists and is a server-side path
    if content is None and getattr(element, "path", None):
        p = Path(element.path)
        if p.exists():
            return str(p)
    # fallback for dict-like or other
    if content is None and isinstance(element, dict):
        content = element.get("content")
        name = name or element.get("name") or element.get("filename")
    if content is None:
        raise RuntimeError("Uploaded element has no readable content")
    if isinstance(content, str):
        content = content.encode("utf-8")
    tmp_path = os.path.join(tmp_dir, f"upload_{name}")
    with open(tmp_path, "wb") as f:
        f.write(content)
    return tmp_path

# --------- Chainlit handlers ----------
@cl.on_chat_start
async def on_chat_start():
    await cl.Message(content="Upload a document (PDF/DOCX/PPTX/TXT) or ask a question. If the KB cannot answer, I'll search the web.").send()

@cl.on_message
async def on_message(message: cl.Message):
    """
    Handles uploaded elements (message.elements) and regular text queries.
    Works across Chainlit versions.
    """
    try:
        # Detect upload element (if user uploaded a file)
        upload_elem = None
        if getattr(message, "elements", None):
            # elements may be a list-like; pick first file-like element
            for e in message.elements:
                # elements can be chainlit.Element objects with .type or attrs
                # we assume the first element that's not a simple UI element is the file
                if getattr(e, "path", None) or getattr(e, "file", None) or getattr(e, "content", None):
                    upload_elem = e
                    break

        text = (message.content or "").strip()

        # If there's an upload, ingest it
        if upload_elem:
            await cl.Message(content="📥 Received upload — saving and indexing...").send()
            try:
                fp = _save_uploaded_temp_file(upload_elem)
            except Exception as ex:
                await cl.Message(content=f"❌ Failed to read upload: {ex}").send()
                return




            # Use extractor for all supported file types
            text = extract_text(fp)
            if not text:
                await cl.Message(content=f"⚠️ No text extracted from uploaded file ({Path(fp).name}).").send()
                return
            chunks = chunk_text(text)
            if not chunks:
                await cl.Message(content="⚠️ No text extracted from uploaded file.").send()
                return
            build_faiss_index(chunks)
            await cl.Message(content=f"✅ Indexed {len(chunks)} chunks from {Path(fp).name}. You can now ask questions.").send()

            # Optionally, if user included a question along with upload, answer it
            if text:
                await cl.Message(content="🔎 Answering your question from the newly indexed document...").send()
                await _answer_and_reply(text)
            return

        # If text is a URL (simple heuristic), do web processing
        if text.startswith("http://") or text.startswith("https://"):
            await cl.Message(content="🌐 URL detected — performing web search + answer...").send()
            # run web search and synthesize
            web_hits = ddg_search(text, max_results=5)
            prompt = build_prompt(text, local_hits=[], web_hits=web_hits)
            try:
                answer = _azure_chat_complete(prompt)
            except Exception as e:
                await cl.Message(content=f"❌ LLM call failed: {e}").send()
                return
            await cl.Message(content=f"**Answer:**\n\n{answer}").send()
            await cl.Message(content=f"Web hits: {len(web_hits)}").send()
            return

        # Otherwise treat as normal query
        if text:
            await cl.Message(content="🔎 Searching local KB...").send()
            local_results = search_local(text)
            use_web = not local_results
            web_hits = []
            if use_web:
                await cl.Message(content="📡 Local KB not sufficient — searching web...").send()
                web_hits = ddg_search(text, max_results=5)
            await cl.Message(content="🧠 Generating answer...").send()
            prompt = build_prompt(text, local_results, web_hits)
            try:
                answer = _azure_chat_complete(prompt)
            except Exception as e:
                await cl.Message(content=f"❌ LLM call failed: {e}").send()
                return
            await cl.Message(content=f"**Answer:**\n\n{answer}").send()
            meta = []
            if local_results:
                meta.append(f"Local hits: {len(local_results)}")
            if web_hits:
                meta.append(f"Web hits: {len(web_hits)}")
            if meta:
                await cl.Message(content=" | ".join(meta)).send()
            return

        # fallback
        await cl.Message(content="❓ Please upload a file, paste a URL, or ask a question.").send()

    except Exception as e:
        logger.exception("Unhandled error in on_message")
        await cl.Message(content=f"Internal error: {e}").send()

# convenience wrapper to answer and reply (used after ingest if needed)
async def _answer_and_reply(query: str):
    local_results = search_local(query)
    web_hits = []
    if not local_results:
        web_hits = ddg_search(query, max_results=5)
    prompt = build_prompt(query, local_results, web_hits)
    ans = _azure_chat_complete(prompt)
    await cl.Message(content=f"**Answer:**\n\n{ans}").send()
    meta = []
    if local_results:
        meta.append(f"Local hits: {len(local_results)}")
    if web_hits:
        meta.append(f"Web hits: {len(web_hits)}")
    if meta:
        await cl.Message(content=" | ".join(meta)).send()
 