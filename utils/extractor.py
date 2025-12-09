# utils/extractor.py
from pathlib import Path
from typing import List
import logging

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        try:
            return path.read_text(encoding="latin-1", errors="ignore")
        except Exception:
            return ""

def _extract_pdf(path: Path) -> str:
    # pdfminer.six simple extractor
    from pdfminer.high_level import extract_text
    try:
        return extract_text(str(path)) or ""
    except Exception as e:
        logger.debug("pdf extract failed: %s", e)
        return ""

def _extract_docx(path: Path) -> str:
    try:
        from docx import Document
        doc = Document(str(path))
        texts = [p.text for p in doc.paragraphs if p.text]
        return "\n".join(texts)
    except Exception as e:
        logger.debug("docx extract failed: %s", e)
        return ""

def _extract_pptx(path: Path) -> str:
    try:
        from pptx import Presentation
        prs = Presentation(str(path))
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    t = shape.text
                    if t:
                        texts.append(t)
        return "\n".join(texts)
    except Exception as e:
        logger.debug("pptx extract failed: %s", e)
        return ""

def extract_text(file_path: str) -> str:
    p = Path(file_path)
    if not p.exists():
        return ""
    suffix = p.suffix.lower()
    if suffix in {".txt", ".csv", ".md"}:
        return " ".join(_read_text_file(p).split())
    if suffix == ".pdf":
        return " ".join(_extract_pdf(p).split())
    if suffix in {".docx"}:
        return " ".join(_extract_docx(p).split())
    if suffix in {".pptx", ".ppt"}:
        return " ".join(_extract_pptx(p).split())
    # fallback: try text read
    return " ".join(_read_text_file(p).split())
 