import os
import re
import json
from dataclasses import dataclass
from typing import List, Dict, Tuple

from pypdf import PdfReader
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

PDF_PATH = os.getenv("PDF_PATH", "data/Национальная_стратегия_развития_ИИ_2024.pdf")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "intfloat/multilingual-e5-large")

TARGET_CHARS = int(os.getenv("TARGET_CHARS", "1800"))
OVERLAP_CHARS = int(os.getenv("OVERLAP_CHARS", "350"))

OUT_DIR = os.getenv("FAISS_DIR", "faiss_db")
INDEX_PATH = os.path.join(OUT_DIR, "index.faiss")
STORE_PATH = os.path.join(OUT_DIR, "store.json")


@dataclass
class Chunk:
    text: str
    meta: Dict


def clean_text(s: str) -> str:
    s = s.replace("\u00ad", "")
    s = s.replace("\r", "")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def read_pdf_pages(path: str) -> List[Tuple[int, str]]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        txt = clean_text(txt)
        if txt:
            pages.append((i + 1, txt))
    return pages


def split_into_paragraphs(pages: List[Tuple[int, str]]) -> List[Dict]:
    out = []
    for page_num, text in pages:
        parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        for p in parts:
            out.append({"page": page_num, "text": p})
    return out


def chunk_paragraphs(paragraphs: List[Dict]) -> List[Chunk]:
    chunks: List[Chunk] = []
    buf: List[str] = []
    buf_chars = 0
    start_page = None

    def flush(with_overlap: bool = True):
        nonlocal buf, buf_chars, start_page
        if not buf:
            return
        text = "\n\n".join(buf).strip()
        if not text:
            return
        chunks.append(
            Chunk(
                text=text,
                meta={"source": os.path.basename(PDF_PATH), "start_page": start_page},
            )
        )
        if with_overlap:
            tail = text[-OVERLAP_CHARS:] if OVERLAP_CHARS > 0 else ""
            buf = [tail] if tail else []
            buf_chars = len(tail)
        else:
            buf = []
            buf_chars = 0
            start_page = None

    for p in paragraphs:
        t = p["text"]
        if start_page is None:
            start_page = p["page"]

        if buf_chars + len(t) + 2 > TARGET_CHARS and buf:
            flush(with_overlap=True)

        buf.append(t)
        buf_chars += len(t) + 2

    flush(with_overlap=False)
    return chunks


def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)

    pages = read_pdf_pages(PDF_PATH)
    paragraphs = split_into_paragraphs(pages)
    chunks = chunk_paragraphs(paragraphs)

    model = SentenceTransformer(EMBED_MODEL_NAME)

    # E5: documents should be prefixed with "passage: "
    texts = [f"passage: {c.text}" for c in chunks]
    embs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    embs = np.asarray(embs, dtype="float32")

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine with normalized vectors = inner product
    index.add(embs)

    faiss.write_index(index, INDEX_PATH)

    store = [
        {"id": i, "text": chunks[i].text, "meta": chunks[i].meta}
        for i in range(len(chunks))
    ]
    with open(STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)

    print(f"Indexed chunks: {len(chunks)}")
    print(f"Saved: {INDEX_PATH}")
    print(f"Saved: {STORE_PATH}")


if __name__ == "__main__":
    main()