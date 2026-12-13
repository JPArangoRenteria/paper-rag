"""Ingest PDFs: extract per-page text, chunk, embed, store.

Usage: python -m paperrag.ingest data/pdfs --db chroma_db --reset
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .chunking import chunk_text
from .embeddings import DEFAULT_MODEL, Embedder, get_embedder
from .store import get_collection


def extract_pdf(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)] with 1-based page numbers."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def index_pages(collection, embedder: Embedder, source: str, pages: list[tuple[int, str]],
                size: int = 180, overlap: int = 40, batch: int = 64) -> int:
    ids, docs, metas = [], [], []
    for page_no, text in pages:
        for j, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{source}:{page_no}:{j}")
            docs.append(chunk)
            metas.append({"source": source, "page": page_no})
    for i in range(0, len(docs), batch):
        sl = slice(i, i + batch)
        collection.upsert(ids=ids[sl], documents=docs[sl], metadatas=metas[sl],
                          embeddings=embedder.embed(docs[sl]))
    return len(docs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_dir")
    ap.add_argument("--db", default="chroma_db")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model, or 'hash'")
    ap.add_argument("--reset", action="store_true", help="wipe the collection first")
    args = ap.parse_args()

    collection = get_collection(args.db, reset=args.reset)
    embedder = get_embedder(args.model)
    pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.pdf_dir}")
    total = 0
    for pdf in pdfs:
        n = index_pages(collection, embedder, pdf.name, extract_pdf(pdf))
        print(f"{pdf.name}: {n} chunks")
        total += n
    print(f"Indexed {total} chunks from {len(pdfs)} PDFs")


if __name__ == "__main__":
    main()
