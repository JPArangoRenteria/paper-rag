"""Ask a question. Uses Claude if ANTHROPIC_API_KEY is set; otherwise prints retrieved passages.

Usage: python -m paperrag.ask "What does the paper say about X?" --k 5
"""
from __future__ import annotations

import argparse
import os

from .embeddings import DEFAULT_MODEL, get_embedder
from .retrieve import retrieve
from .store import get_collection

LLM_MODEL = os.environ.get("PAPERRAG_LLM_MODEL", "claude-sonnet-5-5")

SYSTEM = (
    "Answer using ONLY the numbered passages provided. Cite every claim like [1] or [2][3]. "
    "If the passages do not contain the answer, say you could not find it in the papers."
)


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i}] ({h['source']}, p.{h['page']})\n{h['text']}" for i, h in enumerate(hits, start=1)
    )
    return f"Passages:\n{context}\n\nQuestion: {question}"


def answer(question: str, hits: list[dict]) -> str | None:
    """Return a cited answer from Claude, or None if no API key is configured."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    import anthropic

    msg = anthropic.Anthropic().messages.create(
        model=LLM_MODEL,
        max_tokens=800,
        system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(question, hits)}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def run(question: str, db: str = "chroma_db", model: str = DEFAULT_MODEL, k: int = 5):
    hits = retrieve(get_collection(db), get_embedder(model), question, k)
    return answer(question, hits), hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--db", default="chroma_db")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    text, hits = run(args.question, args.db, args.model, args.k)
    if text:
        print(text, "\n")
    else:
        print("(No ANTHROPIC_API_KEY set: showing retrieved passages only)\n")
    for i, h in enumerate(hits, start=1):
        print(f"[{i}] {h['source']} p.{h['page']} (score {h['score']})\n    {h['text'][:300]}...\n")


if __name__ == "__main__":
    main()
