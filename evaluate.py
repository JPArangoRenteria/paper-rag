"""Retrieval evaluation: does the expected paper show up in the top-k?

Questions file (JSONL), one per line: {"question": "...", "expected_source": "paper.pdf"}
Usage: python -m paperrag.evaluate eval/questions.jsonl --k 5
"""
from __future__ import annotations

import argparse
import json

from .embeddings import DEFAULT_MODEL, Embedder, get_embedder
from .retrieve import retrieve
from .store import get_collection


def evaluate(collection, embedder: Embedder, items: list[dict], k: int = 5) -> dict:
    hit1 = hitk = 0
    rr_sum = 0.0
    failures = []
    for item in items:
        hits = retrieve(collection, embedder, item["question"], k)
        sources = [h["source"] for h in hits]
        expected = item["expected_source"]
        if expected in sources:
            rank = sources.index(expected) + 1
            hitk += 1
            rr_sum += 1 / rank
            hit1 += rank == 1
        else:
            failures.append({"question": item["question"], "expected": expected, "got": sources[:3]})
    n = len(items)
    return {"n": n, "k": k, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr_sum / n,
            "failures": failures}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--db", default="chroma_db")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="eval/results.json")
    args = ap.parse_args()

    with open(args.questions) as f:
        items = [json.loads(line) for line in f if line.strip()]
    res = evaluate(get_collection(args.db), get_embedder(args.model), items, args.k)
    print(f"Questions: {res['n']}  hit@1: {res['hit@1']:.2f}  hit@{args.k}: {res[f'hit@{args.k}']:.2f}  MRR: {res['mrr']:.2f}")
    for fail in res["failures"]:
        print(f"  MISS: {fail['question']!r} expected {fail['expected']} got {fail['got']}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
