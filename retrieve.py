from __future__ import annotations

from .embeddings import Embedder


def retrieve(collection, embedder: Embedder, question: str, k: int = 5) -> list[dict]:
    res = collection.query(query_embeddings=embedder.embed([question]), n_results=k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "source": meta["source"], "page": meta["page"],
                     "score": round(1 - dist, 4)})
    return hits
