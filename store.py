"""Thin wrapper around a persistent Chroma collection (cosine distance)."""
from __future__ import annotations

import chromadb

COLLECTION = "papers"


def get_collection(db_path: str = "chroma_db", reset: bool = False):
    client = chromadb.PersistentClient(path=db_path)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
