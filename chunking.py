"""Sliding-window word chunking."""
from __future__ import annotations


def chunk_text(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    """Split text into chunks of ~`size` words with `overlap` words shared between neighbours."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Need size > 0 and 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks
