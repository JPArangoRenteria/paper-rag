import pytest

from paperrag.chunking import chunk_text
from paperrag.embeddings import HashEmbedder
from paperrag.evaluate import evaluate
from paperrag.ingest import index_pages
from paperrag.retrieve import retrieve
from paperrag.store import get_collection


def test_chunk_overlap_and_coverage():
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_text(" ".join(words), size=30, overlap=10)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[-1].split()[-1] == "w99"


def test_chunk_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("a b c", size=10, overlap=2) == ["a b c"]
    with pytest.raises(ValueError):
        chunk_text("a b", size=5, overlap=5)


@pytest.fixture
def indexed(tmp_path):
    col = get_collection(str(tmp_path / "db"), reset=True)
    emb = HashEmbedder()
    index_pages(col, emb, "mri.pdf", [(1, "diffusion MRI tractography of white matter fiber bundles")])
    index_pages(col, emb, "sleep.pdf", [(3, "polysomnography sleep stage classification with EEG signals")])
    return col, emb


def test_retrieval_returns_right_source_and_page(indexed):
    col, emb = indexed
    hits = retrieve(col, emb, "how is sleep staged from EEG?", k=2)
    assert hits[0]["source"] == "sleep.pdf" and hits[0]["page"] == 3


def test_evaluate_metrics(indexed):
    col, emb = indexed
    items = [
        {"question": "tractography white matter", "expected_source": "mri.pdf"},
        {"question": "EEG sleep stage", "expected_source": "sleep.pdf"},
        {"question": "EEG sleep stage", "expected_source": "nonexistent.pdf"},
    ]
    res = evaluate(col, emb, items, k=2)
    assert res["hit@1"] == pytest.approx(2 / 3)
    assert len(res["failures"]) == 1
