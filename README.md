# paper-rag

Ask questions over a folder of PDFs and get answers with **citations to the exact paper and page**, plus a small **retrieval evaluation harness** so you can measure whether changes help.

```
PDFs -> per-page text -> overlapping chunks -> embeddings -> Chroma
question -> embed -> top-k passages -> Claude (cited answer)  |  or just show passages
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                   # no model download needed (uses a hash embedder)

# 1. Put 30-50 open-access PDFs in data/pdfs/
python -m paperrag.ingest data/pdfs --reset

# 2. Ask
export ANTHROPIC_API_KEY=...             # optional; without it you get retrieved passages only
python -m paperrag.ask "What preprocessing steps were used?"

# 3. Web UI
python app.py
```

## Evaluate retrieval

Write 15-20 questions in `eval/questions.jsonl` (see `eval/questions.example.jsonl`), each with the PDF that should answer it:

```bash
python -m paperrag.evaluate eval/questions.jsonl --k 5
```

It reports **hit@1, hit@k, and MRR**, and lists each miss so you can see why.

### Results

| Configuration | hit@1 | hit@5 | MRR |
|---|---|---|---|
| bge-small, 180-word chunks, 40 overlap | | | |
| bge-small, 400-word chunks, 80 overlap | | | |
| hash embedder (baseline) | | | |

Change `--model` or the chunk size in `paperrag/ingest.py`, re-ingest with `--reset`, and re-run evaluation to fill in each row.

## Design decisions

- **Page-level provenance:** every chunk stores `source` and `page`, so citations are checkable.
- **Chunking:** overlapping word windows. Simple and predictable, and the first thing worth ablating.
- **Grounded prompt:** Claude is told to answer only from the numbered passages and to say so when the answer is missing.
- **Works without an API key:** retrieval and evaluation run fully offline; the LLM is only used for answer writing.
- **Pluggable embedder:** `hash` for tests, any sentence-transformers model for real use.

## Limitations and next steps

- Retrieval evaluation only measures whether the right *paper* is found, not whether the answer is faithful. Next: answer-level evaluation (LLM-as-judge or Ragas).
- No reranker or hybrid BM25 search yet. Adding both and reporting the change in hit@k would be a strong follow-up.
- PDF text extraction is naive: tables and figures are not handled.

## License

MIT
