# RAG Done Properly — Retrieval You Can Measure

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-TF--IDF-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-optional%20web%20UI-009688)
![License](https://img.shields.io/badge/license-MIT-green)

A document-Q&A retrieval system — **chunking → embeddings → vector store →
top-k retrieval → relevance gate** — built around the part most RAG tutorials
skip: **evaluating retrieval with numbers**, finding the false negatives, and
fixing them with a change you can *prove* helped.

## What it does

- Splits a small solar-system knowledge base (`data/corpus.json`, 16 docs) into
  overlapping word-window chunks that stay traceable back to their source
  document.
- Embeds chunks with a swappable embedder: **TF-IDF** (offline, default) or
  **sentence-transformers** (semantic, optional download).
- Indexes chunk vectors in an in-memory cosine vector store with a
  **relevance gate** — a query with no good match returns nothing instead of
  a confident-but-wrong best-of-bad chunk.
- Evaluates retrieval against a labelled set of 20 questions
  (`data/eval.json`), reporting Recall@k, MRR@k, Hit@1, and Precision@k, and
  prints the exact **false negatives** so you know what to fix next.
- Ships an optional FastAPI + React web UI to search the knowledge base and
  toggle live between the lexical and semantic retriever.

## Architecture

```mermaid
flowchart TD
    A["data/corpus.json (16 docs)"] --> B["chunking.py<br/>overlapping word-window chunks"]
    B --> C["embeddings.py<br/>TfidfEmbedder or SentenceTransformerEmbedder"]
    C --> D["store.py: VectorStore<br/>brute-force cosine search + relevance gate"]
    D --> E["rag_cli.py query<br/>prints top-k chunks"]
    D --> F["rag_cli.py eval<br/>evaluation.py: recall@k / MRR / hit@1"]
    F --> G["reports/metrics.json"]
    D --> H["api.py (FastAPI)<br/>/api/search /api/recall /api/info"]
    H --> I["web/ (React + Tailwind)<br/>lexical vs semantic toggle"]
```

The CLI and the web API build the same `VectorStore` + embedder abstraction,
so swapping lexical for semantic retrieval is a one-line change in either
entry point.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Win: .\.venv\Scripts\activate
pip install -e ".[dev]"          # core: fully offline (TF-IDF), no downloads
pip install -e ".[semantic]"     # optional: semantic embeddings (downloads a model)

python rag_cli.py query "Which planet is the Red Planet?"   # retrieve evidence
python rag_cli.py eval                                       # the numbers + ablation
pytest -q                                                    # 22 tests
```

### Web UI (React + Tailwind + FastAPI)

Search the knowledge base and **toggle between the lexical (TF-IDF) and
semantic retrievers** to watch the results — and the **Recall@3** badge (85%
lexical vs 100% semantic) — change live. Try "biggest planet": lexical misses
Jupiter (the doc says "largest"); semantic finds it.

```bash
pip install -e ".[web]"           # lexical works offline
pip install -e ".[semantic]"      # enable the semantic toggle (downloads a model)
uvicorn api:app --reload          # open http://localhost:8000
```

The committed `web/dist` means `uvicorn api:app` works straight from a clone
— no `npm run build` required.

**CORS**: the API allows the Vite dev server and the FastAPI-served build by
default (`http://localhost:5173`, `http://localhost:8000`) — no env needed for
local dev. To allow other origins (e.g. a deployed frontend), set
`ALLOWED_ORIGINS` to a comma-separated list:

```bash
ALLOWED_ORIGINS="https://my-frontend.example.com,http://localhost:5173" uvicorn api:app
```

## The result: measure, then improve (the "Done when")

Evaluated on a labelled set of 20 questions (`data/eval.json`) against a
16-document knowledge base, reporting **Recall@k**, **MRR**, and **Hit@1**:

| Retriever | Recall@3 | MRR@3 | Hit@1 |
| --- | ---: | ---: | ---: |
| TF-IDF (unigram) | 0.850 | 0.850 | 0.850 |
| TF-IDF (uni+bigram) | **0.850** | 0.850 | 0.850 |
| **Semantic** (sentence-transformers) | **1.000** | 0.917 | 0.850 |

Two things this table teaches:

1. **The bigram "fix" did nothing** (0.850 → 0.850). That's a real, measured
   negative result — and the reason you *measure* instead of assuming an idea
   helped.
2. **Semantic embeddings closed the gap** (0.850 → **1.000**). Knowing *which*
   change to reach for came from reading the false negatives, not guessing.

### The false negatives drove the fix

The eval prints the exact questions lexical retrieval got wrong:

```
Q: What is the biggest planet?        expected [jupiter]  (doc says "largest")
Q: Which planet has the most famous rings?  expected [saturn]  (doc says "ring system")
Q: Which planet rotates on its side?  expected [uranus]  (doc says "orbits ... on its side")
```

All three are **synonym gaps** — *biggest↔largest*, *rotates↔orbits*, *famous
rings↔ring system* — that **no lexical method can close** (adding bigrams can't
invent a word the document never uses). That diagnosis is exactly what points you
to dense **semantic** embeddings, which match meaning rather than surface words —
and the numbers confirm it: recall@3 goes to 1.000.

> This is the whole lesson: *"works in the demo"* is a single lucky query;
> *"works"* is a recall number on a labelled set, plus a fix you can defend.

## Project structure

```
src/rag/
├── chunking.py     # overlapping word-window chunks, traceable to source docs
├── embeddings.py   # TfidfEmbedder (offline) + SentenceTransformerEmbedder (optional)
├── store.py        # in-memory cosine vector store + retriever + relevance gate
└── evaluation.py   # recall@k, MRR, hit@1, precision@k + false-negative list
rag_cli.py          # query / eval (with the lexical→semantic ablation)
api.py              # FastAPI backend for the web UI (serves web/dist)
web/                # React + Tailwind retrieval explorer (source + built dist/)
data/corpus.json    # 16-doc knowledge base (solar system)
data/eval.json      # 20 labelled (question -> relevant doc) pairs
reports/metrics.json # output of `rag_cli.py eval`, committed for reproducibility
tests/              # 22 tests: pipeline + evaluation, API (TestClient), CLI
```

## Key design decisions

- **Chunking with overlap** so a fact spanning a window boundary still appears
  intact in at least one chunk; every chunk traces back to its source document.
- **One embedder interface, two implementations.** TF-IDF is the offline default;
  swapping to semantic embeddings is a one-line change and the rest of the
  pipeline is untouched — exactly how you'd A/B retrievers in production.
- **A relevance gate** (`--min-score`): a query with no good match returns
  *nothing* instead of a confident-but-wrong best-of-bad chunk. The system
  declines to answer rather than hallucinate from irrelevant context.
- **Exact (brute-force) cosine** search — correct and transparent at this scale;
  the same `index`/`search` interface is what FAISS/Chroma expose, so scaling up
  is a drop-in.

### Relevance gate in action

```bash
$ python rag_cli.py query "how to bake sourdough bread" --min-score 0.2
No sufficiently relevant context found (relevance gate).
The system declines to answer rather than guess.
```

## Limitations

- The corpus and eval set are small and vendored (16 docs, 20 questions) so
  results are reproducible with no download, but the absolute recall numbers
  are illustrative, not a real benchmark — a single question flipping moves
  Recall@3 by 5 points.
- Brute-force cosine search is O(n) per query; fine at this scale, but it has
  no persistence, no incremental indexing, and would need a real vector DB
  (FAISS/Chroma) for a large corpus.
- Semantic embeddings use `sentence-transformers` (`all-MiniLM-L6-v2`), which
  downloads ~90 MB on first run and has no CLI/env override for the model name.
- The web API has no auth. CORS defaults to localhost origins only
  (configurable via `ALLOWED_ORIGINS`) — fine for a local demo/small
  deployment, not a substitute for real auth on a public deployment.
- A lightweight cross-encoder reranking pass on top of retrieval was
  considered but not added: semantic retrieval already reaches recall@3 =
  1.000 on this eval set, leaving no measurable gap for a reranker to close
  here — it would add a second model download without a provable win on this
  corpus.

## Roadmap

- [x] Add a GitHub Actions workflow to run `pytest -q` on push/PR.
- [x] Add API-layer tests (FastAPI `TestClient`) and a CLI smoke test.
- [x] Make API CORS origins configurable via an environment variable
      (`ALLOWED_ORIGINS`).
- [ ] Grow the eval set and/or add bootstrap confidence intervals around
      recall@k so the numbers are defensible at scale.
- [ ] Make the sentence-transformer model name configurable via an
      environment variable.
- [ ] Swap the brute-force store for FAISS/Chroma behind the same
      `index`/`search` interface once the corpus grows past toy scale.
- [ ] Add a cross-encoder reranking pass behind a flag once the eval set is
      large/hard enough to show a measurable recall/MRR gap for it to close.

## Notes

- The **methodology** — labelled eval, recall@k, false-negative analysis,
  measured fixes — is what transfers to a real corpus, more than the specific
  numbers above.

## License

MIT.
