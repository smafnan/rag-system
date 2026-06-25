# RAG Done Properly — Retrieval You Can Measure

> **AI Engineer Roadmap — Project 4.1**
> *Teaches: embeddings at scale, vector search, the gap between "works in the demo" and "works."*
> *Done when: you can measure retrieval quality with numbers, not vibes.*

A document-Q&A retrieval system — **chunking → embeddings → vector store →
top-k retrieval → relevance gate** — built around the part most RAG tutorials
skip: **evaluating retrieval with numbers**, finding the false negatives, and
fixing them with a change you can *prove* helped.

```bash
python -m venv .venv && source .venv/bin/activate   # Win: .\.venv\Scripts\activate
pip install -e ".[dev]"          # core: fully offline (TF-IDF), no downloads
pip install -e ".[semantic]"     # optional: semantic embeddings (downloads a model)

python rag_cli.py query "Which planet is the Red Planet?"   # retrieve evidence
python rag_cli.py eval                                       # the numbers + ablation
pytest -q                                                    # 12 tests
```

---

## 🖥️ Web UI (React + Tailwind + FastAPI)

A retrieval explorer ships with the project: search the knowledge base and **toggle
between the lexical (TF-IDF) and semantic retrievers** to watch the results — and
the **Recall@3** badge (85% lexical vs 100% semantic) — change live. Try "biggest
planet": lexical misses Jupiter (the doc says "largest"); semantic finds it.

```bash
pip install -e ".[web]"           # lexical works offline
pip install -e ".[semantic]"      # enable the semantic toggle (downloads a model)
uvicorn api:app --reload          # open http://localhost:8000
```

The committed `web/dist` means `uvicorn api:app` works straight from a clone.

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

---

## How it's built

```
src/rag/
├── chunking.py     # overlapping word-window chunks, traceable to source docs
├── embeddings.py   # TfidfEmbedder (offline) + SentenceTransformerEmbedder (optional)
├── store.py        # in-memory cosine vector store + retriever + RELEVANCE GATE
└── evaluation.py   # recall@k, MRR, hit@1, precision@k + false-negative list
rag_cli.py          # query / eval (with the lexical→semantic ablation)
data/corpus.json    # 16-doc knowledge base (solar system)
data/eval.json      # 20 labelled (question -> relevant doc) pairs
tests/              # 12 tests
```

Design choices worth calling out:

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

## Relevance gate in action

```bash
$ python rag_cli.py query "how to bake sourdough bread" --min-score 0.2
No sufficiently relevant context found (relevance gate).
The system declines to answer rather than guess.
```

## Notes

- The corpus and eval set are small and vendored so results are reproducible with
  no download. The **methodology** — labelled eval, recall@k, false-negative
  analysis, measured fixes — is what transfers to a real corpus.
- Semantic embeddings use `sentence-transformers` (`all-MiniLM-L6-v2`), which
  downloads ~90 MB on first run; the core TF-IDF path needs nothing.

## License

MIT.
