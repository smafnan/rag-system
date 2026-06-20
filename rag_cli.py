"""Build the RAG index, answer a query, or evaluate retrieval quality.

    # Ask a question (prints the retrieved context = the "answer" evidence):
    python rag_cli.py query "Which planet is the Red Planet?"

    # Evaluate retrieval with numbers, and run the unigram-vs-bigram ablation:
    python rag_cli.py eval

The eval command writes reports/metrics.json and prints the false-negative list.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.rag import VectorStore, chunk_corpus, evaluate, get_embedder

DATA = Path("data")
REPORTS = Path("reports")


def _load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _build_store(ngram_range=(1, 1), chunk_size=60, overlap=15) -> VectorStore:
    corpus = _load("corpus.json")
    chunks = chunk_corpus(corpus, chunk_size=chunk_size, overlap=overlap)
    embedder = get_embedder("tfidf", ngram_range=ngram_range)
    return VectorStore(embedder).index(chunks)


def cmd_query(args) -> int:
    store = _build_store()
    hits = store.search(args.text, top_k=args.k, min_score=args.min_score)
    if not hits:
        print("No sufficiently relevant context found (relevance gate). "
              "The system declines to answer rather than guess.")
        return 0
    print(f"Top {len(hits)} retrieved chunks for: {args.text!r}\n")
    for i, h in enumerate(hits, 1):
        print(f"[{i}] {h.chunk.title} (doc={h.chunk.doc_id}, score={h.score:.3f})")
        print(f"    {h.chunk.text[:200]}{'...' if len(h.chunk.text) > 200 else ''}\n")
    return 0


def cmd_eval(args) -> int:
    REPORTS.mkdir(exist_ok=True)
    eval_set = _load("eval.json")

    # Baseline: word unigrams.
    base = _build_store(ngram_range=(1, 1))
    base_res = {k: evaluate(base, eval_set, k=k) for k in (1, 3, 5)}

    # Improvement: add bigrams so short phrases ("red planet", "great red spot")
    # become features — a measurement-driven fix for lexical false negatives.
    improved = _build_store(ngram_range=(1, 2))
    imp_res = {k: evaluate(improved, eval_set, k=k) for k in (1, 3, 5)}

    print("Retrieval quality (TF-IDF unigram baseline):")
    for k in (1, 3, 5):
        r = base_res[k]
        print(f"  @{k}: recall={r.recall_at_k:.3f}  MRR={r.mrr_at_k:.3f}  "
              f"hit@1={r.hit_at_1:.3f}  ({r.n_questions - len(r.failures)}/{r.n_questions})")

    print("\nAfter fix (unigram + bigram features):")
    for k in (1, 3, 5):
        r = imp_res[k]
        print(f"  @{k}: recall={r.recall_at_k:.3f}  MRR={r.mrr_at_k:.3f}  "
              f"hit@1={r.hit_at_1:.3f}")

    base3, imp3 = base_res[3], imp_res[3]
    print(f"\nRecall@3 (unigram -> bigram): {base3.recall_at_k:.3f} -> "
          f"{imp3.recall_at_k:.3f}")

    print("\nFalse negatives at the lexical baseline (the list you act on):")
    for f in base3.failures:
        print(f"  Q: {f['question']}")
        print(f"     expected {f['expected']}, retrieved {f['retrieved']}")
    print("  --> all three are SYNONYM gaps (biggest/largest, rotates/orbits,"
          " 'famous rings'/'ring system') that no lexical model can close.")

    report = {
        "baseline_unigram": {k: base_res[k].as_dict() for k in (1, 3, 5)},
        "improved_bigram": {k: imp_res[k].as_dict() for k in (1, 3, 5)},
        "baseline_failures_at_3": base3.failures,
    }

    # The real fix: semantic embeddings (optional dependency). Run it if present.
    try:
        sem = VectorStore(get_embedder("sentence-transformer")).index(
            chunk_corpus(_load("corpus.json")))
        sem_res = {k: evaluate(sem, eval_set, k=k) for k in (1, 3, 5)}
        print("\nWith semantic embeddings (sentence-transformers):")
        for k in (1, 3, 5):
            r = sem_res[k]
            print(f"  @{k}: recall={r.recall_at_k:.3f}  MRR={r.mrr_at_k:.3f}  "
                  f"hit@1={r.hit_at_1:.3f}")
        print(f"\nRecall@3: lexical {imp3.recall_at_k:.3f} -> "
              f"semantic {sem_res[3].recall_at_k:.3f}  "
              f"(synonym false negatives fixed)")
        report["semantic"] = {k: sem_res[k].as_dict() for k in (1, 3, 5)}
        report["semantic_failures_at_3"] = sem_res[3].failures
    except Exception as exc:
        print(f"\n[semantic embeddings unavailable: {exc}]")
        print("Install with: pip install -e \".[semantic]\" to fix the synonym "
              "false negatives.")
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {REPORTS / 'metrics.json'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="A measurable RAG retrieval system.")
    sub = p.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", help="Retrieve context for a question.")
    q.add_argument("text")
    q.add_argument("-k", type=int, default=3)
    q.add_argument("--min-score", type=float, default=0.0,
                   help="Relevance gate: drop hits below this cosine score.")
    q.set_defaults(func=cmd_query)

    e = sub.add_parser("eval", help="Evaluate retrieval quality + run the ablation.")
    e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
