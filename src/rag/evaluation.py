"""Retrieval evaluation — measure quality with numbers, not vibes.

Given a labelled set of (question -> relevant doc ids), we run each question
through the retriever and compute standard IR metrics:

  * **Recall@k**   — fraction of questions whose relevant doc appears in the top k.
                     (The headline number: "did we retrieve the answer at all?")
  * **MRR@k**      — Mean Reciprocal Rank: rewards putting the right doc *high*.
  * **Hit@1**      — fraction where the top result is relevant.
  * **Precision@k**— fraction of the top-k that are relevant.

We also surface the **false negatives** — the exact questions where retrieval
failed — because that list is what you actually act on to improve the system.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .store import VectorStore


@dataclass
class EvalResult:
    k: int
    recall_at_k: float
    mrr_at_k: float
    hit_at_1: float
    precision_at_k: float
    n_questions: int
    failures: list[dict] = field(default_factory=list)  # the false negatives

    def as_dict(self) -> dict:
        return {
            "k": self.k,
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr_at_k": round(self.mrr_at_k, 4),
            "hit_at_1": round(self.hit_at_1, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "n_questions": self.n_questions,
            "n_failures": len(self.failures),
        }


def _retrieved_doc_ids(store: VectorStore, query: str, k: int) -> list[str]:
    """Top-k retrieved *document* ids (dedup chunks back to their docs, in order)."""
    hits = store.search(query, top_k=k * 3)  # over-fetch chunks, then dedup to docs
    seen: list[str] = []
    for h in hits:
        if h.chunk.doc_id not in seen:
            seen.append(h.chunk.doc_id)
        if len(seen) >= k:
            break
    return seen


def evaluate(store: VectorStore, eval_set: list[dict], k: int = 3) -> EvalResult:
    """Compute retrieval metrics over ``eval_set`` at cutoff ``k``."""
    n = len(eval_set)
    recall_sum = mrr_sum = hit1_sum = precision_sum = 0.0
    failures: list[dict] = []

    for item in eval_set:
        question = item["question"]
        relevant = set(item["relevant"])
        retrieved = _retrieved_doc_ids(store, question, k)

        # Recall@k: did any relevant doc make the top k?
        hit = any(d in relevant for d in retrieved)
        recall_sum += 1.0 if hit else 0.0

        # MRR: reciprocal rank of the first relevant doc (0 if none).
        rr = 0.0
        for rank, d in enumerate(retrieved, start=1):
            if d in relevant:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        # Hit@1 and Precision@k.
        hit1_sum += 1.0 if (retrieved and retrieved[0] in relevant) else 0.0
        precision_sum += sum(1 for d in retrieved if d in relevant) / max(k, 1)

        if not hit:
            failures.append({
                "question": question,
                "expected": sorted(relevant),
                "retrieved": retrieved,
            })

    return EvalResult(
        k=k,
        recall_at_k=recall_sum / n,
        mrr_at_k=mrr_sum / n,
        hit_at_1=hit1_sum / n,
        precision_at_k=precision_sum / n,
        n_questions=n,
        failures=failures,
    )
