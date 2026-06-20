"""Embedders — turn text into vectors for similarity search.

Two interchangeable embedders behind one interface:

  * **TfidfEmbedder** (default): a classic TF-IDF vectoriser. Fully offline, no
    model download, fast, and a strong lexical baseline. `ngram_range` lets us
    capture short phrases — the lever we use later to fix retrieval misses.
  * **SentenceTransformerEmbedder** (optional): dense semantic embeddings from a
    pretrained model. Better at synonyms/paraphrase, but needs the
    `sentence-transformers` package and a one-time model download.

Both expose ``fit`` (learn vocabulary / load model), ``embed`` (vectorise), and
produce L2-normalised vectors so cosine similarity is just a dot product.
"""

from __future__ import annotations

import numpy as np


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class TfidfEmbedder:
    """Sparse TF-IDF embeddings (dense-ified for a uniform interface)."""

    name = "tfidf"

    def __init__(self, ngram_range: tuple[int, int] = (1, 1)) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english",
            ngram_range=ngram_range, sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self._vectorizer.fit(texts)
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit before embed.")
        mat = self._vectorizer.transform(texts).toarray().astype(np.float32)
        return _l2_normalize(mat)


class SentenceTransformerEmbedder:
    """Dense semantic embeddings via sentence-transformers (optional)."""

    name = "sentence-transformer"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Install the optional dependency: pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pretrained; nothing to fit

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, convert_to_numpy=True).astype(np.float32)
        return _l2_normalize(vecs)


def get_embedder(name: str = "tfidf", **kwargs):
    """Factory: 'tfidf' (default) or 'sentence-transformer'."""
    if name == "tfidf":
        return TfidfEmbedder(**kwargs)
    if name in ("sentence-transformer", "st"):
        return SentenceTransformerEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder '{name}'")
