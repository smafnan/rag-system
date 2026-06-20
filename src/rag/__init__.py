"""rag - a small, measurable retrieval-augmented-generation pipeline."""

from .chunking import Chunk, chunk_document, chunk_corpus
from .embeddings import TfidfEmbedder, SentenceTransformerEmbedder, get_embedder
from .store import VectorStore, Retrieved
from .evaluation import evaluate, EvalResult

__all__ = [
    "Chunk", "chunk_document", "chunk_corpus",
    "TfidfEmbedder", "SentenceTransformerEmbedder", "get_embedder",
    "VectorStore", "Retrieved",
    "evaluate", "EvalResult",
]
__version__ = "1.0.0"
