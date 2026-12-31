"""BM25, vector and hybrid retrieval behind the same `search(query, k)`."""

import re
import unicodedata
from collections.abc import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import HYBRID_ALPHA
from src.schemas import Chunk
from src.vector_store import VectorStore

_DASHES = re.compile("[\u2010-\u2015\u2212]")
# In order: a temperature ("-1 °C", "165°F"), a number ("12.5", "1,000"), a word ("don't").
_TOKEN = re.compile(r"(?<![\w°])-?\d+(?:\.\d+)?\s*°\s*[cf]\b|\d+(?:[.,]\d+)*|[^\W\d_]+(?:'[^\W\d_]+)*")


def tokenize(text: str) -> list[str]:
    """Split text for BM25. Used for both chunks and queries, so "74 °C" and "74°C" match."""
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    return [re.sub(r"[\s,]", "", token) for token in _TOKEN.findall(_DASHES.sub("-", text))]


def min_max(scores: np.ndarray) -> np.ndarray:
    """Rescale to 0-1. If all scores are equal they say nothing about the ranking, so return zeros."""
    low, high = scores.min(), scores.max()
    return (scores - low) / (high - low) if high > low else np.zeros_like(scores)


class Retriever:
    """Subclasses score every chunk; ranking is shared, so ties are always broken by document order."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def scores(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Return up to k chunks with their score, best first."""
        scores = self.scores(query)
        return [(self.chunks[at], float(scores[at])) for at in np.argsort(-scores, kind="stable")[:max(k, 0)]]


class BM25Retriever(Retriever):
    def __init__(self, chunks: list[Chunk]):
        super().__init__(chunks)
        self._index = BM25Okapi([tokenize(chunk.text) for chunk in chunks])

    def scores(self, query):
        return self._index.get_scores(tokenize(query))

    def search(self, query, k):
        # A score of 0 means no words in common, so it is not a result.
        return [(chunk, score) for chunk, score in super().search(query, k) if score > 0]


class VectorRetriever(Retriever):
    def __init__(self, store: VectorStore, embed_query: Callable[[str], np.ndarray]):
        super().__init__(store.chunks)
        self._store = store
        self._embed_query = embed_query

    def scores(self, query):
        found = {chunk.id: score for chunk, score in self._store.search(self._embed_query(query), len(self._store))}
        return np.array([found[chunk.id] for chunk in self.chunks])


class HybridRetriever(Retriever):
    """alpha * vector + (1 - alpha) * BM25, each rescaled to 0-1 for the query first."""

    def __init__(self, bm25: BM25Retriever, vector: VectorRetriever, alpha: float = HYBRID_ALPHA):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1.")
        if [chunk.id for chunk in bm25.chunks] != [chunk.id for chunk in vector.chunks]:
            raise ValueError("Both retrievers must search the same chunks.")
        super().__init__(vector.chunks)
        self._bm25, self._vector, self._alpha = bm25, vector, alpha

    def scores(self, query):
        return self._alpha * min_max(self._vector.scores(query)) + (1 - self._alpha) * min_max(self._bm25.scores(query))
