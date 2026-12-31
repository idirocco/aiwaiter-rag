import numpy as np
import pytest

from src.retrievers import BM25Retriever, HybridRetriever, VectorRetriever, min_max, tokenize
from src.schemas import Chunk
from src.vector_store import VectorStore

TEXTS = ["Cook poultry to 74°C (165°F).", "Store fish at –1°C on ice.", "Wash hands with soap.", "Cook ground meat to 70°C.", "Keep the freezer clean."]
VECTORS = np.array([[1, 0.1, 0], [0, 1, 0], [0, 0.2, 1], [0.8, 0, 0.5], [0.1, 0.9, 0.4]])


def make_chunk(at, text):
    return Chunk(id=f"c{at}", text=text, page_number=6, chunk_index=at, start_char=0, end_char=len(text), method="sentence",
                 metadata={"chunk_size": 5, "overlap": 1, "parser": "pdfplumber"})


@pytest.fixture
def retrievers():
    store = VectorStore(3)
    store.add([make_chunk(at, text) for at, text in enumerate(TEXTS)], VECTORS)
    return BM25Retriever(store.chunks), VectorRetriever(store, lambda query: np.array([0.2, 1, 0.1]))


def ids(results):
    return [chunk.id for chunk, _ in results]


@pytest.mark.parametrize("text, tokens", [
    ("74°C, 74 °C and 74\u202f°C", ["74°c", "74°c", "and", "74°c"]),
    ("Fish at –1°C to 2°C", ["fish", "at", "-1°c", "to", "2°c"]),
    ("4°C–60°C", ["4°c", "60°c"]),
    ("12.5 ppm, 1,000 g", ["12.5", "ppm", "1000", "g"]),
    ("Don’t use food‑borne", ["don't", "use", "food", "borne"]),
    ("?!", []),
])
def test_tokenizer_keeps_numbers_and_temperatures(text, tokens):
    assert tokenize(text) == tokens


def test_bm25_finds_the_exact_temperature(retrievers):
    assert ids(retrievers[0].search("What reaches 74 °C?", 5)) == ["c0"]


def test_bm25_returns_nothing_without_shared_words(retrievers):
    assert retrievers[0].search("zebra", 5) == [] == retrievers[0].search("?", 5)


def test_vector_matches_the_store(retrievers):
    results = retrievers[1].search("anything", 3)
    assert ids(results) == ["c1", "c4", "c0"]
    assert results[0][1] == pytest.approx(1 / np.linalg.norm([0.2, 1, 0.1]), abs=1e-5)
    assert len(retrievers[1].search("anything", 99)) == 5 and retrievers[1].search("anything", 0) == []


def test_min_max():
    assert min_max(np.array([2.0, 4.0, 3.0])).tolist() == [0, 1, 0.5]
    assert min_max(np.array([3.0, 3.0])).tolist() == [0, 0]


def test_hybrid_ends_match_each_method(retrievers):
    bm25, vector = retrievers
    query = "Cook poultry on ice"
    assert ids(HybridRetriever(bm25, vector, 1).search(query, 5)) == ids(vector.search(query, 5))
    found = ids(bm25.search(query, 5))
    assert found and ids(HybridRetriever(bm25, vector, 0).search(query, len(found))) == found


def test_hybrid_combines_rescaled_scores(retrievers):
    bm25, vector = retrievers
    query = "Cook poultry on ice"
    expected = 0.7 * min_max(vector.scores(query)) + 0.3 * min_max(bm25.scores(query))
    scores = [score for _, score in HybridRetriever(bm25, vector, 0.7).search(query, 5)]
    assert scores == pytest.approx(sorted(expected, reverse=True))
    assert 0 <= min(scores) and max(scores) <= 1


def test_hybrid_rejects_bad_input(retrievers):
    bm25, vector = retrievers
    with pytest.raises(ValueError, match="alpha"):
        HybridRetriever(bm25, vector, 1.5)
    with pytest.raises(ValueError, match="same chunks"):
        HybridRetriever(BM25Retriever(bm25.chunks[:3]), vector)
