import numpy as np
import pytest

from src.schemas import Chunk
from src.vector_store import VectorStore


def make_chunk(name, text="Rice"):
    return Chunk(id=name, text=text, page_number=6, chunk_index=0, start_char=0, end_char=len(text), method="sentence",
                 metadata={"chunk_size": 5, "overlap": 1, "parser": "pdfplumber"})


@pytest.fixture
def store():
    store = VectorStore(3)
    store.add([make_chunk("x"), make_chunk("y"), make_chunk("xy")], np.array([[2, 0, 0], [0, 5, 0], [1, 1, 0]]))
    return store


def ids(results):
    return [chunk.id for chunk, _ in results]


def test_search_ranks_by_cosine_similarity(store):
    results = store.search(np.array([10, 1, 0]), 3)
    assert ids(results) == ["x", "xy", "y"]
    assert [score for _, score in results] == pytest.approx([0.9950, 0.7740, 0.0995], abs=1e-4)
    assert len(store.search(np.array([1, 0, 0]), 99)) == 3
    assert store.search(np.array([1, 0, 0]), 0) == [] == VectorStore(3).search(np.array([1, 0, 0]), 5)


def test_get_returns_the_chunk_and_normalized_vector(store):
    chunk, vector = store.get("y")
    assert chunk.id == "y" and vector.tolist() == [0, 1, 0]


def test_update_replaces_text_and_vector(store):
    store.update(make_chunk("x", "Fish"), np.array([0, 0, 1]))
    assert len(store) == 3
    found, score = store.search(np.array([0, 0, 1]), 1)[0]
    assert (found.id, found.text, score) == ("x", "Fish", 1)


def test_delete_removes_the_chunk_from_search(store):
    store.delete(["x", "x"])
    assert len(store) == 2 and ids(store.search(np.array([1, 0, 0]), 3)) == ["xy", "y"]
    with pytest.raises(KeyError):
        store.get("x")


def test_unknown_and_duplicate_ids_are_rejected(store):
    for action in (lambda: store.delete(["y", "z"]), lambda: store.update(make_chunk("z"), np.array([1, 0, 0]))):
        with pytest.raises(KeyError, match="z"):
            action()
    for chunks in ([make_chunk("x")], [make_chunk("n"), make_chunk("n")]):
        with pytest.raises(ValueError, match="must be new"):
            store.add(chunks, np.ones((len(chunks), 3)))
    assert len(store) == 3


@pytest.mark.parametrize("vector", [[1, 0], [0, 0, 0], [np.nan, 0, 0]])
def test_bad_vectors_leave_the_store_unchanged(store, vector):
    with pytest.raises(ValueError):
        store.update(make_chunk("x"), np.array(vector))
    with pytest.raises(ValueError):
        store.add([make_chunk("new")], np.array(vector))
    assert len(store) == 3 and store.get("x")[1].tolist() == [1, 0, 0]


def test_save_and_load_keep_results_and_ids(store, tmp_path):
    store.delete(["y"])
    store.save(tmp_path / "index")
    loaded = VectorStore.load(tmp_path / "index")
    query = np.array([1, 0.2, 0])
    assert loaded.search(query, 5) == store.search(query, 5)
    loaded.add([make_chunk("new")], np.array([0, 0, 1]))  # must not reuse a taken ID
    assert ids(loaded.search(np.array([0, 0, 1]), 1)) == ["new"] and len(loaded) == 3


def test_mismatched_files_are_detected(store, tmp_path):
    store.save(tmp_path / "a")
    store.delete(["x"])
    store.save(tmp_path / "b")
    (tmp_path / "a" / "index.faiss").replace(tmp_path / "b" / "index.faiss")
    with pytest.raises(ValueError, match="do not match"):
        VectorStore.load(tmp_path / "b")
