"""FAISS index of chunks: exact cosine search with add, get, update, delete, save and load."""

import json
from pathlib import Path

import faiss
import numpy as np

from src.schemas import Chunk


class VectorStore:
    """Vectors are normalized on the way in, so the inner product is the cosine similarity."""

    def __init__(self, dimension: int):
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
        self._chunks: dict[int, Chunk] = {}  # FAISS only accepts integer IDs
        self._numbers: dict[str, int] = {}  # chunk ID to FAISS ID
        self._next = 0

    def __len__(self):
        return self._index.ntotal

    @property
    def dimension(self) -> int:
        return self._index.d

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def _prepare(self, vectors, count):
        vectors = np.array(vectors, dtype=np.float32, ndmin=2)  # a copy: normalize_L2 works in place
        if vectors.shape != (count, self.dimension):
            raise ValueError(f"Expected {count} vectors of {self.dimension} dimensions, got shape {vectors.shape}.")
        if not np.isfinite(vectors).all() or not vectors.any(axis=1).all():
            raise ValueError("Vectors must be finite and not all zeros.")
        faiss.normalize_L2(vectors)
        return vectors

    def _number(self, chunk_id):
        if chunk_id not in self._numbers:
            raise KeyError(f"No chunk with ID {chunk_id}")
        return self._numbers[chunk_id]

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        ids = [chunk.id for chunk in chunks]
        if len(set(ids)) < len(ids) or self._numbers.keys() & set(ids):
            raise ValueError("Every chunk ID must be new. Use update() to replace a chunk.")
        vectors = self._prepare(vectors, len(chunks))
        numbers = range(self._next, self._next + len(chunks))
        self._index.add_with_ids(vectors, np.array(numbers, dtype=np.int64))
        self._chunks.update(zip(numbers, chunks))
        self._numbers.update(zip(ids, numbers))
        self._next += len(chunks)

    def get(self, chunk_id: str) -> tuple[Chunk, np.ndarray]:
        number = self._number(chunk_id)
        return self._chunks[number], self._index.reconstruct(number)

    def delete(self, chunk_ids: list[str]) -> None:
        numbers = [self._number(chunk_id) for chunk_id in dict.fromkeys(chunk_ids)]
        self._index.remove_ids(np.array(numbers, dtype=np.int64))
        for number in numbers:
            del self._numbers[self._chunks.pop(number).id]

    def update(self, chunk: Chunk, vector: np.ndarray) -> None:
        """Replace the chunk that has the same ID."""
        self._number(chunk.id)
        vector = self._prepare(vector, 1)  # checked first, so a bad vector does not delete the old one
        self.delete([chunk.id])
        self.add([chunk], vector)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Return up to k chunks with their cosine similarity, best first."""
        k = min(k, len(self))
        if k < 1:
            return []
        scores, numbers = self._index.search(self._prepare(vector, 1), k)
        return [(self._chunks[int(number)], float(score)) for number, score in zip(numbers[0], scores[0])]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(folder / "index.faiss"))
        records = {number: chunk.model_dump() for number, chunk in self._chunks.items()}
        (folder / "chunks.json").write_text(json.dumps({"next": self._next, "chunks": records}), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "VectorStore":
        index = faiss.read_index(str(folder / "index.faiss"))
        saved = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        store = cls(index.d)
        store._index = index
        store._chunks = {int(number): Chunk.model_validate(chunk) for number, chunk in saved["chunks"].items()}
        store._numbers = {chunk.id: number for number, chunk in store._chunks.items()}
        store._next = saved["next"]
        if set(faiss.vector_to_array(index.id_map).tolist()) != set(store._chunks):
            raise ValueError(f"The index and chunks in {folder} do not match. Rebuild them with: python -m src.pipeline embed")
        return store
