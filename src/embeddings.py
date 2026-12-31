"""Batched embeddings through OpenRouter, cached on disk so the same text is never paid for twice."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from src.clients import openai_client
from src.config import EMBEDDING_BATCH_SIZE, EMBEDDING_DIMENSIONS, EMBEDDING_WORKERS, OUTPUT_DIR

CACHE_PATH = OUTPUT_DIR / "embedding_cache.sqlite"


@dataclass
class EmbeddingUsage:
    cached: int = 0  # unique texts already on disk
    embedded: int = 0  # unique texts sent to the API
    api_calls: int = 0
    tokens: int = 0  # as billed by the provider


def _key(text):
    return sha256(text.encode()).hexdigest()


def _open_cache(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = sqlite3.connect(path)
    cache.execute("CREATE TABLE IF NOT EXISTS embeddings (model TEXT, text_hash TEXT, vector BLOB, PRIMARY KEY (model, text_hash))")
    return cache


def _read_cache(cache, model, keys):
    found = {}
    for key in keys:
        row = cache.execute("SELECT vector FROM embeddings WHERE model = ? AND text_hash = ?", (model, key)).fetchone()
        if row:
            found[key] = np.frombuffer(row[0], dtype=np.float32)
    return found


def missing_texts(texts: list[str], model: str, cache_path: Path = CACHE_PATH) -> list[str]:
    """Return the unique texts that would have to be sent to the API."""
    unique = {_key(text): text for text in texts}
    if not cache_path.exists():
        return list(unique.values())
    with closing(_open_cache(cache_path)) as cache:
        found = _read_cache(cache, model, unique)
    return [text for key, text in unique.items() if key not in found]


def _request(texts, model):
    """Embed one batch. The client retries rate limits and network errors with backoff."""
    response = openai_client().embeddings.create(model=f"openai/{model}", input=texts, encoding_format="float")
    rows = sorted(response.data, key=lambda row: row.index)
    if [row.index for row in rows] != list(range(len(texts))):
        raise ValueError(f"{model} returned {len(rows)} embeddings for {len(texts)} texts.")
    vectors = np.array([row.embedding for row in rows], dtype=np.float32)
    if vectors.shape[1] != EMBEDDING_DIMENSIONS[model]:
        raise ValueError(f"{model} returned {vectors.shape[1]} dimensions, expected {EMBEDDING_DIMENSIONS[model]}.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or not norms.all():
        raise ValueError(f"{model} returned an empty or invalid embedding.")
    return vectors / norms, response.usage.total_tokens if response.usage else 0


def embed_texts(texts: list[str], model: str, cache_path: Path = CACHE_PATH) -> tuple[np.ndarray, EmbeddingUsage]:
    """Return one normalized vector per text, in order, calling the API only for new texts."""
    keys = [_key(text) for text in texts]
    unique = dict(zip(keys, texts))
    with closing(_open_cache(cache_path)) as cache:
        vectors = _read_cache(cache, model, unique)
        usage = EmbeddingUsage(cached=len(vectors))
        new = [key for key in unique if key not in vectors]
        batches = [new[at:at + EMBEDDING_BATCH_SIZE] for at in range(0, len(new), EMBEDDING_BATCH_SIZE)]
        with ThreadPoolExecutor(EMBEDDING_WORKERS) as pool:
            pending = {pool.submit(_request, [unique[key] for key in batch], model): batch for batch in batches}
            error = None
            for future in as_completed(pending):
                try:
                    batch_vectors, tokens = future.result()
                except Exception as failure:  # keep saving the batches that worked, then report it
                    error = error or failure
                    continue
                batch = pending[future]
                # Saved batch by batch, so a later failure does not lose what was paid for.
                with cache:
                    cache.executemany(
                        "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                        [(model, key, vector.tobytes()) for key, vector in zip(batch, batch_vectors)],
                    )
                vectors.update(zip(batch, batch_vectors))
                usage.embedded += len(batch)
                usage.api_calls += 1
                usage.tokens += tokens
            if error:
                raise error
    if not keys:
        return np.empty((0, EMBEDDING_DIMENSIONS[model]), dtype=np.float32), usage
    return np.stack([vectors[key] for key in keys]), usage


def time_queries(texts: list[str], model: str) -> list[float]:
    """Embed each text in its own API call, bypassing the cache, and return the seconds each call took."""
    _request(texts[:1], model)  # not counted: the first call also opens the connection
    seconds = []
    for text in texts:
        start = perf_counter()
        _request([text], model)
        seconds.append(perf_counter() - start)
    return seconds
