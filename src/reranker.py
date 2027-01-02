"""Reranking through OpenRouter, cached on disk and counted against a spending limit."""

import json
import sqlite3
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter

from src.clients import openai_client
from src.config import OUTPUT_DIR, RERANK_MODEL
from src.llm import SpendingLimitReached

CACHE_PATH = OUTPUT_DIR / "rerank_cache.sqlite"


def read_order(response, count):
    """Return the positions of the texts, most relevant first. Every text must be there exactly once."""
    rows = sorted(response["results"], key=lambda row: -row["relevance_score"])
    order = [row["index"] for row in rows]
    if sorted(order) != list(range(count)):
        raise ValueError(f"the reranker returned {len(order)} results that do not match the {count} texts sent.")
    return order


class Reranker:
    def __init__(self, max_cost: float, cache_path: Path = CACHE_PATH):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = sqlite3.connect(cache_path, check_same_thread=False)
        self._cache.execute("CREATE TABLE IF NOT EXISTS orders (key TEXT PRIMARY KEY, reply TEXT)")
        self._lock = Lock()
        self.max_cost = max_cost
        self.cost = 0.0
        self.api_calls = self.cached_calls = 0

    def close(self):
        self._cache.close()

    def _saved(self, query, texts):
        key = sha256(json.dumps([RERANK_MODEL, query, texts]).encode()).hexdigest()
        row = self._cache.execute("SELECT reply FROM orders WHERE key = ?", (key,)).fetchone()
        return key, json.loads(row[0]) if row else None

    def is_cached(self, query, texts):
        with self._lock:
            return self._saved(query, texts)[1] is not None

    def rerank(self, query: str, texts: list[str]) -> dict:
        """Return the new order of the texts, and the seconds and dollars of the original call."""
        if not texts:
            return {"order": [], "seconds": 0.0, "cost": 0.0}
        with self._lock:
            key, saved = self._saved(query, texts)
            if saved:
                self.cached_calls += 1
                return saved
            if self.cost >= self.max_cost:
                raise SpendingLimitReached(f"Stopped after spending ${self.cost:.2f}. The limit is ${self.max_cost:.2f}, set in src/config.py.")
        start = perf_counter()
        # The OpenAI client has no rerank method, but it adds the key and retries here too.
        response = openai_client().post("/rerank", body={"model": RERANK_MODEL, "query": query, "documents": texts}, cast_to=object)
        seconds = perf_counter() - start
        cost = (response.get("usage") or {}).get("cost") or 0.0
        with self._lock:
            self.api_calls += 1
            self.cost += cost
            reply = {"order": read_order(response, len(texts)), "seconds": seconds, "cost": cost}
            with self._cache:
                self._cache.execute("INSERT OR REPLACE INTO orders VALUES (?, ?)", (key, json.dumps(reply)))
        return reply
