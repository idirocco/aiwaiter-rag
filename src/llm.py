"""Structured LLM calls through Instructor, cached on disk and counted against a spending limit."""

import json
import sqlite3
from hashlib import sha256
from pathlib import Path
from threading import Lock

from openai import APIError
from pydantic import BaseModel

from src.clients import instructor_client
from src.config import LLM_MAX_TOKENS, LLM_PRICES, OUTPUT_DIR

CACHE_PATH = OUTPUT_DIR / "llm_cache.sqlite"


class InvalidReply(RuntimeError):
    """The model did not return a valid object within its attempts."""


class SpendingLimitReached(RuntimeError):
    pass


def _api_error(error):
    """Find an API error (bad key, no credit, service down) behind Instructor's own exception."""
    while error is not None:
        if isinstance(error, APIError):
            return error
        error = error.__cause__ or error.__context__
    return None


class StructuredLLM:
    """Replies are cached by model, prompt and schema, so an interrupted run resumes without paying twice."""

    def __init__(self, max_cost: float, cache_path: Path = CACHE_PATH):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = sqlite3.connect(cache_path, check_same_thread=False)
        self._cache.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT)")
        self._lock = Lock()
        self.max_cost = max_cost
        self.cost = 0.0
        self.api_calls = 0
        self.cached_calls = 0

    def close(self):
        self._cache.close()

    def ask(self, model: str, prompt: str, schema: type[BaseModel], effort: str, max_tokens: int = LLM_MAX_TOKENS) -> BaseModel:
        request = [model, prompt, schema.model_json_schema(), effort]
        key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        with self._lock:
            row = self._cache.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
            if row:
                self.cached_calls += 1
                return schema.model_validate_json(row[0])
            if self.cost >= self.max_cost:
                raise SpendingLimitReached(f"Stopped after spending ${self.cost:.2f}. The limit is ${self.max_cost:.2f}, set in src/config.py.")
        try:
            reply, completion = instructor_client().chat.completions.create_with_completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_model=schema,
                max_retries=2,
                max_tokens=max_tokens,
                extra_body={"reasoning": {"effort": effort}},
            )
        except Exception as error:
            if api_error := _api_error(error):
                raise api_error
            raise InvalidReply(f"{model}: {type(error).__name__}") from error
        with self._lock:
            self.api_calls += 1
            if usage := getattr(completion, "usage", None):
                price_in, price_out = LLM_PRICES[model]
                self.cost += (usage.prompt_tokens * price_in + usage.completion_tokens * price_out) / 1_000_000
            with self._cache:
                self._cache.execute("INSERT OR REPLACE INTO replies VALUES (?, ?)", (key, reply.model_dump_json()))
        return reply
