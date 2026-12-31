"""OpenRouter clients and Logfire tracing."""

import os
from functools import lru_cache, wraps
from threading import RLock

import instructor
import logfire
from openai import OpenAI

from src.config import OPENROUTER_BASE_URL

_setup_lock = RLock()


def _once(create):
    """Cache a client. The lock stops parallel threads from each setting one up."""
    cached = lru_cache(maxsize=1)(create)

    @wraps(create)
    def get():
        with _setup_lock:
            return cached()

    get.cache_clear = cached.cache_clear
    return get


@_once
def setup_tracing():
    """Without LOGFIRE_TOKEN nothing leaves the machine."""
    logfire.configure(send_to_logfire="if-token-present", service_name="aiwaiter-rag", console=False)


@_once
def openai_client():
    """Plain client, used for embeddings. Call run_startup_checks first so the key is loaded."""
    setup_tracing()
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=4,
        timeout=90,
    )
    logfire.instrument_openai(client)
    return client


@_once
def instructor_client():
    """Client that returns validated Pydantic objects, used for QA generation and judging."""
    return instructor.from_openai(openai_client(), mode=instructor.Mode.JSON_SCHEMA)
