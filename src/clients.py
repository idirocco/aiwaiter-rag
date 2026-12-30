"""OpenRouter clients and Logfire tracing."""

import os
from functools import lru_cache

import instructor
import logfire
from openai import OpenAI

from src.config import OPENROUTER_BASE_URL


@lru_cache(maxsize=1)
def setup_tracing():
    """Without LOGFIRE_TOKEN nothing leaves the machine."""
    logfire.configure(send_to_logfire="if-token-present", service_name="aiwaiter-rag", console=False)


@lru_cache(maxsize=1)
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


@lru_cache(maxsize=1)
def instructor_client():
    """Client that returns validated Pydantic objects, used for QA generation and judging."""
    return instructor.from_openai(openai_client(), mode=instructor.Mode.JSON_SCHEMA)
