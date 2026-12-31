from types import SimpleNamespace

import numpy as np
import pytest

from src import config, embedding_report, embeddings
from src.embeddings import embed_texts, missing_texts
from src.schemas import Chunk

MODEL = "text-embedding-3-small"


class FakeAPI:
    """Stands in for the OpenAI client: the vector depends only on the text."""

    def __init__(self):
        self.requests, self.fail_on, self.dimension = [], None, 8
        self.embeddings = self

    def create(self, model, input, encoding_format):
        if self.fail_on in input:
            raise RuntimeError("service down")
        self.requests.append((model, list(input)))
        rows = [SimpleNamespace(index=i, embedding=self.vector(text)) for i, text in enumerate(input)]
        return SimpleNamespace(data=rows[::-1], usage=SimpleNamespace(total_tokens=len(input)))  # out of order

    def vector(self, text):
        return np.random.default_rng(list(text.encode())).normal(size=self.dimension).tolist()


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI()
    monkeypatch.setattr(embeddings, "openai_client", lambda: fake)
    monkeypatch.setattr(embeddings, "EMBEDDING_BATCH_SIZE", 3)
    for model in config.EMBEDDING_DIMENSIONS:
        monkeypatch.setitem(config.EMBEDDING_DIMENSIONS, model, 8)
    return fake


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache.sqlite"


def test_vectors_match_their_texts_in_order(api, cache):
    texts = [f"text {n}" for n in range(8)]
    vectors, usage = embed_texts(texts, MODEL, cache)
    expected = np.array([api.vector(text) for text in texts])
    assert np.allclose(vectors, expected / np.linalg.norm(expected, axis=1, keepdims=True), atol=1e-6)
    assert (usage.embedded, usage.api_calls, usage.tokens) == (8, 3, 8)
    assert api.requests[0][0] == f"openai/{MODEL}"


def test_second_run_makes_no_api_calls(api, cache):
    first, _ = embed_texts(["a", "b"], MODEL, cache)
    api.requests.clear()
    second, usage = embed_texts(["b", "a"], MODEL, cache)
    assert api.requests == [] and (usage.cached, usage.api_calls) == (2, 0)
    assert np.array_equal(first, second[::-1])


def test_only_new_texts_are_sent_and_models_do_not_share(api, cache):
    embed_texts(["a", "b"], MODEL, cache)
    assert missing_texts(["a", "c", "c"], MODEL, cache) == ["c"]
    assert missing_texts(["a"], "text-embedding-3-large", cache) == ["a"]
    api.requests.clear()
    vectors, _ = embed_texts(["a", "c", "c"], MODEL, cache)
    assert api.requests[0][1] == ["c"] and np.array_equal(vectors[1], vectors[2])


def test_failure_keeps_the_batches_that_worked(api, cache):
    api.fail_on = "text 7"
    texts = [f"text {n}" for n in range(8)]
    with pytest.raises(RuntimeError, match="service down"):
        embed_texts(texts, MODEL, cache)
    assert missing_texts(texts, MODEL, cache) == ["text 6", "text 7"]


def test_wrong_dimension_is_rejected_and_not_cached(api, cache):
    api.dimension = 5
    with pytest.raises(ValueError, match="5 dimensions"):
        embed_texts(["a"], MODEL, cache)
    assert missing_texts(["a"], MODEL, cache) == ["a"]


def test_no_texts(api, cache):
    vectors, usage = embed_texts([], MODEL, cache)
    assert vectors.shape == (0, 8) and usage.api_calls == 0


@pytest.fixture
def step(api, monkeypatch, tmp_path):
    chunks = [
        Chunk(id=f"c{n}", text=f"text {n}", page_number=1, chunk_index=n, start_char=0, end_char=6, method="sentence",
              metadata={"chunk_size": 5, "overlap": 1, "parser": "pdfplumber"})
        for n in range(4)
    ]
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(embedding_report, "build_chunks", lambda path: {"sentence_5": chunks})
    monkeypatch.setattr(embedding_report, "count_tokens", lambda text: 1000)
    return api


def test_embed_step_builds_an_index_per_model(step, cache, capsys):
    embedding_report.embed_chunks("a.pdf", cache_path=cache)
    assert len(step.requests) == 4
    embedding_report.embed_chunks("a.pdf", cache_path=cache)
    assert len(step.requests) == 4 and "API calls in this run: 0" in capsys.readouterr().out
    for model in config.EMBEDDING_DIMENSIONS:
        assert len(embedding_report.VectorStore.load(embedding_report.index_folder("sentence_5", model))) == 4


def test_embed_step_stops_before_paying_too_much(step, cache, monkeypatch):
    monkeypatch.setattr(config, "MAX_EMBEDDING_COST", 0.0001)
    with pytest.raises(ValueError, match="MAX_EMBEDDING_COST"):
        embedding_report.embed_chunks("a.pdf", cache_path=cache)
    assert step.requests == []


def test_timing_embeds_each_question_alone_after_a_warm_up(api):
    seconds = embeddings.time_queries(["a", "b"], MODEL)
    assert len(seconds) == 2 and min(seconds) >= 0
    assert [texts for _, texts in api.requests] == [["a"], ["a"], ["b"]]
