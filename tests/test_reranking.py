import json

import httpx
import numpy as np
import pytest
from openai import OpenAI
from rich.console import Console

from src import alpha_sweep, config, hard_search, rerank_comparison, reranker
from src.llm import SpendingLimitReached
from src.reranker import Reranker, read_order
from tests.test_hard_search import saved  # noqa: F401 (fixture)
from tests.test_retrieval_report import question
from tests.test_retrievers import TEXTS


def reply(*scores):
    return {"results": [{"index": at, "relevance_score": value} for at, value in enumerate(scores)], "usage": {"cost": 0.01}}


def test_order_follows_the_scores_and_must_be_complete():
    assert read_order(reply(0.1, 0.9, 0.5), 3) == [1, 2, 0]
    with pytest.raises(ValueError, match="do not match"):
        read_order(reply(0.1, 0.9), 3)
    with pytest.raises(ValueError, match="do not match"):
        read_order({"results": [{"index": 0, "relevance_score": 1}] * 2}, 2)


@pytest.fixture
def api(monkeypatch):
    """A real OpenAI client whose requests are answered here, to check what is sent."""
    sent = []

    def answer(request):
        sent.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json=reply(0.1, 0.9))

    client = OpenAI(base_url="https://test/api/v1", api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(reranker, "openai_client", lambda: client)
    return sent


def test_request_cache_and_spending_limit(api, tmp_path):
    first = Reranker(0.01, tmp_path / "cache.sqlite")
    assert first.rerank("q", ["a", "b"])["order"] == [1, 0]
    assert api == [("https://test/api/v1/rerank", {"model": config.RERANK_MODEL, "query": "q", "documents": ["a", "b"]})]
    assert first.rerank("q", ["a", "b"])["cost"] == 0.01 and len(api) == 1 and first.cost == 0.01
    assert first.is_cached("q", ["a", "b"]) and not first.is_cached("q", ["b", "a"])
    with pytest.raises(SpendingLimitReached):
        first.rerank("q", ["b", "a"])
    first.close()
    assert Reranker(0, tmp_path / "cache.sqlite").rerank("q", ["a", "b"])["order"] == [1, 0] and len(api) == 1


def test_no_call_without_texts(api, tmp_path):
    assert Reranker(1, tmp_path / "cache.sqlite").rerank("q", [])["order"] == [] and api == []


class FakeReranker:
    """Puts the texts in reverse order."""

    def __init__(self):
        self.api_calls = self.cached_calls = 0
        self.cost = 0.0

    def is_cached(self, query, texts):
        return False

    def rerank(self, query, texts):
        self.api_calls += 1
        return {"order": list(range(len(texts)))[::-1], "seconds": 0.5, "cost": 0.001}

    def close(self):
        pass


@pytest.fixture
def both_sets(saved, tmp_path, monkeypatch):  # noqa: F811
    (tmp_path / "qa").mkdir()
    rows = [question("How hot must poultry be?", "c0"), question("fish temperature", "c1")]
    for slot, row in enumerate(rows):
        row.metadata.slot = slot
    for name in config.CHUNKING_CONFIGS:
        (tmp_path / "qa" / f"{name}.jsonl").write_text("".join(row.model_dump_json() + "\n" for row in rows))
    return tmp_path


def test_reranking_changes_both_sets(both_sets, capsys):
    fake = FakeReranker()
    results = rerank_comparison.compare_reranking(both_sets, Console(width=80), fake)
    assert len(results) == 4 and results[0]["experiment_id"] == "text-embedding-3-large_fixed_256_vector"
    first = results[0]["main"]
    # Vector search puts c0 first and c1 fourth of five; reversed, they are fifth and second.
    assert first["without"]["mrr"] == pytest.approx((1 + 1 / first_rank(first, "without")) / 2)
    assert first["retrieved"]["with"][0] == first["retrieved"]["without"][0][::-1]
    assert first["with"]["mrr"] == pytest.approx((1 / len(TEXTS) + 1 / first_rank(first, "with")) / 2)
    assert first["questions_worse"] >= 1 and results[0]["rerank_seconds"] == 0.5
    assert json.loads((both_sets / "rerank_comparison.json").read_text())["setups"][0]["hard"]["with"] == results[0]["hard"]["with"]
    assert "…" not in capsys.readouterr().out


def first_rank(row, when):
    return row["retrieved"][when][1].index("c1") + 1


def test_rerank_stops_before_any_call_when_too_expensive(both_sets, monkeypatch):
    monkeypatch.setattr(config, "MAX_RERANK_COST", 0)
    fake = FakeReranker()
    with pytest.raises(ValueError, match="MAX_RERANK_COST"):
        rerank_comparison.compare_reranking(both_sets, Console(width=80), fake)
    assert fake.api_calls == 0


def test_alpha_sweep_picks_on_the_main_set(both_sets, capsys):
    report = alpha_sweep.sweep_alpha(both_sets, Console(width=80))
    assert [row["alpha"] for row in report["alphas"]] == [0.3, 0.5, 0.7, 0.9]
    top = max(row["main_mrr"] for row in report["alphas"])
    assert next(row for row in report["alphas"] if row["alpha"] == report["best_alpha"])["main_mrr"] == top
    assert len(report["alphas"][0]["setups"]) == 8 and (both_sets / "alpha_sweep.json").exists()
    assert "…" not in capsys.readouterr().out


def test_paired_interval():
    assert alpha_sweep.paired_interval([0, 0, 0], [1, 1, 1]) == [1, 1, 1]
    change, low, high = alpha_sweep.paired_interval(np.zeros((40, 2)), np.tile([1, -1], (40, 1)))
    assert change == low == high == 0
