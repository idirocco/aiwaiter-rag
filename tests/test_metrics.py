from math import log2

import pytest

from src import metrics

RANKED = ["a", "b", "c", "d", "e"]


def test_one_right_chunk_in_third_place():
    right = {"c"}
    assert [metrics.recall(RANKED, right, k) for k in (1, 3, 5)] == [0, 1, 1]
    assert [metrics.precision(RANKED, right, k) for k in (1, 3, 5)] == [0, 1 / 3, 1 / 5]
    assert metrics.reciprocal_rank(RANKED, right) == metrics.average_precision(RANKED, right) == 1 / 3
    assert metrics.ndcg(RANKED, right, 5) == pytest.approx(0.5) and metrics.ndcg(RANKED, right, 1) == 0


def test_several_right_chunks():
    right = {"a", "d", "missing"}
    assert metrics.recall(RANKED, right, 5) == 2 / 3
    assert metrics.reciprocal_rank(RANKED, right) == 1
    assert metrics.average_precision(RANKED, right) == pytest.approx((1 / 1 + 2 / 4) / 3)
    ideal = 1 + 1 / log2(3) + 1 / log2(4)
    assert metrics.ndcg(RANKED, right, 5) == pytest.approx((1 + 1 / log2(5)) / ideal)
    assert metrics.ndcg(RANKED, right, 1) == 1


def test_nothing_found_or_few_results():
    assert metrics.reciprocal_rank([], {"a"}) == metrics.average_precision([], {"a"}) == metrics.ndcg([], {"a"}, 5) == 0
    assert metrics.precision(["a"], {"a"}, 5) == 1 / 5  # divided by k even when fewer chunks come back


def test_summary_averages_over_questions():
    result = metrics.summarize([["a", "b"], ["a", "b"], ["a", "b"]], [{"a"}, {"b"}, {"z"}], (1, 3), 0.25)
    assert result.mrr == result.map_score == pytest.approx(0.5)
    assert result.recall_at_k == {1: pytest.approx(1 / 3), 3: pytest.approx(2 / 3)}
    assert (result.total_queries, result.avg_retrieval_time) == (3, 0.25)
    with pytest.raises(ValueError):
        metrics.summarize([["a"]], [], (1,), 0)
