"""Retrieval metrics. They accept several right chunks per question, although the main grid has one."""

from math import log2
from statistics import mean

from src.schemas import Metrics


def recall(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(relevant.intersection(ranked[:k])) / k


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    return next((1 / rank for rank, chunk_id in enumerate(ranked, 1) if chunk_id in relevant), 0.0)


def average_precision(ranked: list[str], relevant: set[str]) -> float:
    hits = [rank for rank, chunk_id in enumerate(ranked, 1) if chunk_id in relevant]
    return sum(found / rank for found, rank in enumerate(hits, 1)) / len(relevant)


def ndcg(ranked: list[str], relevant: set[str], k: int) -> float:
    gain = sum(1 / log2(rank + 1) for rank, chunk_id in enumerate(ranked[:k], 1) if chunk_id in relevant)
    return gain / sum(1 / log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))


def summarize(retrieved: list[list[str]], relevant: list[set[str]], k_values, avg_time: float) -> Metrics:
    """Average every metric over the questions. MRR and MAP use all the retrieved chunks (the top 10)."""
    pairs = list(zip(retrieved, relevant, strict=True))

    def at_k(metric):
        return {k: mean(metric(ranked, right, k) for ranked, right in pairs) for k in k_values}

    return Metrics(
        recall_at_k=at_k(recall), precision_at_k=at_k(precision), ndcg_at_k=at_k(ndcg),
        mrr=mean(reciprocal_rank(*pair) for pair in pairs),
        map_score=mean(average_precision(*pair) for pair in pairs),
        total_queries=len(pairs), avg_retrieval_time=avg_time,
    )
