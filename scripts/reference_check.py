"""Test the spec's reference findings on our grid, with 95% intervals. Run after `grid`: python -m scripts.reference_check"""

import json

import numpy as np

from src import config, metrics
from src.alpha_sweep import paired_interval
from src.grid_search import experiment_id
from src.retrieval_report import load_questions


def load_ranks():
    """Return {(model, config name, method): reciprocal rank of each question}."""
    ranks = {}
    for name, questions in load_questions().items():
        for model in config.EMBEDDING_DIMENSIONS:
            for method in config.RETRIEVAL_METHODS:
                path = config.OUTPUT_DIR / "experiments" / f"{experiment_id(name, model, method)}.json"
                retrieved = json.loads(path.read_text(encoding="utf-8"))["retrieved"]
                ranks[model.removeprefix("text-embedding-"), name, method] = [
                    metrics.reciprocal_rank(ids, set(question.relevant_chunk_ids)) for ids, question in zip(retrieved, questions, strict=True)]
    return ranks


def main():
    ranks = load_ranks()

    def compare(title, before, after):
        """Compare two groups of experiments. Each is given as {position in the key: value}."""
        first, second = (
            np.array([row for key, row in ranks.items() if all(key[at] == value for at, value in wanted.items())]).T for wanted in (before, after))
        change, low, high = paired_interval(first, second)
        print(f"{title}: {first.mean():.3f} to {second.mean():.3f}, change {change:+.3f} (95%: {low:+.3f} to {high:+.3f})")

    for method in config.RETRIEVAL_METHODS:
        compare(f"fixed_512 to fixed_256, {method}", {1: "fixed_512", 2: method}, {1: "fixed_256", 2: method})
    for method in ("vector", "hybrid"):
        compare(f"3-small to 3-large, {method}", {0: "3-small", 2: method}, {0: "3-large", 2: method})
    for before, after in (("bm25", "vector"), ("vector", "hybrid"), ("bm25", "hybrid")):
        compare(f"{before} to {after}, all configs", {2: before}, {2: after})
        for name in config.CHUNKING_CONFIGS:
            compare(f"  {name}", {1: name, 2: before}, {1: name, 2: after})


if __name__ == "__main__":
    main()
