import json

import numpy as np
import pytest
from rich.console import Console

from src import config, metrics, visualization
from src.grid_search import experiment_id
from src.schemas import ExperimentResult


@pytest.fixture
def saved(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "VISUALIZATIONS_DIR", tmp_path / "charts")
    random, rows = np.random.default_rng(0), []
    for model in config.EMBEDDING_DIMENSIONS:
        for name in config.CHUNKING_CONFIGS:
            for method in config.RETRIEVAL_METHODS:
                retrieved = [[str(x) for x in random.permutation(12)[:10]] for _ in range(20)]
                rows.append(ExperimentResult(
                    experiment_id=experiment_id(name, model, method), embedding_model=model, chunking_method=name, retrieval_method=method,
                    metrics=metrics.summarize(retrieved, [{"0"}] * 20, config.K_VALUES, 0.001 if method == "bm25" else 0.5)).model_dump())
    (tmp_path / "results.json").write_text(json.dumps(rows))


def test_six_charts_are_saved(saved):
    paths = visualization.draw_charts(Console(quiet=True))
    assert len({path.name for path in paths}) == 6
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in paths)


def test_precision_follows_recall_with_one_right_chunk(saved):
    names, values = visualization.correlations(visualization.load_rows())
    assert values.shape == (14, 14)
    for one, other in (("Recall@5", "Precision@5"), ("MRR", "MAP"), ("Recall@1", "NDCG@1")):
        assert values[names.index(one), names.index(other)] == pytest.approx(1)


def test_pareto_ignores_tiny_time_differences():
    points = [(0.0011, 0.8), (0.0010, 0.7), (0.58, 0.9), (0.72, 0.9), (0.6, 0.85)]
    assert visualization.pareto(points) == [0, 2]


def test_missing_results_are_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    with pytest.raises(ValueError, match="pipeline grid"):
        visualization.draw_charts()
