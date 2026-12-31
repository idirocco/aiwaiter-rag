import json

import numpy as np
import pytest
from rich.console import Console

from src import config, grid_search
from src.embedding_report import index_folder
from src.schemas import ExperimentResult
from src.vector_store import VectorStore
from tests.test_retrieval_report import question
from tests.test_retrievers import TEXTS, VECTORS, make_chunk

QUESTIONS = [("How hot must poultry be?", "c0"), ("Where is fish stored?", "c1"), ("Is soap needed?", "c2")]


@pytest.fixture
def grid(monkeypatch, tmp_path):
    """Saved indexes and questions for every config, with fake embeddings and timings."""
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "BOOTSTRAP_SAMPLES", 200)
    (tmp_path / "qa").mkdir()
    store = VectorStore(3)
    store.add([make_chunk(at, text) for at, text in enumerate(TEXTS)], VECTORS)
    for name in config.CHUNKING_CONFIGS:
        rows = []
        for slot, (text, chunk_id) in enumerate(QUESTIONS):
            row = question(text, chunk_id)
            row.metadata.slot = slot
            rows.append(row.model_dump_json() + "\n")
        (tmp_path / "qa" / f"{name}.jsonl").write_text("".join(rows))
        for model in config.EMBEDDING_DIMENSIONS:
            store.save(index_folder(name, model))
    calls = {"embed": 0, "time": 0}
    vectors = {text: VECTORS[int(chunk_id[1])] for text, chunk_id in QUESTIONS}

    def fake_embed(texts, model):
        calls["embed"] += 1
        return np.array([vectors[text] for text in texts]), None

    def fake_time(texts, model):
        calls["time"] += 1
        return [0.2, 0.4]

    monkeypatch.setattr(grid_search, "embed_texts", fake_embed)
    monkeypatch.setattr(grid_search, "time_queries", fake_time)
    monkeypatch.setattr(grid_search, "estimate_cost", lambda texts: {})
    return calls


def test_grid_runs_everything_and_saves_the_best(grid, tmp_path, capsys):
    grid_search.run_grid()
    results = [ExperimentResult.model_validate(row) for row in json.loads((tmp_path / "results.json").read_text())]
    assert len(results) == len({r.experiment_id for r in results}) == 24
    assert [r.metrics.mrr for r in results] == sorted((r.metrics.mrr for r in results), reverse=True)
    best = json.loads((tmp_path / "best_config.json").read_text())
    assert best["experiment_id"] == results[0].experiment_id and best["metrics"]["mrr"] == 1
    assert "24/24 (0 reused" in capsys.readouterr().out
    assert grid == {"embed": 2, "time": 2}


def test_tables_fit_a_standard_terminal(grid, capsys):
    grid_search.run_grid(Console(width=80))
    assert "…" not in capsys.readouterr().out


def test_reported_time_includes_embedding_only_when_used(grid, tmp_path):
    grid_search.run_grid()
    for row in json.loads((tmp_path / "results.json").read_text()):
        seconds = row["metrics"]["avg_retrieval_time"]
        assert seconds < 0.1 if row["retrieval_method"] == "bm25" else 0.3 < seconds < 0.4


def test_second_run_reuses_results_until_something_changes(grid, tmp_path, capsys):
    grid_search.run_grid()
    first = (tmp_path / "results.json").read_text()
    grid_search.run_grid()
    assert "(24 reused" in capsys.readouterr().out and (tmp_path / "results.json").read_text() == first
    path = tmp_path / "qa" / "fixed_256.jsonl"
    path.write_text(path.read_text().replace("soap", "a towel"))
    with pytest.raises(ValueError):  # the fake vectors do not know the new question
        grid_search.run_grid()
    assert "(18 reused" in capsys.readouterr().out


def test_one_failure_does_not_stop_the_others(grid, tmp_path, capsys):
    (index_folder("semantic_300", "text-embedding-3-small") / "index.faiss").write_bytes(b"broken")
    (index_folder("sentence_5", "text-embedding-3-large") / "index.faiss").unlink()
    with pytest.raises(ValueError, match="6 experiments failed"):
        grid_search.run_grid()
    assert "18/24" in capsys.readouterr().out
    assert len(json.loads((tmp_path / "results.json").read_text())) == 18


def test_intervals_mark_ties(monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_SAMPLES", 500)
    rows = [question(f"q{at}", "right") for at in range(40)]
    for at, row in enumerate(rows):
        row.metadata.slot = at
    good, bad = [["right"]] * 40, [["wrong"]] * 40
    almost = good[:39] + [["wrong", "right"]]
    done = {"best": ("x", None, good, 9), "close": ("x", None, almost, 9), "far": ("x", None, bad, 9)}
    intervals = grid_search.compare_to_best(done, {"x": rows})
    assert [tied for *_, tied in intervals.values()] == [True, True, False]
    assert intervals["best"][:2] == (1, 1) and intervals["close"][0] < intervals["close"][1] <= 1
