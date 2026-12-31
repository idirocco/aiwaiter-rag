import numpy as np
import pytest

from src import config, retrieval_report
from src.embedding_report import index_folder
from src.retrievers import Retriever
from src.schemas import QAExample
from src.vector_store import VectorStore
from tests.test_retrievers import TEXTS, VECTORS, make_chunk


def question(text, chunk_id):
    return QAExample(question=text, answer="x", relevant_chunk_ids=[chunk_id], metadata={
        "source_page": 6, "chunk_method": "sentence", "question_type": "factual", "generation_method": "test"})


@pytest.fixture
def saved(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    (tmp_path / "qa").mkdir()
    store = VectorStore(3)
    store.add([make_chunk(at, text) for at, text in enumerate(TEXTS)], VECTORS)
    for name in config.CHUNKING_CONFIGS:
        (tmp_path / "qa" / f"{name}.jsonl").write_text(question("How hot must poultry be?", "c0").model_dump_json() + "\n")
        for model in config.EMBEDDING_DIMENSIONS:
            store.save(index_folder(name, model))
    calls = []

    def fake_embed(texts, model, cache_path):
        calls.append(model)
        return np.tile([1, 0.1, 0], (len(texts), 1)), None

    monkeypatch.setattr(retrieval_report, "embed_texts", fake_embed)
    return calls


def test_report_runs_and_both_alpha_checks_pass(saved, tmp_path, capsys):
    retrieval_report.compare_retrievers(cache_path=tmp_path / "cache.sqlite")
    printed = capsys.readouterr().out
    assert printed.count(f"{len(config.CHUNKING_CONFIGS) * 2}/{len(config.CHUNKING_CONFIGS) * 2}") == 2
    assert "hybrid" in printed and len(saved) == 2


def test_no_api_call_when_questions_do_not_match_the_index(saved, tmp_path):
    (tmp_path / "qa" / "semantic_300.jsonl").write_text(question("Gone?", "other").model_dump_json())
    with pytest.raises(ValueError, match="not in the index"):
        retrieval_report.compare_retrievers(cache_path=tmp_path / "cache.sqlite")
    assert saved == []


def test_rank_is_turned_into_scores():
    class Fixed(Retriever):
        def scores(self, query):
            return np.arange(7, 0, -1.0)

    retriever = Fixed([make_chunk(at, "Rice") for at in range(7)])
    rows = retrieval_report.evaluate(retriever, [question("a", "c1"), question("b", "c5"), question("c", "none")])
    assert [row[:2] for row in rows] == [(1 / 2, True), (1 / 6, False), (0, False)]
