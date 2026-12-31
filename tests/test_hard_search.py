import json
from types import SimpleNamespace

import numpy as np
import pytest
from rich.console import Console

from src import config, hard_search
from src.embedding_report import index_folder
from src.hard_questions import apply_review
from src.schemas import HardFact, HardQuestion
from src.vector_store import VectorStore
from tests.test_retrievers import TEXTS, VECTORS, make_chunk


def hard(at, kind, text, *quotes):
    return HardQuestion(id=f"{kind}_{at}", kind=kind, question=text, answer="a", facts=[HardFact(fact="f", quotes=[quote]) for quote in quotes])


QUESTIONS = [
    hard(1, "repeated", "how hot for chicken", "Cook poultry to 74°C"),
    hard(1, "several_chunks", "chicken heat and fish cold", "Cook poultry to 74°C", "Store fish at –1°C"),
    hard(1, "staff_wording", "soap?", "Wash hands with soap"),
]


def test_a_question_is_answered_only_with_every_fact():
    facts = [{"a", "b"}, {"c"}]
    assert hard_search.score(["x", "b", "c"], facts) == {"answered": 1, "facts": 1, "mrr": 0.5}
    assert hard_search.score(["b", "x", "y", "z", "w", "c"], facts) == {"answered": 0, "facts": 0.5, "mrr": 1}
    assert hard_search.score([], facts) == {"answered": 0, "facts": 0, "mrr": 0}


def test_review_removes_questions_and_facts(tmp_path):
    path = tmp_path / "review.json"
    assert apply_review(QUESTIONS, path) == QUESTIONS
    path.write_text(json.dumps({"rejected": [{"question": "soap?"}], "removed_facts": [{"question": "chicken heat and fish cold", "quote": "Store fish at –1°C"}]}))
    kept = apply_review(QUESTIONS, path)
    assert [question.id for question in kept] == ["repeated_1", "several_chunks_1"] and len(kept[1].facts) == 1


@pytest.fixture
def saved(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "BOOTSTRAP_SAMPLES", 100)
    chunks = [make_chunk(at, text) for at, text in enumerate(TEXTS)]
    store = VectorStore(3)
    store.add(chunks, VECTORS)
    for name in config.CHUNKING_CONFIGS:
        for model in config.EMBEDDING_DIMENSIONS:
            store.save(index_folder(name, model))
    order = ["large_fixed_256_vector", "large_fixed_256_hybrid", "large_sentence_5_hybrid", "small_fixed_256_vector", "large_fixed_512_bm25", "small_fixed_512_bm25"]
    (tmp_path / "results.json").write_text(json.dumps([{"experiment_id": f"text-embedding-3-{key}"} for key in order]))
    (tmp_path / "hard").mkdir()
    (tmp_path / "hard" / "questions.jsonl").write_text("".join(q.model_dump_json() + "\n" for q in QUESTIONS))
    monkeypatch.setattr(hard_search, "parse", lambda path: SimpleNamespace(text="\n\n".join(TEXTS)))
    monkeypatch.setattr(hard_search, "chunk_document", lambda document, chunking: chunks)
    monkeypatch.setattr(hard_search, "estimate_cost", lambda texts: {})
    calls = []
    monkeypatch.setattr(hard_search, "embed_texts", lambda texts, model: (calls.append(model), (np.tile([1, 0.1, 0], (len(texts), 1)), None))[1])
    return calls


def test_best_setups_and_the_bm25_baseline_are_run(saved, tmp_path, capsys):
    results = hard_search.search_hard_set(tmp_path, Console(width=80))
    assert [key.removeprefix("text-embedding-3-") for key in results] == [
        "large_fixed_256_vector", "large_fixed_256_hybrid", "large_sentence_5_hybrid", "large_fixed_512_bm25"]
    assert saved == ["text-embedding-3-large"]
    assert json.loads((tmp_path / "hard" / "results.json").read_text()) == results
    assert "…" not in capsys.readouterr().out


def test_no_api_call_when_a_fact_is_in_no_chunk(saved, tmp_path):
    (tmp_path / "hard" / "questions.jsonl").write_text(hard(1, "repeated", "q", "words that are not there").model_dump_json())
    with pytest.raises(ValueError, match="repeated_1"):
        hard_search.search_hard_set(tmp_path, Console(width=80))
    assert saved == []
