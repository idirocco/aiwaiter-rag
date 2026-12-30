import json

import pytest
from pydantic import ValidationError

from src import config, startup_checks
from src.schemas import Chunk, ChunkingConfig, ExperimentResult, QAExample

CHUNK = {
    "id": "c1", "text": "Fish & Chips", "page_number": 5, "chunk_index": 42,
    "start_char": 1200, "end_char": 1212, "method": "fixed_size",
    "metadata": {"chunk_size": 256, "overlap": 50, "parser": "pdfplumber"},
}
QA = {
    "question": "What comes with the fish?", "answer": "Fries", "relevant_chunk_ids": ["c1"],
    "metadata": {"source_page": 5, "chunk_method": "fixed_size", "question_type": "factual",
                 "generation_method": "test"},
}
# Copied from the spec's example result.
RESULT = {
    "experiment_id": "text-embedding-3-small_fixed_size_256_vector",
    "embedding_model": "text-embedding-3-small",
    "chunking_method": "pdfplumber_fixed_size_chunk_size256_overlap50",
    "retrieval_method": "vector_text-embedding-3-small",
    "use_reranking": False,
    "metrics": {
        "recall_at_k": {"1": 0.85, "3": 0.95, "5": 1.0, "10": 1.0},
        "precision_at_k": {"1": 0.85, "3": 0.317, "5": 0.20, "10": 0.10},
        "mrr": 0.963, "map_score": 0.963,
        "ndcg_at_k": {"1": 0.85, "3": 0.933, "5": 0.975, "10": 0.975},
        "total_queries": 20, "avg_retrieval_time": 0.045,
    },
}


def test_grid_has_24_experiments():
    size = len(config.CHUNKING_CONFIGS) * len(config.EMBEDDING_DIMENSIONS) * len(config.RETRIEVAL_METHODS)
    assert size == 24


def test_slug_matches_spec():
    assert config.CHUNKING_CONFIGS["fixed_256"].slug == RESULT["chunking_method"]


@pytest.mark.parametrize("model, record", [(Chunk, CHUNK), (QAExample, QA), (ExperimentResult, RESULT)])
def test_records_round_trip_through_json(model, record):
    parsed = model.model_validate(record)
    assert model.model_validate_json(parsed.model_dump_json()) == parsed


def test_result_json_has_the_spec_shape():
    assert json.loads(ExperimentResult.model_validate(RESULT).model_dump_json()) == RESULT


@pytest.mark.parametrize("model, record", [
    (Chunk, CHUNK | {"end_char": 1300}),
    (Chunk, CHUNK | {"text": " " * 12}),
    (QAExample, QA | {"relevant_chunk_ids": []}),
    (QAExample, QA | {"relevant_chunk_ids": ["c1", "c2"]}),
    (ChunkingConfig, {"parser": "pypdf", "chunker": "sentence", "chunk_size": 5, "overlap": 5}),
])
def test_invalid_records_are_rejected(model, record):
    with pytest.raises(ValidationError):
        model.model_validate(record)


@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_key_explains_the_fix(monkeypatch, capsys, tmp_path, value):
    if value is None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", value)
    with pytest.raises(SystemExit) as error:
        startup_checks.ensure_api_key(tmp_path / ".env")
    assert error.value.code == 1
    assert "cp .env.example .env" in capsys.readouterr().err


def test_missing_package_and_data_folder_are_named(capsys, tmp_path):
    with pytest.raises(SystemExit):
        startup_checks.ensure_dependencies(["not_a_real_package"])
    with pytest.raises(SystemExit):
        startup_checks.find_pdf(tmp_path / "missing_data")
    err = capsys.readouterr().err
    assert "not_a_real_package" in err and "missing_data" in err


def test_first_pdf_alphabetically_is_used(tmp_path):
    for name in ("b.pdf", "A.PDF", "._a.pdf", "a.txt"):
        (tmp_path / name).touch()
    assert startup_checks.find_pdf(tmp_path).name == "A.PDF"


def test_clients_build_without_network(monkeypatch):
    from src import clients

    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    clients.openai_client.cache_clear()
    clients.instructor_client.cache_clear()
    try:
        assert str(clients.openai_client().base_url).startswith(config.OPENROUTER_BASE_URL)
        assert clients.instructor_client() is not None
    finally:
        clients.openai_client.cache_clear()
        clients.instructor_client.cache_clear()
