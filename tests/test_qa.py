import json
from types import SimpleNamespace

import httpx
import numpy as np
import openai
import pytest
from pydantic import ValidationError

from src import config, llm as llm_module, qa_report
from src.llm import InvalidReply, SpendingLimitReached, StructuredLLM
from src.qa_generation import Corpus, generate, judge_prompt, keep_common_slots, similar_chunks, writer_prompt
from src.schemas import Chunk, QADraft, QAVerdict

TOPICS = ("ovens", "knives", "fridges", "sinks", "shelves", "gloves")
REPEATED = "Stir the stew with a long wire whisk until all of the seasoning is fully dissolved in water."


def corpus(texts=None):
    texts = texts or [f"The {t} need a careful check every morning before staff begin cooking {t} meals for guests." for t in TOPICS]
    chunks, text = [], ""
    for n, body in enumerate(texts):
        text += "\n\n" if text else ""
        chunks.append(Chunk(id=f"c{n}", text=body, page_number=n + 6, chunk_index=n, start_char=len(text), end_char=len(text) + len(body),
                            method="sentence", metadata={"chunk_size": 5, "overlap": 1, "parser": "pdfplumber"}))
        text += body
    return Corpus(chunks, text, [[at for at in range(len(texts)) if at != n][:3] for n in range(len(texts))])


def draft(topic="ovens", **changes):
    return QADraft(**{"question": f"When should {topic} be inspected?", "answer": "Every morning",
                      "evidence": f"The {topic} need a careful check every morning", "question_type": "factual"} | changes)


def verdict(**changes):
    return QAVerdict(**{"answerable": True, "answer_correct": True, "specific": True, "natural": True,
                        "other_passages": [], "reason": "ok"} | changes)


class FakeLLM:
    """Writes a valid question about whichever topic is in the passage, unless told otherwise."""

    def __init__(self, write=None, judge=None):
        self.write, self.judge, self.prompts = write, judge, []
        self.api_calls = self.cached_calls = 0
        self.cost = 0.0

    def close(self):
        pass

    def ask(self, model, prompt, schema, effort):
        self.prompts.append((schema, prompt))
        if schema is QAVerdict:
            return self.judge(prompt) if self.judge else verdict()
        topic = next(t for t in TOPICS if f"The {t} need" in prompt)
        return self.write(topic, prompt) if self.write else draft(topic)


@pytest.mark.parametrize("changes, expected", [
    ({}, None),
    ({"evidence": "“The ovens need a careful check – every morning”"}, None),  # punctuation may differ
    ({"evidence": "The ovens need a yearly check"}, "not an exact quote"),
    ({"evidence": "ovens"}, "too short"),
    ({"evidence": "need a careful check every morning before staff"}, "another passage"),
    ({"question": "What does the passage say about ovens?"}, "refers to its source"),
    ({"question": "Which ovens are mentioned?"}, "refers to its source"),
    ({"answer": "question: When? answer: Every morning"}, "only the answer"),
    ({"question": "Do staff need a careful check every morning before staff arrive?"}, "copies"),
])
def test_code_checks(changes, expected):
    problem = corpus().problem(0, draft(**changes))
    assert problem is None if expected is None else expected in problem


def test_evidence_in_the_overlap_is_rejected():
    shared = "Wash both hands after touching raw meat."
    texts = [f"Ovens are hot and need care at all times. {shared}", f"{shared} Dry them with a clean paper towel each time."]
    found = corpus(texts)
    found.text = f"{texts[0]} Dry them with a clean paper towel each time."  # the document holds the shared text once
    found.__post_init__()
    assert "another passage" in found.problem(0, draft(evidence=shared))


def test_repeated_and_tiny_chunks_are_not_used():
    found = corpus([REPEATED, "The ovens need a careful check every morning before staff begin cooking hot meals.", REPEATED, "Short."])
    assert [found.usable(n) for n in range(4)] == [False, True, False, False]


def test_every_slot_gets_its_own_chunk_and_the_code_sets_the_id():
    questions, rejections = generate(corpus(), FakeLLM(), slots=6)
    assert [q.relevant_chunk_ids for q in questions.values()] == [[f"c{n}"] for n in range(6)]
    assert [q.metadata.source_page for q in questions.values()] == [6, 7, 8, 9, 10, 11]
    assert list(questions) == [q.metadata.slot for q in questions.values()] and rejections == []


def test_rejected_draft_is_replaced_using_the_feedback():
    fake = FakeLLM(write=lambda topic, prompt: draft(topic) if "Problem:" in prompt else draft(topic, evidence="made up words here"))
    questions, rejections = generate(corpus(), fake, slots=2)
    assert len(questions) == 2 and len(rejections) == 2
    assert "not an exact quote" in rejections[0].reason


@pytest.mark.parametrize("changes, reason", [
    ({"answerable": False}, "answerable"), ({"natural": False}, "natural"), ({"other_passages": [2]}, "answered elsewhere"),
])
def test_judge_rejections_move_to_another_chunk(changes, reason):
    fake = FakeLLM(judge=lambda prompt: verdict(**changes) if "Question: When should ovens" in prompt else verdict())
    questions, rejections = generate(corpus(), fake, slots=1)
    assert len(questions) == 1  # slot 0 of 1 targets the middle, so ovens is never first
    fake = FakeLLM(judge=lambda prompt: verdict(**changes))
    questions, rejections = generate(corpus(), fake, slots=1)
    assert questions == {} and len(rejections) == config.QA_ATTEMPTS * config.QA_CHUNKS_PER_SLOT
    assert len({r.chunk_id for r in rejections}) == config.QA_CHUNKS_PER_SLOT and reason in rejections[0].reason


def test_judge_naming_a_passage_that_does_not_exist_is_ignored():
    questions, _ = generate(corpus(), FakeLLM(judge=lambda prompt: verdict(other_passages=[0, 99])), slots=1)
    assert len(questions) == 1


def test_invalid_replies_are_logged_and_skipped():
    def write(topic, prompt):
        if topic == "fridges":
            raise InvalidReply("bad json")
        return draft(topic)
    questions, rejections = generate(corpus(), FakeLLM(write=write), slots=6)
    assert 2 not in questions and len(questions) == 5
    assert [r.reason for r in rejections] == ["Invalid reply: bad json"]


def test_only_common_slots_are_kept():
    assert keep_common_slots({"a": {0: "a0", 1: "a1", 2: "a2"}, "b": {2: "b2", 0: "b0"}}) == {"a": ["a0", "a2"], "b": ["b0", "b2"]}


def test_similar_chunks_use_neighbors_meaning_and_words():
    texts = ["alpha beta", "gamma delta", "epsilon zeta", "eta theta", "iota kappa", "alpha beta lambda"]
    vectors = np.eye(6)
    vectors[0, 3] = 0.9
    picked = similar_chunks([SimpleNamespace(text=t) for t in texts], vectors, count=1)[0]
    assert picked == [1, 3, 5]


def test_prompts_are_filled_once():
    chunk = corpus(["Use [PASSAGE] and [QUESTION] signs near the ovens."]).chunks[0]
    prompt = writer_prompt(chunk, "factual", [("Old question?", "Too vague.")])
    assert "Use [PASSAGE] and [QUESTION] signs" in prompt and "Too vague." in prompt and "[FEEDBACK]" not in prompt
    assert "[QUESTION_TYPE]" not in prompt and "[OTHERS]" not in judge_prompt(draft(), chunk, [chunk])


# --- The LLM wrapper ---

def test_reply_schemas_have_no_patterns_but_still_reject_blanks():
    # Providers force the whole reply to match a pattern, which once cut every answer to one character.
    assert not any('"pattern"' in json.dumps(schema.model_json_schema()) for schema in (QADraft, QAVerdict))
    with pytest.raises(ValidationError):
        draft(question="  ")


@pytest.fixture
def client(monkeypatch):
    calls = []

    def create(**request):
        calls.append(request)
        if fake.error:
            raise fake.error
        return draft(), SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=1_000_000))

    fake = SimpleNamespace(calls=calls, error=None, chat=SimpleNamespace(completions=SimpleNamespace(create_with_completion=create)))
    monkeypatch.setattr(llm_module, "instructor_client", lambda: fake)
    return fake


def test_replies_are_cached_and_costed(client, tmp_path):
    first = StructuredLLM(10, tmp_path / "c.sqlite")
    reply = first.ask(config.QA_MODEL, "prompt", QADraft, "low")
    assert first.cost == pytest.approx(0.45) and first.api_calls == 1
    second = StructuredLLM(0, tmp_path / "c.sqlite")  # cached replies are free, so no limit applies
    assert second.ask(config.QA_MODEL, "prompt", QADraft, "low") == reply
    assert len(client.calls) == 1 and second.cached_calls == 1


def test_spending_limit_stops_new_calls(client, tmp_path):
    llm = StructuredLLM(0.40, tmp_path / "c.sqlite")
    llm.ask(config.QA_MODEL, "one", QADraft, "low")
    with pytest.raises(SpendingLimitReached):
        llm.ask(config.QA_MODEL, "two", QADraft, "low")
    assert len(client.calls) == 1


def test_api_errors_stop_the_run_but_bad_replies_do_not(client, tmp_path):
    llm = StructuredLLM(1, tmp_path / "c.sqlite")
    client.error = ValueError("not valid JSON")
    with pytest.raises(InvalidReply):
        llm.ask(config.QA_MODEL, "p", QADraft, "low")
    wrapped = RuntimeError("retries failed")
    wrapped.__cause__ = openai.APIConnectionError(request=httpx.Request("POST", "https://example.com"))
    client.error = wrapped
    with pytest.raises(openai.APIConnectionError):
        llm.ask(config.QA_MODEL, "p", QADraft, "low")


def test_report_saves_the_same_number_for_every_config(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "QA_PER_CONFIG", 6)
    monkeypatch.setattr(qa_report, "count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr(qa_report, "build_corpora", lambda path: {"a": corpus(), "b": corpus(corpus().text.split("\n\n")[:5])})
    qa_report.generate_and_report("a.pdf", llm=FakeLLM())
    saved = [(tmp_path / "qa" / f"{name}.jsonl").read_text().splitlines() for name in "ab"]
    assert len(saved[0]) == len(saved[1]) == 5 and "5/5" in capsys.readouterr().out
