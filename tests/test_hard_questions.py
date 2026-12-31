import json
import sqlite3

import pytest
from rich.console import Console

from src import config, hard_questions
from src.hard_questions import Places, check_draft, choose, collect_facts, draft_problem, fact_problem, fill_kind, repeated_drafts, writer_prompt
from src.schemas import FactPlaces, HardDraft, HardDrafts, HardFact, HardQuestion, HardVerdict
from tests.test_retrievers import make_chunk

FILLER = " ".join(f"word{at}" for at in range(80))
PARTS = [
    "Reheat leftovers to 74°C before serving them.", FILLER,
    "Cool cooked food to 20°C within two hours.", FILLER + " more",
    "Leftovers must be reheated to 74°C every time.",
]
TEXT = "\n\n".join(PARTS)


@pytest.fixture
def places():
    return Places(TEXT, {
        "small": [make_chunk(at, text) for at, text in enumerate(PARTS)],
        "large": [make_chunk(10, "\n\n".join(PARTS[:2])), make_chunk(11, "\n\n".join(PARTS[2:]))],
    })


def draft(*quotes, question="How hot do I get old soup?", answer="74°C"):
    return HardDraft(question=question, answer=answer, facts=[{"fact": f"fact {at}", "quote": quote} for at, quote in enumerate(quotes)])


def verdict(places=(), **changes):
    values = {"reason": "r", "natural": True, "fits_kind": True, "specific": True, "answer_correct": True, "needs_every_fact": True, **changes}
    return HardVerdict(places=list(places), **values)


REHEAT, REHEAT_AGAIN, COOL = "Reheat leftovers to 74°C", "must be reheated to 74°C", "to 20°C within two hours"


class FakeLLM:
    api_calls = cached_calls = cost = 0

    def __init__(self, batches=(), reply=None):
        self.batches, self.reply, self.prompts = list(batches), reply or verdict(), []

    def ask(self, model, prompt, schema, effort, max_tokens=0):
        self.prompts.append(prompt)
        return HardDrafts(questions=self.batches.pop(0)) if schema is HardDrafts else self.reply

    def close(self):
        pass


@pytest.mark.parametrize("bad, reason", [
    (draft("Reheat leftovers to 75°C"), "not exactly"),
    (draft("74°C"), "words"),
    (draft(REHEAT, question="What does the table say?"), "source"),
    (draft(REHEAT, question="What does Figure\u202f4 show?"), "source"),
    (draft(REHEAT, question="Can I cool cooked food to 20°C within two hours?"), "copies"),
])
def test_code_checks_reject_bad_drafts(places, bad, reason):
    assert reason in draft_problem("staff_wording", bad, places, TEXT)


def test_number_of_facts_depends_on_the_kind(places):
    one, two, three = draft(REHEAT), draft(REHEAT, COOL), draft(REHEAT, COOL, REHEAT_AGAIN)
    assert [draft_problem("several_chunks", d, places, TEXT) is None for d in (one, two, three)] == [False, True, True]
    assert [draft_problem("staff_wording", d, places, TEXT) is None for d in (one, two, three)] == [True, True, False]


def test_judge_checks_that_the_question_fits_its_kind(places):
    llm = FakeLLM(reply=verdict(fits_kind=False))
    facts, problem = check_draft("staff_wording", draft(REHEAT), places, TEXT, llm)
    assert facts is None and "fits_kind" in problem and hard_questions.KIND_RULES["staff_wording"] in llm.prompts[0]


def test_only_real_quotes_from_the_judge_are_added(places):
    found = verdict([FactPlaces(fact=1, quotes=[REHEAT_AGAIN, "reheat LEFTOVERS to 74°C", "made up words here"]), FactPlaces(fact=9, quotes=[COOL])])
    assert collect_facts(draft(REHEAT), found, places)[0].quotes == [REHEAT, REHEAT_AGAIN]


def test_right_chunks_accept_any_quote_in_every_config(places):
    facts = [HardFact(fact="f", quotes=[REHEAT, REHEAT_AGAIN]), HardFact(fact="g", quotes=[COOL])]
    assert places.right_chunks(facts) == {"small": [{"c0", "c4"}, {"c2"}], "large": [{"c10", "c11"}, {"c11"}]}


def test_facts_must_fit_the_kind_in_every_config(places):
    def facts(*groups):
        return [HardFact(fact="f", quotes=group) for group in groups]

    assert fact_problem("several_chunks", facts([REHEAT], [COOL]), places) is None
    assert "One short passage" in fact_problem("several_chunks", facts([REHEAT, REHEAT_AGAIN], [COOL]), places)  # both in c11
    assert "not whole" in fact_problem("staff_wording", facts(["serving them word0 word1"]), places)
    assert fact_problem("repeated", facts([REHEAT, REHEAT_AGAIN]), places) is None
    assert "one place" in fact_problem("repeated", facts([REHEAT, "leftovers to 74°C before serving"]), places)


def test_places_of_a_repeated_answer_count_as_one_fact(places):
    llm = FakeLLM(reply=verdict([FactPlaces(fact=1, quotes=[REHEAT_AGAIN])]))
    facts, problem = check_draft("repeated", draft(REHEAT, REHEAT_AGAIN), places, TEXT, llm)
    assert problem is None and [fact.quotes for fact in facts] == [[REHEAT, REHEAT_AGAIN]]


def test_rounds_continue_with_feedback_until_the_kind_is_full(places):
    llm = FakeLLM([[draft("not in the book at all"), draft(REHEAT)], [draft(REHEAT_AGAIN), draft(COOL)]])
    questions, rejections, tried = fill_kind("staff_wording", 2, [], places, TEXT, llm)
    assert [q.id for q in questions] == ["staff_wording_01", "staff_wording_02", "staff_wording_03"] and tried == 4  # extras are kept for choose()
    assert questions[1].facts[0].quotes == [REHEAT_AGAIN] and len(rejections) == 1
    writer_prompts = [prompt for prompt in llm.prompts if "Write " in prompt]
    assert "not exactly" in writer_prompts[1] and "Do not ask about the same facts" in writer_prompts[1]


def test_same_fact_is_not_asked_twice_and_rounds_are_limited(places):
    llm = FakeLLM([[draft(REHEAT)]] * 9)
    questions, rejections, _ = fill_kind("staff_wording", 2, [], places, TEXT, llm)
    assert len(questions) == 1 and "same fact" in rejections[0]["reason"]
    assert len(llm.batches) == 9 - config.HARD_ROUNDS


def test_ready_drafts_are_used_before_writing(places):
    llm = FakeLLM(reply=verdict([FactPlaces(fact=1, quotes=[REHEAT_AGAIN])]))
    questions, _, tried = fill_kind("repeated", 1, [draft(REHEAT)], places, TEXT, llm)
    assert len(questions) == tried == 1 and len(llm.prompts) == 1  # the judge only


def test_prompts_are_filled(places):
    for kind in hard_questions.KINDS:
        prompt = writer_prompt(kind, 3, 1, TEXT, ["Old?"], [{"question": "Bad?", "reason": "Why."}])
        assert TEXT in prompt and "- Old?" in prompt and '"Bad?" Problem: Why.' in prompt and "\n\n3. " in prompt
        assert not any(f"[{name}]" in prompt for name in ("TEXTBOOK", "COUNT", "KIND", "STARTS", "NOTES"))
    assert '1. fact 0 (quote: "' in hard_questions.judge_prompt("repeated", draft(REHEAT), TEXT)


def test_choose_keeps_an_even_spread(places):
    def question(at, quote):
        return HardQuestion(id=f"q{at}", kind="staff_wording", question="q", answer="a", facts=[HardFact(fact="f", quotes=[quote])])

    group = [question(0, REHEAT_AGAIN), question(1, REHEAT), question(2, COOL)]
    assert choose(group, places, 5) == group
    assert [q.id for q in choose(group, places, 1)] == ["q2"]


def test_repeated_drafts_come_from_the_cache_once_per_place(places, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    (tmp_path / "qa").mkdir()
    rows = [("A", "Judge (answered elsewhere): x"), ("B", "Judge (answered elsewhere): x"), ("C", "Judge (natural): x"), ("D", "Judge (answered elsewhere): x"),
            ("E", "The evidence also appears in another passage.")]
    (tmp_path / "qa" / "rejected.json").write_text(json.dumps({"small": [{"question": q, "reason": r} for q, r in rows]}))
    evidence = {"A": REHEAT, "B": "leftovers to 74°C before serving", "C": COOL, "D": REHEAT_AGAIN, "E": COOL}
    with sqlite3.connect(tmp_path / "cache.sqlite") as cache:
        cache.execute("CREATE TABLE replies (key TEXT, reply TEXT)")
        cache.executemany("INSERT INTO replies VALUES (?, ?)", [(q, json.dumps({"question": q, "answer": "a", "evidence": e})) for q, e in evidence.items()])
    assert [d.question for d in repeated_drafts(places, tmp_path / "cache.sqlite")] == ["A", "D"]


def test_too_expensive_run_stops_before_any_call(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setattr(hard_questions, "parse", lambda path: SimpleNamespace(text=TEXT))
    monkeypatch.setattr(hard_questions, "chunk_document", lambda document, chunking: [make_chunk(0, TEXT)])
    monkeypatch.setattr(hard_questions, "repeated_drafts", lambda places: [draft(REHEAT)])
    monkeypatch.setattr(config, "MAX_HARD_COST", 0)
    llm = FakeLLM()
    with pytest.raises(ValueError, match="MAX_HARD_COST"):
        hard_questions.write_hard_set(tmp_path, Console(width=80), llm)
    assert llm.prompts == []
