import json
import re

import pytest
from rich.console import Console

from src import config, pooled_judging
from src.llm import InvalidReply
from src.pooled_judging import Judged, build_pools, judge_question, pool_prompt, rescore
from src.schemas import PassageVerdict, PoolVerdicts
from tests.test_grid_search import grid  # noqa: F401
from tests.test_retrieval_report import question

TEXTS = {f"c{at}": f"Rule {at}: keep food hot at 60°C." for at in range(7)}


class FakeJudge:
    """Accepts the passages whose text contains one of `right`, quoting `quote`."""

    api_calls = cached_calls = cost = 0

    def __init__(self, right=(), quote="keep food hot", skip=(), fail_batches=False, complete=True):
        self.complete = complete
        self.right, self.quote, self.skip, self.fail_batches, self.prompts = right, quote, skip, fail_batches, []

    def ask(self, model, prompt, schema, effort):
        self.prompts.append(prompt)
        found = re.findall(r'<passage number="(\d+)">\n(.*?)\n</passage>', prompt, re.DOTALL)
        if self.fail_batches and len(found) > 1:
            raise InvalidReply("bad")
        return PoolVerdicts(verdicts=[
            PassageVerdict(passage=int(number), reason="r", same_situation=(yes := any(r in text for r in self.right)), complete=yes and self.complete, evidence=self.quote if yes else "")
            for number, text in found if len(found) == 1 or not any(s in text for s in self.skip)
        ])

    def close(self):
        pass


def test_pool_joins_every_result_once_in_a_repeatable_order():
    questions = {"x": [question("q", "c0")]}
    done = {"a": ("x", None, [["c1", "c2"]], 7), "b": ("x", None, [["c2", "c3"]], 7)}
    pools = build_pools(done, questions)
    assert sorted(pools["x"][0]) == ["c0", "c1", "c2", "c3"] and pools == build_pools(done, questions)


def test_judge_is_not_told_the_source():
    prompt = pool_prompt(question("How hot?", "c0"), [TEXTS["c0"], TEXTS["c1"]])
    assert "c0" not in prompt and "How hot?" in prompt and '<passage number="2">\nRule 1' in prompt and "[PASSAGES]" not in prompt


def test_only_verified_answers_are_added():
    judge = FakeJudge(right=["Rule 1", "Rule 6"])
    result = judge_question(question("q", "c0"), list(TEXTS), TEXTS, judge)
    assert set(result.accepted) == {"c1", "c6"} and result.relevant == {"c0", "c1", "c6"}
    assert len(judge.prompts) == 2 and result.unjudged == [] == result.bad_quotes
    for quote in ("not in the text", ""):
        result = judge_question(question("q", "c0"), list(TEXTS), TEXTS, FakeJudge(right=["Rule 1"], quote=quote))
        assert result.relevant == {"c0"} and result.bad_quotes == ["c1"]


@pytest.mark.parametrize("problem", [{"skip": ["Rule 1"]}, {"fail_batches": True}])
def test_skipped_passages_are_asked_again_alone(problem):
    result = judge_question(question("q", "c0"), list(TEXTS), TEXTS, FakeJudge(right=["Rule 1"], **problem))
    assert set(result.accepted) == {"c1"} and result.unjudged == []


def test_a_partial_answer_is_not_added():
    assert judge_question(question("q", "c0"), list(TEXTS), TEXTS, FakeJudge(right=["Rule 1"], complete=False)).relevant == {"c0"}


def test_rescoring_never_lowers_a_score():
    questions = {"x": [question("q", "c2"), question("r", "c3")]}
    done = {"a": ("x", None, [["c1", "c2"], ["c3"]], 7)}
    judged = {"x": [Judged("c2", {"c1": {}}), Judged("c3")]}
    assert rescore(done, questions, judged) == {"a": {"mrr": 0.75, "hit5": 1, "mrr_all": 1, "hit5_all": 1}}


def test_whole_step_saves_results_and_a_review_file(grid, tmp_path, capsys):  # noqa: F811
    judge = FakeJudge(right=["Cook"], quote="Cook")
    _, scores = pooled_judging.run_pool(Console(width=80), judge)
    assert len(scores) == 24 and all(row["mrr_all"] >= row["mrr"] and row["hit5_all"] >= row["hit5"] for row in scores.values())
    rows = json.loads((tmp_path / "pooled" / "results.json").read_text())
    assert [row["mrr_all"] for row in rows] == sorted((row["mrr_all"] for row in rows), reverse=True)
    assert "- [ ] OK" in (tmp_path / "pooled" / "review.md").read_text()
    assert "…" not in capsys.readouterr().out


def test_too_expensive_run_stops_before_any_call(grid, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "MAX_POOL_COST", 0)
    judge = FakeJudge()
    with pytest.raises(ValueError, match="MAX_POOL_COST"):
        pooled_judging.run_pool(Console(width=80), judge)
    assert judge.prompts == []
