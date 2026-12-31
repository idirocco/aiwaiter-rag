"""The `pool` step: find every chunk that answers each question, then score the 24 experiments again.

The judge sees the chunks found by any experiment, shuffled and without their origin. The chunk the
question was written from is hidden among them, as a check of the judge: it is a known right answer.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from random import Random
from statistics import mean

from rich.console import Console
from rich.table import Table

from src import config, metrics
from src.chunkers import count_tokens
from src.grid_search import compare_to_best, run_experiments
from src.llm import InvalidReply, StructuredLLM
from src.qa_generation import _fill, _joined
from src.retrieval_report import load_questions, load_store
from src.schemas import PoolVerdicts

REPLY_TOKENS_PER_PASSAGE = 120  # assumption for the estimate, with reasoning
REVIEW_SAMPLES = 20


@dataclass
class Judged:
    """The judge's decisions for one question."""

    source_id: str
    accepted: dict[str, dict] = field(default_factory=dict)  # chunk ID to {reason, evidence}
    bad_quotes: list[str] = field(default_factory=list)  # said yes, but the quote is not in the chunk
    unjudged: list[str] = field(default_factory=list)

    @property
    def relevant(self):
        return {self.source_id, *self.accepted}


def build_pools(done, questions):
    """Return, for each config and question, the shuffled IDs of every chunk found by any experiment."""
    pools = {name: [{question.relevant_chunk_ids[0]} for question in group] for name, group in questions.items()}
    for name, _, retrieved, _ in done.values():
        for pool, ids in zip(pools[name], retrieved, strict=True):
            pool.update(ids)
    shuffled = {}
    for name, group in pools.items():
        shuffled[name] = []
        for question, pool in zip(questions[name], group):
            ids = sorted(pool)
            Random(question.question).shuffle(ids)  # the same order every run, so cached replies are found
            shuffled[name].append(ids)
    return shuffled


def pool_prompt(question, texts):
    passages = "\n".join(f'<passage number="{at}">\n{text}\n</passage>' for at, text in enumerate(texts, 1))
    template = (config.PROMPTS_DIR / "pool_judge.txt").read_text(encoding="utf-8")
    return _fill(template, {"QUESTION": question.question, "ANSWER": question.answer, "PASSAGES": passages})


def _batches(ids, size):
    return [ids[at:at + size] for at in range(0, len(ids), size)]


def judge_question(question, ids, texts, llm):
    judged = Judged(question.relevant_chunk_ids[0])
    waiting = ids
    # Passages the judge skipped are asked again one at a time.
    for size in (config.POOL_BATCH_SIZE, 1):
        skipped = []
        for batch in _batches(waiting, size):
            try:
                reply = llm.ask(config.JUDGE_MODEL, pool_prompt(question, [texts[i] for i in batch]), PoolVerdicts, config.JUDGE_EFFORT)
            except InvalidReply:
                skipped += batch
                continue
            verdicts = {verdict.passage: verdict for verdict in reply.verdicts}
            for number, chunk_id in enumerate(batch, 1):
                verdict = verdicts.get(number)
                if verdict is None:
                    skipped.append(chunk_id)
                elif verdict.same_situation and verdict.complete:
                    quote = _joined(verdict.evidence)
                    if quote.strip() and quote in _joined(texts[chunk_id]):
                        judged.accepted[chunk_id] = {"reason": verdict.reason, "evidence": verdict.evidence}
                    else:
                        judged.bad_quotes.append(chunk_id)
        waiting = skipped
    judged.unjudged = waiting
    return judged


def judge_pools(questions, pools, texts, llm):
    jobs = [(name, question, ids) for name, group in questions.items() for question, ids in zip(group, pools[name], strict=True)]
    with ThreadPoolExecutor(config.QA_WORKERS) as pool:
        futures = [pool.submit(judge_question, question, ids, texts[name], llm) for name, question, ids in jobs]
        try:
            results = [future.result() for future in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    judged = {name: [] for name in questions}
    for (name, *_), result in zip(jobs, results):
        judged[name].append(result)
    return judged


def estimate_cost(questions, pools, texts):
    """Return (calls, dollars), ignoring any cached replies."""
    price_in, price_out = config.LLM_PRICES[config.JUDGE_MODEL]
    calls = cost = 0
    for name, group in questions.items():
        for question, ids in zip(group, pools[name]):
            for batch in _batches(ids, config.POOL_BATCH_SIZE):
                calls += 1
                cost += count_tokens(pool_prompt(question, [texts[name][i] for i in batch])) * price_in
                cost += len(batch) * REPLY_TOKENS_PER_PASSAGE * price_out
    return calls, cost / 1_000_000


def rescore(done, questions, judged):
    """Return {experiment ID: {mrr, hit5, mrr_all, hit5_all}}: one right chunk, then every right chunk."""
    scores = {}
    for key, (name, _, retrieved, _) in done.items():
        one = [set(question.relevant_chunk_ids) for question in questions[name]]
        every = [result.relevant for result in judged[name]]
        scores[key] = {
            f"{metric}{suffix}": mean(value)
            for suffix, relevant in (("", one), ("_all", every))
            for metric, value in (
                ("mrr", [metrics.reciprocal_rank(ids, right) for ids, right in zip(retrieved, relevant, strict=True)]),
                ("hit5", [bool(right.intersection(ids[:5])) for ids, right in zip(retrieved, relevant, strict=True)]),
            )
        }
    return scores


def _save(judged, scores, intervals, questions, texts):
    folder = config.OUTPUT_DIR / "pooled"
    folder.mkdir(parents=True, exist_ok=True)
    added = []
    for name, results in judged.items():
        rows = []
        for question, result in zip(questions[name], results):
            rows.append({"question": question.question, "answer": question.answer, "source_id": result.source_id,
                         "accepted": result.accepted, "bad_quotes": result.bad_quotes, "unjudged": result.unjudged})
            added += [(name, question, chunk_id, note) for chunk_id, note in result.accepted.items() if chunk_id != result.source_id]
        (folder / f"{name}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    results = [{"experiment_id": key, **scores[key], "mrr_all_95_interval": intervals[key][:2], "could_be_best": intervals[key][2]} for key in scores]
    (folder / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = ["# Added right answers to review", "", "For each one, check that the passage alone answers the question.", ""]
    for at, (name, question, chunk_id, note) in enumerate(Random(0).sample(added, min(REVIEW_SAMPLES, len(added))), 1):
        text = "\n".join(f"> {line}" for line in texts[name][chunk_id].splitlines())
        lines += [f"## {at}. {name}", "", f"- **Question:** {question.question}", f"- **Expected answer:** {question.answer}",
                  f"- **Judge's quote:** {' '.join(note['evidence'].split())}", "- [ ] OK", "", text, ""]
    (folder / "review.md").write_text("\n".join(lines), encoding="utf-8")


def print_judging(judged, pools, console):
    table = Table(title="Chunks that answer each question")
    for column in ("Config", "Judged", "Added", "With 2+", "Source", "Bad quotes", "Unjudged"):
        table.add_column(column, no_wrap=True)
    for name, results in judged.items():
        table.add_row(
            name, str(sum(map(len, pools[name]))), str(sum(len(r.relevant) - 1 for r in results)),
            f"{sum(len(r.relevant) > 1 for r in results)}/{len(results)}",
            f"{sum(r.source_id in r.accepted for r in results)}/{len(results)}",
            str(sum(len(r.bad_quotes) for r in results)), str(sum(len(r.unjudged) for r in results)),
        )
    console.print(table)
    console.print("With 2+: questions with several right chunks. Source: how often the judge, without knowing it, accepted the chunk the question was written from.")


def print_scores(scores, before, intervals, console):
    table = Table(title="One right chunk, and every right chunk (all)")
    for column in ("Experiment", "MRR", "MRR all", "Hit@5", "Hit@5 all", "Place"):
        table.add_column(column, no_wrap=True)
    for place, (key, row) in enumerate(scores.items(), 1):
        table.add_row(
            key.removeprefix("text-embedding-"), f"{row['mrr']:.3f}", f"{row['mrr_all']:.3f}{'*' if intervals[key][2] else ''}",
            f"{row['hit5']:.3f}", f"{row['hit5_all']:.3f}", f"{before.index(key) + 1} > {place}",
        )
    console.print(table)
    console.print("* Best row, and rows whose gap to it could be chance.")


def run_pool(console=None, llm=None):
    console = console or Console()
    questions = load_questions()
    done, failures = run_experiments(questions, console)
    if failures:
        raise ValueError(f"{len(failures)} experiments are missing. Run this first: python -m src.pipeline grid")
    model = next(iter(config.EMBEDDING_DIMENSIONS))
    texts = {name: {chunk.id: chunk.text for chunk in load_store(name, model, group).chunks} for name, group in questions.items()}
    pools = build_pools(done, questions)
    calls, dollars = estimate_cost(questions, pools, texts)
    total = sum(len(ids) for group in pools.values() for ids in group)
    console.print(f"{total:,} chunks to judge in {calls} calls. Rough estimate without cached replies: ${dollars:.2f}. Spending limit: ${config.MAX_POOL_COST:.2f}.")
    if dollars > config.MAX_POOL_COST:
        raise ValueError("the estimate is over MAX_POOL_COST in src/config.py.")

    llm = llm or StructuredLLM(config.MAX_POOL_COST)
    try:
        judged = judge_pools(questions, pools, texts, llm)
    finally:
        console.print(f"API calls: {llm.api_calls}, from cache: {llm.cached_calls}, cost: ${llm.cost:.3f}")
        llm.close()

    scores = rescore(done, questions, judged)
    before = sorted(scores, key=lambda key: (-scores[key]["mrr"], -scores[key]["hit5"]))
    scores = dict(sorted(scores.items(), key=lambda item: (-item[1]["mrr_all"], -item[1]["hit5_all"])))
    relevant = {name: [result.relevant for result in results] for name, results in judged.items()}
    intervals = compare_to_best({key: done[key] for key in scores}, questions, relevant)
    print_judging(judged, pools, console)
    print_scores(scores, before, intervals, console)
    _save(judged, scores, intervals, questions, texts)
    console.print(f"Results and {REVIEW_SAMPLES} added answers to review: {config.OUTPUT_DIR / 'pooled'}")
    return judged, scores
