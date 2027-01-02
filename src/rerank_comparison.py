"""The `rerank` step: compare the best setups with and without reranking, on both question sets."""

import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median

from rich.console import Console
from rich.table import Table

from src import config, metrics
from src.alpha_sweep import paired_interval
from src.grid_search import experiment_id
from src.hard_questions import count_tokens
from src.hard_search import build_retriever, embed_questions, load_hard_questions, pick_setups, right_chunks, score
from src.reranker import Reranker
from src.retrieval_report import TOP_K, load_questions, load_store


def estimate_cost(jobs, reranker):
    """Return the number of new calls and a rough cost. The question is counted once per text, to be on the safe side."""
    new = {(query, tuple(texts)) for query, texts in jobs if texts and not reranker.is_cached(query, texts)}
    tokens = sum(count_tokens(text) + count_tokens(query) for query, texts in new for text in texts)
    return len(new), tokens * config.RERANK_PRICE / 1_000_000


def _rerank_all(jobs, reranker):
    """Rerank in parallel and keep the order. The first error cancels what has not started."""
    with ThreadPoolExecutor(config.RERANK_WORKERS) as pool:
        futures = [pool.submit(reranker.rerank, query, texts) for query, texts in jobs]
        try:
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def main_scores(ranked, relevant):
    summary = metrics.summarize([ids[:TOP_K] for ids in ranked], relevant, config.K_VALUES, 0.0)
    return {"mrr": summary.mrr, "map": summary.map_score, "ndcg@5": summary.ndcg_at_k[5], "recall_at_k": summary.recall_at_k}


def hard_scores(ranked, facts):
    rows = [score(ids, right) for ids, right in zip(ranked, facts, strict=True)]
    return {key: mean(row[key] for row in rows) for key in ("answered", "facts", "mrr")}


def compare_reranking(pdf_path, console=None, reranker=None):
    console = console or Console()
    main, hard, setups = load_questions(), load_hard_questions(), pick_setups()
    names = {name for name, *_ in setups}
    right = right_chunks(pdf_path, hard, names)
    texts = [question.question for group in [*(main[name] for name in main if name in names), hard] for question in group]
    vectors = embed_questions(texts, {model for _, model, method in setups if method != "bm25"}, console)

    found = {}  # {(experiment ID, question set): [(question, candidate chunks)]}
    for name, model, method in setups:
        retriever = build_retriever(load_store(name, model, main[name]), method, vectors.get(model, {}).get)
        for kind, questions in (("main", main[name]), ("hard", hard)):
            found[experiment_id(name, model, method), kind] = [
                (question.question, [chunk for chunk, _ in retriever.search(question.question, config.RERANK_CANDIDATES)]) for question in questions]
    jobs = {key: [(query, [chunk.text for chunk in chunks]) for query, chunks in rows] for key, rows in found.items()}

    reranker = reranker or Reranker(config.MAX_RERANK_COST)
    try:
        calls, dollars = estimate_cost([job for rows in jobs.values() for job in rows], reranker)
        console.print(f"New rerank calls: {calls}. Rough estimate: ${dollars:.3f}. Spending limit: ${config.MAX_RERANK_COST:.2f}.")
        if dollars > config.MAX_RERANK_COST:
            raise ValueError("the estimate is over MAX_RERANK_COST in src/config.py.")
        replies = {key: _rerank_all(rows, reranker) for key, rows in jobs.items()}
    finally:
        console.print(f"API calls: {reranker.api_calls}, from cache: {reranker.cached_calls}, cost: ${reranker.cost:.4f}")
        reranker.close()

    results = []
    for name, model, method in setups:
        key = experiment_id(name, model, method)
        row = {"experiment_id": key}
        calls = []
        for kind in ("main", "hard"):
            before = [[chunk.id for chunk in chunks] for _, chunks in found[key, kind]]
            after = [[ids[at] for at in reply["order"]] for ids, reply in zip(before, replies[key, kind], strict=True)]
            calls += [reply for reply in replies[key, kind] if reply["order"]]
            if kind == "main":
                relevant = [set(question.relevant_chunk_ids) for question in main[name]]
                scorer, each = main_scores, [[metrics.reciprocal_rank(ids[:TOP_K], wanted) for ids, wanted in zip(ranked, relevant)] for ranked in (before, after)]
            else:
                relevant = [by_config[name] for by_config in right]
                scorer, each = hard_scores, [[score(ids, wanted)["answered"] for ids, wanted in zip(ranked, relevant)] for ranked in (before, after)]
            row[kind] = {
                "without": scorer(before, relevant), "with": scorer(after, relevant),
                "change": paired_interval(*each),  # MRR for main, fully answered for hard
                "questions_better": sum(new > old for old, new in zip(*each)), "questions_worse": sum(new < old for old, new in zip(*each)),
                "retrieved": {"without": before, "with": after},
            }
        row["rerank_seconds"] = median(reply["seconds"] for reply in calls) if calls else 0.0
        row["dollars_per_1000_questions"] = 1000 * mean(reply["cost"] for reply in calls) if calls else 0.0
        results.append(row)
    path = config.OUTPUT_DIR / "rerank_comparison.json"
    path.write_text(json.dumps({"model": config.RERANK_MODEL, "candidates": config.RERANK_CANDIDATES, "setups": results}, indent=2), encoding="utf-8")
    print_comparison(results, console)
    console.print(f"Details: {path}")
    return results


def print_comparison(results, console):
    def add(table, row, kind, *cells):
        change, low, high = row[kind]["change"]
        table.add_row(row["experiment_id"].removeprefix("text-embedding-3-"), *cells, f"{change:+.2f}", f"{low:+.2f} to {high:+.2f}",
                      f"{row[kind]['questions_better']}/{row[kind]['questions_worse']}")

    main, hard = Table(title="Main questions: MRR"), Table(title="Hard questions: fully answered by the top 5")
    for table in (main, hard):
        for column in ("Setup", "Before", "After", "Change", "95%", "+/-"):
            table.add_column(column, no_wrap=True)
    speed = Table(title="Price of reranking")
    for column in ("Setup", "ms per question", "$ per 1,000"):
        speed.add_column(column, no_wrap=True)
    for row in results:
        add(main, row, "main", f"{row['main']['without']['mrr']:.3f}", f"{row['main']['with']['mrr']:.3f}")
        add(hard, row, "hard", f"{row['hard']['without']['answered']:.2f}", f"{row['hard']['with']['answered']:.2f}")
        speed.add_row(row["experiment_id"].removeprefix("text-embedding-3-"), f"{row['rerank_seconds'] * 1000:.0f}", f"{row['dollars_per_1000_questions']:.3f}")
    for table in (main, hard, speed):
        console.print(table)
    console.print("+/-: questions that got better and worse. An interval that includes 0 could be chance.")
