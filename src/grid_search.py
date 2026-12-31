"""The `grid` step: run every chunking x embedding x retrieval combination and pick the best one."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from rich.console import Console
from rich.table import Table

from src import config, metrics, retrievers
from src.embedding_report import estimate_cost, index_folder, print_estimate
from src.embeddings import embed_texts, time_queries
from src.retrieval_report import TOP_K, load_questions, load_store
from src.retrievers import BM25Retriever, HybridRetriever, VectorRetriever
from src.schemas import ExperimentResult


def experiment_id(name, model, method):
    return f"{model}_{name}_{method}"


def _short(identifier):
    return identifier.removeprefix("text-embedding-")


def fingerprint(name, model, method):
    """Changes when anything that affects the result changes, so a stale result is never reused."""
    digest = sha256(json.dumps([method, config.HYBRID_ALPHA, config.K_VALUES]).encode())
    folder = index_folder(name, model)
    for path in (
        config.OUTPUT_DIR / "qa" / f"{name}.jsonl", folder / "chunks.json", folder / "index.faiss",
        Path(retrievers.__file__), Path(metrics.__file__),
    ):
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def query_times(model, texts):
    """Return seconds per question for real embedding calls, measured once and then reused."""
    path = config.OUTPUT_DIR / "query_timing.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if model not in saved:
        saved[model] = time_queries(texts[:config.QUERY_TIMING_SAMPLES], model)
        path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return saved[model]


def run_experiment(name, model, method, questions, query_vectors, query_seconds):
    """Return the result, the retrieved chunk IDs for each question and the number of chunks searched."""
    store = load_store(name, model, questions)
    # Asked for only when needed: BM25 does not use embeddings.
    if method == "bm25":
        retriever, embed_seconds = BM25Retriever(store.chunks), 0.0
    else:
        retriever, embed_seconds = VectorRetriever(store, query_vectors(model).__getitem__), query_seconds(model)
        if method == "hybrid":
            retriever = HybridRetriever(BM25Retriever(store.chunks), retriever)
    retrieved, seconds = [], []
    for question in questions:
        start = perf_counter()
        results = retriever.search(question.question, TOP_K)
        seconds.append(perf_counter() - start)
        retrieved.append([chunk.id for chunk, _ in results])
    result = ExperimentResult(
        experiment_id=experiment_id(name, model, method),
        embedding_model=model,
        chunking_method=config.CHUNKING_CONFIGS[name].slug,
        retrieval_method=method if method == "bm25" else f"{method}_{model}",
        metrics=metrics.summarize(
            retrieved, [set(question.relevant_chunk_ids) for question in questions], config.K_VALUES,
            embed_seconds + mean(seconds),
        ),
    )
    return result, retrieved, len(store)


def run_experiments(questions, console):
    """Run what is not saved yet. Return {experiment ID: (config name, result, retrieved IDs, chunk count)} and the failures."""
    texts = [question.question for group in questions.values() for question in group]

    @lru_cache
    def query_vectors(model):
        return dict(zip(texts, embed_texts(texts, model)[0]))

    @lru_cache
    def query_seconds(model):
        return mean(query_times(model, texts))

    folder = config.OUTPUT_DIR / "experiments"
    folder.mkdir(parents=True, exist_ok=True)
    done, failures, reused = {}, {}, 0
    for model in config.EMBEDDING_DIMENSIONS:
        for name, group in questions.items():
            for method in config.RETRIEVAL_METHODS:
                key = experiment_id(name, model, method)
                path = folder / f"{key}.json"
                try:
                    mark = fingerprint(name, model, method)
                    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                    if saved.get("fingerprint") == mark:
                        result, retrieved, chunks = ExperimentResult.model_validate(saved["result"]), saved["retrieved"], saved["chunks"]
                        reused += 1
                    else:
                        result, retrieved, chunks = run_experiment(name, model, method, group, query_vectors, query_seconds)
                        record = {"fingerprint": mark, "result": result.model_dump(), "retrieved": retrieved, "chunks": chunks}
                        path.write_text(json.dumps(record), encoding="utf-8")
                    done[key] = (name, result, retrieved, chunks)
                except Exception as error:  # one broken experiment must not stop the others
                    failures[key] = f"{type(error).__name__}: {error}"
    console.print(f"Experiments completed: {len(done)}/{len(done) + len(failures)} ({reused} reused from an earlier run)")
    return done, failures


def compare_to_best(done, questions, relevant=None):
    """Return {experiment ID: (low, high, tied with best)}: the MRR interval, and whether chance could explain the gap.

    Every config has questions from the same places in the book, so places are resampled, not single questions.
    `done` starts with the best experiment. `relevant` replaces the single right chunk of each question.
    """
    relevant = relevant or {name: [set(question.relevant_chunk_ids) for question in group] for name, group in questions.items()}
    slots = [[question.metadata.slot for question in group] for group in questions.values()]
    if any(group != slots[0] for group in slots):
        raise ValueError("the configs have questions from different places. Run the qa step again.")
    draws = np.random.default_rng(0).integers(0, len(slots[0]), (config.BOOTSTRAP_SAMPLES, len(slots[0])))
    means = {}
    for key, (name, _, retrieved, _) in done.items():
        ranks = [metrics.reciprocal_rank(ids, right) for ids, right in zip(retrieved, relevant[name], strict=True)]
        means[key] = np.array(ranks)[draws].mean(axis=1)
    best = next(iter(done))
    return {
        key: (*np.percentile(values, [2.5, 97.5]).tolist(), bool(np.percentile(means[best] - values, 2.5) <= 0))
        for key, values in means.items()
    }


def target_values(result):
    scores = result.metrics
    return {"mrr": scores.mrr, "recall@5": scores.recall_at_k[5], "map": scores.map_score, "ndcg@5": scores.ndcg_at_k[5]}


def missed_targets(result):
    return [name for name, value in target_values(result).items() if value < config.TARGETS[name]]


def print_results(done, intervals, console):
    # Short headers and a mark on the score keep every number readable in an 80-character terminal.
    table = Table(title="RAG Evaluation Results, best MRR first")
    for column in ("Experiment", "R@5", "P@5", "MRR", "MAP", "NDCG@5", "ms"):
        table.add_column(column, no_wrap=True)
    for key, (_, result, *_) in done.items():
        scores = result.metrics
        table.add_row(
            _short(key), f"{scores.recall_at_k[5]:.3f}", f"{scores.precision_at_k[5]:.3f}",
            f"{scores.mrr:.3f}{'*' if intervals[key][2] else ''}", f"{scores.map_score:.3f}", f"{scores.ndcg_at_k[5]:.3f}",
            f"{scores.avg_retrieval_time * 1000:.0f}",
        )
    console.print(table)
    console.print("R = Recall, P = Precision (0.200 is the maximum with one right chunk), ms = time per question.")
    console.print("BM25 does not use embeddings, so its rows repeat for both models: 24 rows, 20 different experiments.")

    table = Table(title="* Best row, and rows whose gap to it could be chance")
    for column in ("Experiment", "MRR", "95% interval", "Targets met"):
        table.add_column(column, no_wrap=True)
    for key, (_, result, *_) in done.items():
        low, high, tied = intervals[key]
        if tied:
            met = len(config.TARGETS) - len(missed_targets(result))
            table.add_row(_short(key), f"{result.metrics.mrr:.3f}", f"{low:.2f}-{high:.2f}", f"{met}/{len(config.TARGETS)}")
    console.print(table)

    table = Table(title="How hard each search is")
    for column in ("Chunking", "Chunks", "Questions", "Recall@5 by guessing"):
        table.add_column(column)
    sizes = {name: (chunks, result.metrics.total_queries) for name, result, _, chunks in done.values()}
    for name in filter(sizes.get, config.CHUNKING_CONFIGS):
        chunks, count = sizes[name]
        table.add_row(name, str(chunks), str(count), f"{min(5 / chunks, 1):.3f}")
    console.print(table)


def save_results(done, intervals):
    (config.OUTPUT_DIR / "results.json").write_text(
        json.dumps([result.model_dump() for _, result, *_ in done.values()], indent=2), encoding="utf-8")
    key, (name, result, *_) = next(iter(done.items()))
    best = {
        **result.model_dump(),
        "chunking_config": config.CHUNKING_CONFIGS[name].model_dump(),
        "hybrid_alpha": config.HYBRID_ALPHA if result.retrieval_method.startswith("hybrid") else None,
        "mrr_95_interval": intervals[key][:2],
        "targets": {target: {"target": config.TARGETS[target], "value": value} for target, value in target_values(result).items()},
        "could_be_tied_with": [other for other, (*_, tied) in intervals.items() if tied and other != key],
    }
    (config.OUTPUT_DIR / "best_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    return best


def run_grid(console=None):
    console = console or Console()
    questions = load_questions()
    print_estimate(estimate := estimate_cost([q.question for group in questions.values() for q in group]), console)
    if sum(dollars for _, _, dollars in estimate.values()) > config.MAX_EMBEDDING_COST:
        raise ValueError(f"the estimate is over MAX_EMBEDDING_COST (${config.MAX_EMBEDDING_COST:.2f}).")
    done, failures = run_experiments(questions, console)
    if done:
        # Ties in MRR are broken by Recall@5, then by the faster search.
        done = dict(sorted(done.items(), key=lambda item: (
            -item[1][1].metrics.mrr, -item[1][1].metrics.recall_at_k[5], item[1][1].metrics.avg_retrieval_time)))
        intervals = compare_to_best(done, questions)
        print_results(done, intervals, console)
        best = save_results(done, intervals)
        console.print(f"Best configuration by MRR: {best['experiment_id']} ({best['metrics']['mrr']:.3f})")
        console.print(f"Could be tied with it: {len(best['could_be_tied_with'])} other rows. Details: {config.OUTPUT_DIR / 'best_config.json'}")
    if failures:
        raise ValueError(f"{len(failures)} experiments failed. " + " | ".join(f"{key}: {error}" for key, error in failures.items()))
