"""The `alpha` step: compare the weight of vector and keyword search in hybrid retrieval."""

import json
from statistics import mean

import numpy as np
from rich.console import Console
from rich.table import Table

from src import config, metrics
from src.hard_search import build_retriever, embed_questions, load_hard_questions, right_chunks, score
from src.retrieval_report import TOP_K, load_questions, load_store


def paired_interval(before, after):
    """Return the mean change and its 95% interval. The rows are questions and the columns, if any, are setups."""
    change = np.array(after, dtype=float) - np.array(before, dtype=float)
    draws = np.random.default_rng(0).integers(0, len(change), (config.BOOTSTRAP_SAMPLES, len(change)))
    means = change.reshape(len(change), -1).mean(axis=1)[draws].mean(axis=1)
    return [float(change.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


def sweep_alpha(pdf_path, console=None):
    """Pick alpha on the main questions, averaged over every hybrid setup, then check it on the hard ones."""
    console = console or Console()
    main, hard = load_questions(), load_hard_questions()
    slots = [[question.metadata.slot for question in group] for group in main.values()]
    if any(group != slots[0] for group in slots):
        raise ValueError("the configs have questions from different places. Run the qa step again.")
    right = right_chunks(pdf_path, hard, main)
    texts = [question.question for group in [*main.values(), hard] for question in group]
    vectors = embed_questions(texts, set(config.EMBEDDING_DIMENSIONS), console)

    setups = [(name, model) for model in config.EMBEDDING_DIMENSIONS for name in main]
    main_mrr, hard_answered = {}, {}  # {alpha: one row per question, one column per setup}
    for alpha in sorted({*config.ALPHA_VALUES, config.HYBRID_ALPHA}):
        main_columns, hard_columns = [], []
        for name, model in setups:
            retriever = build_retriever(load_store(name, model, main[name]), "hybrid", vectors[model].get, alpha)

            def ids(question):
                return [chunk.id for chunk, _ in retriever.search(question.question, TOP_K)]

            main_columns.append([metrics.reciprocal_rank(ids(question), set(question.relevant_chunk_ids)) for question in main[name]])
            hard_columns.append([score(ids(question), by_config[name])["answered"] for question, by_config in zip(hard, right)])
        main_mrr[alpha], hard_answered[alpha] = np.array(main_columns).T, np.array(hard_columns).T

    best = max(main_mrr, key=lambda alpha: main_mrr[alpha].mean())
    current = config.HYBRID_ALPHA
    report = {
        "current_alpha": current, "best_alpha": best,
        "main_change": paired_interval(main_mrr[current], main_mrr[best]),
        "hard_change": paired_interval(hard_answered[current], hard_answered[best]),
        "alphas": [
            {
                "alpha": alpha, "main_mrr": float(main_mrr[alpha].mean()), "hard_answered": float(hard_answered[alpha].mean()),
                "setups": [
                    {"chunking": name, "embedding_model": model, "main_mrr": mean(main_mrr[alpha][:, at]), "hard_answered": mean(hard_answered[alpha][:, at])}
                    for at, (name, model) in enumerate(setups)
                ],
            }
            for alpha in main_mrr
        ],
    }
    path = config.OUTPUT_DIR / "alpha_sweep.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_sweep(report, console)
    console.print(f"Details: {path}")
    return report


def print_sweep(report, console):
    for key, title in (("main_mrr", "Main questions: MRR"), ("hard_answered", "Hard questions: fully answered by the top 5")):
        table = Table(title=title)
        table.add_column("Hybrid setup", no_wrap=True)
        for row in report["alphas"]:
            table.add_column(f"{row['alpha']}", no_wrap=True)
        for at, setup in enumerate(report["alphas"][0]["setups"]):
            label = f"{setup['embedding_model'].removeprefix('text-embedding-3-')}_{setup['chunking']}"
            table.add_row(label, *(f"{row['setups'][at][key]:.3f}" for row in report["alphas"]))
        table.add_row("Average", *(f"{row[key]:.3f}" for row in report["alphas"]), style="bold")
        console.print(table)
    console.print(f"Columns: alpha, the weight of vector search. Best on the main questions: {report['best_alpha']}. Used in the grid: {report['current_alpha']}.")
    for key, label in (("main_change", "MRR on the main questions"), ("hard_change", "hard questions answered")):
        change, low, high = report[key]
        console.print(f"Change in {label}: {change:+.3f} (95%: {low:+.3f} to {high:+.3f})")
