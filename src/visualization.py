"""The `charts` step: draw the six charts of the spec from the saved grid results."""

import json
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import ScaledTranslation
from rich.console import Console

from src import config
from src.grid_search import experiment_id
from src.schemas import ExperimentResult

COLORS = {"bm25": "#257de0", "vector": "#f47230", "hybrid": "#00b894"}
METHOD_NAMES = {"bm25": "BM25", "vector": "Vector", "hybrid": "Hybrid"}
TEXT, SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11}


def load_rows():
    """Return one dict per experiment, best MRR first."""
    path = config.OUTPUT_DIR / "results.json"
    if not path.exists():
        raise ValueError(f"{path} is missing. Create it with: python -m src.pipeline grid")
    known = {
        experiment_id(name, model, method): {"chunking": name, "model": model.removeprefix("text-embedding-"), "method": method}
        for model in config.EMBEDDING_DIMENSIONS for name in config.CHUNKING_CONFIGS for method in config.RETRIEVAL_METHODS
    }
    results = [ExperimentResult.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))]
    return [{**known[result.experiment_id], "metrics": result.metrics} for result in results]


def label(row):
    return f"{row['model']}, {row['chunking']}, {row['method']}"


def pareto(points):
    """Return the positions of the (seconds, MRR) points that no other point beats on both.

    Times are compared to the nearest 10 ms: smaller differences are measurement noise.
    """
    points = [(round(seconds, 2), score) for seconds, score in points]
    return [
        at for at, (seconds, score) in enumerate(points)
        if not any(s <= seconds and v >= score and (s, v) != (seconds, score) for s, v in points)
    ]


def correlations(rows):
    """Return the names of the metrics and their correlation matrix over the experiments."""
    columns = {}
    for name, field in (("Recall", "recall_at_k"), ("Precision", "precision_at_k"), ("NDCG", "ndcg_at_k")):
        for k in config.K_VALUES:
            columns[f"{name}@{k}"] = [getattr(row["metrics"], field)[k] for row in rows]
    columns["MRR"] = [row["metrics"].mrr for row in rows]
    columns["MAP"] = [row["metrics"].map_score for row in rows]
    return list(columns), np.corrcoef(list(columns.values()))


def _figure(title, subtitle, size, **margins):
    figure, axes = plt.subplots(figsize=size)
    figure.subplots_adjust(**margins)
    figure.text(0.025, 1 - 0.38 / size[1], title, fontsize=15, fontweight="bold", color=TEXT)
    figure.text(0.025, 1 - 0.66 / size[1], subtitle, color=SECONDARY)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=SECONDARY)
    axes.set_axisbelow(True)
    return figure, axes


def _legend(figure, axes, height):
    figure.legend(*axes.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.015, 1 - 0.75 / height), ncols=4, frameon=False, labelcolor=TEXT)


def _save(figure, name):
    config.VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.VISUALIZATIONS_DIR / name
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path


def mrr_chart(rows):
    figure, axes = _figure("MRR of all 24 experiments", "BM25 does not use embeddings, so its bars repeat for both models", (12, 7), left=0.07, right=0.98, top=0.8, bottom=0.33)
    for method, color in COLORS.items():
        picked = [(at, row["metrics"].mrr) for at, row in enumerate(rows) if row["method"] == method]
        axes.bar(*zip(*picked), width=0.72, color=color, label=METHOD_NAMES[method])
    for at, row in enumerate(rows):
        axes.annotate(f"{row['metrics'].mrr:.2f}", (at, row["metrics"].mrr), xytext=(0, -4), textcoords="offset points", ha="center", va="top", fontsize=9, color="white", fontweight="bold")
    axes.axhline(config.TARGETS["mrr"], color=TEXT, linewidth=1, linestyle=(0, (4, 3)), label=f"Target, {config.TARGETS['mrr']}", zorder=0.5)
    axes.set(xlim=(-0.6, len(rows) - 0.4), ylim=(0, 1), ylabel="MRR")
    axes.set_xticks(range(len(rows)), [label(row) for row in rows], rotation=60, ha="right", rotation_mode="anchor", fontsize=9, color=TEXT)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    _legend(figure, axes, 7)
    return _save(figure, "mrr_comparison.png")


def recall_precision_chart(rows, top=5):
    figure, axes = _figure(
        "Recall@5 and Precision@5 say the same thing here",
        "With one right chunk per question, Precision@5 is always Recall@5 divided by 5. Equal scores are drawn side by side.",
        (10, 6.2), left=0.09, right=0.96, top=0.8, bottom=0.11)
    groups = {}
    for rank, row in enumerate(rows, 1):
        groups.setdefault((row["metrics"].recall_at_k[5], row["metrics"].precision_at_k[5]), []).append((rank, row))
    for point, group in groups.items():
        for at, (_, row) in enumerate(group):
            # Each dot after the first moves down and right, away from the diagonal and the labels.
            place = axes.transData + ScaledTranslation(at * 8 / 72, -at * 8 / 72, figure.dpi_scale_trans)
            axes.scatter(*point, s=75, color=COLORS[row["method"]], edgecolor="white", linewidth=1, transform=place, zorder=3)
        if names := [f"{rank}. {label(row)}" for rank, row in group if rank <= top]:
            axes.annotate("\n".join(names), point, xytext=(-14, 10), textcoords="offset points", ha="right", va="center", fontsize=9.5, color=TEXT)
    for method, color in COLORS.items():
        axes.scatter([], [], s=75, color=color, label=METHOD_NAMES[method])
    axes.set(xlabel="Recall@5", ylabel="Precision@5")
    axes.set(xlim=(0.82, 1.02), ylim=(0.162, 0.204))
    axes.grid(color=GRID, linewidth=0.8)
    _legend(figure, axes, 6.2)
    return _save(figure, "recall_vs_precision.png")


def _heatmap(axes, values, low, high, size):
    axes.imshow(values, cmap=BLUES, vmin=low, vmax=high, aspect="auto")
    for (y, x), value in np.ndenumerate(values):
        axes.text(x, y, f"{value:.2f}" if size < 11 else f"{value:.3f}", ha="center", va="center", fontsize=size, color="white" if (value - low) / (high - low) > 0.45 else TEXT)
    axes.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    axes.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    axes.grid(which="minor", color="white", linewidth=2)
    axes.tick_params(which="both", length=0)


def chunking_heatmap(rows):
    names, models = list(config.CHUNKING_CONFIGS), [model.removeprefix("text-embedding-") for model in config.EMBEDDING_DIMENSIONS]
    values = np.array([[mean(row["metrics"].mrr for row in rows if (row["chunking"], row["model"]) == (name, model)) for model in models] for name in names])
    figure, axes = _figure("MRR varies more with the chunks than with the embedding model", "Average MRR of BM25, vector and hybrid search", (7.5, 4.6), left=0.19, right=0.96, top=0.78, bottom=0.1)
    _heatmap(axes, values, values.min() - 0.03, values.max(), 13)
    axes.set_xticks(range(len(models)), models, color=TEXT)
    axes.set_yticks(range(len(names)), names, color=TEXT)
    return _save(figure, "chunking_heatmap.png")


def method_chart(rows):
    names = list(config.CHUNKING_CONFIGS)
    figure, axes = _figure("The best search method depends on the chunks", "MRR, averaged over both embedding models", (10, 5.6), left=0.08, right=0.97, top=0.78, bottom=0.09)
    for shift, (method, color) in zip((-0.27, 0, 0.27), COLORS.items()):
        values = [mean(row["metrics"].mrr for row in rows if (row["chunking"], row["method"]) == (name, method)) for name in names]
        places = [at + shift for at in range(len(names))]
        axes.bar(places, values, width=0.25, color=color, label=METHOD_NAMES[method])
        for x, value in zip(places, values):
            axes.annotate(f"{value:.2f}", (x, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10, color=TEXT)
    axes.set(ylim=(0, 1), ylabel="MRR")
    axes.set_xticks(range(len(names)), names, color=TEXT)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    _legend(figure, axes, 5.6)
    return _save(figure, "retrieval_methods.png")


def correlation_chart(rows):
    names, values = correlations(rows)
    figure, axes = _figure(
        "How the metrics move together over the 24 experiments",
        "Correlation. With one right chunk, Precision@K follows Recall@K exactly and MAP equals MRR.",
        (10, 8.6), left=0.13, right=0.97, top=0.89, bottom=0.11)
    _heatmap(axes, values, float(np.floor(values.min() * 10) / 10), 1, 9)
    axes.set_xticks(range(len(names)), names, rotation=45, ha="right", rotation_mode="anchor", color=TEXT, fontsize=10)
    axes.set_yticks(range(len(names)), names, color=TEXT, fontsize=10)
    return _save(figure, "metric_correlation.png")


def time_chart(rows):
    points = [(row["metrics"].avg_retrieval_time, row["metrics"].mrr) for row in rows]
    best = pareto(points)
    figure, axes = _figure(
        "BM25 is almost instant; the best MRR takes an embedding call",
        "Embedding the question through the API takes nearly all of the time. Ringed: no other setup is both as fast and as good.",
        (10, 6), left=0.08, right=0.96, top=0.79, bottom=0.11)
    for method, color in COLORS.items():
        picked = [point for row, point in zip(rows, points) if row["method"] == method]
        axes.scatter(*zip(*picked), s=80, color=color, edgecolor="white", linewidth=1.2, label=METHOD_NAMES[method], zorder=3)
    named = {}
    for at in best:  # both copies of a BM25 row land on the same place
        named.setdefault((rows[at]["chunking"], rows[at]["method"], round(points[at][1], 6)), at)
    for at in named.values():
        row, point = rows[at], points[at]
        name = f"{row['chunking']}, bm25" if row["method"] == "bm25" else label(row)
        axes.scatter(*point, s=210, facecolor="none", edgecolor=TEXT, linewidth=1.4, zorder=4)
        right = point[0] < 0.3
        axes.annotate(f"{name}: {point[1]:.3f}", point, xytext=(14 if right else -14, 0), textcoords="offset points", ha="left" if right else "right", va="center", color=TEXT, fontweight="bold", fontsize=10)
    axes.set(xlabel="Seconds per question", ylabel="MRR", ylim=(0.68, 0.95))
    axes.margins(x=0.06)
    axes.grid(color=GRID, linewidth=0.8)
    _legend(figure, axes, 6)
    return _save(figure, "time_vs_quality.png")


CHARTS = (mrr_chart, recall_precision_chart, chunking_heatmap, method_chart, correlation_chart, time_chart)


def draw_charts(console=None):
    console = console or Console()
    rows = load_rows()
    with plt.rc_context(STYLE):
        paths = [draw(rows) for draw in CHARTS]
    for path in paths:
        console.print(f"Saved {path}")
    return paths
