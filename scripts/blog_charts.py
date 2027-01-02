"""Draw the blog post charts into blog/images/. Run after `pool`, `hard-search` and `rerank`: python -m scripts.blog_charts"""

import json
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from scripts.chunk_size_check import measure
from src.chunkers import chunk_document
from src.config import CHUNKING_CONFIGS, EMBEDDING_DIMENSIONS, OUTPUT_DIR, RETRIEVAL_METHODS, ROOT
from src.embeddings import embed_texts
from src.grid_search import compare_to_best, experiment_id
from src.hard_questions import Places, count_tokens
from src.hard_search import load_hard_questions, score
from src.parsers import parse
from src.retrieval_report import evaluate, load_questions, load_store
from src.retrievers import BM25Retriever, HybridRetriever, VectorRetriever
from src.schemas import ExperimentResult
from src.startup_checks import find_pdf

IMAGES = ROOT / "blog" / "images"
BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#c4c4c4"
TEXT, SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11})


def _figure(title, subtitle, height, left):
    figure, axes = plt.subplots(figsize=(8, height))
    figure.subplots_adjust(left=left, right=0.95, top=1 - 0.95 / height, bottom=0.6 / height)
    figure.text(0.03, 1 - 0.36 / height, title, fontsize=15, fontweight="bold", color=TEXT)
    figure.text(0.03, 1 - 0.63 / height, subtitle, fontsize=11, color=SECONDARY)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=SECONDARY)
    axes.set_axisbelow(True)
    return figure, axes


def _save(figure, name):
    IMAGES.mkdir(parents=True, exist_ok=True)
    figure.savefig(IMAGES / name, dpi=200, facecolor="white")
    plt.close(figure)
    print(IMAGES / name)


def _bar(axes, y, width, thickness, color):
    """Draw a horizontal bar with a square baseline and a rounded end."""
    scale = axes.transData.transform([[0, 0], [1, 1]])
    radius = 4 * axes.figure.dpi / 72
    rx, ry = min(radius / (scale[1][0] - scale[0][0]), width), radius / abs(scale[1][1] - scale[0][1])
    low, high = y - thickness / 2, y + thickness / 2
    points = [(0, low), (width - rx, low), (width, low), (width, low + ry), (width, high - ry), (width, high), (width - rx, high), (0, high), (0, low)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    axes.add_patch(PathPatch(Path(points, codes), facecolor=color, edgecolor="none"))


def chunk_size_chart():
    rows = list(measure())
    total = rows[0][-1]
    figure, axes = _figure(
        "Where you cut matters more than chunk size",
        f"Facts that fit whole inside one chunk, out of {total} (axis starts at 15)", 5.3, 0.07,
    )
    axes.set(xlim=(140, 740), ylim=(14.6, total + 1.7))
    axes.set_xlabel("Average chunk length (characters)", color=SECONDARY)
    axes.yaxis.set_ticks([15, 20, 25])
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    for chunker, color, name in (("fixed_size", BLUE, "Cut every N characters"), ("sentence", ORANGE, "Cut between sentences, bullets and table rows")):
        points = [(row[4], row[5]) for row in rows if row[0] == chunker]
        axes.scatter(*zip(*points), s=95, color=color, edgecolor="white", linewidth=1.5, label=name, zorder=3, clip_on=False)
    figure.subplots_adjust(top=0.76)
    for chunker, size, overlap, _, average, whole, _ in rows:
        if chunker == "fixed_size":
            axes.annotate(
                f"{size}, {f'overlap {overlap}' if overlap else 'no overlap'}: {whole}", (average, whole),
                xytext=(9, -4) if average < 600 else (0, -18), ha="left" if average < 600 else "center",
                textcoords="offset points", color=TEXT, fontsize=10,
            )
        elif not overlap:  # 5 sentences with overlap sits on top of 5 without
            axes.annotate(f"{size} sentences: {whole}", (average, whole), xytext=(0, 11), textcoords="offset points", ha="center", color=TEXT, fontsize=10, fontweight="bold" if size == 2 else "normal")
    figure.legend(loc="upper left", bbox_to_anchor=(0.015, 0.86), ncols=2, frameon=False, labelcolor=TEXT, fontsize=10, handletextpad=0.2)
    _save(figure, "chunk-size-vs-facts.png")


def rejection_groups():
    """Count rejected drafts by reason, as described in the post."""
    rejected = json.loads((OUTPUT_DIR / "qa" / "rejected.json").read_text(encoding="utf-8"))
    counts = {"Another chunk also had the answer": 0, "Pointed at its source": 0, "Copied six or more words": 0, "Quote not found in the chunk": 0, "Everything else": 0}
    for draft in (draft for drafts in rejected.values() for draft in drafts):
        reason = draft["reason"]
        elsewhere = "also appears in another" in reason or (reason.startswith("Judge") and "answered elsewhere" in reason.split(")")[0])
        name = (
            "Another chunk also had the answer" if elsewhere
            else "Pointed at its source" if "refers to its source" in reason
            else "Copied six or more words" if "question copies" in reason
            else "Quote not found in the chunk" if "not an exact quote" in reason
            else "Everything else"
        )
        counts[name] += 1
    return counts


def _bar_chart(name, title, subtitle, counts, highlight, height, left):
    figure, axes = _figure(title, subtitle, height, left)
    axes.set(xlim=(0, max(counts.values()) * 1.1), ylim=(len(counts) - 0.5, -0.5))
    axes.xaxis.set_visible(False)
    axes.yaxis.set_ticks(range(len(counts)), counts, color=TEXT)
    figure.subplots_adjust(bottom=0.05)
    for at, (label, count) in enumerate(counts.items()):
        _bar(axes, at, count, 0.55, BLUE if label == highlight else MUTED)
        axes.annotate(str(count), (count, at), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontweight="bold" if label == highlight else "normal")
    _save(figure, name)


def rejection_chart():
    counts = rejection_groups()
    _bar_chart(
        "rejected-drafts.png", "Most common problem: a second right answer",
        f"Why {sum(counts.values())} AI-written draft questions were rejected", counts, "Another chunk also had the answer", 3.7, 0.34,
    )


def missed_chart(model="text-embedding-3-large"):
    questions = load_questions()
    texts = [question.question for group in questions.values() for question in group]
    vectors, _ = embed_texts(texts, model)
    embed_query = dict(zip(texts, vectors)).__getitem__
    missed = {"Keyword search": 0, "Vector search": 0, "Both combined": 0}
    for name, group in questions.items():
        store = load_store(name, model, group)
        bm25, vector = BM25Retriever(store.chunks), VectorRetriever(store, embed_query)
        for label, retriever in zip(missed, (bm25, vector, HybridRetriever(bm25, vector))):
            missed[label] += sum(not found for _, found, *_ in evaluate(retriever, group))
    _bar_chart(
        "missed-questions.png", "Two tied methods miss far less together",
        f"Questions, out of {len(texts)}, where the right chunk was not in the top 5", missed, "Both combined", 2.7, 0.2,
    )


def _label(name, model, method):
    chunking = {"fixed_256": "256 characters", "fixed_512": "512 characters", "sentence_5": "5 sentences", "semantic_300": "Semantic"}
    searches = {"bm25": "keyword", "vector": "vector", "hybrid": "hybrid"}
    return f"{chunking[name]}, {searches[method]}" + ("" if method == "bm25" else f", {model.split('-')[-1]}")


def grid_chart():
    """Show the MRR and its 95% interval for the 20 different setups."""
    done, labels = {}, {}
    for model in EMBEDDING_DIMENSIONS:
        for name in CHUNKING_CONFIGS:
            for method in RETRIEVAL_METHODS:
                if method == "bm25" and model != "text-embedding-3-large":
                    continue  # the same result for both models
                key = experiment_id(name, model, method)
                saved = json.loads((OUTPUT_DIR / "experiments" / f"{key}.json").read_text(encoding="utf-8"))
                done[key] = (name, ExperimentResult.model_validate(saved["result"]), saved["retrieved"], saved["chunks"])
                labels[key] = _label(name, model, method)
    done = dict(sorted(done.items(), key=lambda item: -item[1][1].metrics.mrr))
    intervals = compare_to_best(done, load_questions())
    figure, axes = _figure(
        "One setup scores best, but nine could be the winner",
        "MRR for 20 setups, with the range that chance could explain (95%)", 7.6, 0.33,
    )
    figure.subplots_adjust(top=0.84)
    axes.set(xlim=(0.58, 1.0), ylim=(len(done) - 0.4, -0.6))
    axes.yaxis.set_ticks(range(len(done)), [labels[key] for key in done], color=TEXT)
    axes.xaxis.set_ticks([0.6, 0.7, 0.8, 0.9, 1.0])
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    for tied, color, name in ((True, BLUE, "Best score, or could be tied with it"), (False, "#9a9a9a", "Behind the best score")):
        rows = [(at, done[key][1].metrics.mrr, *intervals[key][:2]) for at, key in enumerate(done) if intervals[key][2] == tied]
        at, scores, lows, highs = zip(*rows)
        axes.hlines(at, lows, highs, color=color, linewidth=2, alpha=0.45, zorder=2)
        axes.scatter(scores, at, s=70, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=name)
    figure.legend(loc="upper left", bbox_to_anchor=(0.015, 0.905), ncols=2, frameon=False, labelcolor=TEXT, fontsize=10, handletextpad=0.2)
    axes.annotate(f"{next(iter(done.values()))[1].metrics.mrr:.3f}", (next(iter(done.values()))[1].metrics.mrr, 0), xytext=(0, 7), textcoords="offset points", ha="center", color=TEXT, fontsize=10, fontweight="bold")
    _save(figure, "grid-search-results.png")


def pooled_chart(count=7):
    """Show how the best setups moved when every right chunk was accepted."""
    labels = {
        experiment_id(name, model, method): _label(name, model, method)
        for model in EMBEDDING_DIMENSIONS for name in CHUNKING_CONFIGS for method in RETRIEVAL_METHODS
    }
    rows = json.loads((OUTPUT_DIR / "pooled" / "results.json").read_text(encoding="utf-8"))[:count]
    figure, axes = _figure("The scores got closer, but the winner stayed", f"MRR of the {count} best setups", 4.4, 0.33)
    figure.subplots_adjust(top=0.72)
    axes.set(xlim=(0.85, 0.935), ylim=(count - 0.5, -0.6))
    axes.yaxis.set_ticks(range(count), [labels[row["experiment_id"]] for row in rows], color=TEXT)
    axes.xaxis.set_ticks([0.86, 0.88, 0.90, 0.92])
    axes.xaxis.set_major_formatter("{x:.2f}")
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    before, after = [row["mrr"] for row in rows], [row["mrr_all"] for row in rows]
    axes.hlines(range(count), before, after, color=MUTED, linewidth=2, zorder=2)
    axes.scatter(before, range(count), s=70, color="#9a9a9a", edgecolor="white", linewidth=1.5, zorder=3, label="One right chunk per question")
    axes.scatter(after, range(count), s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4, label="Every right chunk")
    for at, score in enumerate(after):
        axes.annotate(f"{score:.3f}", (score, at), xytext=(9, 0), textcoords="offset points", va="center", color=TEXT, fontsize=10, fontweight="bold" if at == 0 else "normal")
    figure.legend(loc="upper left", bbox_to_anchor=(0.015, 0.84), ncols=2, frameon=False, labelcolor=TEXT, fontsize=10, handletextpad=0.2)
    _save(figure, "every-right-chunk.png")


def text_amount_chart(model="text-embedding-3-large", most=15):
    """Compare two setups by the amount of text they return, not by the number of results."""
    questions = {question.id: question for question in load_hard_questions()}
    results = json.loads((OUTPUT_DIR / "hard" / "results.json").read_text(encoding="utf-8"))
    document = parse(find_pdf())
    figure, axes = _figure(
        "With the same amount of text, the lead disappears",
        f"Hard questions fully answered, out of {len(questions)}, as each setup returns more chunks", 4.8, 0.09,
    )
    figure.subplots_adjust(top=0.76, bottom=0.14)
    setups = (("sentence_5", "hybrid", ORANGE, "5 sentences, hybrid"), ("fixed_256", "vector", BLUE, "256 characters, vector"))
    for name, method, color, label in setups:
        chunks = chunk_document(document, CHUNKING_CONFIGS[name])
        size = {chunk.id: count_tokens(chunk.text) for chunk in chunks}
        places = Places(document.text, {name: chunks})
        rows = [(row["retrieved"], places.right_chunks(questions[row["id"]].facts)[name]) for row in results[experiment_id(name, model, method)]]
        tokens = [mean(sum(size[chunk] for chunk in ranked[:k]) for ranked, _ in rows) for k in range(1, most + 1)]
        answered = [sum(score(ranked, right, k)["answered"] for ranked, right in rows) for k in range(1, most + 1)]
        axes.plot(tokens, answered, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=3)
        for k in (5, 10) if name == "fixed_256" else (5,):
            axes.scatter(tokens[k - 1], answered[k - 1], s=110, color=color, edgecolor="white", linewidth=1.5, zorder=4)
            below = name == "sentence_5"
            axes.annotate(
                f"Top {k}: {answered[k - 1]:.0f}", (tokens[k - 1], answered[k - 1]), xytext=(4, -20) if below else (-4, 12),
                textcoords="offset points", ha="left" if below else "right", color=TEXT, fontsize=10, fontweight="bold")
    axes.set(xlim=(0, 1000), ylim=(0, 50))
    axes.set_xlabel("Average text returned per question (tokens)", color=SECONDARY)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    figure.legend(loc="upper left", bbox_to_anchor=(0.015, 0.86), ncols=2, frameon=False, labelcolor=TEXT, fontsize=10)
    _save(figure, "same-amount-of-text.png")


def rerank_chart():
    """Show the hard questions answered with and without reranking, and the most that reranking could reach."""
    labels = {
        experiment_id(name, model, method): _label(name, model, method)
        for model in EMBEDDING_DIMENSIONS for name in CHUNKING_CONFIGS for method in RETRIEVAL_METHODS
    }
    setups = json.loads((OUTPUT_DIR / "rerank_comparison.json").read_text(encoding="utf-8"))["setups"]
    questions = load_hard_questions()
    names = {key: name for model in EMBEDDING_DIMENSIONS for name in CHUNKING_CONFIGS for method in RETRIEVAL_METHODS for key in [experiment_id(name, model, method)]}
    document = parse(find_pdf())
    places = Places(document.text, {name: chunk_document(document, CHUNKING_CONFIGS[name]) for name in {names[row["experiment_id"]] for row in setups}})
    right = [places.right_chunks(question.facts) for question in questions]

    def answered(row, when, k):
        pairs = zip(row["hard"]["retrieved"][when], right, strict=True)
        return sum(score(ranked, by_config[names[row["experiment_id"]]], k)["answered"] for ranked, by_config in pairs)

    rows = [(labels[row["experiment_id"]], answered(row, "without", 5), answered(row, "with", 5), answered(row, "without", 20)) for row in setups]
    rows.sort(key=lambda row: row[1] - row[2])  # biggest gain first
    figure, axes = _figure("Keyword search gained the most from reranking", f"Hard questions fully answered by the top 5, out of {len(questions)}", 3.6, 0.33)
    figure.subplots_adjust(top=0.66, bottom=0.12)
    axes.set(xlim=(24, 45), ylim=(len(rows) - 0.5, -0.6))
    axes.yaxis.set_ticks(range(len(rows)), [row[0] for row in rows], color=TEXT)
    axes.xaxis.set_ticks([25, 30, 35, 40, 45])
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    before, after, limit = zip(*(row[1:] for row in rows))
    at = range(len(rows))
    axes.hlines(at, before, after, color=MUTED, linewidth=2, zorder=2)
    axes.scatter(before, at, s=70, color="#9a9a9a", edgecolor="white", linewidth=1.5, zorder=3, label="Search only")
    axes.scatter(after, at, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4, label="With reranking")
    axes.scatter(limit, at, s=260, marker="|", color=TEXT, linewidth=1.8, zorder=3, label="Most it could reach")
    for y, (old, new) in enumerate(zip(before, after)):
        axes.annotate(f"{old:.0f}", (old, y), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", color=SECONDARY, fontsize=10)
        axes.annotate(f"{new:.0f}", (new, y), xytext=(0, 8), textcoords="offset points", ha="center", color=TEXT, fontsize=10, fontweight="bold")
    figure.legend(loc="upper left", bbox_to_anchor=(0.015, 0.81), ncols=3, frameon=False, labelcolor=TEXT, fontsize=10, handletextpad=0.2)
    _save(figure, "reranking-gains.png")


if __name__ == "__main__":
    rejection_chart()
    chunk_size_chart()
    missed_chart()
    grid_chart()
    pooled_chart()
    text_amount_chart()
    rerank_chart()
