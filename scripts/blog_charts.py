"""Draw the blog post charts into blog/images/. Run after `retrieve`: python -m scripts.blog_charts"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from scripts.chunk_size_check import measure
from src.config import OUTPUT_DIR, ROOT
from src.embeddings import embed_texts
from src.retrieval_report import evaluate, load_questions, load_store
from src.retrievers import BM25Retriever, HybridRetriever, VectorRetriever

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


if __name__ == "__main__":
    rejection_chart()
    chunk_size_chart()
    missed_chart()
