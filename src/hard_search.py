"""The `hard-search` step: run the best setups of the grid on the hard question set."""

import json
from statistics import mean

import numpy as np
from rich.console import Console
from rich.table import Table

from src import config, metrics
from src.chunkers import chunk_document
from src.embedding_report import estimate_cost, index_folder, print_estimate
from src.embeddings import embed_texts
from src.grid_search import experiment_id
from src.hard_questions import KINDS, Places
from src.parsers import parse
from src.retrievers import BM25Retriever, HybridRetriever, VectorRetriever
from src.schemas import HardQuestion
from src.vector_store import VectorStore

TOP_K = 20  # enough for reranking later
TOP_SETUPS = 3


def load_hard_questions():
    path = config.OUTPUT_DIR / "hard" / "questions.jsonl"
    if not path.exists():
        raise ValueError(f"{path} is missing. Create it with: python -m src.pipeline hard")
    return [HardQuestion.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pick_setups():
    """Return (config name, model, method) for the best setups of the grid, plus the best BM25 one as a baseline."""
    path = config.OUTPUT_DIR / "results.json"
    if not path.exists():
        raise ValueError(f"{path} is missing. Create it with: python -m src.pipeline grid")
    known = {
        experiment_id(name, model, method): (name, model, method)
        for model in config.EMBEDDING_DIMENSIONS for name in config.CHUNKING_CONFIGS for method in config.RETRIEVAL_METHODS
    }
    ranked = [known[row["experiment_id"]] for row in json.loads(path.read_text(encoding="utf-8"))]
    baseline = next(setup for setup in ranked if setup[2] == "bm25")
    return list(dict.fromkeys([*ranked[:TOP_SETUPS], baseline]))


def build_retriever(store, method, embed_query, alpha=config.HYBRID_ALPHA):
    if method == "bm25":
        return BM25Retriever(store.chunks)
    vector = VectorRetriever(store, embed_query)
    return vector if method == "vector" else HybridRetriever(BM25Retriever(store.chunks), vector, alpha)


def score(ranked, facts, k=5):
    """`facts` holds the right chunk IDs for each fact. A question is answered when every fact is in the top k."""
    found = [bool(right.intersection(ranked[:k])) for right in facts]
    return {
        "answered": float(all(found)), "facts": mean(found),
        "mrr": metrics.reciprocal_rank(ranked[:10], set.union(*facts)),
    }


def _interval(values):
    draws = np.random.default_rng(0).integers(0, len(values), (config.BOOTSTRAP_SAMPLES, len(values)))
    return np.percentile(np.array(values)[draws].mean(axis=1), [2.5, 97.5]).tolist()


def right_chunks(pdf_path, questions, names):
    """Return, for each question, {config name: [right chunk IDs of each fact]}."""
    document = parse(pdf_path)
    places = Places(document.text, {name: chunk_document(document, config.CHUNKING_CONFIGS[name]) for name in names})
    right = [places.right_chunks(question.facts) for question in questions]
    lost = [question.id for question, by_config in zip(questions, right) if not all(all(facts) for facts in by_config.values())]
    if lost:
        raise ValueError(f"no chunk holds a fact of these questions: {', '.join(lost)}. Run the hard step again.")
    return right


def embed_questions(texts, models, console):
    """Return {model: {question: vector}}, after showing what the new embeddings would cost."""
    estimate = {model: row for model, row in estimate_cost(texts).items() if model in models}
    print_estimate(estimate, console)
    if sum(dollars for _, _, dollars in estimate.values()) > config.MAX_EMBEDDING_COST:
        raise ValueError(f"the estimate is over MAX_EMBEDDING_COST (${config.MAX_EMBEDDING_COST:.2f}).")
    return {model: dict(zip(texts, embed_texts(texts, model)[0])) for model in sorted(models)}


def search_hard_set(pdf_path, console=None):
    console = console or Console()
    questions = load_hard_questions()
    setups = pick_setups()
    right = right_chunks(pdf_path, questions, {name for name, *_ in setups})
    vectors = embed_questions([question.question for question in questions], {model for _, model, method in setups if method != "bm25"}, console)

    results = {}
    for name, model, method in setups:
        retriever = build_retriever(VectorStore.load(index_folder(name, model)), method, vectors.get(model, {}).get)
        rows = []
        for question, by_config in zip(questions, right):
            ranked = [chunk.id for chunk, _ in retriever.search(question.question, TOP_K)]
            rows.append({"id": question.id, "kind": question.kind, "retrieved": ranked, **score(ranked, by_config[name])})
        results[experiment_id(name, model, method)] = rows
    (config.OUTPUT_DIR / "hard" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_results(results, console)
    return results


def print_results(results, console):
    table = Table(title="Hard set: questions fully answered by the top 5")
    for column in ("Setup", "All", "95%", "Repeat", "Multi", "Staff", "MRR"):
        table.add_column(column, no_wrap=True)
    for key, rows in results.items():
        answered = [row["answered"] for row in rows]
        low, high = _interval(answered)
        by_kind = [[row["answered"] for row in rows if row["kind"] == kind] for kind in KINDS]
        table.add_row(
            key.removeprefix("text-embedding-3-"), f"{mean(answered):.2f}", f"{low:.2f}-{high:.2f}",
            *(f"{sum(group):.0f}/{len(group)}" for group in by_kind), f"{mean(row['mrr'] for row in rows):.2f}",
        )
    console.print(table)
    console.print("95%: interval for All. Multi: needs several chunks. Fully answered: every fact of the answer is in the top 5. MRR: rank of the first chunk with any of the facts.")
