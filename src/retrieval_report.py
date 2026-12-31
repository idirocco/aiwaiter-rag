"""The `retrieve` step: run every retrieval method on the synthetic questions and check the ranking."""

from statistics import mean
from time import perf_counter

from rich.console import Console
from rich.table import Table

from src import config
from src.embedding_report import estimate_cost, index_folder, print_estimate
from src.embeddings import CACHE_PATH, embed_texts
from src.retrievers import BM25Retriever, HybridRetriever, VectorRetriever
from src.schemas import QAExample
from src.vector_store import VectorStore

TOP_K = max(config.K_VALUES)


def load_questions() -> dict[str, list[QAExample]]:
    questions = {}
    for name in config.CHUNKING_CONFIGS:
        path = config.OUTPUT_DIR / "qa" / f"{name}.jsonl"
        if not path.exists():
            raise ValueError(f"{path} is missing. Create it with: python -m src.pipeline qa")
        questions[name] = [QAExample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return questions


def load_store(name: str, model: str, questions: list[QAExample]) -> VectorStore:
    """Load an index and check that it still holds the chunks the questions were written from."""
    folder = index_folder(name, model)
    if not (folder / "index.faiss").exists():
        raise ValueError(f"{folder} is missing. Create it with: python -m src.pipeline embed")
    store = VectorStore.load(folder)
    ids = {chunk.id for chunk in store.chunks}
    if any(question.relevant_chunk_ids[0] not in ids for question in questions):
        raise ValueError(f"the {name} questions point to chunks that are not in the index. Run the embed and qa steps again.")
    return store


def evaluate(retriever, questions):
    """Return (reciprocal rank, found in top 5, seconds, highest score, lowest score) for each question."""
    rows = []
    for question in questions:
        start = perf_counter()
        results = retriever.search(question.question, TOP_K)
        seconds = perf_counter() - start
        ids = [chunk.id for chunk, _ in results]
        target = question.relevant_chunk_ids[0]
        rank = ids.index(target) + 1 if target in ids else None
        scores = [score for _, score in results] or [0.0]
        rows.append((1 / rank if rank else 0.0, rank is not None and rank <= 5, seconds, max(scores), min(scores)))
    return rows


def same_ranking(hybrid, single, questions):
    """Count the questions for which hybrid starts with exactly the results of the single method.

    BM25 can return fewer results: it leaves out chunks that share no words with the question.
    """
    def ids(retriever, question):
        return [chunk.id for chunk, _ in retriever.search(question.question, TOP_K)]

    count = 0
    for question in questions:
        expected = ids(single, question)
        count += ids(hybrid, question)[:len(expected)] == expected
    return count


def compare_retrievers(console=None, cache_path=CACHE_PATH):
    console = console or Console()
    questions = load_questions()
    texts = [question.question for group in questions.values() for question in group]
    estimate = estimate_cost(texts, cache_path)
    print_estimate(estimate, console)
    if sum(dollars for _, _, dollars in estimate.values()) > config.MAX_EMBEDDING_COST:
        raise ValueError(f"the estimate is over MAX_EMBEDDING_COST (${config.MAX_EMBEDDING_COST:.2f}).")

    rows, checks = {}, {"alpha 1 ranks like vector": 0, "alpha 0 ranks like BM25": 0}
    # Loaded before any API call, so a missing index costs nothing.
    stores = {(name, model): load_store(name, model, group) for name, group in questions.items() for model in config.EMBEDDING_DIMENSIONS}
    for model in config.EMBEDDING_DIMENSIONS:
        vectors, _ = embed_texts(texts, model, cache_path)
        embed_query = dict(zip(texts, vectors)).__getitem__
        for name, group in questions.items():
            store = stores[name, model]
            bm25 = BM25Retriever(store.chunks)
            vector = VectorRetriever(store, embed_query)
            if name not in rows.get(("bm25", "none"), {}):  # the same for both models
                rows.setdefault(("bm25", "none"), {})[name] = evaluate(bm25, group)
            rows.setdefault(("vector", model), {})[name] = evaluate(vector, group)
            rows.setdefault(("hybrid", model), {})[name] = evaluate(HybridRetriever(bm25, vector), group)
            checks["alpha 1 ranks like vector"] += same_ranking(HybridRetriever(bm25, vector, 1), vector, group)
            checks["alpha 0 ranks like BM25"] += same_ranking(HybridRetriever(bm25, vector, 0), bm25, group)

    table = Table(title=f"Retrieval methods, {len(texts)} questions, all chunking configs together")
    for column in ("Method", "Embedding", "Recall@5", f"MRR@{TOP_K}", "Avg search time", "Score range"):
        table.add_column(column)
    for (method, model), by_config in sorted(rows.items(), key=lambda item: config.RETRIEVAL_METHODS.index(item[0][0])):
        ranks, found, seconds, highs, lows = zip(*(row for group in by_config.values() for row in group))
        table.add_row(method, model.removeprefix("text-embedding-"), f"{mean(found):.3f}", f"{mean(ranks):.3f}", f"{mean(seconds) * 1000:.1f} ms", f"{min(lows):.2f} - {max(highs):.2f}")
    console.print(table)
    console.print("Search time leaves out embedding the question. Step 7 measures both.")
    for check, count in checks.items():
        console.print(f"Hybrid with {check}: {count}/{len(texts) * len(config.EMBEDDING_DIMENSIONS)}")
