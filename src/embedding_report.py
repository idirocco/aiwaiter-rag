"""The `embed` step: embed every chunk with both models and build one FAISS index for each pair."""

from rich.console import Console
from rich.table import Table

from src import config
from src.chunkers import chunk_document, count_tokens
from src.embeddings import CACHE_PATH, embed_texts, missing_texts
from src.parsers import parse
from src.vector_store import VectorStore


def index_folder(chunking: str, model: str):
    return config.OUTPUT_DIR / "indexes" / f"{chunking}_{model}"


def build_chunks(pdf_path):
    document = parse(pdf_path)
    return {name: chunk_document(document, chunking) for name, chunking in config.CHUNKING_CONFIGS.items()}


def estimate_cost(chunks, cache_path=CACHE_PATH):
    """Return {model: (new texts, tokens, dollars)} for the texts that are not cached yet."""
    texts = [chunk.text for group in chunks.values() for chunk in group]
    estimate = {}
    for model, price in config.EMBEDDING_PRICES.items():
        new = missing_texts(texts, model, cache_path)
        tokens = sum(count_tokens(text) for text in new)
        estimate[model] = (len(new), tokens, tokens * price / 1_000_000)
    return estimate


def print_estimate(estimate, console):
    table = Table(title="Estimated cost of new embeddings")
    for column in ("Model", "New texts", "Tokens", "Cost"):
        table.add_column(column)
    for model, (count, tokens, dollars) in estimate.items():
        table.add_row(model, str(count), f"{tokens:,}", f"${dollars:.4f}")
    console.print(table)


def _finds_itself(store, chunks, vectors):
    """Count the chunks whose own vector returns their text first, as a check of the index."""
    return sum(store.search(vector, 1)[0][0].text == chunk.text for chunk, vector in zip(chunks, vectors))


def embed_chunks(pdf_path, console=None, cache_path=CACHE_PATH):
    console = console or Console()
    chunks = build_chunks(pdf_path)
    estimate = estimate_cost(chunks, cache_path)
    print_estimate(estimate, console)
    total = sum(dollars for _, _, dollars in estimate.values())
    if total > config.MAX_EMBEDDING_COST:
        raise ValueError(f"the estimate of ${total:.2f} is over MAX_EMBEDDING_COST (${config.MAX_EMBEDDING_COST:.2f}).")

    table = Table(title="FAISS indexes")
    for column in ("Chunking", "Model", "Vectors", "Dimensions", "From cache", "API calls", "Billed tokens", "Finds itself"):
        table.add_column(column)
    calls = 0
    for name, group in chunks.items():
        for model, dimension in config.EMBEDDING_DIMENSIONS.items():
            vectors, usage = embed_texts([chunk.text for chunk in group], model, cache_path)
            store = VectorStore(dimension)
            store.add(group, vectors)
            store.save(index_folder(name, model))
            store = VectorStore.load(index_folder(name, model))
            calls += usage.api_calls
            table.add_row(
                name, model, str(len(store)), str(store.dimension), str(usage.cached), str(usage.api_calls),
                f"{usage.tokens:,}", f"{_finds_itself(store, group, vectors)}/{len(group)}",
            )
    console.print(table)
    console.print(f"API calls in this run: {calls}. Indexes: {config.OUTPUT_DIR / 'indexes'}")
