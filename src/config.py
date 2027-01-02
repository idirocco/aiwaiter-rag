"""All tunables for the pipeline. Edit here rather than passing flags."""

from pathlib import Path

from src.schemas import ChunkingConfig

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROMPTS_DIR = ROOT / "prompts"
OUTPUT_DIR = ROOT / "output"
VISUALIZATIONS_DIR = ROOT / "visualizations"

# Parsing
# First and last PDF page to index, counted from 1 and inclusive, or None for all pages.
# (6, 74) leaves out the food safety textbook's front and back matter. Change it if you switch PDFs.
PAGE_RANGE = (6, 74)
MIN_PAGE_CHARS = 50  # pages with fewer letters and digits, such as blank forms, are skipped

# Providers
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
QA_MODEL = "openai/gpt-oss-120b"
# A different model family from QA_MODEL, so the judge does not grade its own output.
JUDGE_MODEL = "anthropic/claude-haiku-5.5"
# The hard set needs a stronger writer. Not a Claude model either, for the same reason.
HARD_WRITER_MODEL = "openai/gpt-6.2-sol"
RERANK_MODEL = "cohere/rerank-5-pro"

# Grid: 4 chunking configs x 2 embedding models x 3 retrieval methods = 24 experiments
PARSER = "pdfplumber"
CHUNKING_CONFIGS = {
    "fixed_256": ChunkingConfig(parser=PARSER, chunker="fixed_size", chunk_size=256, overlap=50),
    "fixed_512": ChunkingConfig(parser=PARSER, chunker="fixed_size", chunk_size=512, overlap=100),
    "sentence_5": ChunkingConfig(parser=PARSER, chunker="sentence", chunk_size=5, overlap=1),
    "semantic_300": ChunkingConfig(parser=PARSER, chunker="semantic", chunk_size=300, overlap=0),
}
# semantic_300 starts a new chunk where neighboring sentences are less similar than this
# percentile of the document, unless the current chunk is still under the minimum size.
SEMANTIC_SPLIT_PERCENTILE = 25
SEMANTIC_MIN_TOKENS = 30

EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}
# Dollars per million tokens on OpenRouter, checked 2026-12-30. Used only for the estimate.
EMBEDDING_PRICES = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}
MAX_EMBEDDING_COST = 0.10  # dollars; the embed step stops before any API call if the estimate is higher
EMBEDDING_BATCH_SIZE = 100
EMBEDDING_WORKERS = 4
RETRIEVAL_METHODS = ("bm25", "vector", "hybrid")
HYBRID_ALPHA = 0.7  # weight of the vector score; BM25 gets the rest
ALPHA_VALUES = (0.3, 0.5, 0.7, 0.9)  # compared by the alpha step

# Reranking
RERANK_CANDIDATES = 20  # search results the reranker reads for each question
RERANK_PRICE = 0.05  # dollars per million tokens on OpenRouter, checked 2027-01-02; used only for the estimate
RERANK_WORKERS = 4
MAX_RERANK_COST = 0.25  # dollars per run

# Evaluation
QA_PER_CONFIG = 60
QA_ATTEMPTS = 3  # first try plus two replacements, before moving to another chunk
QA_CHUNKS_PER_SLOT = 3
QA_WORKERS = 20
# Repeated in this order over the slots, so every config is asked for the same mix.
QA_TYPE_CYCLE = ("factual", "conceptual", "factual", "comparative", "factual", "conceptual")
QA_EFFORT = "medium"  # reasoning effort
JUDGE_EFFORT = "medium"
LLM_MAX_TOKENS = 4000
# Dollars per million input and output tokens on OpenRouter, checked 2026-12-31.
LLM_PRICES = {QA_MODEL: (0.09, 0.36), JUDGE_MODEL: (0.10, 0.50), HARD_WRITER_MODEL: (2.00, 10.00)}
MAX_QA_COST = 1.00  # dollars per run; no new call starts once this is spent
HARD_PER_KIND = 20
HARD_BATCH_SIZE = 13  # questions written in one call, so the book is not paid for once per question
HARD_ROUNDS = 3  # tries to fill each kind
HARD_MAX_TOKENS = 8000  # OpenRouter reserves credit for a full-length reply before each call
MAX_HARD_COST = 1.25  # dollars per run
POOL_BATCH_SIZE = 5  # chunks the judge reads at once when looking for every right answer
MAX_POOL_COST = 1.00  # dollars per run
QUERY_TIMING_SAMPLES = 20  # questions embedded one at a time, uncached, to measure real response time
BOOTSTRAP_SAMPLES = 10_000
K_VALUES = (1, 3, 5, 10)
TARGETS = {"mrr": 0.85, "recall@5": 0.90, "map": 0.80, "ndcg@5": 0.85}
