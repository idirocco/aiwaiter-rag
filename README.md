# aiwaiter-rag

A retrieval-augmented generation (RAG) pipeline for PDF documents that finds its best setup by measurement. It compares 24 combinations of chunking, embedding model and retrieval method on the PDF you give it, then adds a harder question set and reranking. It was developed with a restaurant food safety textbook.

## Results

| Setup | MRR | Recall@5 | Time per question |
|---|---:|---:|---:|
| Best of the grid: 256-character chunks, `text-embedding-3-large`, vector search | 0.924 | 0.964 | about 0.6 s |
| The same, with Cohere reranking | **0.979** | **1.000** | about 1.1 s |
| No embeddings: 512-character chunks, BM25, with Cohere reranking | 0.964 | 0.982 | about 0.6 s |

On this data, the third row cannot be told apart from the second. [`RESULTS.md`](RESULTS.md) has the charts, the harder questions, the comparison with the reference findings and the limits. The [iteration log](iteration_log.md) has every step.

![Grouped bars of MRR by chunking config and search method. Vector is highest for fixed_256. Hybrid is highest for the other three.](visualizations/retrieval_methods.png)

## How it works

```mermaid
flowchart LR
    PDF --> Parse --> Chunk[Chunk: 4 configs]
    Chunk --> Embed[Embed: 2 models] --> Retrieve[Retrieve: 3 methods]
    Chunk --> QA[Synthetic questions per config]
    QA --> Retrieve --> Evaluate --> Best[Best configuration]
```

| Dimension | Options |
|---|---|
| Chunking | Fixed-size (256 and 512 characters), sentence (5 sentences), semantic (up to 300 tokens) |
| Embeddings | `text-embedding-3-small`, `text-embedding-3-large` |
| Retrieval | BM25, vector (FAISS), hybrid (70% vector, 30% BM25) |

Each chunking configuration gets its own synthetic questions, because questions written from one set of chunks would favor that set. Every question maps to exactly one source chunk.

Targets for the best configuration:

| MRR | Recall@5 | MAP | NDCG@5 |
|---:|---:|---:|---:|
| ≥ 0.85 | ≥ 0.90 | ≥ 0.80 | ≥ 0.85 |

## Setup

You need Python 3.12 and an [OpenRouter](https://openrouter.ai/) API key, which covers the LLM, embeddings and reranking.

1. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/idirocco/aiwaiter-rag.git
   cd aiwaiter-rag
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m nltk.downloader -d .venv/nltk_data punkt_tab
   ```

2. Put a PDF with selectable text in `data/`. Any file name works. If there are several, the pipeline uses the first one alphabetically.

   To use the food safety textbook this project is developed with:

   ```bash
   mkdir -p data
   curl -fL -o data/Food-Safety-Sanitation-and-Personal-Hygiene.pdf \
     "https://openlibrary-repo.ecampusontario.ca/jspui/bitstream/123456789/434/1/Food-Safety-Sanitation-and-Personal-Hygiene-1446146470.pdf"
   ```

3. Create `.env` and set `OPENROUTER_API_KEY` in it:

   ```bash
   cp .env.example .env
   ```

   `LOGFIRE_TOKEN` is optional and enables [Logfire](https://logfire.pydantic.dev/) tracing. When it is set, PDF excerpts and prompts are sent to Logfire.

## Usage

Check that the packages, NLTK data, PDF and API key are in place, and see which PDF will be used. This makes no API calls:

```bash
python -m src.pipeline check
```

Compare the three PDF parsers and save their text to `output/parsing/`. This needs no API key. For the textbook, it also scores each parser on 25 facts (`data/parser_facts.json`), which Claude wrote from images of the PDF pages and the author checked:

```bash
python -m src.pipeline parse
```

`PAGE_RANGE` in `src/config.py` is set to `(6, 74)`, which leaves out the textbook's front and back matter. **If you use another PDF, change it**, or set it to `None` to index every page.

Split the text four ways, check the boundaries and save the chunks to `output/chunks/`. This needs no API key:

```bash
python -m src.pipeline chunk
```

Embed the chunks with both models and build the FAISS indexes in `output/indexes/`. **This makes paid API calls**, about $0.01 for the textbook. It prints an estimate first and stops if that is above `MAX_EMBEDDING_COST`. Results are cached, so running it again is free:

```bash
python -m src.pipeline embed
```

Write the test questions with one model and check them with another, saving them to `output/qa/`. Run `embed` first. **This makes paid API calls**, about $0.30 for the textbook, and no new call starts once a run has spent `MAX_QA_COST`. Replies are cached, so an interrupted or repeated run does not pay twice:

```bash
python -m src.pipeline qa
```

Compare BM25, vector and hybrid search on those questions. Run `embed` and `qa` first. **This makes paid API calls** to embed the questions, well under $0.01 for the textbook, and they are cached too:

```bash
python -m src.pipeline retrieve
```

Run all 24 combinations, print them ranked by MRR, and save `output/results.json` and `output/best_config.json`. Run `embed` and `qa` first. **This makes 42 small paid API calls** the first time, well under $0.01, to measure how long embedding a question takes. Finished experiments are reused unless something that affects them changes:

```bash
python -m src.pipeline grid
```

Find every chunk that answers each question, not only the one it was written from, and score the 24 experiments again. Run `grid` first. A judge model reads everything any experiment found, and results go to `output/pooled/`, with 20 added answers to review by hand. **This makes paid API calls**, about $0.35 for the textbook, and no new call starts once a run has spent `MAX_POOL_COST`. Replies are cached:

```bash
python -m src.pipeline pool
```

Write a harder question set from the whole document: answers stated in several places, answers that need several chunks, and questions worded the way staff talk. Run `qa` first. A stronger model writes them, code and a judge check them, and `output/hard/review.md` lists them for you to review. Rejections by hand go in `data/hard_review.json`. **This makes paid API calls**, about $1 for the textbook, and no new call starts once a run has spent `MAX_HARD_COST`:

```bash
python -m src.pipeline hard
```

After reviewing them, run the best setups of the grid on those questions (paid, well under $0.01):

```bash
python -m src.pipeline hard-search
```

Compare weights of vector and keyword search in hybrid retrieval. Run `grid` and `hard` first. It only pays for embedding new questions, well under $0.01:

```bash
python -m src.pipeline alpha
```

Rerank the top 20 results of the best setups with a Cohere model and compare the scores with and without it. **This makes paid API calls**, about $0.04 for the textbook, and replies are cached:

```bash
python -m src.pipeline rerank
```

Draw the six charts of the grid results into `visualizations/`:

```bash
python -m src.pipeline charts
```

Or run every step in order. **Without the caches this makes paid API calls**, about $2 for the textbook. Note that it does not pause for you to review the hard questions:

```bash
python -m src.pipeline all
```

Run the tests:

```bash
python -m pytest
```

Models, chunk sizes, the hybrid weight and evaluation settings are all in [`src/config.py`](src/config.py).

## Project structure

```
src/
  config.py             Pipeline settings
  schemas.py            Pydantic models for chunks, questions and results
  clients.py            OpenRouter clients and Logfire tracing
  parsers.py            PDF text extraction with three libraries
  parser_facts.py       Fact check for the parsers
  parser_comparison.py  Side-by-side parser report
  chunkers.py           Fixed-size, sentence and semantic chunking
  chunk_report.py       Chunk counts, boundary checks and samples
  embeddings.py         Batched embeddings with a disk cache
  vector_store.py       FAISS index with add, get, update, delete and search
  retrievers.py         BM25, vector and hybrid search
  embedding_report.py   Cost estimate and index building
  llm.py                Structured LLM calls with a cache and spending limit
  qa_generation.py      Question writing, code checks and judging
  qa_report.py          Question summary and samples
  retrieval_report.py   Comparison of the three search methods
  metrics.py            Recall, Precision, MRR, MAP and NDCG
  grid_search.py        All 24 experiments, ranking and best setup
  pooled_judging.py     Second score that accepts every right chunk
  hard_questions.py     Writes and checks the harder question set
  hard_search.py        Runs the best setups on the harder questions
  alpha_sweep.py        Compares hybrid weights
  reranker.py           Cohere reranking, with its cache
  rerank_comparison.py  Scores with and without reranking
  visualization.py      The six charts of the grid results
  startup_checks.py     Setup checks that explain how to fix what is missing
  pipeline.py           Command-line entry point
data/parser_facts.json  Facts used to score the parsers
data/hard_review.json   Hard questions rejected by hand
prompts/                Prompts for the question writer and the judges
scripts/                One-off experiments
tests/                  Test suite
visualizations/         Charts
RESULTS.md              Final results, comparison with the reference and self-evaluation
Specs.md                Project requirements
PLAN.md                 Implementation plan and technical decisions
iteration_log.md        Measured results and decisions
```

## Roadmap

- [x] 1. Scaffold
- [x] 2. PDF parsing with pdfplumber, pypdf and PyMuPDF
- [x] 3. Chunking
- [x] 4. Embeddings and FAISS index
- [x] 5. Synthetic question generation, checked by an LLM judge
- [x] 6. BM25, vector and hybrid retrieval
- [x] 7. Metrics and the 24-experiment grid search
- [x] 7a. Second score that accepts every chunk with the right answer
- [x] 7b. A harder question set: several right chunks, several chunks needed, and staff wording
- [x] 8. Cohere reranking and hybrid weight comparison
- [x] 9. Charts and write-up

[`PLAN.md`](PLAN.md) covers each step in detail, and the [project spec](Specs.md) has the full requirements.

## Credits

The development document is *Food Safety, Sanitation, and Personal Hygiene* by the BC Cook Articulation Committee, published by BCcampus under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
