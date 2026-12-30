# aiwaiter-rag

A retrieval-augmented generation (RAG) pipeline for PDF documents that finds its best setup by measurement. It is designed to compare 24 combinations of chunking, embedding model and retrieval method on the PDF you give it. It is being developed with a restaurant food safety textbook.

> **Status: early development.** Only the scaffold (step 1 of 9) is built: configuration, data schemas, API clients, startup checks and tests. Parsing, retrieval and evaluation are not implemented yet, so there are no results to report. See the [roadmap](#roadmap).

## How it will work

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

Check that the packages, NLTK data, PDF and API key are in place, and see which PDF will be used. This is the only command so far, and it makes no API calls:

```bash
python -m src.pipeline check
```

Run the tests:

```bash
python -m pytest
```

Models, chunk sizes, the hybrid weight and evaluation settings are all in [`src/config.py`](src/config.py).

## Project structure

```
src/
  config.py          Pipeline settings
  schemas.py         Pydantic models for chunks, questions and results
  clients.py         OpenRouter clients and Logfire tracing
  startup_checks.py  Setup checks that explain how to fix what is missing
  pipeline.py        Command-line entry point
tests/               Test suite
PLAN.md              Implementation plan and technical decisions
```

## Roadmap

- [x] 1. Scaffold
- [ ] 2. PDF parsing with pdfplumber, pypdf and PyMuPDF
- [ ] 3. Chunking
- [ ] 4. Embeddings and FAISS index
- [ ] 5. Synthetic question generation, checked by an LLM judge
- [ ] 6. BM25, vector and hybrid retrieval
- [ ] 7. Metrics and the 24-experiment grid search
- [ ] 8. Cohere reranking and hybrid weight comparison
- [ ] 9. Charts and write-up

[`PLAN.md`](PLAN.md) covers each step in detail, and the [project spec](RAG%20Pipeline%20for%20PDF%20Documents-%20Project%20spec.md) has the full requirements.

## Credits

The development document is *Food Safety, Sanitation, and Personal Hygiene* by the BC Cook Articulation Committee, published by BCcampus under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
