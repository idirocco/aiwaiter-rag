# RAG pipeline for PDF documents: stepped plan

## Context

The project starts from the spec and a restaurant food safety textbook in `data/`. The goal is a pipeline that parses a PDF, chunks it 4 ways, embeds with 2 OpenAI models, retrieves 3 ways, and grid-searches all 24 combinations against synthetic QA generated **separately for each chunking config**, to find the best setup.

Targets for the best config: MRR ≥ 0.85, Recall@5 ≥ 0.90, MAP ≥ 0.80, NDCG@5 ≥ 0.85.

**Your choices:** a longer prose document as the main PDF, with the Cheesecake Factory menu as a second test (compared below); strict 1:1 question-to-chunk mapping for the main grid, with a separate hard set (Step 7b); extras are Cohere reranking, LLM-as-judge and Logfire. Out of scope: Turbopuffer, knowledge graph, Braintrust, SentenceTransformers.

**Needed from you**
- `OPENROUTER_API_KEY` in `.env`. This one key covers LLM, embeddings and reranking.
- Optional `LOGFIRE_TOKEN`. Without it, tracing sends nothing. With it, PDF excerpts and prompts go to Logfire.

## The source PDF (inspected)

`data/Food-Safety-Sanitation-and-Personal-Hygiene.pdf`: *Food Safety, Sanitation, and Personal Hygiene* by the BC Cook Articulation Committee (BCcampus), a 79-page textbook for restaurant workers. License: CC BY 4.0, so credit it in the README. [Download](https://openlibrary-repo.ecampusontario.ca/jspui/bitstream/123456789/434/1/Food-Safety-Sanitation-and-Personal-Hygiene-1446146470.pdf).

- **Real prose, no OCR needed.** All pages have text, mostly single-column paragraphs and bullet lists.
- **For this PDF, set the page range to 6-74** (~77,600 characters). The rest is cover, license, contents, activities, references and author notes.
- **Enough chunks.** Estimates: ~376 for `fixed_256`, ~188 for `fixed_512`, ~198 for `sentence_5`; at least ~60 for `semantic_300`, to be measured in Step 3.
- **pdfplumber's default spacing glues words together** ("extradangerous"). Set `x_tolerance_ratio=0.15`; pypdf and PyMuPDF do not have the problem.
- **Tables read badly across cells** (e.g. pages 55 and 71), and pages 60 and 66 are nearly blank forms.
- **The beef stew recipe repeats** in several versions around pages 46-58, so questions about it can match more than one chunk.

### Why this PDF

| PDF | Pages | Characters | Est. `fixed_256` / `fixed_512` chunks | Verdict |
|---|---:|---:|---:|---|
| **Food Safety, Sanitation, and Personal Hygiene** | 79 | ~83,000 (77,600 used) | 376 / 188 | **Use.** Real prose, distinct topics, close to the spec's 342 / 178 |
| Working in the Food Service Industry | 144 | ~302,000 | 1,467 / 733 | Backup if results are too easy; mostly employment law and workplace skills |
| USDA Kitchen Companion | 52 | ~87,800 | 426 / 213 | pdfplumber reads no pages from it |
| CCF MO_Main Menu_EN | 26 | ~35,300 | 171 / 85 | Second test: closest to what an AI waiter reads, but too small for the main comparison |
| Complete Wine List 40 Pages | 42 | ~25,600 | 124 / 62 | Repetitive lists; almost no prose |
| Catering-Sample-Menus | 14 | ~11,600 | 56 / 28 | Too short |

Documents are never mixed. The menu is an optional separate run after Step 9, with its own chunks, questions and results; its two-column pages need column-aware extraction first.

## Technical decisions

| Topic | Decision | Why |
|---|---|---|
| Python | 3.12.8 (already in pyenv), in `.venv` | Safe wheel coverage on this Intel Mac |
| PyMuPDF | Pin `1.28.2` | 2.x has no Intel Mac wheel |
| PyPDF2 | Use `pypdf` | PyPDF2 is discontinued; `pypdf` is its successor |
| Embeddings | `openai` SDK pointed at OpenRouter | Both `text-embedding-3-*` models are listed there; LiteLLM not needed |
| QA model | `openai/gpt-oss-120b` | Cheap, supports structured output. The spec's free `deepseek-r1-0528` is no longer listed |
| Judge | `anthropic/claude-haiku-5.5` | Different model family; same judge as your resume-coach project |
| Reranker | `cohere/rerank-5-pro` via OpenRouter `/api/v1/rerank` | No Cohere account needed |

All of these are constants in `src/config.py`.

## Layout

Follows `resume-coach-synthetic-data-pipeline`: `src/` package, `python3 -m src.pipeline <step>`, prompts as text files, `iteration_log.md`.

```
data/  prompts/{qa_generation,qa_judge}.txt  tests/
output/                                      # gitignored
visualizations/  RESULTS.md
src/ config.py schemas.py clients.py startup_checks.py pipeline.py
     parsers.py chunkers.py embeddings.py vector_store.py retrievers.py
     qa_generation.py qa_judge.py metrics.py grid_search.py reranker.py
     report.py visualization.py
```

Adapt from that project: `src/startup_checks.py` (dependency and key checks), the `OpenAI(base_url=...)` client and concurrency in `src/llm_judge.py`, and chart helpers `_style`, `_save`, `_title`, `placeholder` in `src/step4_visualization.py`.

## Steps

Each step starts only when requested and ends with a check that must pass before the next.

### Step 1: Scaffold
- `git init`, `.gitignore` (`.env`, `.venv/`, `data/*.pdf`, `output/`, `visualizations/`), `.env.example`, pinned `requirements.txt`, NLTK `punkt_tab`, spaCy `en_core_web_md`.
- `schemas.py`: Pydantic `Chunk`, `QAExample`, `ChunkingConfig`, `ExperimentResult`, matching the spec's JSON shapes.
- `clients.py`: OpenAI and Instructor clients, Logfire setup with `send_to_logfire="if-token-present"`.

**Check:** `python3 -m src.pipeline --help` runs; a missing key gives a clear error.

### Step 2: PDF parsing
- One `parse(path) -> ParsedDocument` interface over pdfplumber, pypdf and PyMuPDF. It holds the full text plus page offsets, so any character position maps to a page.
- Light cleanup: hyphenated line breaks and repeated headers/footers. Keep paragraph and bullet boundaries.
- Read the first PDF in `data/` alphabetically (`find_pdf`), whatever its name.
- `PAGE_RANGE` in `src/config.py` (1-based and inclusive) limits the pages indexed. It is set to `(6, 74)` for the textbook; `None` means all pages. A range outside the document gives a clear error.
- Skip near-empty pages, such as blank forms. Extract tables row by row so each row keeps its own values. A row that continues on the next page stays split.
- `parse` prints a comparison: characters, empty pages, odd-character rate, time, and sample pages side by side.
- `parse` also scores each parser on 25 facts Claude wrote from images of the PDF pages (`data/parser_facts.json`): readable, paired with the right value, and separate from other rows and sections.

**Check:** with no page range every page is read, and with `(6, 74)` only those pages are, keeping their original page numbers. You and I review the samples and choose the parser for the grid (**chosen: pdfplumber**; PyMuPDF gives identical text). In the textbook, on page 27 no words are glued together; on pages 55 and 71 each table row keeps its own values.

### Step 3: Chunking

| Config | Method |
|---|---|
| `fixed_256` | 256 chars, 50 overlap, cut at word boundaries |
| `fixed_512` | 512 chars, 100 overlap, cut at word boundaries |
| `sentence_5` | 5 units, 1 overlap. A unit is an NLTK sentence, a bullet, or a table row |
| `semantic_300` | Keep headings and lead-ins with the text after them. Split where spaCy similarity between adjacent units drops (below the 25th percentile) once a chunk has 30 tokens; max 300 tokens |

- Invariant: `doc.text[start_char:end_char] == chunk.text`.
- IDs are deterministic UUIDs (from document hash, config, position), so caches and QA stay valid across reruns.

**Check:** the spec's Step 1 table prints; any config under 100 chunks is explained by document size, not lost text; every config has at least 60 chunks for Step 5. Spot-check boundaries.

### Step 4: Embeddings and FAISS
- Batched embedding through `ThreadPoolExecutor`, with retry and backoff. Disk cache keyed by model + text hash.
- FAISS `IndexIDMap2(IndexFlatIP)` on normalized vectors (exact cosine), with add, get, update, delete, search, save and load.

**Check:** dimensions are 1536 and 3072; a second run makes zero API calls; CRUD tests pass.

### Step 5: Synthetic QA
- Never write questions from chunks whose text, or key facts, repeat elsewhere: the beef stew recipe is printed several times, so the right chunk would be ambiguous.
- Never write questions whose answer lies entirely in text shared with a neighboring chunk (the overlap), since both chunks would be right but only one would count.
- **60 questions per config**, at most one per chunk (the spec's minimum is 20). If a config cannot fill a position, drop that position from all of them. **Result: 55 per config.**
- Pick source chunks at the **same relative document positions** in every config, so configs are tested on similar content.
- Instructor returns question, answer and type (factual, conceptual, comparative). Code assigns the chunk ID, never the LLM.
- Questions must name the specific food, step or hazard, since temperatures and the beef stew recipe recur across chunks.
- Reject questions that copy long phrases from the chunk or refer to "the text above".
- The judge checks that each question is answerable, unambiguous and natural. Replace a rejected question up to 2 times, then use a neighboring chunk. Log and skip invalid records.
- The judge also sees each chunk's neighbors and its closest chunks by meaning and by words, and flags any that answer the question too.
- All filtering finishes **before** retrieval runs, so results cannot influence the dataset.

**Check:** the spec's Step 2 table prints; 100% valid chunk IDs; ≥ 20 pairs per config; you spot-check 5 per config.

### Step 6: Retrieval
- Common `search(query, k)` for BM25, vector and hybrid.
- Hybrid: score every chunk both ways, min-max normalize each to 0–1 per query, then `alpha * vector + (1 - alpha) * bm25`, with `alpha = 0.7`. If all scores are equal, use 0.
- Shared BM25 tokenizer for documents and queries that keeps numbers and temperatures.

**Check:** hybrid with alpha 1 ranks like vector, and with alpha 0 like BM25; the spec's Step 3 table prints and hybrid MRR is not near zero.

### Step 7: Metrics and grid search
- `metrics.py`: Recall, Precision and NDCG at 1/3/5/10, plus MRR and MAP over the top 10.
- Run all 24 experiments. Isolate failures so one crash does not stop the rest, and save each result as it finishes so runs can resume.
- Time query embedding (measured on a real, uncached call) and search separately; the reported time is the sum.
- Write `output/results.json` and `output/best_config.json`; print the Rich table. Rank by MRR, with bootstrap 95% intervals and any near-ties listed.

**Check:** 24 of 24 complete, all reported against targets.

### Step 7a: Accept every right chunk (pooled judging)
Real documents repeat themselves, so a search that finds another chunk with the full answer should not lose points. This adds a second score; the 1:1 score stays the main one, as in the spec.
- For each of the 220 questions, pool the top 10 from every BM25, vector and hybrid run on that config, and remove duplicates.
- The judge decides for each pooled chunk whether it fully answers the question. It sees the chunks in shuffled order and is never told which method found them or how they ranked.
- The source chunk always counts as right. Questions are never changed or removed at this point; only labels are added.
- Report MRR and Hit@5 (at least one right chunk in the top 5) beside the 1:1 scores, how many questions gained a second right chunk, and whether the best setup changes.
- Estimate the cost before running, and cache the verdicts.

**Check:** no score drops compared with 1:1 scoring; you review 20 of the added labels.

### Step 7b: Hard set
A separate test of 60 harder questions, run before Step 8 because the main set is nearly maxed out: the best setups already find the right chunk in the top 5 for almost every question. It does not replace the 1:1 set or choose the winner of the main grid.
- Three kinds, 20 each: questions with **several right chunks**, questions that **need two or three chunks**, and questions **worded like real staff** ("chicken's been out for 3 hours, can I still serve it?").
- Write the questions once from the whole document, not from one config's chunks, and store the answer as facts, each with short evidence quotes. For each config, code marks every chunk that contains a quote as right, so all configs answer the same questions.
- For the several-right-chunks kind, start from Step 5 drafts that the judge rejected only because the answer also appeared elsewhere.
- The judge reads the whole document and quotes every place that states each fact. Code checks the quotes.
- A question that needs several chunks is kept only if no single chunk of any config has all its facts.
- Allow several right chunks for this set only. MAP and Recall then measure something different from MRR. Report Hit@5 and MRR, and for questions that need several chunks, how often all the facts are in the top 5.
- Finish and review the questions before running any search on them. Only the labels may grow afterwards, through pooled judging (Step 7a).
- Run the top 3 setups from Step 7, plus the best BM25 setup as a baseline.

**Check:** every fact is found in at least one chunk of every config, or the question is dropped from all; you review every question; results are reported beside the main grid, never mixed with it. **Result: 58 questions passed the checks and 50 passed the review** (15 repeated, 16 several chunks, 19 staff wording).

### Step 8: Reranking and alpha
- Rerank the top 20 of the grid's best 3 setups and the best BM25 setup, keep 10, and report the change in MRR, Recall@K, MAP, latency and cost.
- Sweep alpha over 0.3, 0.5, 0.7, 0.9 on the main set, then check the best value on the hard set. Report it separately: tuning on the evaluation set is optimistic, so it does not replace the grid result.
- Score reranking on both the main set and the hard set.

**Check:** with/without table saved to `output/rerank_comparison.json`, and the alpha table to `output/alpha_sweep.json`. **Result: alpha stays at 0.7; reranking raises every setup, and BM25 the most.**

### Step 9: Charts and write-up
- The spec's six PNGs in `visualizations/`.
- `README.md`, `iteration_log.md` in the spec's format with measured numbers only, and `RESULTS.md` with the reference-pattern comparison (spec Step 5) and self-evaluation answers (Step 6).

**Check:** all six charts reviewed by eye.

## How to read the results

- **24 rows, 20 distinct experiments.** BM25 ignores embeddings, so its rows repeat across the two models. This still clears the ≥ 12 target, and the output will say so.
- **MAP equals MRR** and Precision@5 tops out at 0.20 with 1:1 mapping.
- **Overlap can understate quality.** An overlapping neighbor may contain the answer but counts as a miss.
- **Chunking comparisons are approximate**, because each config has its own questions. Embedding and retrieval comparisons within a config are paired and stronger.
- **Chunk counts differ.** Configs with fewer chunks have an easier search, so the report shows chunk count and random-guess Recall@5 beside each. With 60 questions, one question moves Recall@5 by 1.7 points, so small gaps are still noise.
- **Reference results are not goals.** In particular, the spec's 0–6% hybrid MRR looks like the normalization bug it warns about.
- If targets are missed, investigate chunks and questions and log it; do not make questions easier to raise scores.

## Verification

1. `python3 -m pytest`, with no network calls. Covers chunk offsets and overlap, word boundaries, table rows, hand-calculated metrics, score normalization, FAISS CRUD, QA validation, and grid failure/resume.
2. A small paid trial before each full paid run. (This replaced the planned `--smoke` option.)
3. `python3 -m src.pipeline all`: full run. Confirm 24 results, best config, rerank comparison and six PNGs.
4. Run it again: chunks, embeddings and QA come from cache, and quality metrics are identical.
