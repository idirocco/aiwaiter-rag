# Iteration log

Measured results only. MRR and Recall@K start once retrieval is built (Steps 6-7).

| Iteration | Change | Before | After | Decision |
|---:|---|---|---|---|
| 1 | Main PDF: menu to food safety textbook | ~35,300 characters | 75,696 characters after parsing | Keep |
| 2 | Rebuild paragraphs and tables from word positions | 11/25 facts paired, 0/25 separate | 25/25 and 25/25 | Keep |
| 3 | Compare the three parsers on the same facts | N/A | pdfplumber 25/25, PyMuPDF 25/25, pypdf 8/25 separate | Keep pdfplumber |
| 4 | Chunk the text four ways | N/A | 368 / 184 / 196 / 113 chunks | Keep all four for the grid |
| 5 | Embed the chunks and build the FAISS indexes | N/A | 8 indexes, about $0.011 | Keep |
| 6 | Write and check synthetic questions | N/A | 55 questions per config, about $0.30 | Keep |
| 7 | Compare the three search methods | Average MRR: BM25 0.795, vector 0.801 | Hybrid 0.870 | Keep all three for the grid |
| 8 | Full grid search | N/A | Best MRR 0.924, tied with 9 other rows | Keep as the grid winner |
| 9 | Accept every right chunk | Best MRR 0.924 | 0.924, same winner | Report beside the main score |
| 10 | Harder questions | N/A | Grid winner answers 34 of 50 | Use both sets |
| 11 | Hybrid weight | 0.7: MRR 0.870 | No better weight | Keep 0.7 |
| 12 | Reranking | Grid winner: MRR 0.924 | 0.979 | Add reranking |
| 13 | Compare with the reference findings | N/A | 1 of 5 matches, 2 in part | Explain in `RESULTS.md` |

### Iteration 1: Switch the main PDF
- **Date**: 2026-12-30
- **Change**: Replaced the Cheesecake Factory menu with *Food Safety, Sanitation, and Personal Hygiene* (BCcampus), pages 6-74.
- **Hypothesis**: A longer document with real prose gives more chunks and separates the chunking methods better.
- **Result**: 75,696 characters from 67 pages. Chunk counts are measured in Step 3.
- **Decision**: Keep. The menu becomes an optional second test.
- **Next step**: Parse it cleanly.

### Iteration 2: Rebuild the page layout after extraction
- **Date**: 2026-12-30
- **Change**: On top of pdfplumber's words: relative spacing tolerance, whole words assigned to table cells, one line per table row, paragraphs from line spacing and indents, and removal of running headers and double-drawn text.
- **Hypothesis**: Default extraction damages the facts people would ask about, mostly in tables.
- **Result**: Fact check on 25 facts, against pdfplumber's default output (`python -m scripts.raw_parser_baseline`):

  | | Readable | Paired | Separate |
  |---|---:|---:|---:|
  | Default output | 11/25 | 11/25 | 0/25 |
  | With clean-up | 25/25 | 25/25 | 25/25 |

  Examples of damage: "extra dangerous" became "extradangerous"; cropping text to table cells cut "Remained" to "Remai"; the bold heading on page 40 read "FFrreesshh MMeeaattss".
- **Decision**: Keep.
- **Next step**: Compare the libraries through the same code.

### Iteration 3: Compare the parsers
- **Date**: 2026-12-30
- **Change**: Ran all three through `python -m src.pipeline parse`. pypdf supplies no word positions here, so it is the plain-text baseline.
- **Hypothesis**: The parsers differ in structure more than in the words they extract.
- **Result**: Pages 6-74; times are from one run.

  | Parser | Characters | Readable | Paired | Separate | Time |
  |---|---:|---:|---:|---:|---:|
  | pdfplumber | 75,696 | 25/25 | 25/25 | 25/25 | 6.9s |
  | PyMuPDF | 75,696 | 25/25 | 25/25 | 25/25 | 4.0s |
  | pypdf | 75,251 | 24/25 | 24/25 | 8/25 | 0.7s |

  pdfplumber and PyMuPDF gave identical text. pypdf keeps values next to their labels but runs rows, headings and paragraphs together. Its one unreadable fact is "Eggs2", where a footnote number stuck to the word. Character counts differ by under 1%, so they hide all of this.
- **Decision**: Keep pdfplumber.
- **Next step**: Step 3, chunking. After Step 7, test pdfplumber against pypdf on retrieval, using the same questions matched by fact or page. Guess to test: pypdf loses more with sentence and semantic chunking than with fixed-size.

**Limits of the fact check**
- Claude wrote the facts from page images; the author checked all 25 against the PDF on 2026-12-30.
- One book and 25 facts, chosen after tuning the parser on some of the same pages, so the scores are probably generous. Adding facts from other pages would be fairer.
- pdfplumber and PyMuPDF share the same clean-up code, so matching results do not show the libraries are equal in general.
- It measures text quality, not retrieval quality.
- Known defects it does not cover: table rows split across pages 62-63 and 64-65, and a few sentences interrupted by figures or footnotes.

### Iteration 4: Chunk the text four ways
- **Date**: 2026-12-30
- **Change**: Added fixed-size, sentence and semantic chunking (`python -m src.pipeline chunk`).
- **Hypothesis**: Sentence and semantic chunks keep facts whole that fixed-size chunks cut.
- **Result**:

  | Config | Chunks | Avg length | Max tokens | Clean boundaries | Facts whole |
  |---|---:|---:|---:|---:|---:|
  | fixed_256 | 368 | 252 chars | 96 | 1% | 18/25 |
  | fixed_512 | 184 | 508 chars | 176 | 1% | 24/25 |
  | sentence_5 | 196 | 487 chars | 479 | 100% | 25/25 |
  | semantic_300 | 113 | 668 chars | 300 | 100% | 25/25 |

  "Facts whole" counts the parser facts that fit in one chunk. All configs cover all of the text, and a rerun gave identical chunks and IDs.
- **Decision**: Keep all four. The semantic settings (25th percentile, 30-token minimum) were chosen from chunk structure, before any retrieval result.
- **Next step**: Step 4, embeddings and FAISS.

**Notes**
- Larger chunks keep facts whole partly because they are larger: fixed_512 beats fixed_256 with equally rough boundaries. Clean boundaries are guaranteed by design for the sentence and semantic configs.
- Fewer chunks make search easier: a random guess gets Recall@5 of 4.4% with 113 chunks, but 1.4% with 368.
- Semantic chunking is not perfect. Averaged word vectors are a weak topic signal, so some chunks span two topics and some tables are split from their header row.
- The beef stew recipe is printed several times, so a few chunks have identical text. Step 5 must not write questions from them.
- Fixed a parsing defect found here: a sentence continuing on the next page with an opening bracket was split. pdfplumber's text went from 75,696 to 75,695 characters; fact scores did not change.

**Follow-up: size, overlap or boundaries?** (`python -m scripts.chunk_size_check`)

| Chunker | Size | Overlap | Chunks | Avg length | Facts whole |
|---|---:|---:|---:|---:|---:|
| fixed_size | 256 | 0 | 299 | 252 | 16/25 |
| fixed_size | 256 | 50 | 368 | 252 | 18/25 |
| fixed_size | 256 | 100 | 484 | 253 | 21/25 |
| fixed_size | 512 | 0 | 149 | 507 | 21/25 |
| fixed_size | 512 | 100 | 184 | 508 | 24/25 |
| fixed_size | 668 | 0 | 114 | 663 | 24/25 |
| sentence | 2 | 0 | 392 | 191 | 25/25 |
| sentence | 3 | 0 | 262 | 287 | 25/25 |
| sentence | 5 | 0 | 157 | 480 | 25/25 |
| sentence | 5 | 1 | 196 | 487 | 25/25 |

- For fixed-size chunks, both more overlap and larger chunks help. Clean boundaries help more: two-sentence chunks averaging 191 characters keep every fact whole, but fixed-size chunks averaging 663 characters still cut one.
- All 7 facts that fixed_256 cuts are table rows.
- This measure favors the sentence and semantic configs. The facts were chosen to sit inside a single sentence, bullet or table row, which those chunkers never cut below their size limit. It cannot show how they handle facts spread over several units.
- "Whole" does not mean understandable: a table row separated from its header keeps its values but loses the column names.

### Iteration 5: Embed the chunks and build the indexes
- **Date**: 2026-12-30
- **Change**: Embedded all 861 chunks with both models through OpenRouter, and built one FAISS index for each config and model (`python -m src.pipeline embed`).
- **Hypothesis**: None to test; this prepares retrieval.
- **Result**:
  - 851 distinct texts and 75,874 billed tokens per model, matching the estimate. Cost at list prices: $0.0015 for 3-small and $0.0099 for 3-large.
  - Vector sizes are 1536 and 3072. In all 8 indexes, every chunk's own vector returns that chunk's text first.
  - The first run made 20 API calls; a second run made none.
- **Decision**: Keep.
- **Next step**: Step 5, synthetic questions.

### Iteration 6: Write and check synthetic questions
- **Date**: 2026-12-31
- **Change**: Generated questions separately for each config (`python -m src.pipeline qa`). `gpt-oss-120b` writes; code checks and Claude Haiku 5.5 filter.
- **Hypothesis**: None to test; this prepares the evaluation.
- **Result**: 220 questions, 55 per config, all with valid chunk IDs. 60 positions were tried; 5 were dropped because at least one config could not fill them.

  | Config | Questions | Factual | Conceptual | Comparative | Drafts rejected |
  |---|---:|---:|---:|---:|---:|
  | fixed_256 | 55 | 44 | 7 | 4 | 86 |
  | fixed_512 | 55 | 43 | 8 | 4 | 109 |
  | sentence_5 | 55 | 42 | 9 | 4 | 169 |
  | semantic_300 | 55 | 45 | 6 | 4 | 69 |

  Cost: $0.243 for the first full run and $0.053 for the second, plus small trials. A rerun from the cache made no API calls and gave identical files.
- **Decision**: Keep. All filtering was finished before any retrieval was built.
- **Next step**: Step 6, retrieval.

**What the checks caught**
- A schema bug: text fields used the regex pattern `\S`, which the provider applied to the whole reply, so every answer was one character long. A small trial found it before the full run. Blank text is now checked in code.
- Claude read all 212 questions from the first run. Several pointed at their source ("mentioned", "listed") or had messy answers, so the code checks were tightened and those positions regenerated.
- sentence_5 had the most rejections, mostly because the evidence also appeared in another chunk: with 1 of 5 units shared on each side, much of its text is in two chunks.

**Limits**
- The mix is mostly factual. About a third of the positions asked for conceptual questions and a sixth for comparative ones, but the writer often fell back to factual.
- Removing questions with two right answers is fair, but it also removes some of the hardest cases, so scores may be a little optimistic.
- Some weak questions remain, such as "What key factor should be closely monitored when handling food?".
- The author reviewed 20 questions on 2026-12-31, 5 per config, and rejected 2. Both stay in the set, because two isolated problems do not justify regenerating it:
  - sentence_5, page 32: "How does checking the internal temperature differ from just relying on cooking times...?" The answer does not really compare the two.
  - semantic_300, page 56: "What is the minimum internal temperature that cooked food must reach...?" Too general: the book gives lower temperatures for some foods, such as 70°C for ground meat and 63°C for eggs.
- 2 of 20 suggests roughly 10% of the set may be weak, but a sample this small is only a rough guide.

### Iteration 7: Compare BM25, vector and hybrid retrieval
- **Date**: 2026-12-31
- **Change**: Added the three retrieval methods and ran all 220 questions through them (`python -m src.pipeline retrieve`). Hybrid rescales both scores to 0-1 for each question, then uses 70% vector and 30% BM25.
- **Hypothesis**: Hybrid beats either method alone, because they fail on different questions.
- **Result**: Supported overall.

  | Method | Embedding | Recall@5 | MRR@10 |
  |---|---|---:|---:|
  | BM25 | none | 0.895 | 0.795 |
  | Vector | 3-small | 0.914 | 0.802 |
  | Vector | 3-large | 0.914 | 0.800 |
  | Hybrid | 3-small | 0.973 | 0.861 |
  | Hybrid | 3-large | 0.973 | 0.878 |

  MRR@10 by chunking config, 55 questions each:

  | Config | BM25 | Vector small | Vector large | Hybrid small | Hybrid large |
  |---|---:|---:|---:|---:|---:|
  | fixed_256 | 0.786 | 0.891 | 0.924 | 0.881 | 0.912 |
  | fixed_512 | 0.856 | 0.782 | 0.751 | 0.879 | 0.858 |
  | sentence_5 | 0.745 | 0.812 | 0.820 | 0.886 | 0.901 |
  | semantic_300 | 0.792 | 0.721 | 0.704 | 0.800 | 0.839 |

  Estimated cost: $0.0006 for 215 distinct questions.
- **Decision**: Keep all three for the grid.
- **Next step**: Step 7, all metrics and the full grid search.

**What the comparison shows**
- With 3-large, hybrid MRR is 0.078 above vector (95% bootstrap interval 0.043 to 0.114) and 0.083 above BM25 (0.045 to 0.121). The questions come from the same places in the book for every config, so they are not fully independent and the real intervals are somewhat wider.
- Vector and BM25 are tied overall, and so are the two embedding models with hybrid.
- Hybrid is not best everywhere: on fixed_256, vector alone scores slightly higher with both models, well within what chance could explain.
- BM25 and vector miss different questions. With 3-large, the right chunk is outside the top 5 for 23 questions with BM25, 19 with vector, 5 with both, and 6 with hybrid.
- Rescaling matters. In a one-off test with 3-large, adding the raw scores 70/30 gave MRR 0.810 instead of 0.878, and the same first result as BM25 for 213 of 220 questions (166 with rescaling), because BM25 scores are much larger.
- The spec's reference shows hybrid MRR of 0-6%, which it describes as a sign of broken score rescaling. That does not happen here: hybrid gives the same ranking as vector at alpha 1 and as BM25 at alpha 0, for all 440 question and model pairs.

**Limits**
- Synthetic questions often reuse the book's words, which favors BM25.
- The BM25 tokenizer is deliberately simple: no stemming and no stop word list. It was fixed before seeing any score.
- Alpha 0.7 comes from the plan and was not tuned. Step 8 compares other values.

### Iteration 8: Run the full grid search
- **Date**: 2026-12-31
- **Change**: Ran all 24 combinations of chunking, embedding and retrieval on the 220 questions with every metric (`python -m src.pipeline grid`).
- **Hypothesis**: Hybrid takes the top places, following Iteration 7.
- **Result**: Partly supported. 24 of 24 completed. Vector search on fixed_256 with 3-large has the highest MRR (0.924), but its lead over 9 other rows could be chance, and 6 of those rows are hybrid.

  | Experiment | Recall@5 | Precision@5 | MRR | MAP | NDCG@5 | Time |
  |---|---:|---:|---:|---:|---:|---:|
  | 3-large_fixed_256_vector | 0.964 | 0.193 | 0.924 | 0.924 | 0.932 | 585 ms |
  | 3-large_fixed_256_hybrid | 0.964 | 0.193 | 0.912 | 0.912 | 0.924 | 586 ms |
  | 3-large_sentence_5_hybrid | 1.000 | 0.200 | 0.901 | 0.901 | 0.926 | 586 ms |
  | 3-small_fixed_256_vector | 0.964 | 0.193 | 0.891 | 0.891 | 0.910 | 722 ms |
  | 3-small_sentence_5_hybrid | 1.000 | 0.200 | 0.886 | 0.886 | 0.915 | 722 ms |
  | 3-small_fixed_256_hybrid | 0.964 | 0.193 | 0.881 | 0.881 | 0.900 | 723 ms |
  | 3-small_fixed_512_hybrid | 0.982 | 0.196 | 0.879 | 0.879 | 0.905 | 722 ms |
  | 3-large_fixed_512_hybrid | 0.982 | 0.196 | 0.858 | 0.858 | 0.888 | 586 ms |
  | 3-small_fixed_512_bm25 | 0.927 | 0.185 | 0.856 | 0.856 | 0.870 | 1 ms |
  | 3-large_fixed_512_bm25 | 0.927 | 0.185 | 0.856 | 0.856 | 0.870 | 1 ms |
  | 3-large_semantic_300_hybrid | 0.945 | 0.189 | 0.839 | 0.839 | 0.861 | 585 ms |
  | 3-large_sentence_5_vector | 0.909 | 0.182 | 0.820 | 0.820 | 0.836 | 585 ms |
  | 3-small_sentence_5_vector | 0.927 | 0.185 | 0.812 | 0.812 | 0.837 | 722 ms |
  | 3-small_semantic_300_hybrid | 0.945 | 0.189 | 0.800 | 0.800 | 0.835 | 722 ms |
  | 3-small_semantic_300_bm25 | 0.909 | 0.182 | 0.792 | 0.792 | 0.822 | 1 ms |
  | 3-large_semantic_300_bm25 | 0.909 | 0.182 | 0.792 | 0.792 | 0.822 | 1 ms |
  | 3-small_fixed_256_bm25 | 0.855 | 0.171 | 0.786 | 0.786 | 0.796 | 1 ms |
  | 3-large_fixed_256_bm25 | 0.855 | 0.171 | 0.786 | 0.786 | 0.796 | 1 ms |
  | 3-small_fixed_512_vector | 0.909 | 0.182 | 0.782 | 0.782 | 0.808 | 722 ms |
  | 3-large_fixed_512_vector | 0.945 | 0.189 | 0.751 | 0.751 | 0.796 | 585 ms |
  | 3-large_sentence_5_bm25 | 0.891 | 0.178 | 0.745 | 0.745 | 0.775 | 1 ms |
  | 3-small_sentence_5_bm25 | 0.891 | 0.178 | 0.745 | 0.745 | 0.775 | 1 ms |
  | 3-small_semantic_300_vector | 0.855 | 0.171 | 0.721 | 0.721 | 0.749 | 722 ms |
  | 3-large_semantic_300_vector | 0.836 | 0.167 | 0.704 | 0.704 | 0.728 | 585 ms |

  Estimated cost: $0.00005 for 42 timing calls. A second run made no calls and gave an identical file.
- **Decision**: Keep fixed_256 with 3-large and vector search as the best score, and treat it as tied with the setups listed in `output/best_config.json`.
- **Next step**: Step 7a, a second score that accepts every right chunk.

**What the grid shows**
- Against the targets (MRR 0.85, Recall@5 0.90, MAP 0.80, NDCG@5 0.85), 10 rows meet all four. BM25 ignores embeddings, so its rows repeat: 24 rows are 20 different setups, and 9 different setups meet every target.
- Hybrid is the most consistent. It has the best average MRR in three of the four chunking configs and is a close second in fixed_256.
- sentence_5 with hybrid is the only setup that puts the right chunk in the top 5 for every question, with both models.
- semantic_300 has the lowest best score, although it has the fewest chunks (113) and so the easiest search.
- Almost all the response time is the call that embeds the question: 0.58 s on average for 3-large and 0.72 s for 3-small, over 20 calls each. The 3-small average includes one 2.4 s call; the medians are 0.57 s and 0.62 s. Searching takes about 1 ms. These times depend on the network and provider.

**Limits**
- 55 questions per config cannot separate the top setups. One question moves Recall@5 by 1.8 points.
- Picking the best of 24 on the same questions makes the winner's score slightly optimistic.
- In a one-off check, resampling the questions 10,000 times put the best setup first 52% of the time among the 20 different setups.
- The score measures finding the chunk, not the quality of its text. fixed_256 scores highest here but cuts 7 of the 25 facts (Iteration 4), and a fact cut in half probably rarely becomes a question (not measured).
- Each config has its own questions, so comparisons between configs are approximate. The ties are estimated by resampling places in the book, which all configs share.
- MAP equals MRR, and Precision@5 cannot pass 0.200, because each question has one right chunk.

### Iteration 9: Accept every chunk with the right answer
- **Date**: 2026-12-31
- **Change**: Claude Haiku 5.5 judged every chunk that any experiment put in its top 10: 4,233 question and chunk pairs, shuffled and without their origin (`python -m src.pipeline pool`). The 24 experiments were then scored again, accepting every right chunk.
- **Hypothesis**: Accepting only one right chunk understates the configs with overlap, and could change the best setup.
- **Result**: The first part is supported, the second is not. 33 right chunks were added, for 22 of the 220 questions. The best setup stays the same.

  | Config | Chunks added | Questions with several right chunks | Source chunk accepted |
  |---|---:|---:|---:|
  | fixed_256 | 9 | 6/55 | 53/55 |
  | fixed_512 | 10 | 7/55 | 53/55 |
  | sentence_5 | 13 | 8/55 | 52/55 |
  | semantic_300 | 1 | 1/55 | 54/55 |

  | Setup | MRR, one right chunk | MRR, every right chunk | Place |
  |---|---:|---:|---|
  | fixed_256, 3-large, vector | 0.924 | 0.924 | 1 to 1 |
  | sentence_5, 3-large, hybrid | 0.901 | 0.913 | 3 to 2 |
  | fixed_256, 3-large, hybrid | 0.912 | 0.912 | 2 to 3 |
  | sentence_5, 3-small, hybrid | 0.886 | 0.908 | 5 to 4 |
  | fixed_512, 3-small, hybrid | 0.879 | 0.898 | 7 to 5 |

  Hit@5 (at least one right chunk in the top 5) changed for only one of the 24 rows. Cost: $0.345 for the full run and $0.034 for a discarded first trial. A second run made no calls and gave identical files.
- **Decision**: Keep the one-chunk score as the main one, as in the spec, and report this one beside it.
- **Next step**: Step 8, reranking and the hybrid weight.

**What the second score shows**
- The top of the table is even closer. In a one-off check, the best setup came first in 37% of 10,000 resamples, down from 52%.
- The gains went to fixed_512 and sentence_5, by up to 0.045 MRR. No fixed_256 or semantic_300 score changed: where they had added chunks, the source chunk already ranked first or the new one was no higher.
- The one-chunk rule was not hiding a different winner. The question checks in Step 5 had already removed most questions with two right answers.

**What the checks caught**
- In a first trial, the judge accepted chunks with the right number for the wrong situation, such as a beef stew recipe for a general reheating question. It now decides separately whether the situation matches and whether the answer is complete, and both are required. The second trial had 12 new questions besides the first 20.
- The judge accepted the hidden source chunk for 212 of 220 questions (96%). In 2 of the 8 misses it said yes, but its quote was not one exact piece of the chunk. Several others are chunks that do not stand on their own, such as table rows cut off from their heading or a list that never says what it lists. They still count as right.

**Limits**
- The author reviewed 20 of the 33 additions on 2026-12-31 and rejected 5, agreeing with the 5 that Claude had flagged as doubtful, so the review was not independent. For example, a chunk about receiving meat was accepted for a question about produce.
- The 5 rejected additions stay in the scores, because removing them does not change the MRR of the top 7 setups. Removing all 20 keeps the same best setup.
- Only chunks in some experiment's top 10 were judged. That covers every score reported here, but not every right chunk in the book.
- The judge and the author of this code are both Claude models.

### Iteration 10: Harder questions
- **Date**: 2026-12-31
- **Change**: Wrote a second question set from the whole document (`python -m src.pipeline hard`) and ran the top 3 setups of the grid and the best BM25 setup on it (`hard-search`). It has 50 questions: 15 whose answer is stated in several places, 16 that need several chunks, and 19 worded the way staff talk.
- **Hypothesis**: The main set is too easy to separate the best setups. Harder questions will lower the scores, most of all for BM25 on staff wording.
- **Result**: Scores drop a lot and BM25 falls behind, but the top 3 still cannot be separated.

  Questions fully answered, meaning that every fact of the answer is in the top 5:

  | Setup | All | 95% interval | Repeated | Several chunks | Staff wording | MRR |
  |---|---:|---:|---:|---:|---:|---:|
  | sentence_5, 3-large, hybrid | 0.74 | 0.62-0.86 | 14/15 | 7/16 | 16/19 | 0.70 |
  | fixed_256, 3-large, vector | 0.68 | 0.54-0.80 | 14/15 | 6/16 | 14/19 | 0.71 |
  | fixed_256, 3-large, hybrid | 0.62 | 0.48-0.76 | 14/15 | 3/16 | 14/19 | 0.70 |
  | fixed_512, BM25 | 0.52 | 0.38-0.66 | 11/15 | 5/16 | 10/19 | 0.48 |

- **Decision**: Keep the winner of the main grid. Use both sets in Step 8.
- **Next step**: Step 8, reranking and the hybrid weight.

**What it shows**
- Questions that need several chunks are the weak point: the best setup fully answers 7 of 16. Most failures find one fact and miss another.
- BM25 is the weakest on staff wording. Over all questions, only the gap to sentence_5 hybrid is clear: 13 questions answered only by sentence_5 hybrid against 2 only by BM25 (sign test, p = 0.007, not corrected for comparing several pairs).
- sentence_5 returns more text: about 648 tokens in its top 5, against 286 for fixed_256 vector. With 10 chunks, a similar amount of text, fixed_256 vector fully answers 38 of 50, against 37 for the top 5 of sentence_5 hybrid. So its lead may come from the amount of text.
- Going from the top 5 to the top 20 raises the fully answered questions from 37 to 43 for sentence_5 hybrid, from 34 to 40 for fixed_256 vector and from 31 to 41 for fixed_256 hybrid. That is the most a perfect reranker of 20 results could gain.

**What it took to write the questions**
- gpt-oss-120b, the Step 5 writer, was not good enough: in two trials 12 of 27 drafts passed, and many were long exam questions. GPT-6.2 Sol replaced it.
- 61 of 127 drafts passed the checks in the full run. Repeated answers were the hardest kind: 18 of 62, so that kind never reached 20.
- The author rejected 8 of the 58 questions, the same 8 that Claude had suggested, so the review was not independent. The reasons are in `data/hard_review.json`.
- Cost: about $1.29, of which $0.96 was the full run. The search cost $0.0001.

**Limits**
- With 15 to 19 questions of each kind, one question moves a score by 5 to 7 points.
- A chunk counts as right only if it contains one of the quotes the judge found. Some misses may be right answers in other words: for "do we only check the food is safe right before it goes out", sentence_5 hybrid returned a passage that says to follow safety steps throughout preparation.
- The top 3 were chosen on the main set, so another setup could be better on these questions.

### Iteration 11: Hybrid weight
- **Date**: 2027-01-02
- **Change**: Tried four weights for vector search in hybrid (`python -m src.pipeline alpha`). The best weight is picked on the main questions, averaged over the eight hybrid setups, and then checked on the hard questions.
- **Hypothesis**: The 0.7 used in the grid was a guess, so another weight may be better.
- **Result**: Not supported. 0.7 has the best average, and 0.5 is almost the same.

  | Weight of vector search | 0.3 | 0.5 | 0.7 | 0.9 |
  |---|---:|---:|---:|---:|
  | Main questions, MRR | 0.843 | 0.867 | 0.870 | 0.839 |
  | Hard questions, fully answered | 0.598 | 0.660 | 0.682 | 0.700 |

- **Decision**: Keep 0.7. No grid result changes.
- **Next step**: Reranking.

**Notes**
- The best weight depends on the chunks: on the main questions it is 0.9 for both fixed_256 setups, 0.7 for sentence_5, 0.5 for semantic_300, and 0.5 or 0.3 for fixed_512.
- fixed_256 with 3-large and 0.9 reaches an MRR of 0.925, the same as vector search alone (0.924).
- On the hard questions 0.9 has the highest average. That is not a reason to switch: the weight was to be picked on the main set, and choosing it on the hard set would use up the check.

### Iteration 12: Reranking
- **Date**: 2027-01-02
- **Change**: Cohere Rerank 5 Pro reordered the top 20 of the grid's best 3 setups and of the best BM25 setup (`rerank`). The plan named Rerank v3.5; 5 Pro is newer and costs about 20 times less for chunks this short.
- **Hypothesis**: Reranking raises the scores, and helps most on the hard questions, where facts often sit just below the top 5.
- **Result**: Every setup scores higher on both sets. BM25 gains the most.

  | Setup | Main MRR | 95% of the change | Hard, fully answered | 95% of the change |
  |---|---:|---:|---:|---:|
  | fixed_256, 3-large, vector | 0.924 to 0.979 | +0.02 to +0.10 | 34 to 37 of 50 | -0.06 to +0.18 |
  | fixed_256, 3-large, hybrid | 0.912 to 0.979 | +0.02 to +0.12 | 31 to 38 of 50 | +0.02 to +0.26 |
  | sentence_5, 3-large, hybrid | 0.901 to 0.924 | -0.03 to +0.08 | 37 to 41 of 50 | -0.02 to +0.18 |
  | fixed_512, BM25 | 0.856 to 0.964 | +0.05 to +0.18 | 26 to 36 of 50 | +0.10 to +0.32 |

  For the grid winner, Recall@5 goes from 0.964 to 1.000, MAP from 0.924 to 0.979 and NDCG@5 from 0.932 to 0.984. Cost of the run: $0.043. A second run made no calls.
- **Decision**: Add reranking to the grid winner. The grid result itself does not change.
- **Next step**: Step 9, charts and write-up.

**What it shows**
- After reranking, the first search matters less. The two fixed_256 setups get identical main scores, and BM25 with reranking cannot be told apart from any of the other three on either set.
- BM25 with reranking needs no embeddings. Reranking takes about 590 ms, and embedding a question with 3-large takes about 580 ms, so it answers about as fast as vector search alone. Vector search with reranking takes both, about 1.1 s. These times include the network.
- Reranking costs $0.07 to $0.14 per 1,000 questions.
- A reranker cannot add what the search missed. BM25 had every needed fact in its top 20 for 36 hard questions, and answers exactly 36 after reranking.
- Questions that need several chunks stay hard: 5 of 16 for both fixed_256 setups, 6 for BM25 and 10 for sentence_5. The reranker scores each chunk alone, so nothing rewards covering both facts. For fixed_256 vector, 3 of these questions got worse.

**Limits**
- The main set accepts one right chunk. 4 sentence_5 questions got worse there; for at least one of them, about when to wash hands, the chunk now ranked first also gives a good answer. Chunks ranked 11 to 20 were never judged in Iteration 9, so this was not corrected.
- sentence_5 still returns more text in its top 5: about 728 tokens, against 281 for fixed_256 vector.
- Only one reranker was tried.

### Iteration 13: Compare with the reference findings
- **Date**: 2027-01-02
- **Change**: Checked the spec's five reference findings against the grid, with 95% intervals (`python -m scripts.reference_check`), and drew the six charts (`charts`).
- **Hypothesis**: None to test. Differences would point to a bug or to a real difference.
- **Result**: One finding matches, two match in part and two do not.

  | Reference finding | Here | MRR |
  |---|---|---|
  | Smaller chunks win | Partly | Vector: 0.908 against 0.767. Hybrid: 0.897 against 0.869, could be chance. BM25: 0.786 against 0.856, could be chance |
  | 3-small beats 3-large | No | Vector: 0.802 against 0.800, a tie |
  | Vector far ahead of BM25 | Partly | fixed_256: 0.908 against 0.786. All configs: 0.801 against 0.795, a tie |
  | Hybrid underperforms | No | 0.870 against 0.801 for vector, +0.037 to +0.101 |
  | Perfect recall is possible | Yes | Recall@5 of 1.000 for sentence_5 hybrid |

- **Decision**: Keep the results. The hybrid difference is explained by the rescaling problem that the spec describes, which Iteration 7 ruled out here. The others are most likely the different document and questions, which was not tested.
- **Next step**: None planned. Open ideas are fewer misses on questions that need several chunks, a second document, and pdfplumber against pypdf on retrieval (Iteration 3).
