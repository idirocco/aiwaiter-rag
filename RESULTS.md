# Results

24 combinations of chunking, embedding model and search, tested on one food safety textbook (69 pages, about 75,700 characters). Every number here was measured; the [iteration log](iteration_log.md) has the details and the limits of each step.

## Summary

- **Best setup of the grid:** 256-character chunks, `text-embedding-3-large`, vector search. It meets all four targets, but 9 other rows could be tied with it.
- **Reranking is the clearest improvement.** It lifts that setup's MRR from 0.924 to 0.979.
- **BM25 with reranking is a strong, simpler option.** It uses no embeddings, and with this much data it cannot be told apart from the other reranked setups.
- **Answers spread over several chunks are the weak spot.** On those questions, the best setup tested found every needed fact for 10 of 16.

| Metric | Target | Best of the grid | With reranking |
|---|---:|---:|---:|
| MRR | ≥ 0.85 | 0.924 | 0.979 |
| Recall@5 | ≥ 0.90 | 0.964 | 1.000 |
| MAP | ≥ 0.80 | 0.924 | 0.979 |
| NDCG@5 | ≥ 0.85 | 0.932 | 0.984 |

**Setup to use:** the best of the grid with reranking, at about 1.1 seconds per question. If a simpler system matters more, BM25 on 512-character chunks with reranking takes about 0.6 seconds and has no vector index to maintain.

## The grid

Each chunking config has its own 55 questions, and each question has one right chunk. The full table is in [Iteration 8](iteration_log.md#iteration-8-run-the-full-grid-search).

![Bar chart of MRR for the 24 experiments, from 0.92 to 0.70. Ten bars pass the 0.85 target.](visualizations/mrr_comparison.png)

![Grouped bars of MRR by chunking config and search method. Vector is highest for fixed_256. Hybrid is highest for the other three.](visualizations/retrieval_methods.png)

![Heatmap of average MRR. fixed_256 is highest at 0.852 and 0.874, and semantic_300 lowest at 0.771 and 0.779. The two embedding models are close in every row.](visualizations/chunking_heatmap.png)

![Scatter plot of time against MRR. Two setups are ringed: BM25 on fixed_512 at about 1 ms and 0.856, and vector search on fixed_256 with 3-large at 0.585 seconds and 0.924.](visualizations/time_vs_quality.png)

Embedding the question through the API takes nearly all of the time, so the times depend on the network. The gap between the two models comes from 20 calls each and may not be stable.

![Scatter plot of Recall@5 and Precision@5. All points follow one line, because Precision@5 is Recall@5 divided by 5. The top 5 setups are labeled.](visualizations/recall_vs_precision.png)

![Correlation matrix of the metrics. MRR, MAP and NDCG move almost together. Recall@10 follows them least, at 0.63 with MRR.](visualizations/metric_correlation.png)

## Harder questions and reranking

The hard set has 50 questions. Each counts as answered only if every fact it needs is in the top 5. The reranker is Cohere Rerank 5 Pro, reading the top 20.

| Setup | Main MRR | With reranking | Hard, answered | With reranking |
|---|---:|---:|---:|---:|
| fixed_256, 3-large, vector | 0.924 | 0.979 | 34/50 | 37/50 |
| fixed_256, 3-large, hybrid | 0.912 | 0.979 | 31/50 | 38/50 |
| sentence_5, 3-large, hybrid | 0.901 | 0.924 | 37/50 | 41/50 |
| fixed_512, BM25 | 0.856 | 0.964 | 26/50 | 36/50 |

- Three of the eight gains could be chance: fixed_256 vector on the hard set, and sentence_5 on both.
- sentence_5 returns more than twice as much text as fixed_256 in its top 5. With a similar amount of text and no reranking, fixed_256 vector answers 38 of 50, so the lead of sentence_5 is not a like-for-like win.

## Comparison with the reference findings

The spec, which is the original assignment for this project, lists five findings from its own reference implementation. This compares them with ours, using `python -m scripts.reference_check`. Changes are in MRR, with 95% intervals.

| Reference finding | Matches? | What we measured |
|---|---|---|
| Smaller chunks win | **Partly** | With vector search, yes: fixed_256 is 0.141 above fixed_512 (+0.051 to +0.235). With hybrid and BM25, the difference could be chance. |
| 3-small beats 3-large | **No** | A tie: with vector search the two average 0.802 and 0.800. |
| Vector search far ahead of BM25 | **Partly** | True on fixed_256 (0.908 against 0.786). Averaged over all configs it is a tie, 0.801 against 0.795, and on fixed_512 BM25 is ahead. |
| Hybrid underperforms | **No** | Hybrid is the best method on average: 0.069 above vector (+0.037 to +0.101) and 0.075 above BM25 (+0.032 to +0.120). |
| Perfect recall is possible | **Yes** | sentence_5 with hybrid reaches Recall@5 of 1.000 with both models. |

**Why hybrid differs.** The spec itself says a hybrid MRR near zero means broken score rescaling. Here, both scores are rescaled to 0-1 for each question before they are mixed. As a check, a weight of 1 gives the same ranking as vector search and a weight of 0 the same as BM25, for all 440 question and model pairs.

**Why the others may differ.** The document and the questions are different. Synthetic questions often reuse the book's words, which helps BM25. These are possible explanations, not something we tested.

## Self-evaluation

- **Does the best configuration reach MRR ≥ 0.85?** Yes, 0.924, with a 95% interval of 0.86 to 0.98.
- **At least 12 configurations in a systematic grid search?** Yes. 24 rows, of which 20 are different, because BM25 does not use embeddings.
- **Separate questions for each chunking config, with matching chunk IDs?** Yes, 55 for each config, 220 in total, and every ID is checked against the index.
- **Do the metrics follow the expected pattern?** Yes. Recall is high, Precision@5 cannot pass 0.200, and MAP equals MRR, all because each question has one right chunk.
- **Can we explain why one setup beats another?** In part. Hybrid helps because BM25 and vector search miss different questions: with 3-large they miss 23 and 19, but only 5 are the same. We did not test why small chunks suit vector search. One possible reason is that a short chunk covers fewer topics, so its embedding is more specific.
- **Does hybrid rescale and combine the scores correctly?** Yes, see the check above. Four weights were compared, and the 0.7 used in the grid has the best average.
- **Is reranking compared with and without?** Yes, for four setups on two question sets. It adds about 0.6 seconds per question and $0.07 to $0.14 per 1,000 questions.

## Limits

- One book, one language and questions written by AI models. Expect different numbers on other documents.
- About 10% of the main questions may be weak: the author rejected 2 of 20 in a sample.
- Configs have different questions and different numbers of chunks, so comparisons between chunking methods are approximate. Comparisons of models and search methods within a config are stronger.
- The winner was picked and scored on the same questions, which makes its score slightly optimistic.
- This measures whether the right text is found, not the quality of an answer written from it.

## Cost

About $2 in paid API calls for the results reported here and the trials that led to them:

| Step | Cost |
|---|---:|
| Embeddings | about $0.01 |
| Main questions | about $0.30 |
| Judging every right chunk | $0.38 |
| Hard questions | $1.29 |
| Reranking | $0.04 |

Every reply is cached. With the caches in place, `python -m src.pipeline all` repeats the whole project without any API call.
