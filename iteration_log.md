# Iteration log

Measured results only. MRR and Recall@K start once retrieval is built (Steps 6-7).

| Iteration | Change | Before | After | Decision |
|---:|---|---|---|---|
| 1 | Main PDF: menu to food safety textbook | ~35,300 characters | 75,696 characters after parsing | Keep |
| 2 | Rebuild paragraphs and tables from word positions | 11/25 facts paired, 0/25 separate | 25/25 and 25/25 | Keep |
| 3 | Compare the three parsers on the same facts | N/A | pdfplumber 25/25, PyMuPDF 25/25, pypdf 8/25 separate | Keep pdfplumber |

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
- Claude wrote the facts from page images; a person has not checked them yet.
- One book and 25 facts, chosen after tuning the parser on some of the same pages, so the scores are probably generous. Adding facts from other pages would be fairer.
- pdfplumber and PyMuPDF share the same clean-up code, so matching results do not show the libraries are equal in general.
- It measures text quality, not retrieval quality.
- Known defects it does not cover: table rows split across pages 62-63 and 64-65, and a few sentences interrupted by figures or footnotes.
