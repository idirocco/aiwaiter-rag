"""Entry point: python -m src.pipeline <step>"""

import argparse

from src.startup_checks import find_pdf, run_startup_checks


def _check():
    print("Setup OK: packages, NLTK data, PDF and API key found. The key itself was not tested.")
    print(f"PDF to process: {find_pdf().name}")


def _run_on_pdf(run):
    try:
        run(find_pdf())
    except ValueError as error:
        raise SystemExit(f"Could not process the PDF: {error}")


def _parse():
    from src.parser_comparison import compare_parsers

    _run_on_pdf(compare_parsers)


def _chunk():
    from src.chunk_report import report_chunks

    _run_on_pdf(report_chunks)


def _embed():
    from src.embedding_report import embed_chunks

    _run_on_pdf(embed_chunks)


def _qa():
    from src.qa_report import generate_and_report

    _run_on_pdf(generate_and_report)


def _retrieve():
    from src.retrieval_report import compare_retrievers

    try:
        compare_retrievers()
    except ValueError as error:
        raise SystemExit(f"Could not compare the retrieval methods: {error}")


def _grid():
    from src.grid_search import run_grid

    try:
        run_grid()
    except ValueError as error:
        raise SystemExit(f"Grid search problem: {error}")


def _pool():
    from src.pooled_judging import run_pool

    try:
        run_pool()
    except ValueError as error:
        raise SystemExit(f"Pooled judging problem: {error}")


def _hard():
    from src.hard_questions import write_hard_set

    _run_on_pdf(write_hard_set)


def _hard_search():
    from src.hard_search import search_hard_set

    _run_on_pdf(search_hard_set)


def _alpha():
    from src.alpha_sweep import sweep_alpha

    _run_on_pdf(sweep_alpha)


def _rerank():
    from src.rerank_comparison import compare_reranking

    _run_on_pdf(compare_reranking)


def _charts():
    from src.visualization import draw_charts

    try:
        draw_charts()
    except ValueError as error:
        raise SystemExit(f"Could not draw the charts: {error}")


def _all():
    """Run every step in order. A step that fails stops the run."""
    for name, (_, _, run) in STEPS.items():
        if name != "all":
            print(f"\n=== {name} ===", flush=True)
            run()


# name: (help text, needs API key, function). Later steps are added here as they are built.
STEPS = {
    "check": ("verify packages, NLTK data, PDF and API key (makes no API calls)", True, _check),
    "parse": ("compare the three PDF parsers and save their text", False, _parse),
    "chunk": ("split the text four ways and save the chunks", False, _chunk),
    "embed": ("embed the chunks with both models and build the FAISS indexes (paid API calls)", True, _embed),
    "qa": ("write and check synthetic questions for each config (paid API calls)", True, _qa),
    "retrieve": ("compare BM25, vector and hybrid search on the questions (paid API calls)", True, _retrieve),
    "grid": ("run all 24 combinations and save the best one (paid API calls)", True, _grid),
    "pool": ("find every chunk that answers each question and score again (paid API calls)", True, _pool),
    "hard": ("write and check a harder question set from the whole document (paid API calls)", True, _hard),
    "hard-search": ("run the best setups on the harder questions (paid API calls)", True, _hard_search),
    "alpha": ("compare weights of vector and keyword search in hybrid (embeds only new questions)", True, _alpha),
    "rerank": ("rerank the results of the best setups and compare (paid API calls)", True, _rerank),
    "charts": ("draw the six charts of the grid results", False, _charts),
    "all": ("run every step in order (paid API calls for anything not cached)", True, _all),
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.pipeline", description="RAG pipeline for PDF documents")
    commands = parser.add_subparsers(dest="step", required=True, metavar="step")
    for name, (help_text, _, _) in STEPS.items():
        commands.add_parser(name, help=help_text)
    _, needs_api_key, run = STEPS[parser.parse_args(argv).step]
    run_startup_checks(needs_api_key)
    run()


if __name__ == "__main__":
    main()
