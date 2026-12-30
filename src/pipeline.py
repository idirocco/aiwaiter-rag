"""Entry point: python -m src.pipeline <step>"""

import argparse

from src.startup_checks import find_pdf, run_startup_checks


def _check():
    print("Setup OK: packages, NLTK data, PDF and API key found. The key itself was not tested.")
    print(f"PDF to process: {find_pdf().name}")


def _parse():
    from src.parser_comparison import compare_parsers

    try:
        compare_parsers(find_pdf())
    except ValueError as error:
        raise SystemExit(f"Could not parse the PDF: {error}")


# name: (help text, needs API key, function). Later steps are added here as they are built.
STEPS = {
    "check": ("verify packages, NLTK data, PDF and API key (makes no API calls)", True, _check),
    "parse": ("compare the three PDF parsers and save their text", False, _parse),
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
