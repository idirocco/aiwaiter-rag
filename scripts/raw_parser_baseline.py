"""Fact-check pdfplumber's default output, without our clean-up. Run: python -m scripts.raw_parser_baseline"""

import pdfplumber

from src.config import PAGE_RANGE
from src.parser_facts import CHECKS, check_fact, load_facts
from src.parsers import BLOCK_SEPARATOR, PageSpan, ParsedDocument
from src.startup_checks import find_pdf


def main():
    path = find_pdf()
    facts = load_facts(path.name, PAGE_RANGE)
    if not facts:
        raise SystemExit("data/parser_facts.json has no facts for these pages of this PDF.")
    text, spans = "", []
    with pdfplumber.open(path) as pdf:
        for number in sorted({fact.page for fact in facts}):
            page_text = pdf.pages[number - 1].extract_text()
            spans.append(PageSpan(number, len(text), len(text) + len(page_text)))
            text += page_text + BLOCK_SEPARATOR
    document = ParsedDocument(path.name, "pdfplumber", text, tuple(spans), ())
    results = [check_fact(fact, document) for fact in facts]
    for check in CHECKS:
        print(f"{check}: {sum(result[check] for result in results)}/{len(facts)}")


if __name__ == "__main__":
    main()
