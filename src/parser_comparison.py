"""The `parse` step: run every parser on the PDF and show the results side by side."""

import time

from rich.console import Console
from rich.table import Table
from rich.text import Text

from src import config
from src.parser_facts import CHECKS, check_fact, load_facts
from src.parsers import CELL_SEPARATOR, READERS, odd_character_rate, parse

SAMPLE_CHARS = 700


def _sample_pages(document):
    """Pick a typical page and the page with the most table cells."""
    by_length = sorted(document.pages, key=lambda page: page.end_char - page.start_char)
    typical = by_length[len(by_length) // 2].page_number
    cells = {page.page_number: document.page_text(page.page_number).count(CELL_SEPARATOR) for page in document.pages}
    most_cells = max(cells, key=cells.get)
    return sorted({typical, most_cells}) if cells[most_cells] else [typical]


def _save(document):
    folder = config.OUTPUT_DIR / "parsing"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{document.parser}.txt"
    path.write_text("\n\n".join(
        f"===== page {page.page_number} =====\n{document.page_text(page.page_number)}" for page in document.pages
    ), encoding="utf-8")


def _print_fact_check(documents, facts, console):
    table = Table(title=f"Fact check: {len(facts)} facts taken from images of the PDF pages")
    for name in ("Parser", *(check.capitalize() for check in CHECKS)):
        table.add_column(name)
    misses = []
    for name, document in documents.items():
        results = [check_fact(fact, document) for fact in facts]
        table.add_row(name, *(f"{sum(result[check] for result in results)}/{len(facts)}" for check in CHECKS))
        for fact, result in zip(facts, results):
            failed = next((check for check in CHECKS if not result[check]), None)
            if failed:
                misses.append(f"  {name}, page {fact.page}, not {failed}: {' > '.join(fact.parts)[:90]}")
    console.print(table)
    console.print("Readable: words intact. Paired: label and value in order, nothing from another row between them.")
    console.print("Separate: the block holding the fact has no text from other rows or sections.")
    if misses:
        console.print(Text("\n".join(["Misses:", *misses])))


def compare_parsers(pdf_path, console=None):
    console = console or Console()
    pages = "all" if config.PAGE_RANGE is None else "{}-{}".format(*config.PAGE_RANGE)
    summary = Table(title=f"{pdf_path.name} (pages: {pages})")
    for name in ("Parser", "Characters", "Words", "Pages used", "Near-empty pages skipped", "Odd characters", "Time"):
        summary.add_column(name)

    documents = {}
    for name in READERS:
        start = time.perf_counter()
        document = documents[name] = parse(pdf_path, name, config.PAGE_RANGE)
        elapsed = time.perf_counter() - start
        _save(document)
        summary.add_row(
            f"{name} (selected)" if name == config.PARSER else name,
            f"{len(document.text):,}", f"{len(document.text.split()):,}", str(len(document.pages)),
            ", ".join(map(str, document.skipped_pages)) or "none",
            f"{odd_character_rate(document.text):.2%}", f"{elapsed:.1f}s",
        )
    console.print(summary)

    facts = load_facts(pdf_path.name, config.PAGE_RANGE)
    if facts:
        _print_fact_check(documents, facts, console)
    else:
        console.print("Fact check skipped: data/parser_facts.json has no facts for these pages of this PDF.")

    for number in _sample_pages(documents[config.PARSER]):
        sample = Table(title=f"Page {number}, first {SAMPLE_CHARS} characters", show_lines=True)
        for name in documents:
            sample.add_column(name, ratio=1)
        # Text() stops Rich from reading square brackets in the PDF as markup.
        sample.add_row(*(Text(document.page_text(number)[:SAMPLE_CHARS]) for document in documents.values()))
        console.print(sample)
    console.print(f"Full text from each parser: {config.OUTPUT_DIR / 'parsing'}")
