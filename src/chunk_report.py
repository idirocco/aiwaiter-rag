"""The `chunk` step: build every chunking config, save the chunks and check their boundaries."""

from statistics import mean

from rich.console import Console
from rich.table import Table
from rich.text import Text

from src import config
from src.chunkers import chunk_document, count_tokens, split_units
from src.parser_facts import is_paired, load_facts
from src.parsers import parse

SMALL_CORPUS = 100  # the spec asks for an explanation below this many chunks


def boundary_quality(document, chunks):
    """Return the share of chunks that both start and end at a sentence, list item or table row edge."""
    units = split_units(document.text)
    starts, ends = {unit.start for unit in units}, {unit.end for unit in units}
    return mean(chunk.start_char in starts and chunk.end_char in ends for chunk in chunks)


def facts_kept_whole(document, chunks, facts):
    """Count the facts that fit in a single chunk, so one search result could answer them."""
    pages = {page.page_number: page for page in document.pages}
    count = 0
    for fact in facts:
        page = pages.get(fact.page)
        count += page is not None and any(
            chunk.start_char < page.end_char and chunk.end_char > page.start_char
            and is_paired(fact, " ".join(chunk.text.split()))
            for chunk in chunks
        )
    return count


def uncovered_text(document, chunks):
    """Return any text that no chunk contains. It should always be empty."""
    missing, position = "", 0
    for chunk in chunks:
        missing += document.text[position:chunk.start_char]
        position = max(position, chunk.end_char)
    return (missing + document.text[position:]).strip()


def _save(name, chunks):
    folder = config.OUTPUT_DIR / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.jsonl").write_text("".join(f"{chunk.model_dump_json()}\n" for chunk in chunks), encoding="utf-8")


def report_chunks(pdf_path, console=None):
    console = console or Console()
    document = parse(pdf_path)
    facts = load_facts(pdf_path.name, config.PAGE_RANGE)
    summary = Table(title=f"Chunking {pdf_path.name}: {len(document.text):,} characters, {len(document.pages)} pages")
    columns = ("Config", "Chunks", "Avg length", "Min-max", "Max tokens", "Clean boundaries", "Facts whole")
    for column in columns:
        summary.add_column(column)
    samples = Table(title="Three neighboring chunks from the middle of each config", show_lines=True)
    for column in ("Config", "Page", "Text"):
        samples.add_column(column)

    notes = []
    for name, chunking in config.CHUNKING_CONFIGS.items():
        chunks = chunk_document(document, chunking)
        missing = uncovered_text(document, chunks)
        if missing:
            raise ValueError(f"{name} lost text: {missing[:80]!r}")
        _save(name, chunks)
        lengths = [len(chunk.text) for chunk in chunks]
        summary.add_row(
            name, str(len(chunks)), f"{mean(lengths):.0f} chars", f"{min(lengths)}-{max(lengths)}",
            str(max(count_tokens(chunk.text) for chunk in chunks)), f"{boundary_quality(document, chunks):.0%}",
            f"{facts_kept_whole(document, chunks, facts)}/{len(facts)}" if facts else "n/a",
        )
        if len(chunks) < SMALL_CORPUS:
            notes.append(f"{name} has under {SMALL_CORPUS} chunks because the document is short; no text was lost.")
        if len(chunks) < config.QA_PER_CONFIG:
            notes.append(f"{name} has too few chunks for {config.QA_PER_CONFIG} questions: lower QA_PER_CONFIG.")
        middle = len(chunks) // 2
        for chunk in chunks[max(middle - 1, 0):middle + 2]:
            samples.add_row(name, str(chunk.page_number), Text(chunk.text))
    console.print(summary)
    console.print("Clean boundaries: starts and ends at the edge of a sentence, list item or table row.")
    console.print("Facts whole: facts from data/parser_facts.json that fit inside a single chunk.")
    console.print("Every config covers all of the text.")
    for note in notes:
        console.print(note)
    console.print(samples)
    console.print(f"All chunks: {config.OUTPUT_DIR / 'chunks'}")
