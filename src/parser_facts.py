"""Score parsers on facts that Claude read from images of the PDF pages, not from any parser's output."""

import re
from pathlib import Path

from src.config import DATA_DIR
from src.parsers import BLOCK_SEPARATOR, ParsedDocument
from src.schemas import ParserFact, ParserFacts

FACTS_PATH = DATA_DIR / "parser_facts.json"
CHECKS = ("readable", "paired", "separate")


def load_facts(pdf_name: str, page_range: tuple[int, int] | None, path: Path = FACTS_PATH) -> list[ParserFact]:
    """Return the facts on the indexed pages, or none if the file describes another PDF."""
    if not path.is_file():
        return []
    facts = ParserFacts.model_validate_json(path.read_text(encoding="utf-8"))
    if facts.pdf != pdf_name:
        return []
    first, last = page_range or (1, float("inf"))
    return [fact for fact in facts.facts if first <= fact.page <= last]


def _pattern(part):
    # Whole words only, so "Cooked rice" is not found inside "Uncooked rice", nor "4°" inside "54°".
    return re.compile(rf"(?<!\w){re.escape(part)}(?!\w)")


def is_paired(fact, text):
    """Whether the parts appear in order, with no rival text between them."""
    first, *rest = map(_pattern, fact.parts)
    for start in first.finditer(text):
        end = start.end()
        for pattern in rest:
            match = pattern.search(text, end)
            if not match:
                break
            end = match.end()
        else:
            if not any(rival in text[start.start():end] for rival in fact.rivals):
                return True
    return False


def check_fact(fact: ParserFact, document: ParsedDocument) -> dict[str, bool]:
    """readable: every part is intact. paired: also in order. separate: also in a block free of rivals."""
    page = document.page_text(fact.page)
    text = " ".join(page.split())
    readable = all(_pattern(part).search(text) for part in fact.parts)
    paired = readable and is_paired(fact, text)
    separate = paired and any(
        is_paired(fact, block) and not any(rival in block for rival in fact.rivals)
        for block in page.split(BLOCK_SEPARATOR)
    )
    return dict(zip(CHECKS, (readable, paired, separate)))
