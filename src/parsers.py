"""PDF text extraction: three libraries behind one parse() function.

pdfplumber and PyMuPDF supply positioned words and table cells, from which paragraphs, bullets and
table rows are rebuilt. pypdf supplies plain lines only and is the baseline.
Text is read top to bottom as a single column.
"""

import logging
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import NamedTuple

from src.config import MIN_PAGE_CHARS, PAGE_RANGE, PARSER

# pdfminer warns about harmless font and inline-image quirks on many PDFs.
logging.getLogger("pdfminer").setLevel(logging.CRITICAL)

BLOCK_SEPARATOR = "\n\n"
CELL_SEPARATOR = " | "
LIST_ITEM = re.compile(r"(?:[•◦▪●‣*–-]|\d{1,2}[.)]|[a-z][.)])\s")
ODD_CHARACTERS = re.compile(r"\(cid:\d+\)|[\ufffd\ue000-\uf8ff\x00-\x08\x0b-\x1f]")
CHARACTER_FIXES = str.maketrans({
    "\u00a0": " ", "\u00ad": None, "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
})


class Word(NamedTuple):
    x0: float
    top: float
    x1: float
    bottom: float
    text: str

    @property
    def middle(self):
        return (self.top + self.bottom) / 2


@dataclass
class Line:
    text: str
    # Position and height are None when the library gives no layout (pypdf).
    x0: float | None = None
    top: float | None = None
    height: float | None = None
    is_table_row: bool = False


@dataclass
class Block:
    """A paragraph, heading, list item or table row."""

    text: str
    is_table_row: bool = False


@dataclass(frozen=True)
class PageSpan:
    page_number: int  # position in the PDF, starting at 1
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ParsedDocument:
    source: str
    parser: str
    text: str
    pages: tuple[PageSpan, ...]
    skipped_pages: tuple[int, ...]  # near-empty pages, left out of the text

    def page_at(self, char: int) -> int:
        """Return the page number that contains a character position."""
        if not 0 <= char < len(self.text):
            raise IndexError(f"character {char} is outside the document (0-{len(self.text) - 1})")
        return self.pages[bisect_right([page.start_char for page in self.pages], char) - 1].page_number

    def page_text(self, page_number: int) -> str:
        for page in self.pages:
            if page.page_number == page_number:
                return self.text[page.start_char:page.end_char]
        return ""


# --- Reading each library ---

def _select_pages(page_count, page_range):
    if page_range is None:
        return range(1, page_count + 1)
    first, last = page_range
    if not 1 <= first <= last <= page_count:
        raise ValueError(f"PAGE_RANGE {first}-{last} is not valid: this PDF has pages 1-{page_count}.")
    return range(first, last + 1)


def _read_pdfplumber(path, page_range):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        pages = {}
        for number in _select_pages(len(pdf.pages), page_range):
            page = pdf.pages[number - 1]
            # dedupe_chars removes text drawn twice to fake bold.
            # The default fixed tolerance glues words together in tightly set text.
            words = [
                Word(w["x0"], w["top"], w["x1"], w["bottom"], w["text"])
                for w in page.dedupe_chars().extract_words(x_tolerance_ratio=0.15)
            ]
            pages[number] = _layout_lines(words, page.find_tables())
            page.close()  # frees the page's cached objects
        return pages


def _drop_double_drawn(words):
    """Keep one copy of words drawn twice in almost the same place to fake bold."""
    kept = {}
    for word in words:
        copies = kept.setdefault(word.text, [])
        if not any(abs(word.x0 - copy.x0) < 1 and abs(word.top - copy.top) < 1 for copy in copies):
            copies.append(word)
    return [word for copies in kept.values() for word in copies]


def _read_pymupdf(path, page_range):
    import pymupdf

    pymupdf.no_recommend_layout()  # silences an advert printed by find_tables
    with pymupdf.open(path) as pdf:
        pages = {}
        for number in _select_pages(len(pdf), page_range):
            page = pdf[number - 1]
            words = _drop_double_drawn([Word(*w[:5]) for w in page.get_text("words")])
            pages[number] = _layout_lines(words, page.find_tables().tables)
        return pages


def _read_pypdf(path, page_range):
    from pypdf import PdfReader

    pdf = PdfReader(path)
    return {
        number: [
            Line(" ".join(text.split()))
            for text in (pdf.pages[number - 1].extract_text() or "").splitlines() if text.strip()
        ]
        for number in _select_pages(len(pdf.pages), page_range)
    }


READERS = {"pdfplumber": _read_pdfplumber, "pypdf": _read_pypdf, "pymupdf": _read_pymupdf}


# --- Words to lines ---

def _group_lines(words):
    """Group words that share a baseline, left to right within each line."""
    lines = []
    for word in sorted(words, key=lambda w: w.middle):
        if lines and word.middle - lines[-1][0].middle < 0.5 * (word.bottom - word.top):
            lines[-1].append(word)
        else:
            lines.append([word])
    return [
        Line(
            text=" ".join(w.text for w in sorted(line, key=lambda w: w.x0)),
            x0=min(w.x0 for w in line),
            top=min(w.top for w in line),
            height=median(w.bottom - w.top for w in line),
        )
        for line in lines
    ]


def _layout_lines(words, tables):
    """Turn a page's words into lines, with each table row as a single line."""
    rows = []
    for table in tables:
        cells_by_row = [[cell for cell in row.cells if cell] for row in table.rows]
        if max(map(len, cells_by_row), default=0) < 2:
            continue  # a bordered box around normal text, not a table
        for cells in cells_by_row:
            texts = []
            for x0, top, x1, bottom in cells:
                # A word belongs to the cell it starts in, so text that spills over a border stays whole.
                inside = [w for w in words if x0 <= w.x0 + 1 < x1 and top <= w.middle < bottom]
                words = [w for w in words if w not in inside]
                texts.append("\n".join(line.text for line in _group_lines(inside)))
            texts = [text for text in texts if re.search(r"\w", text.replace("_", ""))]
            if texts:
                rows.append(Line(CELL_SEPARATOR.join(texts), cells[0][0], cells[0][1], is_table_row=True))
    return sorted(_group_lines(words) + rows, key=lambda line: line.top)


# --- Cleanup ---

def _printed_number(text):
    """Return the page number at either end of a header or footer such as 'STORAGE • 36'."""
    parts = text.split()
    for part in (parts[0], parts[-1]):
        if part.isdecimal():
            return int(part)
    return None


def _strip_headers_and_footers(pages):
    """Drop first and last lines that repeat, or carry a running page number, on 3 or more pages."""
    def keys(number, line):
        found = [("text", re.sub(r"\d+", "#", line.text))]
        printed = _printed_number(line.text)
        if printed is not None:
            found.append(("offset", number - printed))
        return found

    def edges(lines):
        return [] if not lines else [lines[0]] if len(lines) == 1 else [lines[0], lines[-1]]

    counts = Counter()
    for number, lines in pages.items():
        counts.update({key for line in edges(lines) if not line.is_table_row for key in keys(number, line)})
    return {
        number: [
            line for line in lines
            if line.is_table_row or not any(line is edge for edge in edges(lines))
            or all(counts[key] < 3 for key in keys(number, line))
        ]
        for number, lines in pages.items()
    }


def _join(left, right, vocabulary):
    """Join wrapped text, dropping a line-break hyphen only if the whole word appears elsewhere."""
    before, after = re.search(r"([^\W\d_]+)-$", left), re.match(r"[^\W\d_]+", right)
    if not before or not after:
        return f"{left} {right}"
    if (before[1] + after[0]).lower() in vocabulary:
        return left[:-1] + right
    return left + right  # a real compound, such as "ready-" + "to-eat"


def _unwrap(text, vocabulary):
    first, *rest = text.split("\n")
    for line in rest:
        first = _join(first, line, vocabulary)
    return first


# --- Lines to blocks ---

def _starts_block(line, previous, in_list, pitch):
    if line.is_table_row or previous.is_table_row or LIST_ITEM.match(line.text):
        return True
    if line.top is None:
        return False
    if line.top - previous.top > 1.3 * pitch or abs(line.height - previous.height) > 0.25 * previous.height:
        return True
    shift = line.x0 - previous.x0
    # In a list item, wrapped lines are indented and an outdent ends the item.
    # In a paragraph, it is the first line that is indented.
    return shift < -5 if in_list else shift > 5


def _build_blocks(lines, pitch, vocabulary):
    blocks, previous, in_list = [], None, False
    for line in lines:
        text = _unwrap(line.text, vocabulary)
        if previous is None or _starts_block(line, previous, in_list, pitch):
            blocks.append(Block(text, line.is_table_row))
            in_list = bool(LIST_ITEM.match(line.text)) and not line.is_table_row
        else:
            blocks[-1].text = _join(blocks[-1].text, text, vocabulary)
        previous = line
    return blocks


def _line_pitch(pages):
    """Return the usual distance between consecutive lines of running text."""
    gaps = [
        line.top - previous.top
        for lines in pages.values() for previous, line in zip(lines, lines[1:])
        if line.top is not None and not line.is_table_row and not previous.is_table_row
    ]
    return median(gaps) if gaps else 0


def _continues(previous, block):
    """Whether a page's first block carries on the sentence that ended the previous page."""
    return (
        not previous.is_table_row and not block.is_table_row
        and previous.text[-1] not in ".!?:" and (block.text[0].islower() or block.text[0] == "(") and not LIST_ITEM.match(block.text)
    )


def parse(path: Path, parser: str = PARSER, page_range: tuple[int, int] | None = PAGE_RANGE) -> ParsedDocument:
    """Extract clean text, with blocks separated by blank lines and every character mapped to a page."""
    path = Path(path)
    pages = READERS[parser](path, page_range)
    for lines in pages.values():
        for line in lines:
            line.text = line.text.translate(CHARACTER_FIXES)
    pages = _strip_headers_and_footers({n: [li for li in lines if li.text.strip()] for n, lines in pages.items()})

    vocabulary = {w.lower() for lines in pages.values() for li in lines for w in re.findall(r"[^\W\d_]+", li.text)}
    pitch = _line_pitch(pages)
    text, spans, skipped, last_block = "", [], [], None
    for number, lines in pages.items():
        blocks = _build_blocks(lines, pitch, vocabulary)
        if sum(char.isalnum() for block in blocks for char in block.text) < MIN_PAGE_CHARS:
            skipped.append(number)
            continue
        page_text = BLOCK_SEPARATOR.join(block.text for block in blocks)
        if last_block and _continues(last_block, blocks[0]):
            # Joining may drop a hyphen from the end of the previous page.
            joined = _join(text, page_text, vocabulary)
            start = len(joined) - len(page_text)
            if start < len(text):
                spans[-1] = PageSpan(spans[-1].page_number, spans[-1].start_char, start)
            text = joined
        else:
            text += BLOCK_SEPARATOR if text else ""
            start = len(text)
            text += page_text
        spans.append(PageSpan(number, start, len(text)))
        last_block = blocks[-1]
    if not text:
        raise ValueError(f"No selectable text found in {path.name}. Scanned PDFs need OCR first.")
    return ParsedDocument(path.name, parser, text, tuple(spans), tuple(skipped))


def odd_character_rate(text: str) -> float:
    """Return the share of the text that failed to decode."""
    return sum(len(match) for match in ODD_CHARACTERS.findall(text)) / max(len(text), 1)
