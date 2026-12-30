"""Split a parsed document into chunks: fixed-size, sentence-based or semantic.

Every chunk is an exact slice of the document: document.text[start_char:end_char] == chunk.text.
"""

import re
import uuid
from functools import lru_cache
from hashlib import sha256
from typing import NamedTuple

import numpy as np

from src.config import SEMANTIC_MIN_TOKENS, SEMANTIC_SPLIT_PERCENTILE
from src.parsers import BLOCK_SEPARATOR, CELL_SEPARATOR, LIST_ITEM, ParsedDocument
from src.schemas import Chunk, ChunkingConfig, ChunkMetadata

WORD = re.compile(r"\S+")


class Span(NamedTuple):
    start: int
    end: int


# --- Text units ---

@lru_cache
def _sentence_tokenizer():
    from nltk.tokenize import PunktTokenizer

    return PunktTokenizer()


@lru_cache
def _encoding():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")  # used by both text-embedding-3 models


@lru_cache
def _language_model():
    import spacy

    return spacy.load("en_core_web_md")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


def split_units(text: str) -> list[Span]:
    """Return the spans of sentences, list items and table rows, in order."""
    units, start = [], 0
    for block in text.split(BLOCK_SEPARATOR):
        if CELL_SEPARATOR in block or LIST_ITEM.match(block):
            units.append(Span(start, start + len(block)))
        else:
            units += [Span(start + a, start + b) for a, b in _sentence_tokenizer().span_tokenize(block)]
        start += len(block) + len(BLOCK_SEPARATOR)
    return units


# --- Strategies: each returns the spans of its chunks ---

def _fixed_size(text, size, overlap):
    """Cut at word boundaries, so chunks have at most `size` characters and `overlap` shared ones."""
    words = []
    for match in WORD.finditer(text):
        # A word longer than a chunk, such as a very long URL, is the only thing cut in the middle.
        words += [Span(at, min(at + size, match.end())) for at in range(match.start(), match.end(), size)]
    spans, first = [], 0
    while first < len(words):
        last = first
        while last + 1 < len(words) and words[last + 1].end - words[first].start <= size:
            last += 1
        spans.append(Span(words[first].start, words[last].end))
        if last + 1 == len(words):
            break
        following = last + 1
        # Step back over whole words that fit in the overlap, while still moving forward.
        while following - 1 > first and words[last].end - words[following - 1].start <= overlap:
            following -= 1
        first = following
    return spans


def _sentence(text, size, overlap):
    units, spans = split_units(text), []
    for first in range(0, len(units), size - overlap):
        group = units[first:first + size]
        spans.append(Span(group[0].start, group[-1].end))
        if first + size >= len(units):
            break
    return spans


def _attach_lead_ins(text, units, max_tokens):
    """Join headings and lead-ins such as 'To prevent problems:' to the unit that follows them."""
    joined, start = [], None
    for unit in units:
        content = text[unit.start:unit.end]
        candidate = unit if start is None else Span(start, unit.end)
        if start is not None and count_tokens(text[candidate.start:candidate.end]) > max_tokens:
            joined.append(Span(start, joined_end))
            candidate = unit
        joined_end = unit.end
        is_lead_in = content[-1] not in ".!?" and CELL_SEPARATOR not in content and not LIST_ITEM.match(content)
        if is_lead_in:
            start = candidate.start
        else:
            joined.append(candidate)
            start = None
    if start is not None:
        joined.append(Span(start, joined_end))
    return joined


def _split_to_fit(text, unit, max_tokens):
    """Cut a unit that is over the token limit at word boundaries."""
    if count_tokens(text[unit.start:unit.end]) <= max_tokens:
        return [unit]
    parts, start, end = [], None, None
    for match in WORD.finditer(text, unit.start, unit.end):
        if start is not None and count_tokens(text[start:match.end()]) > max_tokens:
            parts.append(Span(start, end))
            start = None
        start = match.start() if start is None else start
        end = match.end()
    return [*parts, Span(start, end)]


def _similarities(texts):
    """Return the cosine similarity of each text to the next, from spaCy's word vectors."""
    vectors = np.array([_language_model().make_doc(text).vector for text in texts])
    norms = np.linalg.norm(vectors, axis=1)
    products = (vectors[:-1] * vectors[1:]).sum(axis=1)
    return products / np.maximum(norms[:-1] * norms[1:], 1e-9)


def _semantic(text, max_tokens, overlap):
    """Start a new chunk where the topic shifts, or where the next unit would not fit."""
    if overlap:
        raise ValueError("semantic chunking does not support overlap")
    units = [part for unit in split_units(text) for part in _split_to_fit(text, unit, max_tokens)]
    units = _attach_lead_ins(text, units, max_tokens)
    similarities = _similarities([text[unit.start:unit.end] for unit in units])
    threshold = np.percentile(similarities, SEMANTIC_SPLIT_PERCENTILE) if len(similarities) else 0
    spans = [units[0]]
    for unit, similarity in zip(units[1:], similarities):
        current = spans[-1]
        shifted = similarity < threshold and count_tokens(text[current.start:current.end]) >= SEMANTIC_MIN_TOKENS
        if shifted or count_tokens(text[current.start:unit.end]) > max_tokens:
            spans.append(unit)
        else:
            spans[-1] = Span(current.start, unit.end)
    return spans


STRATEGIES = {"fixed_size": _fixed_size, "sentence": _sentence, "semantic": _semantic}


def chunk_document(document: ParsedDocument, config: ChunkingConfig) -> list[Chunk]:
    """Split a document. IDs depend only on the text, config and position, so reruns keep them."""
    if document.parser != config.parser:
        raise ValueError(f"The config expects {config.parser} text, but the document came from {document.parser}.")
    digest = sha256(document.text.encode()).hexdigest()
    settings = config.slug
    if config.chunker == "semantic":
        settings += f"_percentile{SEMANTIC_SPLIT_PERCENTILE}_min{SEMANTIC_MIN_TOKENS}"
    metadata = ChunkMetadata(chunk_size=config.chunk_size, overlap=config.overlap, parser=config.parser)
    return [
        Chunk(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{digest}/{settings}/{index}")),
            text=document.text[span.start:span.end],
            page_number=document.page_at(span.start),
            chunk_index=index,
            start_char=span.start,
            end_char=span.end,
            method=config.chunker,
            metadata=metadata,
        )
        for index, span in enumerate(STRATEGIES[config.chunker](document.text, config.chunk_size, config.overlap))
    ]
