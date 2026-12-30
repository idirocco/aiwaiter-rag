import numpy as np
import pytest

from src import chunkers
from src.chunk_report import boundary_quality, facts_kept_whole, uncovered_text
from src.chunkers import chunk_document, split_units
from src.parsers import PageSpan, ParsedDocument
from src.schemas import ChunkingConfig, ParserFact

TEXT = "\n\n".join([
    "Cold storage",
    "Keep the fridge at 4°C. Check it twice each shift. Write the result down.",
    "To prevent problems:",
    "• Store raw meat low. Cover it.",
    "• Label everything.",
    "Rice | Dry shelf | One year",
    "Fish | On ice | 2 days",
    "Knives must be sharp. Wash them by hand.",
])


@pytest.fixture(autouse=True)
def offline_models(monkeypatch):
    """One token per word, and a topic shift wherever a text mentions knives, without loading any model."""
    monkeypatch.setattr(chunkers, "count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr(chunkers, "_similarities", lambda texts: np.array([0.1 if "Knives" in t else 0.9 for t in texts[1:]]))
    monkeypatch.setattr(chunkers, "SEMANTIC_MIN_TOKENS", 5)


def document(text=TEXT):
    half = len(text) // 2
    return ParsedDocument("a.pdf", "pdfplumber", text, (PageSpan(6, 0, half), PageSpan(7, half, len(text))), ())


def chunk(chunker, size, overlap=0, text=TEXT):
    settings = ChunkingConfig(parser="pdfplumber", chunker=chunker, chunk_size=size, overlap=overlap)
    return chunk_document(document(text), settings)


def test_units_are_sentences_list_items_and_table_rows():
    assert [TEXT[a:b] for a, b in split_units(TEXT)] == [
        "Cold storage", "Keep the fridge at 4°C.", "Check it twice each shift.", "Write the result down.",
        "To prevent problems:", "• Store raw meat low. Cover it.", "• Label everything.",
        "Rice | Dry shelf | One year", "Fish | On ice | 2 days", "Knives must be sharp.", "Wash them by hand.",
    ]


@pytest.mark.parametrize("chunker, size, overlap", [
    ("fixed_size", 60, 20), ("fixed_size", 60, 0), ("sentence", 5, 1), ("sentence", 3, 0), ("semantic", 20, 0), ("semantic", 3, 0),
])
def test_chunks_are_exact_slices_that_lose_nothing(chunker, size, overlap):
    chunks = chunk(chunker, size, overlap)
    assert all(TEXT[c.start_char:c.end_char] == c.text for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(a.start_char < b.start_char and a.end_char < b.end_char for a, b in zip(chunks, chunks[1:]))
    assert uncovered_text(document(), chunks) == ""


def test_fixed_size_respects_limits_and_words():
    chunks = chunk("fixed_size", 60, 20)
    words = TEXT.split()
    for c in chunks:
        assert len(c.text) <= 60 and set(c.text.split()) <= set(words)
    overlaps = [a.end_char - b.start_char for a, b in zip(chunks, chunks[1:])]
    assert max(overlaps) <= 20 and min(overlaps) > 0


def test_fixed_size_cuts_a_word_longer_than_a_chunk():
    assert [c.text for c in chunk("fixed_size", 10, 3, "see " + "x" * 25 + " end")] == ["see", "x" * 10, "x" * 10, "xxxxx end"]


def test_sentence_chunks_share_one_unit():
    chunks = chunk("sentence", 5, 1)
    assert len(chunks) == 3
    assert chunks[0].text.endswith("To prevent problems:") and chunks[1].text.startswith("To prevent problems:")
    assert chunks[-1].text.endswith("Wash them by hand.")


def test_semantic_splits_at_the_topic_shift():
    chunks = chunk("semantic", 100)
    assert [c.text.split()[0] for c in chunks] == ["Cold", "Knives"]


def test_semantic_respects_the_token_limit_and_keeps_lead_ins():
    chunks = chunk("semantic", 14)
    assert all(len(c.text.split()) <= 14 for c in chunks)
    assert not any(c.text.endswith(("Cold storage", "To prevent problems:")) for c in chunks)
    assert all(len(c.text.split()) <= 3 for c in chunk("semantic", 3))


def test_semantic_does_not_split_a_chunk_that_is_too_small():
    assert len(chunk("semantic", 100, text="Short one. Knives must be sharp.")) == 1
    assert [c.text for c in chunk("semantic", 100, text="Only a heading")] == ["Only a heading"]


def test_ids_are_stable_and_unique():
    ids = [c.id for c in chunk("fixed_size", 60, 20)]
    assert ids == [c.id for c in chunk("fixed_size", 60, 20)]
    others = [c.id for c in chunk("fixed_size", 80, 20)] + [c.id for c in chunk("fixed_size", 60, 20, TEXT + " More.")]
    assert len(set(ids)) == len(ids) and not set(ids) & set(others)


def test_chunks_keep_the_page_they_start_on():
    chunks = chunk("sentence", 1)
    assert chunks[0].page_number == 6 and chunks[-1].page_number == 7


def test_wrong_parser_and_semantic_overlap_are_rejected():
    settings = ChunkingConfig(parser="pypdf", chunker="sentence", chunk_size=5, overlap=1)
    with pytest.raises(ValueError, match="expects pypdf"):
        chunk_document(document(), settings)
    with pytest.raises(ValueError, match="overlap"):
        chunk("semantic", 100, 10)


def test_report_measures():
    whole, cut = chunk("sentence", 1), chunk("fixed_size", 20)
    assert boundary_quality(document(), whole) == 1 and boundary_quality(document(), cut) < 0.5
    fact = ParserFact(page=7, parts=["Fish", "2 days"], rivals=["Rice"])
    assert facts_kept_whole(document(), whole, [fact]) == 1
    assert facts_kept_whole(document(), cut, [fact]) == 0
    assert uncovered_text(document(), whole[1:]) == "Cold storage"
