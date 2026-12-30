import pytest

from src.parser_facts import CHECKS, FACTS_PATH, check_fact, load_facts
from src.parsers import PageSpan, ParsedDocument
from src.schemas import ParserFact, ParserFacts

FACT = ParserFact(page=3, parts=["Cooked rice", "Uncooked rice"], rivals=["Bread", "Onions"])


@pytest.mark.parametrize("text, passed", [
    ("Bread | Toast\n\nCooked rice | Uncooked rice\n\nOnions", 3),
    ("Bread Cooked rice Uncooked rice Onions", 2),  # one block for the whole table
    ("Cooked rice\n\nUncooked rice", 2),  # label and value split apart
    ("Cooked rice Bread Uncooked rice", 1),  # another row in between
    ("Uncooked rice Cooked rice", 1),  # wrong order
    ("Cooked rice Uncookedrice", 0),  # glued words
    ("Uncooked rice", 0),  # the label only appears inside another word
])
def test_each_level_of_damage(text, passed):
    document = ParsedDocument("a.pdf", "pypdf", text, (PageSpan(3, 0, len(text)),), ())
    assert list(check_fact(FACT, document).values()) == [n < passed for n in range(len(CHECKS))]


def test_fact_on_a_skipped_page_fails():
    document = ParsedDocument("a.pdf", "pypdf", "Other", (PageSpan(1, 0, 5),), (3,))
    assert not any(check_fact(FACT, document).values())


def test_facts_are_limited_to_the_pdf_and_pages(tmp_path):
    path = tmp_path / "facts.json"
    path.write_text(ParserFacts(pdf="a.pdf", facts=[FACT]).model_dump_json())
    assert load_facts("a.pdf", None, path) == load_facts("a.pdf", (3, 3), path) == [FACT]
    assert load_facts("b.pdf", None, path) == load_facts("a.pdf", (4, 9), path) == []
    assert load_facts("a.pdf", None, tmp_path / "missing.json") == []


def test_project_facts_file_is_valid():
    assert len(ParserFacts.model_validate_json(FACTS_PATH.read_text(encoding="utf-8")).facts) == 25
