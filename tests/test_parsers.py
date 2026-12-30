import pymupdf
import pytest

from src import config, parser_comparison
from src.parsers import READERS, odd_character_rate, parse

LAYOUT_PARSERS = ("pdfplumber", "pymupdf")
FILLER = "This sentence is here so that the page has enough text to be kept."


def make_pdf(path, pages):
    """Each page is a list of (x, y, text) or (x, y, text, size)."""
    with pymupdf.open() as pdf:
        for items in pages:
            page = pdf.new_page()
            for x, y, text, *size in items:
                page.insert_text((x, y), text, fontsize=size[0] if size else 11)
        pdf.save(path)
    return path


def numbered_pages(count):
    topics = ("Fridges", "Ovens", "Knives", "Sinks", "Shelves")
    return [[(72, 100, f"{topics[n - 1]} are on page {n}. {FILLER}")] for n in range(1, count + 1)]


def draw_table(path, columns, rows, cells):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for x in columns:
            page.draw_line((x, rows[0]), (x, rows[-1]))
        for y in rows:
            page.draw_line((columns[0], y), (columns[-1], y))
        for x, y, text in cells:
            page.insert_text((x, y), text, fontsize=11)
        pdf.save(path)
    return path


@pytest.mark.parametrize("parser", READERS)
def test_page_range_keeps_original_page_numbers(tmp_path, parser):
    path = make_pdf(tmp_path / "a.pdf", numbered_pages(5))
    assert [p.page_number for p in parse(path, parser, None).pages] == [1, 2, 3, 4, 5]
    document = parse(path, parser, (2, 4))
    assert [p.page_number for p in document.pages] == [2, 3, 4]
    assert "page 1." not in document.text and "page 5." not in document.text


@pytest.mark.parametrize("parser", READERS)
@pytest.mark.parametrize("page_range", [(0, 2), (3, 2), (2, 9)])
def test_invalid_page_range_is_explained(tmp_path, parser, page_range):
    with pytest.raises(ValueError, match="this PDF has pages 1-3"):
        parse(make_pdf(tmp_path / "a.pdf", numbered_pages(3)), parser, page_range)


@pytest.mark.parametrize("parser", READERS)
def test_every_character_maps_to_its_page(tmp_path, parser):
    document = parse(make_pdf(tmp_path / "a.pdf", numbered_pages(3)), parser, None)
    for n in (1, 2, 3):
        assert document.page_at(document.text.index(f"page {n}.")) == n
        assert f"are on page {n}." in document.page_text(n)
    for outside in (-1, len(document.text)):
        with pytest.raises(IndexError):
            document.page_at(outside)


@pytest.mark.parametrize("parser", READERS)
def test_near_empty_pages_are_skipped_and_reported(tmp_path, parser):
    pages = numbered_pages(3)
    pages[1] = [(72, 100, "Date: ____________")]
    document = parse(make_pdf(tmp_path / "a.pdf", pages), parser, None)
    assert document.skipped_pages == (2,) and "Date" not in document.text


@pytest.mark.parametrize("parser", READERS)
def test_pdf_without_text_is_an_error(tmp_path, parser):
    with pytest.raises(ValueError, match="No selectable text"):
        parse(make_pdf(tmp_path / "scan.pdf", [[]]), parser, None)


@pytest.mark.parametrize("parser", READERS)
def test_running_headers_are_removed_but_content_stays(tmp_path, parser):
    # Page 2 is the only one with its chapter title, but its page number gives it away.
    headers = ["STORAGE 11", "COOKING 12", "STORAGE 13", "STORAGE 14"]
    pages = [[(72, 40, header)] + page for header, page in zip(headers, numbered_pages(4))]
    text = parse(make_pdf(tmp_path / "a.pdf", pages), parser, None).text
    assert "STORAGE" not in text and "COOKING" not in text
    assert all(f"are on page {n}." in text for n in range(1, 5))


@pytest.mark.parametrize("parser", LAYOUT_PARSERS)
def test_paragraphs_headings_and_bullets_become_blocks(tmp_path, parser):
    path = make_pdf(tmp_path / "a.pdf", [[
        (72, 80, "Cold storage", 20),
        (72, 110, "Keep the fridge cold and check"), (72, 124, "it twice each shift."),
        (90, 138, "An indented line starts a new"), (72, 152, "paragraph."),
        (80, 166, "- Store raw meat below"), (90, 180, "cooked food."),
        (80, 194, "- Label everything."),
        (72, 208, "Back to normal text here."),
    ]])
    assert parse(path, parser, None).text.split("\n\n") == [
        "Cold storage",
        "Keep the fridge cold and check it twice each shift.",
        "An indented line starts a new paragraph.",
        "- Store raw meat below cooked food.",
        "- Label everything.",
        "Back to normal text here.",
    ]


@pytest.mark.parametrize("parser", LAYOUT_PARSERS)
def test_table_rows_keep_their_own_values(tmp_path, parser):
    # "Refrigerated" spills over its cell's right border and must stay whole.
    path = draw_table(tmp_path / "a.pdf", (72, 132, 260, 400), (100, 140, 180, 220), [
        (76, 115, "Food"), (136, 115, "Storage"), (264, 115, "Limit"),
        (76, 155, "Refrigerated"), (76, 170, "fish"), (150, 155, "On ice in"), (150, 170, "the cooler"), (264, 155, "2 days"),
        (76, 195, "Rice"), (150, 195, "Dry shelf"), (264, 195, "One year or so"),
    ])
    assert parse(path, parser, None).text.split("\n\n") == [
        "Food | Storage | Limit", "Refrigerated fish | On ice in the cooler | 2 days", "Rice | Dry shelf | One year or so",
    ]


@pytest.mark.parametrize("parser", READERS)
def test_line_break_hyphens(tmp_path, parser):
    path = make_pdf(tmp_path / "a.pdf", [[
        (72, 100, "The restaurant serves ready-"), (72, 114, "to-eat food, and the restau-"), (72, 128, "rant is open every day of the week."),
    ]])
    text = parse(path, parser, None).text
    assert "ready-to-eat food, and the restaurant is open" in text


@pytest.mark.parametrize("parser", READERS)
@pytest.mark.parametrize("continuation", ["reaches the safe temperature. ", "(60°C) stays hot. "])
def test_sentence_continues_across_pages(tmp_path, parser, continuation):
    path = make_pdf(tmp_path / "a.pdf", [
        [(72, 100, FILLER), (72, 114, "Reheat the soup until it")],
        [(72, 100, continuation + FILLER)],
    ])
    document = parse(path, parser, None)
    assert f"until it {continuation}" in document.text
    assert document.page_at(document.text.index(continuation)) == 2


@pytest.mark.parametrize("parser", LAYOUT_PARSERS)
def test_double_drawn_text_is_read_once(tmp_path, parser):
    path = make_pdf(tmp_path / "a.pdf", [[
        (72, 80, "Poultry, eggs"), (72.3, 80, "Poultry, eggs"),
        (72, 110, FILLER), (72, 124, "It wraps here"), (72, 138, "and here."),
    ]])
    assert parse(path, parser, None).text.startswith("Poultry, eggs\n\n")


def test_odd_character_rate():
    assert odd_character_rate("clean text\n4°C – café") == 0
    assert odd_character_rate("ab\ufffd(cid:3)") == pytest.approx(8 / 10)


def test_comparison_saves_every_parser(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(config, "PAGE_RANGE", (1, 2))
    parser_comparison.compare_parsers(make_pdf(tmp_path / "a.pdf", numbered_pages(3)))
    assert "pages: 1-2" in capsys.readouterr().out
    for name in READERS:
        saved = (tmp_path / "output" / "parsing" / f"{name}.txt").read_text()
        assert "===== page 2 =====" in saved and "page 3" not in saved
