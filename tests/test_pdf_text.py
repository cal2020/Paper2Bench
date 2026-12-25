"""What the pipeline is given when a PDF's text is unusual.

The parser is a stand-in that returns fixed page text, so these tests cover the
worker and its caller, not text extraction by PyMuPDF.
"""
import pytest

from paper2bench import pdf_utils
from paper2bench.evidence import index_paper
from paper2bench.pdf_utils import PDFExtractionError, extract_text_from_pdf


@pytest.fixture
def paper(monkeypatch, tmp_path):
    """Build a file that the real worker reads as the given pages."""
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.7\nstand-in")
    worker = pdf_utils._WORKER

    def pages(*texts):
        monkeypatch.setattr(pdf_utils, "_WORKER", f'''
import builtins, types
original_import = builtins.__import__
class Page:
    def __init__(self, text): self.text = text
    def get_text(self): return self.text
class Document:
    needs_pass = False
    page_count = {len(texts)}
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def __iter__(self): return iter([Page(text) for text in {texts!a}])
def stand_in(name, *args, **kwargs):
    if name == "pymupdf": return types.SimpleNamespace(open=lambda **kwargs: Document())
    return original_import(name, *args, **kwargs)
builtins.__import__ = stand_in
''' + worker)
        return str(path)
    return pages


@pytest.mark.parametrize("line", ["--- Page 2 ---", "--- Page 7 ---", "--- Page 1 ---  "])
def test_a_paper_that_prints_page_markers_keeps_its_real_page_numbers(paper, line):
    path = paper("Methods\nThe prompt shows\n" + line + "\nthen the page.\n", "Results\nAccuracy was 91.\n", "Limits\nSee\n" + line)
    index = index_paper(path)
    assert [page["page"] for page in index["pages"]] == [1, 2, 3]
    assert "then the page." in index["pages"][0]["text"] and line.strip() in index["pages"][0]["text"]
    assert index["pages"][1]["text"].startswith("Results\nAccuracy was 91.")


def test_half_a_character_does_not_lose_the_paper(paper):
    text = extract_text_from_pdf(paper("Let \ud835 be the rate, 0.1.\n", "Let \ud835\udc65 = 3.\n", "\ufeffEnd.\n"))
    assert "Let \ufffd be the rate, 0.1." in text
    assert "Let \U0001d465 = 3." in text
    assert "\ufeffEnd." in text


def test_a_scan_with_only_a_stamp_is_not_a_readable_paper(paper):
    stamp = "arXiv:math/0211159v1 [math.DG] 11 Nov 2002\n"
    for read in (extract_text_from_pdf, index_paper):
        with pytest.raises(PDFExtractionError, match="1 of 4 pages.*scanned"):
            read(paper(stamp, "", " \n", ""))
        with pytest.raises(PDFExtractionError, match="0 of 2 pages.*scanned"):
            read(paper("", ""))


def test_missing_pages_are_reported_but_a_few_figures_are_not(paper, capsys):
    assert "--- Page 4 ---" in extract_text_from_pdf(paper("One.\n", "", "", "Four.\n"))
    assert "2 of 4 pages have no text" in capsys.readouterr().err
    assert extract_text_from_pdf(paper("One.\n", "Two.\n", "", "Four.\n"))
    assert extract_text_from_pdf(paper("Short note.\n"))
    assert capsys.readouterr().err == ""


def test_a_missing_parser_is_not_blamed_on_the_paper(monkeypatch, tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.7\n")
    monkeypatch.setattr(pdf_utils, "_WORKER", '''
import builtins
original_import = builtins.__import__
def without_parser(name, *args, **kwargs):
    if name in {"pymupdf", "fitz"}: raise ModuleNotFoundError("absent", name=name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_parser
''' + pdf_utils._WORKER)
    with pytest.raises(PDFExtractionError, match="pip install pymupdf") as caught:
        extract_text_from_pdf(path)
    assert "rejected the input" not in str(caught.value)
