"""Symbols split by a font map are joined, and refusals say what the reader can do.

The real container program runs here as a plain subprocess on synthetic PDFs. This checks
its text handling only, not the container.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from paper2bench.repro import parsers
from paper2bench.repro.authoring import SourceError, ingest_source
from paper2bench.repro.parsers import _PARSER_CODE, ParserFailure, _decode_result


def make_pdf(first=None, second=None):
    """One page reading "AB accuracy 0.93"; the font may map A and B to other UTF-16 units."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    if first is not None:
        units = {code: code for code in range(32, 127)} | {ord("A"): first, ord("B"): second}
        pairs = " ".join(f"<{code:02X}> <{unit:04X}>" for code, unit in units.items())
        cmap = DecodedStreamObject()
        cmap.set_data(
            (
                "/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
                "1 begincodespacerange <00> <FF> endcodespacerange "
                f"{len(units)} beginbfchar {pairs} endbfchar endcmap end end"
            ).encode()
        )
        font[NameObject("/ToUnicode")] = writer._add_object(cmap)
    fonts = DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 10 100 Td (AB accuracy 0.93) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def extract(raw):
    payload = {
        "pdf_base64": base64.b64encode(raw).decode("ascii"),
        "max_chars": 1000,
        "max_pages": 5,
    }
    completed = subprocess.run(
        [sys.executable, "-I", "-c", _PARSER_CODE],
        input=json.dumps(payload).encode(),
        capture_output=True,
        timeout=60,
        check=True,
    )
    return _decode_result(completed.stdout, 1000, 5)


def test_symbol_split_into_two_halves_is_read_as_one_character():
    # U+1D401, a bold mathematical B, stored as two separate glyphs.
    result = extract(make_pdf(0xD835, 0xDC01))
    assert result["text"].endswith("\U0001d401 accuracy 0.93")
    result["text"].encode("utf-8")


def test_ordinary_text_is_unchanged():
    assert extract(make_pdf())["text"].endswith("AB accuracy 0.93")


@pytest.mark.parametrize("first,second", [(0xD835, 0x42), (0x41, 0xDC01), (0x0000, 0x42)])
def test_unreadable_character_is_refused_with_a_way_forward(first, second):
    with pytest.raises(ParserFailure, match="unreadable characters.*provide extracted text"):
        extract(make_pdf(first, second))


@pytest.mark.parametrize(
    "code,expected",
    [("encrypted", "Encrypted PDFs"), ("no_text", "no extractable text"), ("page_limit", "limit")],
)
def test_ingestion_passes_on_the_reason_for_a_refusal(tmp_path, monkeypatch, code, expected):
    def refuse(*_args, **_kwargs):
        return _decode_result(json.dumps({"ok": False, "code": code}).encode(), 1000, 5)

    monkeypatch.setattr(parsers, "parse_pdf", refuse)
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-fixture")
    with pytest.raises(SourceError, match="Isolated PDF extraction") as caught:
        ingest_source(path, None, parser_image="sha256:" + "a" * 64)
    assert expected in str(caught.value)
