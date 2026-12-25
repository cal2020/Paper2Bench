"""A page must show text from papers as text, whatever the text says."""

import json
import re

import pytest

import paper2bench.page as page_module
from paper2bench.page import PageError, render_page

HOSTILE = "</script><script>window.pwned=1</script><img src=x onerror=pwned()>\u2028\u2029&lt;{{PAGE_TITLE}}{{PAGE_DATA}}/*PAGE_CSS*/"
TEMPLATE = ("<!doctype html><html lang=\"en\"><head><meta http-equiv=\"Content-Security-Policy\" content=\"{{PAGE_POLICY}}\"><title>{{PAGE_TITLE}}</title>"
            "<style>/*PAGE_CSS*/</style></head><body><script type=\"application/json\" id=\"data\">{{PAGE_DATA}}</script><script>show()</script></body></html>")


@pytest.fixture
def template(tmp_path, monkeypatch):
    monkeypatch.setattr(page_module, "TEMPLATES", tmp_path)
    (tmp_path / "page.css").write_text("body{color:red}", encoding="utf-8")
    (tmp_path / "t.html").write_text(TEMPLATE, encoding="utf-8")
    return tmp_path


def test_hostile_text_stays_data(template):
    page = render_page("t.html", {"text": HOSTILE}, title="A <b>title</b>\n " + HOSTILE)
    assert page.count("<script") == 2 and "onerror" not in re.sub(r'<script type="application/json".*?</script>|<title>.*?</title>', "", page, flags=re.S)
    body = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)[1]
    assert json.loads(body) == {"text": HOSTILE}
    assert not set("<>&\u2028\u2029") & set(body)


def test_policy_allows_only_the_packaged_style_and_script(template):
    page = render_page("t.html", {}, title="t")
    policy = re.search(r'content="([^"]*)"', page)[1]
    assert "default-src &#x27;none&#x27;" in policy and "unsafe" not in policy and "http" not in policy
    assert policy.count("sha256-") == 2  # The JSON block is data and needs no permission.


@pytest.mark.parametrize("broken", [TEMPLATE.replace("{{PAGE_DATA}}", ""), TEMPLATE + "{{PAGE_DATA}}", TEMPLATE.replace("{{PAGE_POLICY}}", "")])
def test_template_without_its_placeholders_is_refused(template, broken):
    (template / "t.html").write_text(broken, encoding="utf-8")
    with pytest.raises(PageError, match="exactly one"):
        render_page("t.html", {}, title="t")


def test_numbers_that_json_cannot_hold_are_refused(template):
    with pytest.raises(ValueError):
        render_page("t.html", {"value": float("nan")}, title="t")


def test_oversized_document_is_refused(template, monkeypatch):
    monkeypatch.setattr(page_module, "MAX_PAGE_BYTES", 1000)
    with pytest.raises(PageError, match="too large"):
        render_page("t.html", {"text": "x" * 2000}, title="t")
