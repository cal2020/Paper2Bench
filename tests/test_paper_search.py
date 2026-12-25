"""Finding the right paper from what people really type or paste."""
from urllib.parse import parse_qs, urlsplit
from xml.sax.saxutils import escape

import pytest

from paper2bench import downloader
from paper2bench.network import FetchResult, NetworkFetchError

# Real titles and first authors; the feeds around them are made up for these tests.
REVERSAL = ("2309.12288v4", 'The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A"', ["Lukas Berglund", "Meg Tong"])
ATTENTION = ("1706.03762v7", "Attention Is All You Need", ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"])
GPT4 = ("2303.08774v6", "GPT-4 Technical Report", ["OpenAI", "Josh Achiam"])
QWEN = ("2309.16609v1", "Qwen Technical Report", ["Jinze Bai", "Shuai Bai"])
OLD_STYLE = ("math/0211159v1", "The entropy formula for the Ricci flow and its geometric applications", ["Grisha Perelman"])


def feed(*papers):
    entries = "".join(
        f'<entry><id>http://arxiv.org/abs/{ident}</id><title>{escape(title)}</title><published>2023-01-01T00:00:00Z</published>'
        + "".join(f"<author><name>{escape(name)}</name></author>" for name in authors)
        + f'<summary>s</summary><link title="pdf" href="http://arxiv.org/pdf/{ident}" type="application/pdf"/></entry>'
        for ident, title, authors in papers)
    return f'<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode()


@pytest.fixture
def arxiv(monkeypatch, tmp_path):
    """Answer each search with the next feed; record searches and downloads."""
    class Site:
        def __init__(self):
            self.answers, self.searches, self.downloads = [], [], []

        def find(self, query, *answers, **options):
            self.answers = list(answers)
            return downloader.find_and_download(query, "task", str(tmp_path / "papers"), **{"auto": True, **options})
    site = Site()

    def fetch(url, **kwargs):
        if "/api/query?" in url:
            site.searches.append({key: value[0] for key, value in parse_qs(urlsplit(url).query).items()})
            return FetchResult(url, 200, {}, feed(*(site.answers.pop(0) if site.answers else [])))
        site.downloads.append(url)
        return FetchResult(url, 200, {}, b"%PDF-1.7\n%%EOF")
    monkeypatch.setattr(downloader, "safe_fetch", fetch)
    return site


@pytest.mark.parametrize("query,other", [
    ("GPT-3.5 Technical Report", GPT4),
    ("Qwen2 Technical Report", QWEN),
    ("Qwen2 Technical Report", ("2412.15115v2", "Qwen2.5 Technical Report", ["An Yang"])),
    ("Findings of the 2019 Shared Task", ("1", "Findings of the 2018 Shared Task", ["A. Person"])),
])
def test_auto_never_takes_a_paper_with_another_number_in_its_title(arxiv, capsys, query, other):
    assert arxiv.find(query, [], [other]) is None
    assert arxiv.downloads == []
    assert "In the best match, the number " in capsys.readouterr().out


def test_auto_accepts_numbers_that_do_not_disagree(arxiv):
    assert arxiv.find("Attention Is All You Need 2017", [], [ATTENTION])
    assert arxiv.find("A Study of 1000 Models", [("1", "A Study of 1,000 Models", ["A. Person"])])
    assert arxiv.find("LLaMA Open and Efficient Foundation Language Models",
                      [("1", "LLaMA 1: Open and Efficient Foundation Language Models", ["Hugo Touvron"])])


@pytest.mark.parametrize("query", [
    "The Reversal Curse Berglund",  # the example in the README
    "The Reversal Curse Lukas Berglund, Meg Tong",
    "The Reversal Curse Berglund et al. 2023",
    "The Reversal Curse (Berglund et al.)",
    "The Reversal Curse (Berglund et al., 2023)",
])
def test_auto_finds_a_paper_by_short_title_and_author(arxiv, query):
    assert arxiv.find(query, [QWEN, REVERSAL])
    assert arxiv.downloads == ["http://arxiv.org/pdf/2309.12288v4"]


def test_auto_finds_a_full_title_followed_by_several_authors(arxiv):
    assert arxiv.find("Attention Is All You Need Ashish Vaswani Noam Shazeer Niki Parmar", [], [ATTENTION])


def test_auto_does_not_guess_from_a_short_title_alone(arxiv):
    assert arxiv.find("The Reversal Curse", [REVERSAL]) is None
    assert arxiv.find("The Reversal Curse (Vaswani)", [REVERSAL]) is None
    assert arxiv.downloads == []


def test_citation_year_is_not_searched_as_an_author(arxiv):
    arxiv.find("Attention Is All You Need (Vaswani et al., 2017)", [ATTENTION])
    assert arxiv.searches[0]["search_query"] == 'ti:"Attention Is All You Need" AND au:Vaswani'
    arxiv.searches.clear()
    arxiv.find("Attention Is All You Need (2017)", [ATTENTION])
    assert arxiv.searches[0]["search_query"] == 'ti:"Attention Is All You Need"'


def test_quotes_and_colons_in_a_title_are_not_query_syntax(arxiv):
    arxiv.find('"Why Should I Trust You?": Explaining the Predictions of Any Classifier', [], [])
    title, words = [search["search_query"] for search in arxiv.searches]
    assert title == 'ti:"Why Should I Trust You? : Explaining the Predictions of Any Classifier"'
    assert words == "Why Should I Trust You? Explaining the Predictions of Any Classifier"


def test_a_field_query_written_on_purpose_is_sent_unchanged(arxiv):
    arxiv.find('au:vaswani AND ti:"attention is all"', [], [])
    assert arxiv.searches[1]["search_query"] == 'au:vaswani AND ti:"attention is all"'


@pytest.mark.parametrize("query,ident", [
    ("1706.03762", "1706.03762"),
    ("arXiv:1706.03762v5", "1706.03762v5"),
    ("https://arxiv.org/abs/1706.03762v7", "1706.03762v7"),
    ("http://www.arxiv.org/pdf/1706.03762v7.pdf", "1706.03762v7"),
    ("arxiv.org/pdf/1706.03762?download=1#page=3", "1706.03762"),
    ("https://doi.org/10.48550/arXiv.1706.03762", "1706.03762"),
    ("math/0211159", "math/0211159"),
    ("https://arxiv.org/abs/math.DG/0211159v1", "math/0211159v1"),
])
def test_pasted_identifier_or_address_is_looked_up_directly(arxiv, query, ident):
    paper = OLD_STYLE if "0211159" in ident else (ident if "v" in ident else ident + "v7",) + ATTENTION[1:]
    assert arxiv.find(query, [paper])
    assert [(search.get("id_list"), search.get("search_query")) for search in arxiv.searches] == [(ident, None)]
    assert arxiv.downloads == [f"http://arxiv.org/pdf/{paper[0]}"]


def test_identifier_lookup_refuses_a_different_paper(arxiv):
    assert arxiv.find("1706.03762", [GPT4]) is None
    assert arxiv.find("1706.03762v2", [ATTENTION]) is None
    assert arxiv.downloads == []


def test_old_identifiers_keep_their_archive_name(arxiv):
    arxiv.answers = [[OLD_STYLE]]
    assert downloader.search_arxiv("ricci flow")[0]["arxiv_id"] == "math/0211159v1"


def test_a_web_page_is_not_read_as_no_such_paper(monkeypatch):
    page = b'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Down for maintenance</title></head><body/></html>'
    monkeypatch.setattr(downloader, "safe_fetch", lambda url, **kwargs: FetchResult(url, 200, {}, page))
    with pytest.raises(NetworkFetchError, match="invalid"):
        downloader.search_arxiv("anything")


def test_results_print_on_a_console_without_greek(arxiv, monkeypatch):
    import io
    import sys
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    monkeypatch.setattr("builtins.input", lambda: "1")
    paper = ("2401.00001v1", "Learning α-divergences", ["Σ. Author"])
    assert arxiv.find("Learning α-divergences", [], [paper], auto=False)


def test_failed_download_says_what_the_server_answered(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader, "safe_fetch", lambda url, **kwargs: FetchResult(url, 404, {}, b"<html>"))
    with pytest.raises(NetworkFetchError, match="HTTP 404"):
        downloader.download_pdf("https://arxiv.org/pdf/1", str(tmp_path / "paper.pdf"))
