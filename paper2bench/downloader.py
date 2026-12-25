"""Search arXiv and download paper PDFs."""

import argparse
import os
import re
import sys
import time
import tempfile
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

from .network import NetworkFetchError, require_external_access, safe_fetch


def _safe_print(s: str) -> None:
    """Print a string that may contain chars unencodable on the current console
    (e.g. cp1252 on Windows can't render Greek letters from arxiv titles)."""
    try:
        print(s)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "ascii"
        print(s.encode(enc, errors="replace").decode(enc))


def _normalize_title(t: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace -- for fuzzy matching."""
    t = re.sub(r"[^\w\s]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def _split_query(query: str) -> tuple[str, str]:
    """Split 'Title (Author et al.)' into (title, author_hint).

    The parenthetical author suffix poisons arxiv's relevance ranking
    (the literal token 'et al' floods unrelated papers), so we strip
    it from the search query and use the author last name only as a
    soft re-ranking hint.
    """
    m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", query.strip())
    if not m:
        return query.strip(), ""
    title = m.group(1).strip()
    author = re.sub(r"\bet\s+al\b\.?", " ", m.group(2), flags=re.I)
    # "(Berglund et al., 2023)": the year is not a name to search for.
    author = re.sub(r"\b(?:19|20)\d\d[a-z]?\b", " ", author)
    return title, " ".join(re.sub(r'[",;:]', " ", author).split()).strip(" .")


# New identifiers look like 2309.12288v4, old ones like math/0211159 or math.DG/0211159.
_ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?", re.I)
_ARXIV_ADDRESS = re.compile(r"(?:https?://)?(?:(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/|"
                            r"(?:dx\.)?doi\.org/10\.48550/arxiv\.)([^?#]+).*", re.I)


def _arxiv_id(query: str) -> str:
    """The arXiv identifier in a pasted ID or arXiv address, or "" for a title."""
    text = re.sub(r"^arxiv:\s*", "", query.strip(), flags=re.I)
    address = _ARXIV_ADDRESS.fullmatch(text)
    if address:
        text = re.sub(r"\.pdf$", "", address.group(1).rstrip("/"), flags=re.I)
    if not _ARXIV_ID.fullmatch(text):
        return ""
    # arXiv lists old papers by archive only: math.DG/0211159 is math/0211159.
    return re.sub(r"^([a-z-]+)(?:\.[a-z]{2})?/", r"\1/", text.lower())


def _free_text(query: str) -> str:
    """Drop the characters arXiv reads as query syntax, unless the user wrote a field query."""
    if re.search(r"\b(?:ti|au|abs|co|jr|cat|rn|id|all):\S", query):
        return query
    return " ".join(re.sub(r'[":()\\]', " ", query).split())


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)*", re.sub(r"(?<=\d),(?=\d{3})", "", text))


def _title_similarity(title_query: str, author_hint: str, result: dict) -> tuple[float, str]:
    """Compare what the user typed with one search result.

    People type the whole title, or the part before its colon, and often add
    author names. Returns the similarity and, when it is zero because the
    result is a different paper, the reason.
    """
    names = {word for author in result["authors"] for word in _normalize_title(author).split() if len(word) > 1}
    words = _normalize_title(title_query).split()
    end = len(words)
    for position in range(len(words) - 1, -1, -1):
        if words[position] in names:
            end = position
        elif not re.fullmatch(r"et|al|and|(?:19|20)\d\d", words[position]):
            break
    named = end < len(words) or bool(names & set(_normalize_title(author_hint).split()))
    typed, title = " ".join(words[:end]), _normalize_title(result["title"])
    # A number that the title lacks means another paper: "GPT-3.5 Technical
    # Report" is not "GPT-4 Technical Report". A year may simply be extra.
    shown = set(_numbers(result["title"]))
    year = re.compile(r"(?:19|20)\d\d")
    for number in _numbers(title_query):
        if number not in shown and not (year.fullmatch(number) and not any(map(year.fullmatch, shown))):
            return 0.0, f"the number {number} in the query is not in this title"
    if named and typed and typed == _normalize_title(result["title"].split(":")[0]):
        return 1.0, ""
    return max(SequenceMatcher(None, text, title).ratio() for text in (" ".join(words), typed)), ""


# Backoff schedule for arxiv HTTP 429 rate-limits.
_BACKOFF_SECONDS = (1, 2)


def search_arxiv(query: str, max_results: int = 5) -> list:
    """Search arXiv by title/author and return a list of result dicts.

    Retries with exponential backoff on HTTP 429 (rate limit) errors from
    the arxiv API, which are common when multiple jobs query in parallel.
    """
    require_external_access("arXiv search")
    if not isinstance(query, str) or not query.strip() or len(query) > 4096:
        raise ValueError("arXiv query must contain between 1 and 4096 characters")
    if type(max_results) is not int or not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100")
    identifier = _arxiv_id(query)
    url = "https://export.arxiv.org/api/query?" + urlencode({
        **({"id_list": identifier} if identifier else {"search_query": query}),
        "start": 0, "max_results": max_results,
        "sortBy": "relevance", "sortOrder": "descending",
    })
    last_status = None
    for attempt, delay in enumerate((0,) + _BACKOFF_SECONDS):
        if delay:
            print(f"[arxiv] rate-limited, retrying in {delay}s "
                  f"(attempt {attempt}/{len(_BACKOFF_SECONDS)}) ...")
            time.sleep(delay)
        fetched = safe_fetch(url, max_bytes=2 * 1024 * 1024, timeout_seconds=30)
        last_status = fetched.status
        if fetched.status == 429:
            continue
        if fetched.status != 200:
            raise NetworkFetchError(f"arXiv search returned HTTP {fetched.status}")
        try:
            text = fetched.body.decode("utf-8")
            if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
                raise ValueError("XML declarations are prohibited")
            root = ET.fromstring(text)
            if root.tag != "{http://www.w3.org/2005/Atom}feed":
                raise ValueError("Not an Atom feed")
        except (UnicodeError, ET.ParseError, ValueError) as exc:
            raise NetworkFetchError("arXiv returned an invalid bounded Atom response") from exc
        namespace = {"a": "http://www.w3.org/2005/Atom"}
        results = []
        for entry in root.findall("a:entry", namespace)[:max_results]:
            def field(name):
                return (entry.findtext("a:" + name, default="", namespaces=namespace) or "").strip()
            pdf_url = next((link.attrib.get("href", "") for link in entry.findall("a:link", namespace)
                            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf"), "")
            if not pdf_url:
                continue
            results.append({
                "title": " ".join(field("title").split()),
                "authors": [(author.findtext("a:name", default="", namespaces=namespace) or "").strip()
                            for author in entry.findall("a:author", namespace)],
                "published": field("published")[:10],
                "arxiv_id": field("id").split("/abs/", 1)[-1],  # Old identifiers contain a slash.
                "pdf_url": pdf_url,
                "abstract": " ".join(field("summary").split())[:300],
            })
        return results
    raise RuntimeError(
        f"arxiv search failed after {len(_BACKOFF_SECONDS)} retries: HTTP {last_status}"
    )


def display_results(results: list) -> None:
    """Pretty-print search results to stdout."""
    for i, r in enumerate(results, 1):
        authors = ", ".join(r["authors"][:3])
        if len(r["authors"]) > 3:
            authors += " et al."
        _safe_print(f"\n[{i}] {r['title']}")
        _safe_print(f"    Authors:   {authors}")
        _safe_print(f"    Published: {r['published']}")
        _safe_print(f"    arXiv ID:  {r['arxiv_id']}")
        _safe_print(f"    Abstract:  {r['abstract']}...")


def download_pdf(pdf_url: str, output_path: str, *, max_bytes: int = 32 * 1024 * 1024) -> None:
    """Fetch a bounded PDF atomically; never follow a destination symlink."""
    require_external_access("paper PDF download")
    output = Path(output_path)
    if output.is_symlink():
        raise ValueError("PDF destination must not be a symlink")
    print(f"Downloading PDF to {output_path} ...")
    fetched = safe_fetch(pdf_url, max_bytes=max_bytes, timeout_seconds=60)
    if fetched.status != 200 or not fetched.body.startswith(b"%PDF-"):
        raise NetworkFetchError("Paper download did not return a successful PDF response "
                                f"(HTTP {fetched.status}{', but not a PDF' if fetched.status == 200 else ''})")
    if not fetched.length_known and b"%%EOF" not in fetched.body[-2048:]:
        raise NetworkFetchError("The connection closed before the whole PDF arrived; nothing was saved")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".p2b-download-", dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(fetched.body)
            handle.flush()
            os.fsync(handle.fileno())
        if output.is_symlink():
            raise ValueError("PDF destination became a symlink")
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Downloaded: {size_mb:.1f} MB")


def find_and_download(
    query: str,
    task_id: str,
    output_dir: str = "./papers",
    auto: bool = False,
    max_results: int = 10,
    min_similarity: float = 0.75,
) -> Optional[str]:
    """
    Search arXiv for a paper, optionally confirm with user, and download PDF.
    Returns the output path on success, None on failure. ``query`` is a title,
    with or without authors, or one arXiv identifier or address.

    In ``auto`` mode, results are re-ranked by title similarity against the
    query title rather than blindly picking arxiv's #1 -- arxiv's relevance
    sort is unreliable for short title-style queries (a single noisy hit can
    bump the real paper out of the top slot).
    """
    if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", task_id):
        raise ValueError("task_id must be a bounded alphanumeric identifier with underscores or hyphens")
    if not isinstance(query, str) or not query.strip() or len(query) > 4096:
        raise ValueError("arXiv query must contain between 1 and 4096 characters")
    if isinstance(min_similarity, bool) or not isinstance(min_similarity, (int, float)) or not 0 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between zero and one")
    title_query, author_hint = _split_query(query)

    # Strategy: title-field search first (high precision for known titles),
    # fall back to free-text if it returns nothing.
    identifier = _arxiv_id(query)
    if identifier:
        # The user named one exact paper, so accept that paper or nothing.
        results = [r for r in search_arxiv(identifier, max_results=max_results)
                   if r["arxiv_id"].lower() == identifier or re.sub(r"v\d+$", "", r["arxiv_id"].lower()) == identifier]
    else:
        # A double quote inside the title would end the quoted phrase early.
        phrase = " ".join(title_query.replace('"', " ").split())
        ti_query = f'ti:"{phrase}"'
        surnames = [name for name in author_hint.split() if len(name.strip(".")) > 1]
        if surnames:
            ti_query += f" AND au:{surnames[-1]}"
        results = search_arxiv(ti_query, max_results=max_results)
        if not results:
            cleaned_query = _free_text(f"{title_query} {author_hint}".strip()) or title_query
            _safe_print(f"[search] ti: returned 0 results, falling back to free-text: {cleaned_query!r}")
            results = search_arxiv(cleaned_query, max_results=max_results)

    if not results:
        _safe_print(f"No results found for query: {query}")
        return None

    if auto and identifier:
        selected = results[0]
        _safe_print(f"\n[auto] {selected['arxiv_id']}: {selected['title'][:90]}")
    elif auto:
        norm_author = author_hint.lower()
        scored, reasons = [], {}
        for r in results:
            title_sim, reasons[id(r)] = _title_similarity(title_query, author_hint, r)
            author_bonus = 0.1 if norm_author and any(
                norm_author in a.lower() for a in r["authors"]
            ) else 0.0
            scored.append((title_sim + author_bonus, title_sim, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_title_sim, selected = scored[0]
        _safe_print(f"\n[auto] best match: {selected['title'][:90]}")
        _safe_print(f"[auto] title-similarity={best_title_sim:.2f}  combined={best_score:.2f}")
        if best_title_sim < min_similarity:
            _safe_print(f"[auto] ABORT: best match below similarity threshold "
                  f"({best_title_sim:.2f} < {min_similarity})."
                  + (f" In the best match, {reasons[id(selected)]}." if reasons[id(selected)] else ""))
            _safe_print(f"[auto] top candidates:")
            for sc, ts, r in scored[:5]:
                _safe_print(f"   sim={ts:.2f}  {r['title'][:90]}")
            return None
    else:
        display_results(results)
        print(f"\nSelect a paper [1-{len(results)}] or 0 to skip: ", end="")
        try:
            choice = int(input().strip()) - 1
        except (ValueError, EOFError):
            print("Invalid input, skipping.")
            return None
        if choice < 0 or choice >= len(results):
            print("Skipped.")
            return None
        selected = results[choice]
        _safe_print(f"\nSelected: {selected['title']}")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{task_id}.pdf")
    download_pdf(selected["pdf_url"], output_path)

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Search arXiv and download a paper PDF."
    )
    parser.add_argument("query", help="Paper title and/or author names, or an arXiv ID or address")
    parser.add_argument("--task-id", required=True, help="Task ID for naming the output PDF")
    parser.add_argument("-o", "--output-dir", default="./papers", help="Output directory (default: ./papers)")
    parser.add_argument("--auto", action="store_true", help="Auto-select first result")
    parser.add_argument("--max-results", type=int, default=5, help="Max search results (default: 5)")
    args = parser.parse_args()

    result = find_and_download(
        query=args.query,
        task_id=args.task_id,
        output_dir=args.output_dir,
        auto=args.auto,
        max_results=args.max_results,
    )
    if result:
        print(f"\nPDF saved to: {result}")
    else:
        print("\nNo PDF downloaded.")
        sys.exit(1)


if __name__ == "__main__":
    main()
