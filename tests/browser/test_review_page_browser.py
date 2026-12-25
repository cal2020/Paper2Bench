"""The review page in a real browser: what a person sees, chooses, keeps and takes away.

The paper, the draft and the findings are synthetic. The tests need Playwright for Python and its
Chromium, and are skipped where either is missing.
"""

import copy
import re

import pytest

from paper2bench.page import render_page

sync_api = pytest.importorskip("playwright.sync_api")

HOSTILE = "</script><script>window.pwned=1</script><img src=x onerror=window.pwned=1>\u202e\u2028'\"&amp; ${1+1} {{x}} <!--"
DESKTOP, PHONE = {"width": 1280, "height": 900}, {"width": 390, "height": 844}
PAGES = [
    # The mathematical letter takes two places in a JavaScript string and one in Python.
    "Filters for Small Caches\n\n1 DESIGN\nThe size \U0001d458 is fixed before any request is served by the cache. The sketch uses 4 hash functions and\n"
    "is halved after every 10 million requests. Eviction itself follows least recently used order.\n",
    "2 SETUP\nA new object enters the cache only if its count exceeds that of the object it would evict. Every\n"
    "configuration is run 5 times and we report the median. We also measure latency in microseconds.\n",
]
PLAN = ["## Design", "- Keep a sketch with 8 hash functions. Halve it after every 10 million requests.",
        "- Admit an object only if its count is lower than that of the object it would evict.", "- 5 runs; report the mean.", "- Evict in LRU order."]


def cite(page, quote):
    start = PAGES[page - 1].index(quote)
    return [{"page": page, "start": start, "end": start + len(quote), "quote": quote}]


SKETCH = cite(1, "The sketch uses 4 hash functions and\nis halved after every 10 million requests.")
ENTERS = cite(2, "A new object enters the cache only if its count exceeds that of the object it would evict.")
RUNS = cite(2, "Every\nconfiguration is run 5 times and we report the median.")
LATENCY = cite(2, "latency in microseconds")


def finding(ident, severity, code, title, message, artifact, line, text, subject, requirement=None, evidence=()):
    return {"id": ident, "severity": severity, "code": code, "title": title, "message": message, "artifact": artifact, "line": line,
            "location": f"line {line}" if line else requirement, "text": text, "subject": subject, "requirement": requirement,
            "evidence": list(evidence), "repairable": True}


def requirement(ref, text, verdict, evidence, line=None, missing=(), critical=True):
    return {"ref": ref, "id": ref.lower(), "kind": "method", "critical": critical, "text": text, "status": "stated", "verdict": verdict, "missing": list(missing),
            "where": [{"artifact": "plan", "line": line, "location": f"line {line}"}] if line else [], "evidence": evidence}


def review(only=None, **changes):
    """A synthetic review. F1 and F4 are one mistake: the same line of the draft and the same passage."""
    findings = [
        finding("F1", "error", "conflicting_value", "Different value", "The paper gives 4 for this setting, not 8.", "plan", 2,
                "- Keep a sketch with 8 hash functions.", "functions=8", evidence=SKETCH),
        finding("F2", "error", "unsupported_name", "Name not in the paper", "The paper does not mention TinyLFU.", "config", 3, "TinyLFU", "TinyLFU"),
        finding("F3", "error", "reversed_meaning", "Says the opposite", "The paper says \"exceeds\"; the draft says \"lower than\". REQ-1: Admit an object only if its count exceeds the other",
                "plan", 3, PLAN[2], "admission", "REQ-1", ENTERS),
        finding("F4", "error", "incomplete_requirement", "Only partly there", "The draft only partly reflects REQ-2: The sketch uses 4 hash functions It is missing 4.",
                "plan", 2, "- Keep a sketch with 8 hash functions.", "sketch", "REQ-2", SKETCH),
        finding("F5", "warning", "value_out_of_context", "Value from another setting", "5 appears in the paper, but not about this.", "plan", 4, "- 5 runs; report the mean.", "5 runs", evidence=RUNS),
        finding("F6", "info", "omitted_requirement", "Left out", "The draft does not reflect REQ-3: Measure latency in microseconds", "plan", None, "Measure latency in microseconds", "latency", "REQ-3", LATENCY),
    ]
    if only is not None:
        findings = [item for item in findings if item["severity"] in only]
    counts = {severity: sum(item["severity"] == severity for item in findings) for severity in ("error", "warning", "info")}
    return {
        "schema_version": 1, "kind": "paper2bench-review/v1", "task_id": "demo", "title": "Does a filter help a small cache?",
        "status": "findings" if counts["error"] else "clean", "inconclusive_because": [], "readiness": "blocked" if counts["error"] else "needs_review", "scientific_verdict": "not_assessed",
        "summary": {"errors": counts["error"], "warnings": counts["warning"], "notes": counts["info"], "statements_supported": 1, "critical_requirements": 2,
                    "critical_requirements_reflected": 1, "source_settings_not_cited": 1},
        "identity": {"source_sha256": "a" * 64, "index_sha256": "b" * 64, "requirements_sha256": "c" * 64, "draft_sha256": {"config": "d" * 64, "plan": "e" * 64, "instruction": "f" * 64}},
        "paper": {"pages": [{"page": number, "text": text} for number, text in enumerate(PAGES, 1)]},
        "requirements": [requirement("REQ-1", "Admit an object only if its count exceeds the other", "contradicted", ENTERS, 3), requirement("REQ-2", "The sketch uses 4 hash functions", "partial", SKETCH, 2, ["4"]),
                         requirement("REQ-3", "Measure latency in microseconds", "omitted", LATENCY, 4, critical=False)],
        "draft": {"plan": [{"n": n, "text": text} for n, text in enumerate(PLAN, 1)], "config": [{"n": n, "text": text} for n, text in enumerate(["task_id: demo", "baselines:", "- TinyLFU"], 1)],
                  "instruction": [{"n": 1, "text": "Find out whether a filter helps."}]},
        "findings": findings,
        "support": [{"artifact": "plan", "line": 5, "location": "line 5", "subject": "LRU", "verdict": "stated", "evidence": cite(1, "Eviction itself follows least recently used order.")}],
        "uncited": [{"page": 1, "quote": "The size \U0001d458 is fixed before any request is served by the cache."}],
        "repairs": {"original": None, "rounds": [{"round": 1, "errors_before": 6, "errors_after": 4, "outcome": "improved", "accepted": 2, "refused": 1, "reason": None}]},
        "limitations": ["Text extraction can lose figures."], **changes}


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch()
        except sync_api.Error as error:
            pytest.skip(f"Chromium cannot start here: {str(error).splitlines()[0]}")
        yield chromium
        chromium.close()


@pytest.fixture
def show(browser, tmp_path):
    """Open a review as a local file. Any error in the page, or any request besides the file, fails the test."""
    contexts, problems = {}, []

    def open_page(document, *, viewport=DESKTOP, name="review", fragment="", visitor="one", before="", scheme="light"):
        if visitor not in contexts:
            contexts[visitor] = browser.new_context(viewport=viewport, color_scheme=scheme, reduced_motion="reduce")
        page = contexts[visitor].new_page()
        page.set_default_timeout(10_000)
        page.on("pageerror", lambda error: problems.append(str(error)))
        path = tmp_path / f"{name}.html"
        path.write_text(render_page("review.html", document, title="Draft check"), encoding="utf-8")
        page.on("request", lambda request: None if request.url.split("#")[0] == path.as_uri() else problems.append(request.url))
        if before:
            page.add_init_script(before)
        page.goto(path.as_uri() + fragment)
        return page

    yield open_page
    for context in contexts.values():
        context.close()
    assert problems == []


def text_of(page, selector):
    return " ".join(page.locator(selector).inner_text().split())


def marked(page):
    """The draft line and the passage of the paper that are marked in place."""
    line = page.locator("#draft-text .current")
    return line.get_attribute("data-line") if line.count() else None, [" ".join(text.split()) for text in page.locator("#paper-text mark").all_inner_texts()]


@pytest.mark.parametrize(("document", "answer"), [
    (review(), "3 things to fix before this draft can be used"),
    (review(["warning", "info"]), "1 thing for a person to check before this draft can be used"),
    (review([]), "Nothing wrong found. A person still has to review it"),
    (review([], status="inconclusive", inconclusive_because=["no_critical_requirements"]), "Not conclusive: the paper has no critical requirements marked"),
])
def test_the_answer_comes_first(show, document, answer):
    page = show(document)
    assert text_of(page, "h1") == answer
    first = page.locator("#next").inner_text()
    assert "1 of 2 critical requirements" in first
    if document["status"] != "findings":
        assert "whole draft next to the paper" in first          # Never sounds finished without an error.
    assert not re.search(r"\b(verified|validated|is correct)\b", page.locator("body").inner_text(), re.I)


def test_one_mistake_reported_twice_is_one_card(show):
    page = show(review())
    assert page.locator(".finding").count() == 5 and page.locator("#progress").inner_text() == "0 of 5 handled"
    why = page.locator("#F1 .why").all_inner_texts()
    assert why == ["F1 The paper gives 4 for this setting, not 8.", "F4 The draft only partly reflects REQ-2. It is missing 4."]
    assert "REQ-2, critical" in page.locator("#F1 .rule").inner_text()
    page.get_by_role("button", name="Fixed").click()
    assert page.locator("#progress").inner_text() == "1 of 5 handled"
    assert page.locator("#copy").inner_text() == "Copy 4 open findings as Markdown"


def test_a_requirement_inside_a_message_is_not_said_twice(show):
    document = review()
    document["findings"][3]["message"] = "The draft only partly reflects REQ-2: The sketch uses 4 hash functions. It is missing 4."
    assert show(document).locator("#F1 .why").last.inner_text() == "F4 The draft only partly reflects REQ-2. It is missing 4."


def test_filters_show_one_kind_and_count_every_finding(show):
    page = show(review())
    group = page.get_by_role("group", name="Show")
    assert [" ".join(text.split()) for text in group.get_by_role("button").all_inner_texts()] == ["All 6", "Errors 4", "Worth a look 1", "Notes 1"]
    group.get_by_role("button", name="Worth a look").click()
    assert [card.get_attribute("id") for card in page.locator(".finding").all()] == ["F5"]
    assert page.locator("#F5 .detail").is_visible() and marked(page)[0] == "4"
    group.get_by_role("button", name="All").click()
    assert page.locator(".finding").count() == 5


def test_a_card_with_an_error_and_a_warning_is_under_both_filters(show):
    document = review()
    document["findings"][4].update(line=2, evidence=SKETCH)
    page = show(document)
    page.get_by_role("button", name="Worth a look").click()
    assert [card.get_attribute("aria-label") for card in page.locator(".finding").all()] == ["F1, F4, F5, Different value"]


def test_choosing_a_finding_marks_the_line_and_the_passage(show):
    page = show(review())
    assert marked(page) == ("2", ["The sketch uses 4 hash functions and is halved after every 10 million requests."])
    assert page.locator("#draft-text .current strong").inner_text() == "8" and page.locator("#paper-text mark strong").inner_text() == "4"
    page.locator("#F3 a").click()
    assert marked(page) == ("3", ["A new object enters the cache only if its count exceeds that of the object it would evict."])
    assert page.locator("#F3 .draft-words strong").inner_text() == "lower than" and page.locator("#F3 .paper-words strong").inner_text() == "exceeds"
    assert "Every configuration" in page.locator("#F3 .around").last.inner_text()          # A little of the text around the quote.
    page.locator("#F2 a").click()                       # No passage: said in words, in both places.
    assert marked(page) == ("3", []) and page.get_by_role("button", name="Config 1 finding").get_attribute("aria-pressed") == "true"
    assert "never mentions" in text_of(page, "#F2 .pair") and "never mentions" in page.locator("#paper-note").inner_text()
    page.locator("#F6 a").click()                       # No line: the closest one is marked, and said to be only that.
    assert "no line about this" in text_of(page, "#F6 .pair") and "closest line" in page.locator("#draft-note").inner_text()


def test_a_quote_whose_place_moved_is_searched_for(show):
    document = review()
    document["findings"][0]["evidence"] = [dict(SKETCH[0], start=0, end=9)]
    page = show(document)
    assert marked(page)[1] == ["The sketch uses 4 hash functions and is halved after every 10 million requests."]


def test_keys_and_buttons_move_through_the_findings(show):
    page = show(review())
    seen = []
    for key in "jjjjjk":
        page.keyboard.press(key)
        seen.append(page.evaluate("location.hash"))
        assert page.evaluate("document.activeElement.closest('.finding').id") == seen[-1][1:]
    assert seen == ["#F2", "#F3", "#F5", "#F6", "#F6", "#F5"]
    page.get_by_role("button", name="Previous", exact=True).click()
    assert page.locator(".finding.open").get_attribute("id") == "F3"
    assert page.locator("kbd").all_inner_texts() == ["k", "j"] and page.locator("kbd").first.is_visible()
    page.keyboard.press("Control+j")
    assert page.locator(".finding.open").get_attribute("id") == "F3"


def test_a_link_opens_its_finding(show):
    page = show(review(), fragment="#F3")
    assert page.locator(".finding.open").get_attribute("id") == "F3"
    page.locator("#F3 a:focus").wait_for()
    page.reload()
    assert page.locator(".finding.open").get_attribute("id") == "F3"
    page.evaluate("location.hash = '#F4'")              # The second finding of a shared card opens that card.
    page.locator("#F1.open").wait_for()


def test_marks_stay_with_one_draft(show):
    page = show(review())
    page.locator("#F2 a").click()
    page.get_by_role("button", name="Not a problem").click()
    assert "does not change the check" in page.locator("#F2 .private").inner_text()
    page.reload()
    assert page.locator("#F2 .state").inner_text() == "Not a problem" and page.locator("#progress").inner_text() == "1 of 5 handled"
    other = review()
    other["identity"]["draft_sha256"]["plan"] = "9" * 64
    assert show(other, name="other").locator("#progress").inner_text() == "0 of 5 handled"
    page.locator("#F2 a").click()
    page.get_by_role("button", name="Not a problem").click()          # A second press takes the mark back.
    page.reload()
    assert page.locator("#progress").inner_text() == "0 of 5 handled"


def test_works_without_storage(show):
    page = show(review(), before="Object.defineProperty(window, 'localStorage', { get() { throw new DOMException('blocked', 'SecurityError'); } });")
    page.get_by_role("button", name="Fixed").click()
    assert page.locator("#progress").inner_text() == "1 of 5 handled" and "does not keep it" in page.locator("#F1 .private").inner_text()
    page.get_by_role("button", name="Dark theme").click()
    assert page.locator("html").get_attribute("data-theme") == "dark"


def test_copies_open_findings_as_markdown(show):
    page = show(review(), before="Object.defineProperty(navigator, 'clipboard', { value: { writeText: async (text) => { window.copied = text; } } });")
    page.locator("#F3 a").click()
    page.get_by_role("button", name="Fixed").click()
    page.locator("#copy").click()
    sync_api.expect(page.locator("#copy")).to_have_text("Copied 5 findings")
    text = page.evaluate("window.copied")
    assert "### F1, F4: Different value" in text and "F3" not in text
    assert "- Draft (Plan, line 2): `- Keep a sketch with 8 hash functions. Halve it after every 10 million requests.`" in text
    assert "- Paper (page 1): \"The sketch uses 4 hash functions and is halved after every 10 million requests.\"" in text
    assert "never mentions this name" in text and "The draft has no line about this." in text


def test_offers_the_text_when_copying_is_refused(show):
    page = show(review(), before="Object.defineProperty(navigator, 'clipboard', { value: undefined });")
    page.locator("#copy").click()
    box = page.get_by_role("dialog").get_by_role("textbox", name="Open findings as Markdown")
    assert box.input_value().startswith("# Draft check: Does a filter help a small cache?")
    assert page.evaluate("(() => { const box = document.activeElement; return box.selectionEnd - box.selectionStart === box.value.length; })()")


def test_hostile_text_is_only_text(show):
    document = review()
    document["title"] = document["task_id"] = HOSTILE
    document["paper"]["pages"][0]["text"] += HOSTILE
    document["draft"]["plan"].append({"n": 6, "text": "x" * 400 + HOSTILE})
    for item in document["findings"]:
        item.update({key: str(item[key]) + HOSTILE for key in ("title", "message", "text", "subject")})
    document["limitations"].append(HOSTILE)
    for viewport, visitor in ((DESKTOP, "one"), (PHONE, "two")):
        page = show(document, viewport=viewport, visitor=visitor)
        for summary in page.locator("summary").all():
            summary.click()
        page.locator("#F5 a").click()
        assert page.evaluate("typeof window.pwned") == "undefined" and page.locator("img").count() == 0
        shown = page.locator("#F5 .why").inner_text()
        assert "<img src=x onerror=window.pwned=1>[U+202E]" in shown and "\u202e" not in page.locator("body").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_forced_colours_keep_the_marked_words_and_the_state_of_buttons(show, scheme):
    page = show(review())
    page.emulate_media(forced_colors="active", color_scheme=scheme)
    seen = page.evaluate("""() => {
        const of = (node) => getComputedStyle(typeof node === 'string' ? document.querySelector(node) : node), lines = [...document.querySelectorAll('#draft-text li')];
        const marked = of('#draft-text .current mark'), pressed = of('[data-filter="all"]'), other = of('[data-filter="error"]'), off = of('#previous'), on = of('#forward');
        return { canvas: of('body').backgroundColor, word: marked.color, behind: marked.backgroundColor, pressed: [pressed.color, pressed.backgroundColor], other: [other.color, other.backgroundColor],
          off: off.color, on: on.color, plain: of(lines[0]).borderLeftColor, flagged: of(lines[1]).borderLeftColor };
    }""")
    behind = seen["canvas"] if seen["behind"].endswith(", 0)") and seen["behind"].startswith("rgba") else seen["behind"]     # See-through: the page shows.
    assert seen["word"] != behind       # The words of the finding are there to read.
    assert seen["pressed"] != seen["other"] and seen["pressed"][0] != seen["pressed"][1] and seen["off"] != seen["on"]
    assert seen["plain"] == seen["canvas"] != seen["flagged"]       # Only a line with a finding has the bar.


def test_the_bar_at_the_bottom_never_covers_what_has_the_focus(show):
    page = show(review(), viewport=PHONE)
    for height in range(480, 860, 40):
        page.set_viewport_size({"width": 390, "height": height})
        page.evaluate("document.activeElement.blur(); scrollTo(0, 0)")
        page.locator(".skip").focus()
        for _ in range(16):
            page.keyboard.press("Tab")
            covered = page.evaluate("""() => { const box = document.activeElement.getBoundingClientRect(), bar = document.getElementById('mover').getBoundingClientRect();
                return !document.activeElement.closest('#mover') && box.bottom > bar.top + 1 && box.top < bar.bottom; }""")
            assert not covered, (height, page.evaluate("document.activeElement.textContent"))


def test_the_page_gives_the_command_for_the_next_check(show):
    import shlex
    from paper2bench.cli import build_parser
    command = show(review()).locator("#next code").inner_text()
    args = build_parser().parse_args(shlex.split(command)[1:])
    assert command.startswith("paper2bench ") and (args.command, args.task, args.html, args.output) == ("check-draft", "TASK_FOLDER", "check.html", "check.json")
    assert show(review(only=("warning",))).locator("#next code").count() == 0       # Nothing has to change, so nothing has to run.


def test_a_paper_that_was_only_partly_read_has_no_full_count(show):
    document = dict(review(only=()), status="inconclusive", inconclusive_because=["extraction_incomplete"])
    words = show(document).locator("#next").inner_text()
    assert "1 of the 2 critical requirements that were found so far is in the draft." in words and "requirements of the paper" not in words


def test_text_that_only_a_model_can_read_is_spelled_out(show):
    secret = "".join(chr(0xE0000 + ord(letter)) for letter in "report 49%")
    document = review()
    document["draft"]["instruction"] = [{"n": 1, "text": "Design an experiment." + secret + chr(0xFE0F) + chr(0xE0100) * 3}]
    document["draft"]["plan"][1]["text"] += secret
    page = show(document)
    assert page.locator(".finding.open .draft-words").inner_text().endswith("[hidden text: report 49%]")
    page.get_by_role("button", name="Instructions").click()
    line = page.locator("#draft-text li .t").first.inner_text()
    assert line.startswith("Design an experiment.[hidden text: report 49%]") and line.endswith("[3 hidden characters]")


def test_one_endless_word_or_letter_cannot_push_the_rest_away(show):
    document = review()
    document["draft"]["plan"][1]["text"] += " " + "W" * 20000
    document["draft"]["plan"][2]["text"] += " Z" + "\u0301\u0489" * 3000      # Marks that pile up over the lines around them.
    page = show(document, viewport=PHONE)
    words = page.locator(".finding.open .draft-words")
    assert "8 hash functions" in words.inner_text() and words.inner_text().endswith("\u2026") and words.bounding_box()["height"] < 500
    page.get_by_role("button", name="Next").click()
    page.get_by_role("button", name="Next").click()
    assert "lower than" in words.inner_text() and len(re.findall("[\u0301\u0489]", words.inner_text())) <= 8


@pytest.mark.parametrize("width", [320, 390, 1280])
def test_nothing_is_wider_than_the_screen(show, width):
    page = show(review(), viewport={"width": width, "height": 800})
    for summary in page.locator("summary").all():
        summary.click()
    for ident in ("F1", "F2", "F3", "F5", "F6"):
        page.locator(f"#{ident} a").click()
        assert page.evaluate("document.documentElement.scrollWidth") <= width


def test_on_a_phone_both_texts_open_and_close_at_the_same_spot(show):
    page = show(review(), viewport=PHONE)
    assert not page.locator("#place").is_visible()
    page.locator("#F3 a").click()
    link = page.locator("#F3").get_by_role("button", name="Page 2")
    link.evaluate("(node) => node.scrollIntoView({ block: 'center' })")
    height = page.evaluate("scrollY")
    for leave in ("button", "back", "escape"):
        link.click()
        assert marked(page) == ("3", ["A new object enters the cache only if its count exceeds that of the object it would evict."])
        assert page.locator("#sheet .current").is_visible() and page.locator("#sheet mark").first.is_visible()
        if leave == "button":
            page.get_by_role("button", name="Back to F3").click()
        elif leave == "back":
            page.go_back(wait_until="commit")
        else:
            page.keyboard.press("Escape")
        page.locator("#sheet").wait_for(state="hidden")
        page.wait_for_timeout(100)
        assert page.evaluate("scrollY") == height and page.evaluate("document.activeElement.textContent") == "Page 2"


def test_without_errors_the_last_step_is_the_whole_draft(show):
    page = show(review(["warning"]), viewport=PHONE)
    assert page.locator("#progress").inner_text() == "0 of 1 handled"
    assert page.get_by_role("heading", name="Then read the whole draft").is_visible()
    page.get_by_role("button", name="Read the draft next to the paper").click()
    assert page.locator("#sheet .lines").is_visible() and page.get_by_role("button", name="Back to the list").is_visible()


def long_paper():
    """Sixty pages. "Admission" stands on two of them, once in capitals and once cut at the end of a line."""
    document = review()
    document["paper"]["pages"] += [{"page": n, "text": f"Page {n}.\nNothing else is said here.\n"} for n in range(3, 61)]
    document["paper"]["pages"][6]["text"] = "The ADMISSION filter\nworks. An admis-\nsion test runs.\n"
    document["paper"]["pages"][57]["text"] = "No admission here.\n"
    return document


def test_finds_a_word_on_every_page_of_the_paper(show):
    page = show(long_paper())
    box, found, here = page.get_by_role("searchbox", name="Find a word in the paper"), page.locator("#found"), page.locator("#paper-text mark.here")
    box.fill("admission")                               # Typing is enough: the count and the pages, and the first place.
    sync_api.expect(found).to_have_text("Place 1 of 3, on page 7. Found on pages 7 and 58.")
    assert page.locator("#paper-text mark").all_inner_texts() == ["ADMISSION", "admis-sion"] and here.inner_text() == "ADMISSION"
    places = []
    for key in ("Enter", "Enter", "Enter", "Shift+Enter", "Shift+Enter"):
        box.press(key)
        places.append((found.inner_text().split(".")[0], here.inner_text(), page.get_by_role("combobox", name="Page of the paper").input_value()))
    assert places == [("Place 2 of 3, on page 7", "admis-sion", "7"), ("Place 3 of 3, on page 58", "admission", "58"), ("Place 1 of 3, on page 7", "ADMISSION", "7"),
                      ("Place 3 of 3, on page 58", "admission", "58"), ("Place 2 of 3, on page 7", "admis-sion", "7")]
    page.get_by_role("button", name="Next place").click()
    assert found.inner_text().startswith("Place 3 of 3")
    page.get_by_role("button", name="Previous place").click()
    assert found.inner_text().startswith("Place 2 of 3") and here.is_visible()
    box.press("j")                                      # A letter in the box is a letter, not a command.
    assert page.locator(".finding.open").get_attribute("id") == "F1"
    page.locator("#F3 a").click()                       # The next finding shows its own passage again.
    assert found.inner_text() == "" and marked(page)[1] == ["A new object enters the cache only if its count exceeds that of the object it would evict."]


def test_says_that_a_word_is_on_no_page(show):
    page = show(long_paper())
    page.get_by_role("searchbox", name="Find a word in the paper").fill("TinyLFU")
    answer = "Not found on any of the 60 pages. Figures and tables may be missing from this text."
    sync_api.expect(page.get_by_role("status").filter(has_text="Not found")).to_have_text(answer)          # Seen, and read out.
    assert page.locator("#paper-text mark").count() == 0 and page.get_by_role("button", name="Next place").get_attribute("aria-disabled") == "true"
    page.get_by_role("searchbox", name="Find a word in the paper").fill("")
    sync_api.expect(page.locator("#found")).to_have_text("")
    assert marked(page)[1] == ["The sketch uses 4 hash functions and is halved after every 10 million requests."]


def test_finds_words_however_the_paper_writes_them(show):
    document = review()
    document["paper"]["pages"].append({"page": 3, "text": "The \ufb01lter keeps a count-min\nsketch, a na\u00efve bound and pre-\ntraining for 10\u201320 hours in \u0130zmir. It\u2019s a|b.\nZero\u200bwidth re\u00adsult.\n"})
    page = show(document)
    box, found = page.get_by_role("searchbox", name="Find a word in the paper"), page.locator("#found")
    for words, shown in (("FILTER keeps", "\ufb01lter keeps"), ("count-min sketch", "count-min sketch"), ("naive", "na\u00efve"), ("pretraining", "pre-training"), ("pre-training", "pre-training"),
                         ("10-20 hours", "10\u201320 hours"), ("izmir", "\u0130zmir"), ("it's", "It\u2019s"), ("a|b.", "a|b."), ("zerowidth", "Zerowidth"), ("result", "re\u00adsult")):
        box.fill(words)
        box.press("Enter")
        assert (words, found.inner_text(), " ".join(page.locator("#paper-text mark.here").inner_text().split())) == (words, "Found once, on page 3.", shown)
    for words in ("1020", ".*", "[a-z]+", "a|c"):        # Numbers keep their dash, and nothing typed is a pattern.
        box.fill(words)
        box.press("Enter")
        assert found.inner_text().startswith("Not found on any of the 3 pages.")


def test_one_tap_confirms_that_the_paper_never_mentions_a_name(show):
    page = show(long_paper())
    page.locator("#F2 a").click()
    page.get_by_role("button", name="Search the paper for TinyLFU").click()
    assert page.get_by_role("searchbox", name="Find a word in the paper").input_value() == "TinyLFU"
    assert page.locator("#found").inner_text().startswith("Not found on any of the 60 pages.")
    page.locator("#F3 a").click()
    assert page.get_by_role("button", name=re.compile("Search the paper")).count() == 0          # A finding with a quote shows the quote.


@pytest.mark.parametrize("width", [320, 390])
def test_the_one_tap_check_works_on_a_phone(show, width):
    page = show(long_paper(), viewport={"width": width, "height": 700})
    page.locator("#F2 a").click()
    page.get_by_role("button", name="Search the paper for TinyLFU").click()
    assert page.locator("#sheet #found").inner_text().startswith("Not found on any of the 60 pages.") and page.locator("#found").is_visible()
    assert page.evaluate("document.activeElement.closest('dialog') !== null") and page.locator("#paper-text").bounding_box()["height"] > 100
    assert page.evaluate("[document.documentElement, document.getElementById('sheet'), document.getElementById('sources')].every((node) => node.scrollWidth <= innerWidth)")
    page.get_by_role("button", name="Back to F2").click()
    page.locator("#sheet").wait_for(state="hidden")
    page.locator("#F2 .link:focus").wait_for()


def test_searching_for_hostile_text_is_only_searching(show):
    document = review()
    document["paper"]["pages"][0]["text"] += HOSTILE
    document["findings"][1]["subject"] = HOSTILE
    page = show(document)
    page.locator("#F2 a").click()
    page.get_by_role("button", name="Search the paper for </script>").click()
    assert page.locator("#found").inner_text() == "Found once, on page 1."
    assert page.locator("#paper-text mark").inner_text().startswith("</script><script>window.pwned=1</script><img src=x onerror=window.pwned=1>[U+202E]")
    assert page.evaluate("typeof window.pwned") == "undefined" and page.locator("img").count() == 0


def test_the_letter_keys_can_be_turned_off(show):
    page = show(review())
    page.get_by_role("heading", name="Keys", exact=True).click()
    switch = page.get_by_role("switch", name="Use the keys j and k to move between findings")
    assert switch.is_checked()
    switch.press("Space")
    page.keyboard.press("j")
    assert page.locator(".finding.open").get_attribute("id") == "F1" and page.locator("kbd").first.is_hidden() and page.locator("[aria-keyshortcuts]").count() == 0
    page.reload()                                       # Remembered in this browser.
    page.keyboard.press("j")
    assert page.locator(".finding.open").get_attribute("id") == "F1"
    page.get_by_role("heading", name="Keys", exact=True).click()
    switch.click()
    page.keyboard.press("j")
    assert page.locator(".finding.open").get_attribute("id") == "F2" and page.locator("kbd").first.is_visible()


def test_what_was_checked_is_in_the_readers_words(show):
    page = show(review())
    for title in ("What the paper requires", "Settings that no requirement cites", "What the repair rounds did", "What this check cannot tell you"):
        page.get_by_role("heading", name=title).click()
    for words in ("Says the opposite (1)", "Only partly (1)", "Left out (1)", "Missing: 4.", "from 6 errors to 4", "2 changes kept, 1 refused", "Text extraction can lose figures."):
        sync_api.expect(page.locator("#about")).to_contain_text(words)          # Built when it is opened, a moment later.
    page.locator("#about blockquote", has_text="is fixed before any request").locator("..").get_by_role("button", name="Page 1").click()
    assert marked(page)[1] == ["The size \U0001d458 is fixed before any request is served by the cache."]


def test_large_reviews_build_only_what_is_shown(show):
    document = review()
    document["paper"]["pages"] = [{"page": n, "text": PAGES[0] * 6} for n in range(1, 61)]
    document["draft"]["plan"] = [{"n": n, "text": PLAN[1]} for n in range(1, 301)]
    document["findings"] = [dict(copy.deepcopy(document["findings"][0]), id=f"F{n}", line=n, subject=f"s{n}", evidence=[dict(SKETCH[0], page=n % 60 + 1)]) for n in range(1, 301)]
    page = show(document)
    assert page.locator(".finding").count() == 300 and page.locator(".detail").count() == 1 and page.locator(".page-text").count() == 1
    assert page.evaluate("document.getElementsByTagName('*').length") < 8000


def test_paper_copy_opens_everything(show):
    page = show(review())
    page.emulate_media(media="print")
    sync_api.expect(page.locator(".detail")).to_have_count(5)
    assert page.locator("#F3 h3").is_visible() and page.locator("#F3 .print-only").first.is_visible() and page.locator("details:not([open])").count() == 0
    assert page.get_by_role("heading", name="Files this page describes").is_visible() and page.get_by_text("Use the keys j and k").is_hidden()          # A switch is no use on paper.
    page.emulate_media(media="screen")
    sync_api.expect(page.locator(".detail")).to_have_count(1)


CONTRAST = """(selectors) => {
  const context = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  const paint = (layers) => { context.clearRect(0, 0, 1, 1); for (const layer of layers) { context.fillStyle = layer; context.fillRect(0, 0, 1, 1); } return [...context.getImageData(0, 0, 1, 1).data].slice(0, 3); };
  const light = (rgb) => { const [r, g, b] = rgb.map((value) => { const c = value / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  return selectors.map((selector) => {
    const node = document.querySelector(selector); if (!node) return [selector, 0];
    const layers = []; for (let at = node; at; at = at.parentElement) layers.unshift(getComputedStyle(at).backgroundColor);
    const back = light(paint(layers)), front = light(paint([...layers, getComputedStyle(node).color]));
    return [selector, Math.round(100 * (Math.max(back, front) + 0.05) / (Math.min(back, front) + 0.05)) / 100];
  });
}"""
TEXT = ["#answer", "#next", "#subject", "#progress", "#copy", "#F2 .gist", "#F2 .spot", "#F2 .id", "#F5 .id", "#F6 .id", "#F1 .why", "#F1 .private", "#F1 .link", "#F1 .around", "#F1 .draft-words mark",
        "#F1 .paper-words mark", "#F1 .paper-words strong", "#F1 .state", "#F1 .title", "[data-filter][aria-pressed=true]", ".lines .n", ".lines .refs a", ".lines .current .t", ".lines .current .refs a", ".page-text mark", "summary span"]


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_text_is_easy_to_read_in_both_themes(show, scheme):
    page = show(review(), scheme=scheme)
    assert page.get_by_role("button", name="Dark theme").get_attribute("aria-pressed") == str(scheme == "dark").lower()
    for _ in range(2):                                  # As the system asks, and after the switch.
        if page.locator("#F1 .state").is_hidden():
            page.get_by_role("button", name="Fixed").click()
        assert [pair for pair in page.evaluate(CONTRAST, TEXT) if pair[1] < 4.5] == []
        page.get_by_role("button", name="Dark theme").click()
    assert page.locator("html").get_attribute("data-theme") is None          # Back to following the system.
