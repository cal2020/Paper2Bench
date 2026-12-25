"""The page of local runs, used the way a person uses it: on a phone and on a desktop, in a real browser."""

import datetime
import json
import re

import pytest

sync_api = pytest.importorskip("playwright.sync_api", reason="Playwright for Python is not installed")

from paper2bench.page import render_page  # noqa: E402

START = 1_780_000_000  # 28 May 2026, 20:26:40 UTC
PHONE, DESKTOP = (390, 844), (1280, 900)
HOSTILE = "</script><script>window.pwned=1</script><img src=x onerror=window.pwned=1>\u202e\u2028'\"&amp; ${1+1} {{PAGE_DATA}} <!--"


def ident(number):
    return f"{number:08x}" * 4


def make_run(number, state="succeeded", *, passed=True, task="linear-fit", kind="execution", took=4.5, attention=None, **more):
    """One run the way the runs document describes it. A higher number is an older run."""
    created, name = START - number * 600, ident(number)
    ended = state not in {"pending", "running", "cancellation_requested"}
    tail = f" --run {name} --runs-dir runs"
    commands = [{"label": "Show this run", "command": "paper2bench status" + tail}]
    if state in {"failed", "blocked"}:
        commands.append({"label": "Try again", "command": "paper2bench resume" + tail})
        attention = attention or "The run failed. What it printed is in execution_result.json, in the folder of its last attempt."
    if state == "reconciling":
        commands.append({"label": "Check the worker", "command": "paper2bench reconcile" + tail})
        attention = attention or "The outcome is unknown. Check the worker, then reconcile this run."
    evaluation = None if state != "succeeded" or passed is None else {
        "profile": "method_output/v1", "pass": passed, "execution": "pass", "method_output": "pass" if passed is True else "fail",
        "scientific_reproduction": "not_assessed", "evaluation_status": "complete",
        "metrics": [{"name": "mse", "value": 0.0042}, {"name": "threshold", "value": 0.01}], "seeds": []}
    value = {"id": name, "kind": kind, "state": state, "active": not ended, "created": created, "updated": created + (took if ended else 0),
             "parent": None, "children": [], "attention": attention, "commands": commands,
             "facts": [{"label": "Task", "value": f"{task}/task_manifest.json"}, {"label": "Seed", "value": 0}, {"label": "Attempts allowed", "value": 3}],
             "budget": [{"name": "wall_seconds", "label": "Wall time (seconds)", "limit": 60, "used": 15, "reserved": 0}],
             "attempts": [] if state == "pending" else [{"id": f"attempt-{number}", "state": state, "created": created, "updated": created + took,
                                                         "reason": "preparation_failed" if state == "blocked" else None, "error_type": None}],
             "evaluation": evaluation, "events": [{"at": created, "kind": "created", "detail": {"parent_run": None}}, {"at": created + took, "kind": state, "detail": {}}]}
    return {**value, **more}


def make_document(*runs, made=START + 60):
    states = [run["state"] for run in runs]
    return {"schema_version": 1, "kind": "paper2bench-runs/v1", "journal": "runs",
            "generated_at": datetime.datetime.fromtimestamp(made, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "totals": {"runs": len(runs), "active": sum(run["active"] for run in runs), "attention": sum(run["attention"] is not None for run in runs),
                       "by_state": {state: states.count(state) for state in sorted(set(states))}}, "runs": list(runs)}


MIXED = [make_run(1, "failed"), make_run(2, "reconciling", task="cache-policy"), make_run(3, passed=False, task="knapsack"), make_run(4), make_run(5, "running"),
         make_run(6, "blocked", attention="The run could not be prepared, so nothing was executed."), make_run(7, "cancelled"), make_run(8, passed=None, kind="authoring"),
         make_run(9, "paused_for_review")]


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            started = playwright.chromium.launch()
        except sync_api.Error as error:
            pytest.skip(f"No browser for Playwright: {str(error).splitlines()[0]}")
        yield started
        started.close()


@pytest.fixture
def show(browser, tmp_path):
    """Open a document as a local file. Script errors, blocked content and network requests fail the test."""
    opened, trouble = [], []

    def go(document, address="", *, size=PHONE, dark=False, before=None, zone="Europe/Istanbul"):
        path = tmp_path / f"runs-{len(opened)}.html"
        path.write_text(render_page("runs.html", document, title="Runs"), encoding="utf-8")
        context = browser.new_context(viewport={"width": size[0], "height": size[1]}, color_scheme="dark" if dark else "light", locale="en-GB",
                                      timezone_id=zone, reduced_motion="reduce", has_touch=size[0] < 700, is_mobile=size[0] < 700)
        opened.append(context)
        page = context.new_page()
        page.on("pageerror", lambda error: trouble.append(f"script error: {error}"))
        page.on("console", lambda message: trouble.append(f"console: {message.text}") if message.type == "error" else None)
        page.on("request", lambda request: trouble.append(f"request: {request.url}") if not request.url.startswith(path.as_uri()) else None)
        if before:
            page.add_init_script(before)
        page.goto(path.as_uri() + address)
        return page

    yield go
    for context in opened:
        context.close()
    assert not trouble


def until(page, condition):
    """Wait for a condition. Playwright's own wait evaluates text inside the page, which the content policy forbids."""
    for _ in range(200):
        if page.evaluate(condition):
            return
        page.wait_for_timeout(25)
    raise AssertionError(f"This never became true: {condition}")


def opened(page, number):
    """Wait until the page shows this run, and return its text on one line."""
    until(page, f"location.hash.startsWith('#run={ident(number)}') && document.querySelector('#run-body code[dir=ltr], #run-body dd code') !== null "
                f"&& document.getElementById('run-body').textContent.includes('{ident(number)}')")
    return " ".join(page.locator("#run").inner_text().split())


def rows(page):
    return [" ".join(text.split()) for text in page.locator("#board .run").all_inner_texts()]


def names(page):
    return page.locator("#board .run .task a").all_inner_texts()


@pytest.mark.parametrize("runs, sentence", [
    (MIXED, "3 of 9 runs need you"),
    ([make_run(1, "failed"), make_run(2)], "1 of 2 runs needs you"),
    ([make_run(1, "failed"), make_run(2, "failed")], "All 2 runs need you"),
    ([make_run(1, "running"), make_run(2, "pending"), make_run(3)], "2 runs are still working"),
    ([make_run(1, "running"), make_run(2)], "1 run is still working"),
    ([make_run(1), make_run(2, passed=False), make_run(3, passed=None)], "All 3 runs finished"),
    ([make_run(1), make_run(2, "cancelled")], "Nothing needs you, and nothing is running"),
    ([make_run(1)], "Your one run passed"),
    ([make_run(1, passed=False)], "Your one run did not pass"),
    ([make_run(1, passed=None)], "Your one run finished"),
    ([], "No runs yet"),
])
def test_the_page_says_the_answer_first(show, runs, sentence):
    page = show(make_document(*runs))
    assert page.locator("h1:visible").all_inner_texts() == [sentence]


def test_the_snapshot_has_its_local_time_its_age_and_a_command(show):
    page = show(make_document(*MIXED), before=f"Date.now = () => {(START + 60 + 7500) * 1000}")
    assert re.fullmatch(r"This is a snapshot of the folder runs, made (yesterday|on .*2026) at 23:27, 2 hours ago\.", page.locator("#made-when").inner_text())
    assert page.locator(".made code").inner_text() == "paper2bench runs --runs-dir runs --html runs.html"


def test_a_snapshot_from_the_future_blames_the_clock(show):
    page = show(make_document(make_run(1), made=START), before=f"Date.now = () => {(START - 3600) * 1000}")
    assert "1 h ahead of this device's clock" in page.locator("#made-when").inner_text()


def test_attention_items_say_what_happened_and_give_the_next_command(show):
    page = show(make_document(*MIXED))
    items = page.locator("#needs-list > li")
    assert items.count() == 3
    assert items.locator(".signal").all_inner_texts() == ["Failed", "Outcome unknown", "Could not start"]
    assert items.locator("code").all_inner_texts() == [f"paper2bench {verb} --run {ident(number)} --runs-dir runs" for verb, number in (("resume", 1), ("reconcile", 2), ("resume", 6))]
    assert "The outcome is unknown." in items.nth(1).inner_text() and "nothing was executed" in items.nth(2).inner_text()
    # The list comes first on the page, before the filters and the table.
    assert page.locator("#needs").bounding_box()["y"] < page.locator("#runs").bounding_box()["y"]


def test_the_advice_of_the_record_is_shown_as_it_is(show):
    spent = make_run(1, "blocked", attention="The run used up its budget, so nothing more was executed. Start a new run.")
    seed = make_run(2, "failed", attention="The run failed. A protocol run never repeats a seed. What it printed is in execution_result.json, in the folder of its last attempt.")
    saved = make_run(3, "failed", attention="The run stopped before it finished. Try again: finished steps are kept.")
    spent["commands"][1] = {"label": "Start a new run", "command": f"paper2bench reproduce --run {ident(1)} --runs-dir runs"}
    seed["commands"][1] = {"label": "Show its protocol run", "command": f"paper2bench status --run {ident(9)} --runs-dir runs"}
    page = show(make_document(spent, seed, saved, make_run(4)))
    items = page.locator("#needs-list > li")
    assert items.locator(".cmd-label").all_inner_texts() == ["Start a new run", "Show its protocol run", "Try again"]
    assert items.locator("code").nth(1).inner_text() == seed["commands"][1]["command"]
    # The page adds no advice of its own: one sentence of the record, then its command.
    assert items.locator("p:not(.cmd-note)").all_inner_texts() == [run["attention"] for run in (spent, seed, saved)]


def test_a_page_with_only_some_of_the_runs_says_so(show):
    document = make_document(make_run(1, "failed"), make_run(2))
    document["totals"].update(runs=2300, attention=41)
    page = show(document)
    # The headline counts only what is on the page. The line under it says what is not.
    assert page.locator("#answer").inner_text() == "1 of the 2 runs shown needs you"
    assert page.locator("#partial").inner_text() == "Showing 2 of 2,300 runs. 40 that need you are not on this page."
    assert page.locator("#count-text").inner_text() == "2 runs on this page, newest first"
    document["totals"].update(attention=1)
    assert show(document).locator("#partial").inner_text() == "Showing 2 of 2,300 runs. The others were left out when this page was made."
    none = show({**document, "runs": []})
    assert none.locator("#answer").inner_text() == "No runs are on this page" and none.locator("#empty").is_hidden()
    assert show(make_document(make_run(1))).locator("#partial").is_hidden()


@pytest.mark.parametrize("folder, said", [("runs", True), ("'my runs'", True), ("work/runs", True), ("../runs", True), ("/data/runs", False), ("~/runs", False), ("~/'my runs'", False), ("'/data/my runs'", False)])
def test_the_page_says_where_its_commands_work(show, folder, said):
    """A folder that is not written out in full is only found from the right place."""
    document = make_document(make_run(1, "failed"))
    for item in document["runs"][0]["commands"]:
        item["command"] = item["command"].replace("--runs-dir runs", f"--runs-dir {folder}")
    note = show(document).locator("#made-where")
    assert note.is_visible() == said
    if said:
        assert note.inner_text() == f"The commands on this page work in the folder where {folder} is."


def test_the_command_for_a_new_snapshot_uses_the_folder_of_the_run_commands(show):
    run = make_run(1)
    run["commands"][0]["command"] = f"paper2bench status --run {ident(1)} --runs-dir ~/'my bench'/runs"
    page = show(make_document(run))
    assert page.locator(".made code").inner_text() == "paper2bench runs --runs-dir ~/'my bench'/runs --html runs.html"


def test_many_attention_items_are_shortened_and_lead_to_the_full_list(show):
    page = show(make_document(*[make_run(number, "failed") for number in range(1, 13)]))
    assert page.locator("#needs-list > li").count() == 5
    page.get_by_role("link", name="See all 12 runs that need you").click()
    until(page, "document.getElementById('state').value === 'needs-you'")
    assert page.locator("#board .run").count() == 12 and page.locator("#state").input_value() == "needs-you"


@pytest.mark.parametrize("claim", [False, None, "true", 1, "pass"])
def test_a_finished_run_is_passed_only_when_its_evaluation_says_true(show, claim):
    run = make_run(1)
    run["evaluation"]["pass"] = claim
    page = show(make_document(run, make_run(2, "cancelled")))
    assert "Finished, did not pass" in rows(page)[0] and "Passed" not in page.locator("#list").inner_text()
    page.locator("#board a").first.click()
    text = opened(page, 1)
    assert "Finished, did not pass" in text and "Passed its check No" in text and page.locator("#run .signal.good").count() == 0


def test_a_pass_never_looks_like_a_reproduced_paper(show):
    run = make_run(1, kind="scientific")
    run["evaluation"].update(profile="reproduction/v1", scientific_reproduction="pass")
    text = show(make_document(run), f"#run={ident(1)}").locator("#run").inner_text()
    assert "Met its fixed protocol" in text and "It does not show that the paper's results were reproduced." in text


def test_every_state_has_plain_words_and_an_unknown_one_is_shown_as_it_is(show):
    page = show(make_document(*MIXED), size=DESKTOP)
    assert [text.split("\n")[0] for text in page.locator("#board .run .state").all_inner_texts()] == [
        "Failed", "Outcome unknown", "Finished, did not pass", "Passed", "Working", "Could not start", "Stopped by you", "Finished, not scored", "paused_for_review"]
    assert page.get_by_role("columnheader").all_inner_texts() == ["When", "State", "Task", "Kind", "Score", "How long", "Run"]


def test_a_quiet_run_is_named_as_possibly_stuck(show):
    page = show(make_document(make_run(1, "running"), make_run(2), made=START + 3 * 3600))
    assert "recorded nothing for 3 h 10 min" in page.locator("#quiet").inner_text()
    page.locator("#quiet a").click()
    assert "It may be stuck." in opened(page, 1) and "nothing recorded until this snapshot" in page.locator(".events").inner_text()


def test_filter_and_search_survive_a_reload(show):
    page = show(make_document(*MIXED, make_run(10, task="cache-policy")))
    page.locator("#state").select_option("passed")
    assert page.locator("#count-text").inner_text() == "Showing 2 of 10 runs, newest first"
    page.get_by_role("searchbox", name="Search by task or ID").fill("CACHE")
    assert names(page) == ["cache-policy"]
    until(page, "location.hash.includes('q=CACHE')")
    page.reload()
    assert names(page) == ["cache-policy"] and page.locator("#state").input_value() == "passed" and page.locator("#q").input_value() == "CACHE"
    page.get_by_role("button", name="Show all 10 runs").click()
    assert page.locator("#board .run").count() == 10 and page.locator("#count-text").inner_text() == "10 runs, newest first"
    page.locator("#kind").select_option("authoring")
    assert len(rows(page)) == 1 and "Finished, not scored" in rows(page)[0]
    page.locator("#kind").select_option("")
    page.locator("#q").fill(ident(7)[:8])
    assert len(rows(page)) == 1 and "Stopped by you" in rows(page)[0]


def test_no_match_offers_a_way_back(show):
    page = show(make_document(*MIXED), "#state=stopped&q=nothing-like-this")
    assert page.locator("#count-text").inner_text() == "No run matches this choice." and page.locator("#board").is_hidden()
    page.get_by_role("button", name="Show all 9 runs").click()
    assert page.locator("#board .run").count() == 9
    assert page.evaluate("document.activeElement.id") == "q"


def family():
    seeds = [make_run(number, parent=ident(4), facts=[{"label": "Task", "value": "linear-fit/task_manifest.json"}, {"label": "Seed", "value": 3 - number}]) for number in (1, 2, 3)]
    parent = make_run(4, kind="scientific", children=[run["id"] for run in reversed(seeds)])
    parent["evaluation"].update(profile="reproduction/v1", metrics=[], seeds=[{"seed": 3 - run_number, "status": "succeeded", "run": ident(run_number)} for run_number in (3, 2, 1)])
    return [*seeds, parent, *[make_run(number) for number in range(5, 40)]]


def test_a_child_leads_to_its_parent_and_back(show):
    page = show(make_document(*family()))
    link = page.locator("#board .run a").nth(1)
    link.scroll_into_view_if_needed()
    top = page.evaluate("scrollY")
    link.click()
    opened(page, 2)
    assert page.locator("h1:visible").inner_text() == "linear-fit, seed 1" and page.evaluate("location.hash") == f"#run={ident(2)}"
    assert page.evaluate("[document.activeElement.id, scrollY]") == ["run-title", 0]
    page.get_by_role("link", name=f"linear-fit, run {ident(4)[:8]}").click()
    opened(page, 4)
    seeds = page.locator(".kids a")
    assert seeds.all_inner_texts() == [f"Seed {3 - number}, run {ident(number)[:8]}" for number in (3, 2, 1)]
    seeds.nth(1).click()
    opened(page, 2)
    page.go_back(), page.go_back(), page.go_back()
    until(page, "document.getElementById('run').hidden && document.activeElement.closest('.run') !== null")
    # The list is where it was, and the keyboard is on the run that was opened.
    assert page.locator("#board").is_visible() and abs(page.evaluate("scrollY") - top) < 2
    assert page.evaluate("document.activeElement.closest('.run').run.id") == ident(2)


def test_an_address_reported_twice_keeps_the_place_and_the_focus(show):
    """Going back several steps at once reports the last address once for each step."""
    page = show(make_document(*MIXED))
    page.locator("#board .run a").nth(2).click()
    until(page, "document.activeElement.id === 'run-title'")
    page.go_back()
    until(page, "document.getElementById('run').hidden && document.activeElement.closest('.run') !== null")
    before = page.evaluate("[document.activeElement.closest('.run').run.id, scrollY]")
    page.evaluate("dispatchEvent(new HashChangeEvent('hashchange'))")
    assert page.evaluate("[document.activeElement.closest('.run')?.run.id, scrollY]") == before
    page.locator("#state").select_option("failed")      # A choice changes the address without an event. A link to the first address still works.
    until(page, "location.hash === '#state=failed'")
    page.evaluate("location.hash = '#state='")
    until(page, "document.getElementById('state').value === ''")


def test_a_run_started_from_another_is_not_called_a_part_of_it(show):
    page = show(make_document(make_run(1, parent=ident(2)), make_run(2, children=[ident(1)])), f"#run={ident(2)}")
    assert "Later runs" in page.locator("#run").inner_text() and "Seeds" not in page.locator("#run").inner_text()
    page.get_by_role("link", name=f"Seed 0, run {ident(1)[:8]}").click()
    assert f"Started from linear-fit, run {ident(2)[:8]}" in opened(page, 1)


def test_a_run_that_is_not_in_the_snapshot_is_explained(show):
    page = show(make_document(*MIXED), "#run=missing")
    assert page.locator("h1:visible").inner_text() == "This run is not in the snapshot"
    page.get_by_role("link", name="All runs").click()
    page.locator("#board").wait_for()
    assert page.locator("#board .run").count() == 9
    child = show(make_document(make_run(1, parent=ident(77), children=[ident(78)])), f"#run={ident(1)}")
    assert child.locator("#run").inner_text().lower().count("not in this snapshot") == 2


def test_budget_attempts_and_facts_of_a_run(show):
    budget = [{"name": f"author.{name}", "label": f"Author.{name}", "limit": limit, "used": used, "reserved": held}
              for name, limit, used, held in (("requests", 40, 7, 1), ("input_tokens", 400000, 81234, 0), ("output_tokens", 60000, 71000, 0))]
    page = show(make_document(make_run(1, "failed", kind="authoring", budget=budget, facts=[])), f"#run={ident(1)}")
    text = page.locator("#run").inner_text()
    assert page.locator("h1:visible").inner_text() == "Authoring run"
    for words in ("Author\n", "Model requests\n7 of 40", "1 more set aside", "Input tokens\n81,234 of 400,000", "Over its limit by 11,000", ident(1)):
        assert words in text
    assert page.locator(".bar").count() == 3 and page.locator(".bar i").first.evaluate("node => node.getBoundingClientRect().width / node.parentNode.getBoundingClientRect().width") == pytest.approx(7 / 40, abs=0.01)


def test_the_timeline_uses_local_time_and_shows_gaps(show):
    events = [{"at": START, "kind": "created", "detail": {}}, {"at": START + 5, "kind": "job_intent", "detail": {"container": "p2b-1"}},
              {"at": START + 5 + 7620, "kind": "succeeded", "detail": {}}, {"at": START + 7626, "kind": "something_new", "detail": {}}]
    page = show(make_document(make_run(0, events=events)), f"#run={ident(0)}", zone="America/New_York")
    assert page.locator(".events li").all_inner_texts() == ["16:26:40\nRun created", "16:26:45\nJob sent to the worker\ncontainer: p2b-1", "2 h 7 min, nothing recorded",
                                                            "18:33:45\nFinished", "18:33:46\nsomething_new"]


COPY = "[...document.querySelectorAll('#needs button')][0]"


def test_copy_with_a_clipboard(show):
    page = show(make_document(*MIXED), before="Object.defineProperty(navigator, 'clipboard', {value: {writeText: async (text) => { window.copied = text; }}})")
    button = page.get_by_role("button", name=f"Copy the command: Try again, run {ident(1)[:8]}")
    button.click()
    until(page, "document.getElementById('say').textContent === 'Copied: Try again'")
    assert page.evaluate("copied") == f"paper2bench resume --run {ident(1)} --runs-dir runs" and button.inner_text() == "Copied"


def test_copy_the_older_way(show):
    page = show(make_document(*MIXED), before="Object.defineProperty(navigator, 'clipboard', {value: undefined}); document.execCommand = () => { window.copied = document.activeElement.value; return true; }")
    page.locator("#needs button").first.click()
    until(page, "window.copied")
    assert page.evaluate("copied") == f"paper2bench resume --run {ident(1)} --runs-dir runs"
    assert page.evaluate(f"document.activeElement === {COPY}")


def test_copy_without_any_clipboard_selects_the_command(show):
    page = show(make_document(*MIXED), before="Object.defineProperty(navigator, 'clipboard', {value: undefined}); document.execCommand = () => false;")
    page.locator("#needs button").first.click()
    until(page, "document.getElementById('say').textContent.startsWith('Copying is blocked here.')")
    assert "copy it by hand" in page.locator("#needs-list > li").first.inner_text()
    assert page.evaluate("String(getSelection())").strip() == f"paper2bench resume --run {ident(1)} --runs-dir runs"


def poison(value, name=None):
    if isinstance(value, dict):
        return {key + (HOSTILE if name == "detail" else ""): poison(item, key) for key, item in value.items()}
    if isinstance(value, list):
        return [poison(item, name) for item in value]
    return value + HOSTILE if isinstance(value, str) and name != "generated_at" else value


@pytest.mark.parametrize("size", [PHONE, DESKTOP])
def test_text_from_the_data_is_shown_and_never_run(show, size):
    page = show(poison(make_document(*MIXED)), size=size)
    first = poison(ident(1))
    for _ in range(2):
        assert page.evaluate("window.pwned === undefined && !document.querySelector('main img, main script, main style')")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert "<script>window.pwned=1</script>" in page.locator("main").inner_text()
        page.evaluate("id => { location.hash = new URLSearchParams({run: id}); }", first)
        until(page, "!document.getElementById('run').hidden")
    assert page.locator("#run h1").count() == 1


def test_a_command_with_hidden_characters_cannot_be_copied(show):
    run = make_run(1, "failed", commands=[{"label": "Try again", "command": "paper2bench resume\nrm -rf x \u202egnp"}])
    page = show(make_document(run))
    assert page.locator("#needs code").inner_text() == "paper2bench resume[U+000A]rm -rf x [U+202E]gnp" and page.locator("#needs button").is_disabled()


@pytest.mark.parametrize("width", [320, 390, 768, 1024, 1280])
def test_the_page_never_scrolls_sideways(show, width):
    long = make_run(11, "failed", task="a-task-name-without-a-single-space-" * 12, commands=[{"label": "Try again", "command": "paper2bench resume --run " + "f" * 300}])
    page = show(make_document(*MIXED, long), size=(width, 800))
    for address in ("", f"#run={ident(11)}", f"#run={ident(4)}"):
        page.evaluate("address => { location.hash = address; }", address)
        page.wait_for_timeout(50)
        assert page.evaluate("Math.max(document.documentElement.scrollWidth, document.body.scrollWidth)") <= width


def test_missing_fields_do_not_stop_the_page(show):
    bare = [{"id": ident(1), "state": "succeeded"}, {"id": ident(2), "state": "failed", "attention": "It failed."}, {"id": ident(3)}, {"state": "succeeded", "evaluation": {}},
            {"id": ident(4), "state": "blocked", "created": 1e18, "updated": "x", "facts": None, "events": [{}], "attempts": [{}], "budget": [{}], "evaluation": {}, "commands": [{}]}]
    page = show({"kind": "paper2bench-runs/v1", "runs": bare})
    assert page.locator("h1:visible").inner_text() == "1 of 5 runs needs you" and page.locator("#board .run").count() == 5
    for number in range(5):
        page.locator("#board .run a").nth(number).click()
        page.locator("#run-title").wait_for()
        assert page.locator("#run h1").inner_text() == "Unnamed run"
        page.get_by_role("link", name="All runs").click()
        page.locator("#board").wait_for()


def test_an_empty_journal_explains_the_first_run(show):
    page = show(make_document())
    commands = page.locator("#empty code").all_inner_texts()
    assert commands[0] == "paper2bench doctor --execution" and commands[1].startswith("paper2bench execute --task examples/tasks/linear-fit/task_manifest.json ")
    assert page.locator("#runs").is_hidden() and page.locator("#needs").is_hidden()


def test_two_thousand_runs_open_quickly_and_scroll(show):
    states = ["succeeded"] * 7 + ["failed", "cancelled", "reconciling"]
    page = show(make_document(*[make_run(number, states[number % 10], task=f"task-{number % 40}") for number in range(2000)]), size=DESKTOP)
    assert page.evaluate("performance.timing.domContentLoadedEventEnd - performance.timing.navigationStart") < 2000
    assert page.locator("#count-text").inner_text() == "2,000 runs, newest first" and page.locator("#board .run").count() <= 200
    height = page.evaluate("document.documentElement.scrollHeight")
    page.evaluate("scrollTo(0, document.documentElement.scrollHeight)")
    until(page, f"[...document.querySelectorAll('#board .run')].some((row) => row.run.id === '{ident(1999)}')")
    assert page.locator("#board .run").count() <= 200 and abs(page.evaluate("document.documentElement.scrollHeight") - height) < 400
    assert page.evaluate("() => { const at = performance.now(), box = document.getElementById('q'); box.value = 'task-7'; box.dispatchEvent(new Event('input', {bubbles: true})); return performance.now() - at; }") < 500
    assert page.locator("#count-text").inner_text() == "Showing 50 of 2,000 runs, newest first"


@pytest.mark.parametrize("dark", [False, True])
def test_text_has_enough_contrast(show, dark):
    page = show(make_document(*MIXED, make_run(10, budget=[{"name": "requests", "label": "Requests", "limit": 1, "used": 3, "reserved": 0}])), size=DESKTOP, dark=dark)
    ratios = """() => {
      const rgb = (text) => text.match(/[\\d.]+/g).map(Number), light = (color) => { const [r, g, b] = color.slice(0, 3).map((part) => { part /= 255; return part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
      const found = [];
      for (const node of document.querySelectorAll('main *, header *')) {
        if (!node.checkVisibility() || node.closest('svg') || ![...node.childNodes].some((child) => child.nodeType === 3 && child.textContent.trim())) continue;
        let behind = node; while (behind && (rgb(getComputedStyle(behind).backgroundColor)[3] ?? 1) === 0) behind = behind.parentElement;
        const pair = [light(rgb(getComputedStyle(node).color)), light(rgb(getComputedStyle(behind || document.body).backgroundColor))].sort((a, b) => b - a);
        found.push([(pair[0] + 0.05) / (pair[1] + 0.05), parseFloat(getComputedStyle(node).fontSize), node.className || node.tagName, node.textContent.slice(0, 30)]);
      }
      return found;
    }"""
    for address in ("", f"#run={ident(10)}", f"#run={ident(1)}"):
        page.evaluate("address => { location.hash = address; }", address)
        page.wait_for_timeout(50)
        found = page.evaluate(ratios)
        assert len(found) > 20 and [item for item in found if item[0] < 4.5 or item[1] < 12] == []


def test_the_theme_follows_the_system_until_it_is_switched(show):
    background = "getComputedStyle(document.body).backgroundColor"
    page = show(make_document(*MIXED), dark=True)
    night = page.evaluate(background)
    button = page.get_by_role("button", name="Dark")
    assert button.get_attribute("aria-pressed") == "true"
    button.click()
    assert page.evaluate(background) != night and button.get_attribute("aria-pressed") == "false"
    page.reload()
    assert page.evaluate(background) != night
    page.get_by_role("button", name="Dark").click()
    assert page.evaluate(background) == night and page.evaluate("localStorage.length") == 0


def test_the_page_works_without_storage(show):
    page = show(make_document(*MIXED), before="Object.defineProperty(window, 'localStorage', {get() { throw new DOMException('denied', 'SecurityError'); }})")
    page.get_by_role("button", name="Dark").click()
    assert page.evaluate("document.documentElement.dataset.theme") == "dark" and page.locator("#board .run").count() == 9


def test_the_links_of_the_list_tell_their_runs_apart(show):
    page = show(make_document(*MIXED), size=DESKTOP)
    labels = [link.get_attribute("aria-label") for link in page.locator("#board .run .task a").all()]
    assert len(set(labels)) == len(labels) > 3
    for link, label in zip(page.locator("#board .run .task a").all_inner_texts(), labels):
        assert label.startswith(link) and re.search(r", \w[^,]*(, did not pass|, not scored)?, run [0-9a-f]{8}$", label), label


def test_the_page_can_be_used_with_the_keyboard(show):
    page = show(make_document(*MIXED), size=DESKTOP)
    stops = []
    for _ in range(12):
        page.keyboard.press("Tab")
        stops.append(page.evaluate("(document.activeElement.getAttribute('aria-label') || document.activeElement.labels?.[0]?.firstChild.textContent || document.activeElement.textContent).trim()"))
    again = [f"Copy the command: {label}, run {ident(number)[:8]}" for label, number in (("Try again", 1), ("Check the worker", 2), ("Try again", 6))]
    assert stops == ["Skip to the runs", "Dark", "Copy the command: Make a new snapshot", "linear-fit", again[0], "cache-policy", again[1], "linear-fit", again[2], "Search by task or ID", "State", "Kind"]
    page.keyboard.press("Tab")
    assert page.evaluate("getComputedStyle(document.activeElement).outlineStyle") == "solid"
    page.keyboard.press("Enter")
    until(page, "document.activeElement.id === 'run-title'")
    page.keyboard.press("Tab"), page.keyboard.press("Shift+Tab")
    assert page.evaluate("document.activeElement.id") == "back"
    page.keyboard.press("Enter")
    until(page, f"document.activeElement.closest('.run')?.run.id === '{ident(1)}'")


def test_printing_includes_every_run(show):
    page = show(make_document(*[make_run(number) for number in range(400)]), size=DESKTOP)
    assert page.locator("#board .run").count() < 400
    page.evaluate("dispatchEvent(new Event('beforeprint'))")
    assert page.locator("#board .run").count() == 400
    page.emulate_media(media="print")
    assert page.locator("#filters").is_hidden() and page.locator("#answer").is_visible()


def test_the_template_keeps_to_the_shared_shape():
    page = render_page("runs.html", json.loads(json.dumps(make_document())), title="Runs")
    assert page.count("sha256-") == 2 and not re.search(r"\son[a-z]+=|\sstyle=|innerHTML|https?://(?!www\.w3\.org/2000/svg)", page.split('id="data"')[0])
