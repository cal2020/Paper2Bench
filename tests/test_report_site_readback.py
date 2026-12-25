"""Classify recorded Site answers without a network, and bound the optional collector.

Every answer here is a synthetic fixture. Hosts end in .example, .test or
.no-such-tld, which no public Site can use. The collector is tried only on a
server on 127.0.0.1.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time

import pytest

from test_release_artifact import packager

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/report_site_readback.py"
CASES = Path(__file__).resolve().parent / "fixtures/site-readback"
RELEASE = CASES / "release"
PIN = "851a755776a05e16ab5efb1343208b396c4e975220e858b595f7c18cbe5857e7"
SITE = "https://site.example"
EDGE_ORIGIN = "https://beacon.edge.example"
HTML = "text/html; charset=utf-8"


def load_script():
    spec = importlib.util.spec_from_file_location("report_site_readback", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get("package_demo")
    sys.modules["package_demo"] = packager
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            del sys.modules["package_demo"]
        else:
            sys.modules["package_demo"] = previous
    return module


readback = load_script()
EXPECTED = readback.load_release(RELEASE, PIN)
PAGE = EXPECTED.pages["example.html"].decode()


def recording(*observations, **changes):
    return json.dumps(dict({"schema_version": 1, "kind": readback.KIND, "evidence": "fixture",
                            "observations": list(observations)}, **changes)).encode()


def seen(path="/example.html", **changes):
    """A good answer for one file, with changes; None removes a field."""
    name = path.lstrip("/")
    item = {"url": SITE + path, "method": "GET", "client": "fixture client", "observed_at": "2026-01-31T12:00:00Z",
            "status": 200, "headers": {"content-type": HTML}, "body": {"text": PAGE}}
    if name in EXPECTED.files and not name.endswith(".html"):
        item["headers"] = {"content-type": sorted(readback.CONTENT_TYPES["." + name.rsplit(".", 1)[1]])[-1]}
        item["body"] = {"sha256": EXPECTED.files[name], "size": 1}
    item.update(changes)
    return {key: value for key, value in item.items() if value is not None}


def report(*observations, release=EXPECTED, origin=SITE, edge_origins=(), **changes):
    return readback.build_report(release, origin, recording(*observations, **changes), edge_origins)


def result_for(item, **options):
    name = item["url"].removeprefix(SITE + "/")
    return next(entry for entry in report(item, **options)["paths"] if entry["path"] == name)


def steps(*pairs):
    return [{"status": status, "location": location} for status, location in pairs]


def run(*arguments):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)], capture_output=True, text=True, timeout=60)


def report_arguments(observations, output):
    return ["report", "--release", RELEASE, "--manifest-sha256", PIN, "--origin", SITE, "--edge-origin", EDGE_ORIGIN,
            "--observations", observations, "--output", output]


# Whole recordings ---------------------------------------------------------------------------------------------------


def test_harmless_host_changes_are_counted_apart_and_pass(tmp_path):
    done = run(*report_arguments(CASES / "harmless.json", tmp_path / "out"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[1:] == ["9 exact, 2 redirected, 1 edge-modified, 0 unexpected, 0 not observed",
                                            "Bodies behind the expected redirects: 1 exact, 1 edge-modified."]
    data = json.loads((tmp_path / "out/site-readback.json").read_text())
    results = {entry["path"]: (entry["result"], entry["body_behind_redirect"]) for entry in data["paths"]}
    assert set(results) == set(EXPECTED.files) and len(results) == 12
    assert results["example.html"] == ("redirected", "exact")
    assert results["index.html"] == ("redirected", "edge-modified")
    assert results["examples/demo/index.html"] == ("edge-modified", None)
    assert data["bodies_behind_redirects"] == {"exact": 1, "edge-modified": 1}
    assert data["publication_attested_by_this_command"] is False


def test_each_problem_gets_its_own_class_and_reason(tmp_path):
    done = run(*report_arguments(CASES / "broken.json", tmp_path / "out"))
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1] == "2 exact, 0 redirected, 0 edge-modified, 7 unexpected, 3 not observed"
    data = json.loads((tmp_path / "out/site-readback.json").read_text())
    actual = {entry["path"]: (entry["result"], entry["reason"]) for entry in data["paths"]}
    for path, result, reason in [
        ("asset-manifest.json", "exact", "Same bytes"),
        ("build-provenance.json", "exact", "Other attempts: 1 not observed"),
        ("index.html", "unexpected", "Redirects away from the site, to `https://login.elsewhere.test`"),
        ("example.html", "not observed", "refused with status 403"),
        ("examples/demo/index.html", "unexpected", "cut short: 180 of 315 bytes"),
        ("site-styles.css", "unexpected", "Status 404"),
        ("assets/index-0000000000000001.js", "unexpected", "Served as `text/html`"),
        ("examples/demo/config.yaml", "unexpected", "bytes differ"),
        ("results/run notes (100%).txt", "not observed", "timeout"),
        ("results/files.zip", "unexpected", "to `https://site.example.evil.test`"),
        ("results/summary.json", "unexpected", "Served as `text/plain`"),
        ("assets/example-0000000000000002.js", "not observed", "No answer was recorded."),
    ]:
        assert actual[path][0] == result and reason in actual[path][1], (path, actual[path])
    written = (tmp_path / "out/site-readback.json").read_text() + (tmp_path / "out/site-readback.md").read_text()
    assert "fixture-secret" not in written and "start?removed" in written


@pytest.mark.parametrize("change,summary", [
    (lambda answers: answers.pop(0), "0 unexpected, 1 not observed"),
    (lambda answers: answers[0].update(status=404), "1 unexpected, 0 not observed"),
])
def test_one_wrong_or_missing_file_is_enough_to_fail(change, summary, tmp_path, capsys):
    data = json.loads((CASES / "harmless.json").read_text())
    change(data["observations"])
    recorded = tmp_path / "observations.json"
    recorded.write_text(json.dumps(data))
    assert readback.main([str(part) for part in report_arguments(recorded, tmp_path / "out")]) == 1
    assert summary in capsys.readouterr().out


def test_a_report_made_from_fixtures_says_so_at_the_top(tmp_path):
    for name in ("harmless.json", "broken.json"):
        assert json.loads((CASES / name).read_text())["evidence"] == "fixture"
        done = run(*report_arguments(CASES / name, tmp_path / name))
        markdown = (tmp_path / name / "site-readback.md").read_text().splitlines()
        assert markdown[0].startswith("> **TEST FIXTURE.") and done.stdout.startswith("TEST FIXTURE.")
        assert next(iter(json.loads((tmp_path / name / "site-readback.json").read_text()).items())) == (
            "notice", readback.FIXTURE_NOTICE)


def test_fixtures_and_observations_cannot_trade_places():
    public = "https://site.no-such-tld"
    item = dict(seen(), url=public + "/example.html")
    real = readback.build_report(EXPECTED, public, recording(item, evidence="observed"))
    assert real["evidence"] == "observed" and "TEST FIXTURE" not in readback.render_markdown(real)
    with pytest.raises(readback.ArtifactError, match="Fixtures must use a host reserved for tests"):
        readback.build_report(EXPECTED, public, recording(item))
    with pytest.raises(readback.ArtifactError, match="cannot be real observations"):
        report(seen(), evidence="observed")
    for unlabelled in ("", None, "real", ["observed"]):
        with pytest.raises(readback.ArtifactError, match="must say whether"):
            report(seen(), evidence=unlabelled)


def test_no_report_claims_a_verified_deployment(tmp_path):
    perfect = report(*(seen("/" + path) for path in ["example.html"]))
    for data in (perfect, report()):
        text = json.dumps(data) + readback.render_markdown(data)
        assert "It does not verify a deployment." in text
        assert "verified" not in text.lower() and data["publication_attested_by_this_command"] is False


def test_nothing_recorded_is_nothing_observed():
    data = report()
    assert data["summary"] == "0 exact, 0 redirected, 0 edge-modified, 0 unexpected, 12 not observed"
    assert "Nothing was observed" in readback.render_markdown(data)


# One answer at a time -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("location", ["/example", "example", SITE + "/example", SITE + ":443/example", "//site.example/example"])
@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_the_short_address_of_a_page_is_an_expected_redirect(location, status):
    entry = result_for(seen(redirects=steps((status, location))))
    assert (entry["result"], entry["body_behind_redirect"]) == ("redirected", "exact")


@pytest.mark.parametrize("path,redirects,reason", [
    ("/example.html", [(308, "/Example")], "to `/Example`; `/example` is expected"),
    ("/example.html", [(308, "/ex%61mple")], "to `/ex%61mple`"),
    ("/example.html", [(308, "/example/")], "to `/example/`"),
    ("/example.html", [(308, "/example?next=1")], "Redirects to"),
    ("/example.html", [(308, "/")], "to `/`"),
    ("/example.html", [(308, "")], "not a plain URL"),
    ("/example.html", [(303, "/example")], "status 303"),
    ("/example.html", [(308, "/example/"), (308, "/example")], "Takes 2 redirects"),
    ("/example.html", [(302, "https://evil.test/"), (302, SITE + "/example")], "away from the site, to `https://evil.test`"),
    ("/example.html", [(308, "https://site.example.evil.test/example")], "to `https://site.example.evil.test`"),
    ("/example.html", [(308, "//evil.test/example")], "to `https://evil.test`"),
    ("/example.html", [(308, "http://site.example/example")], "to `http://site.example`"),
    ("/example.html", [(308, SITE + ":8443/example")], "to `https://site.example:8443`"),
    ("/example.html", [(308, "https://site.example@evil.test/example")], "not a plain URL"),
    ("/example.html", [(308, "/\\evil.test/example")], "not a plain URL"),
    ("/example.html", [(308, "/\t/evil.test/example")], "not a plain URL"),
    ("/site-styles.css", [(308, "/site-styles")], "only pages have a short address"),
])
def test_any_other_redirect_is_unexpected_even_when_the_bytes_behind_it_match(path, redirects, reason):
    entry = result_for(seen(path, redirects=steps(*redirects)))
    assert entry["result"] == "unexpected" and reason in entry["reason"], entry["reason"]
    assert entry["body_behind_redirect"] is None


def test_a_recorded_location_keeps_no_credentials_or_query():
    item = seen(redirects=steps((302, "https://name:fixture-secret@evil.test/a?token=fixture-secret#fixture-secret")))
    data = report(item)
    assert "fixture-secret" not in json.dumps(data) + readback.render_markdown(data)
    assert next(entry for entry in data["paths"] if entry["path"] == "example.html")["attempts"][0]["redirects"] == [
        {"status": 302, "location": "https://removed@evil.test/a?removed"}]


@pytest.mark.parametrize("changes,result,reason", [
    ({"status": 404}, "unexpected", "Expected redirect to `/example`. Status 404"),
    ({"body": {"text": "<h1>Other</h1>"}}, "unexpected", "Expected redirect to `/example`. The page is not"),
    ({"status": 403}, "not observed", "Expected redirect to `/example`. The client was refused"),
    ({"status": None, "headers": None, "body": None, "failure": "redirect not followed"}, "not observed", "No answer was recorded"),
])
def test_an_expected_redirect_does_not_hide_what_is_behind_it(changes, result, reason):
    entry = result_for(seen(redirects=steps((308, "/example")), **changes))
    assert entry["result"] == result and reason in entry["reason"], entry["reason"]


@pytest.mark.parametrize("path,changes,result,reason", [
    ("/site-styles.css", {}, "exact", "Same bytes"),
    ("/results/run%20notes%20%28100%25%29.txt", {"body": {"text": "Synthetic notes.\n"}, "headers": {"content-type": "text/plain"}},
     "exact", "Same bytes"),
    ("/site-styles.css", {"status": 500}, "unexpected", "Status 500"),
    ("/site-styles.css", {"status": 206}, "unexpected", "Status 206"),
    ("/site-styles.css", {"status": 304}, "unexpected", "Status 304"),
    ("/site-styles.css", {"status": 401}, "not observed", "status 401"),
    ("/site-styles.css", {"status": 429}, "not observed", "status 429"),
    ("/site-styles.css", {"headers": {}}, "unexpected", "No content type"),
    ("/site-styles.css", {"headers": {"Content-Type": "TEXT/CSS"}}, "exact", "Same bytes"),
    ("/site-styles.css", {"headers": {"content-type": "text/css; charset=iso-8859-1"}}, "unexpected", "the release is UTF-8"),
    ("/assets/index-0000000000000001.js", {"headers": {"content-type": "text/plain"}}, "unexpected", "Served as `text/plain`"),
    ("/site-styles.css", {"body": {"text": "body {}"}}, "unexpected", "bytes differ"),
    ("/site-styles.css", {"body": {"sha256": "0" * 64, "size": 9, "complete": False}}, "unexpected", "cut short after 9 bytes"),
    ("/site-styles.css", {"body": {"sha256": "0" * 64, "size": 9}, "headers": {"content-type": "text/css", "content-encoding": "br"}},
     "unexpected", "sent as `br`"),
    ("/site-styles.css", {"method": "HEAD", "body": None}, "not observed", "Only the headers"),
    ("/site-styles.css", {"method": "HEAD", "body": None, "status": 404}, "unexpected", "Status 404"),
    ("/example.html", {"body": {"sha256": EXPECTED.files["index.html"], "size": 321}}, "unexpected", "another file of the release, `index.html`"),
    ("/example.html", {"headers": {"content-type": HTML, "content-length": "306"}, "body": {"text": PAGE[:200]}},
     "unexpected", "cut short: 200 of 306 bytes"),
    ("/example.html", {"body": {"text": PAGE[:200]}}, "unexpected", "of the expected page"),
])
def test_status_type_and_bytes_decide_the_class(path, changes, result, reason):
    name = {"/results/run%20notes%20%28100%25%29.txt": "results/run notes (100%).txt"}.get(path, path[1:])
    entry = next(entry for entry in report(seen(path, **changes))["paths"] if entry["path"] == name)
    assert entry["result"] == result and reason in entry["reason"], (entry["result"], entry["reason"])


# Edge changes need evidence -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("extra,kind,source", [
    ("<script>window.fixture=1</script>", "script", "inline"),
    ("<script src='/cdn-cgi/fixture.js' defer></script>", "script", SITE + "/cdn-cgi/fixture.js"),
    (f'<script src="{EDGE_ORIGIN}/v1.js?id=fixture-secret"></script>', "script", EDGE_ORIGIN + "/v1.js"),
    ("<!-- added by the host -->", "comment", None),
    ('<meta name="generator" content="fixture">', "meta", None),
    ('<link rel="dns-prefetch" href="//beacon.edge.example">', "link", None),
])
@pytest.mark.parametrize("before", ["<title>", "<div id", "</body>"])
def test_additions_around_unchanged_content_are_edge_changes(extra, kind, source, before):
    entry = result_for(seen(body={"text": PAGE.replace(before, extra + "\n" + before, 1)}), edge_origins=[EDGE_ORIGIN])
    assert entry["result"] == "edge-modified", entry["reason"]
    addition, blank = entry["attempts"][0]["added"]
    assert (addition["kind"], addition.get("from"), addition["bytes"]) == (kind, source, len(extra))
    assert blank == {"kind": "blank space", "bytes": 1}


def test_an_edge_change_is_never_exact():
    for text in (PAGE + "\n", PAGE + "<!-- x -->", "\n" + PAGE):
        data = report(seen(body={"text": text}))
        assert data["counts"]["exact"] == 0 and data["counts"]["edge-modified"] == 1


def test_an_edge_change_needs_the_body_and_the_expected_page(tmp_path):
    changed = PAGE.replace("</body>", "<script>1</script></body>")
    assert result_for(seen(body={"text": changed}))["result"] == "edge-modified"
    entry = result_for(seen(body={"sha256": packager.sha256(changed.encode()), "size": len(changed)}))
    assert entry["result"] == "unexpected" and "cannot be told without the recorded body." in entry["reason"]
    folder = tmp_path / "release"
    shutil.copytree(RELEASE, folder)
    (folder / "example.html").unlink()
    entry = result_for(seen(body={"text": changed}), release=readback.load_release(folder, PIN))
    assert entry["result"] == "unexpected" and "without the expected page in the release folder" in entry["reason"]


@pytest.mark.parametrize("extra,reason", [
    ('<script src="https://evil.test/x.js"></script>', "from `https://evil.test`, which was not given"),
    (f'<script src="{EDGE_ORIGIN}.evil.test/x.js"></script>', "which was not given"),
    ('<script src="//evil.test/x.js"></script>', "which was not given"),
    ('<script src="https&#58;//evil.test/x.js"></script>', "which was not given"),
    ('<script src="/\\evil.test/x.js"></script>', "not a plain URL"),
    ('<script src="data:text/javascript,1"></script>', "not a plain URL"),
    ('<script src="/ok.js" src="https://evil.test/x.js"></script>', "malformed `<script>`"),
    ('<base href="https://evil.test/">', "has `<base>`"),
    ('<meta http-equiv="refresh" content="0;url=https://evil.test/">', "can redirect"),
    ('<link rel="preload StyleSheet" href="/x.css">', "added stylesheet"),
    ('<link rel="preload" href="/x.css" onload="this.rel=\'stylesheet\'">', "a script in it"),
    ("<style>#root{display:none}</style>", "has `<style>`"),
    ('<div class="overlay">Suspended</div>', "has `<div>`"),
    ("<noscript>x</noscript>", "has `<noscript>`"),
    ("</div>", "has `</div>`"),
    ("Suspended", "has other text"),
    ("<script>", "of the expected page"),
    ("<!--", "of the expected page"),
    ("<script><!--<script></script>", "malformed `<script>`"),
    ('<script a=b"></script><h1>Taken over</h1><script b=">1</script>', "malformed `<script>`"),
    ("<!--><h1>Taken over</h1>-->", "of the expected page"),
])
def test_additions_that_can_move_hide_or_replace_the_page_are_unexpected(extra, reason):
    entry = result_for(seen(body={"text": PAGE.replace("<div id", extra + "<div id", 1)}), edge_origins=[EDGE_ORIGIN])
    assert entry["result"] == "unexpected" and reason in entry["reason"], entry["reason"]
    assert entry["attempts"][0]["added"] == []


@pytest.mark.parametrize("text", [
    PAGE.replace("3 papers", "4 papers"),
    PAGE.replace("3 papers", "3 pap ers"),
    PAGE.replace("2 runs", "20 runs"),
    PAGE.replace("2 runs", "runs"),
    PAGE.replace("0000000000000002.js", "0000000000000009.js"),
    PAGE.replace('<script defer src="assets/example-0000000000000002.js"></script>\n', ""),
    PAGE.replace("Fixture example", "Fixture example<script>1</script>"),
    "<!-- " + PAGE + " -->",
    "<template>" + PAGE + "</template>",
    "<script>1</script>" + PAGE,
    PAGE.replace("</html>\n", "<script>1</script>"),
    "<title>Checking your browser</title><script>1</script>",
    "",
])
def test_a_page_whose_own_content_changed_is_not_an_edge_change(text):
    entry = result_for(seen(body={"text": text}))
    assert entry["result"] == "unexpected" and entry["attempts"][0]["added"] == [], entry["reason"]


# Several clients ----------------------------------------------------------------------------------------------------


def test_the_answer_furthest_from_exact_decides_and_every_attempt_is_listed():
    exact, edge = seen(client="a"), seen(client="b", body={"text": PAGE + "<!-- x -->"})
    refused, missing = seen(client="c", status=403), seen(client="d", status=404)

    def decide(*items):
        entry = next(entry for entry in report(*items)["paths"] if entry["path"] == "example.html")
        assert sorted(attempt["client"] for attempt in entry["attempts"]) == sorted(item["client"] for item in items)
        return entry["result"]

    assert decide(exact, refused) == decide(refused, exact) == "exact"
    assert decide(exact, edge, refused) == "edge-modified"
    assert decide(edge, exact, missing, refused) == "unexpected"
    assert decide(refused) == "not observed"
    for pair in ((exact, edge), (edge, exact)):
        behind = report(*(dict(item, redirects=steps((308, "/example"))) for item in pair))
        assert behind["bodies_behind_redirects"] == {"exact": 0, "edge-modified": 1}
    markdown = readback.render_markdown(report(exact, refused))
    assert "- `example.html`: not observed, by `c`, 2026-01-31T12:00:00Z. The client was refused with status 403." in markdown


def test_recorded_text_cannot_break_out_of_the_table():
    item = seen("/site-styles.css", client="x` | exact |\n| y", headers={"content-type": "text/`|\n<b>"},
                redirects=None)
    markdown = readback.render_markdown(report(item))
    rows = [line for line in markdown.splitlines() if line.startswith("| `")]
    assert len(rows) == 12 and all(row.count("|") == 7 for row in rows)
    assert "- Clients: `x? ? exact ??? y`" in markdown


# Refusals -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("url,reason", [
    ("https://other.example/example.html", "another site"),
    ("https://site.example.evil.test/example.html", "another site"),
    ("https://sub.site.example/example.html", "another site"),
    ("https://site.example:8443/example.html", "another site"),
    ("https://site.example./example.html", "another site"),
    ("http://site.example/example.html", "plain http"),
    ("https://name:fixture-secret@site.example/example.html", "user name or password"),
    ("https://site.example@evil.test/fixture-secret", "user name or password"),
    ("ftp://site.example/example.html", "not an https URL"),
    ("/example.html", "not an https URL"),
    ("https://site.example\\@evil.test/example.html", "not a plain URL"),
    ("https://site.example/example.html\n", "not a plain URL"),
    ("https://site.example:port/example.html", "not a plain URL"),
    ("https://site.example/%zz", "not a plain URL"),
    ("https://site.example/example.html?v=fixture-secret", "query or fragment"),
    ("https://site.example/example.html#top", "query or fragment"),
    ("https://site.example/private/fixture-secret.txt", "not the address of a file in the manifest"),
    ("https://site.example/Example.html", "not the address of a file in the manifest"),
    ("https://site.example/ex%61mple.html", "not the address of a file in the manifest"),
    ("https://site.example/assets/../example.html", "not the address of a file in the manifest"),
    ("https://site.example/examples%2Fdemo%2Findex.html", "not the address of a file in the manifest"),
    ("https://site.example/", "not the address of a file in the manifest"),
    (None, "lacks: url"),
    (7, "not a plain URL"),
])
def test_addresses_outside_the_approved_site_and_manifest_are_refused(url, reason):
    with pytest.raises(readback.ArtifactError, match=reason) as refused:
        report(seen("/site-styles.css"), seen(url=url))
    assert "Observation 2" in str(refused.value) and "fixture-secret" not in str(refused.value)


@pytest.mark.parametrize("changes,reason", [
    ({"method": "POST"}, "only GET and HEAD"),
    ({"method": ["GET"]}, "only GET and HEAD"),
    ({"client": " "}, "which client"),
    ({"observed_at": "2026-01-31 12:00"}, "UTC time"),
    ({"observed_at": "2026-01-31T12:00:00+02:00"}, "UTC time"),
    ({"observed_at": "2026-13-31T12:00:00Z"}, "UTC time"),
    ({"observed_at": 5}, "UTC time"),
    ({"headers": {"content-type": HTML, "Set-Cookie": "id=fixture-secret"}}, "remove these headers.*set-cookie"),
    ({"headers": {"authorization": "fixture-secret"}}, "remove these headers.*authorization"),
    ({"headers": {"content-type": HTML, "Content-Type": "text/plain"}}, "recorded twice"),
    ({"headers": {"content-type": 1}}, "text values"),
    ({"cookies": "fixture-secret"}, "may not be recorded: cookies"),
    ({"status": None}, "final status or a failure"),
    ({"status": True}, "final status or a failure"),
    ({"failure": "timeout"}, "without an answer beside it"),
    ({"failure": "asleep", "status": None, "headers": None, "body": None}, "failure must be one of"),
    ({"body": None}, "a GET answer needs its body"),
    ({"method": "HEAD"}, "a HEAD answer has none"),
    ({"body": {"size": 4}}, "needs its text, or its SHA-256 and size"),
    ({"body": {"sha256": "0" * 64}}, "needs its text, or its SHA-256 and size"),
    ({"body": {"text": PAGE, "size": 4}}, "does not match its recorded digest"),
    ({"body": {"text": PAGE, "sha256": "0" * 64}}, "does not match its recorded digest"),
    ({"body": {"text": "\ud800"}}, "valid text"),
    ({"body": {"text": PAGE, "complete": "yes"}}, "true or false"),
    ({"redirects": steps((200, "/example"))}, "3xx status"),
    ({"redirects": [{"status": 308}]}, "lacks: location"),
    ({"redirects": steps(*[(308, "/example")] * 11)}, "at most 10 steps"),
])
def test_incomplete_or_sensitive_recordings_are_refused(changes, reason):
    with pytest.raises(readback.ArtifactError, match=reason) as refused:
        report(seen(**changes))
    assert "fixture-secret" not in str(refused.value)


@pytest.mark.parametrize("origin,reason", [
    ("http://site.example", "not plain http"),
    ("http://127.0.0.2:8080", "not plain http"),
    ("https://name:fixture-secret@site.example", "user name or password"),
    ("https://site.example/folder", "scheme and a host only"),
    ("https://site.example?x", "scheme and a host only"),
    ("site.example", "not an https URL"),
    ("", "not a plain URL"),
])
def test_only_one_explicit_https_origin_can_be_approved(origin, reason):
    with pytest.raises(readback.ArtifactError, match=reason) as refused:
        report(seen(), origin=origin)
    assert "fixture-secret" not in str(refused.value)
    with pytest.raises(readback.ArtifactError, match="edge origin.*" + reason):
        report(seen(), edge_origins=[origin])


def test_the_release_is_pinned_by_the_hash_of_its_manifest(tmp_path):
    def broken(change, pin=PIN):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        shutil.copytree(RELEASE, folder)
        if change:
            change(folder)
        if pin is None:
            pin = packager.sha256((folder / "asset-manifest.json").read_bytes())
        with pytest.raises(readback.ArtifactError) as refused:
            readback.load_release(folder, pin)
        return str(refused.value)

    def edit(name, old, new):
        return lambda folder: (folder / name).write_text((folder / name).read_text().replace(old, new))

    def dirty(folder):
        edit("build-provenance.json", '"dirty": false', '"dirty": true')(folder)
        digest = packager.sha256((folder / "build-provenance.json").read_bytes())
        edit("asset-manifest.json", EXPECTED.files["build-provenance.json"], digest)(folder)

    assert "does not have the pinned SHA-256" in broken(None, "0" * 64)
    assert "full lowercase SHA-256" in broken(None, PIN[:12])
    assert "does not have the pinned SHA-256" in broken(edit("asset-manifest.json", "site-styles", "site-style"))
    assert "build-provenance.json does not match" in broken(edit("build-provenance.json", "0001", "0003"))
    assert "example.html in the release folder does not match" in broken(edit("example.html", "3 papers", "4 papers"))
    assert "clean release build" in broken(dirty, None)
    assert "Hidden or escaping" in broken(edit("asset-manifest.json", "site-styles.css", "../site-styles.css"), None)
    assert "is missing" in broken(lambda folder: (folder / "asset-manifest.json").unlink())


def test_the_content_types_cover_every_file_kind_a_release_may_hold():
    assert set(readback.CONTENT_TYPES) == packager.SOURCE_SUFFIXES - {".jsx"}


def test_refused_input_writes_nothing_and_reports_are_never_overwritten(tmp_path):
    output = tmp_path / "out"
    recorded = tmp_path / "observations.json"
    recorded.write_bytes(recording(seen(url="https://evil.test/fixture-secret")))
    done = run(*report_arguments(recorded, output))
    assert (done.returncode, done.stdout) == (2, "") and "another site" in done.stderr and "fixture-secret" not in done.stderr
    assert not output.exists()
    for missing in (tmp_path / "none.json", tmp_path):
        done = run(*report_arguments(missing, output))
        assert done.returncode == 2 and "is missing or not a regular file" in done.stderr and not output.exists()
    assert run(*report_arguments(CASES / "harmless.json", output)).returncode == 0
    before = (output / "site-readback.md").read_bytes()
    done = run(*report_arguments(CASES / "broken.json", output))
    assert done.returncode == 2 and "already holds a report" in done.stderr
    assert (output / "site-readback.md").read_bytes() == before


# The optional collector ---------------------------------------------------------------------------------------------


@pytest.fixture
def server():
    """Serve the fixture release on 127.0.0.1; `replies` overrides one path."""
    recorded = {item["url"].removeprefix(SITE): item for item in json.loads((CASES / "harmless.json").read_text())["observations"]}
    texts = {"/site-styles.css": b"body { color: #222; }\n", "/example": PAGE.encode(),
             "/": recorded["/index.html"]["body"]["text"].encode()}

    class Handler(BaseHTTPRequestHandler):
        def reply(self):
            self.server.requests.append((self.command, self.path, dict(self.headers)))
            if self.path in self.server.replies:
                return self.server.replies[self.path](self)
            if self.path in {"/example.html", "/index.html"}:
                return send(self, 308, b"", Location=self.path.removesuffix(".html").removesuffix("index"))
            body = texts.get(self.path)
            kind = "text/css" if self.path.endswith(".css") else HTML
            return send(self, 200, body, **{"Content-Type": kind}) if body else send(self, 404, b"missing")

        do_GET = do_HEAD = reply

        def log_message(self, *arguments):
            pass

    running = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    running.daemon_threads = True
    running.requests, running.replies = [], {}
    running.origin = f"http://127.0.0.1:{running.server_port}"
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running
    running.shutdown()
    running.server_close()


def send(handler, status, body, **headers):
    handler.send_response(status)
    for name, value in dict({"Content-Length": str(len(body)), "Set-Cookie": "id=fixture-secret"}, **headers).items():
        handler.send_header(name, value)
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def collected(server, *only, **options):
    """Collect from the test server, all files or `only` the named ones, and classify the result."""
    release = EXPECTED._replace(files={name: EXPECTED.files[name] for name in only or EXPECTED.files})
    raw = json.dumps(readback.collect(release, server.origin, loopback_test=True, **options)).encode()
    outcome = readback.build_report(release, server.origin, raw)
    return raw, {entry["path"]: entry for entry in outcome["paths"]}


def test_collector_records_what_the_report_reads(server):
    raw, paths = collected(server)
    assert paths["example.html"]["result"] == paths["index.html"]["result"] == "redirected"
    assert paths["example.html"]["body_behind_redirect"] == "exact"
    assert paths["index.html"]["body_behind_redirect"] == "edge-modified"
    assert paths["site-styles.css"]["result"] == "exact"
    assert "Status 404" in paths["results/summary.json"]["reason"]
    assert json.loads(raw)["evidence"] == "fixture" and b"fixture-secret" not in raw and b"cookie" not in raw.lower()
    assert {method for method, _, _ in server.requests} == {"GET"}
    allowed = {readback._address(name) for name in EXPECTED.files} | {"/example", "/", "/examples/demo/"}
    assert {path for _, path, _ in server.requests} <= allowed
    assert all(set(headers) == {"Host", "User-Agent", "Accept-Encoding"} for _, _, headers in server.requests)


@pytest.mark.parametrize("location", ["{other}/taken", "//{host}/taken", "/elsewhere", "/example?token=fixture-secret"])
def test_collector_asks_no_address_that_the_server_chose(server, location):
    other = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    host = f"127.0.0.1:{other.server_port}"
    target = location.format(other=f"http://{host}", host=host)
    server.replies["/example.html"] = lambda handler: send(handler, 302, b"", Location=target)
    other.timeout, asked = 0.2, []
    other.process_request = lambda *arguments: asked.append(arguments)
    try:
        raw, paths = collected(server, "example.html")
        other.handle_request()
    finally:
        other.server_close()
    assert asked == [] and {path for _, path, _ in server.requests}.isdisjoint({"/elsewhere", "/example", "/taken"})
    assert paths["example.html"]["result"] == "unexpected" and b"fixture-secret" not in raw


def test_collector_stops_at_a_second_redirect(server):
    server.replies["/example"] = lambda handler: send(handler, 302, b"", Location="/example.html")
    _, paths = collected(server)
    assert "Takes 2 redirects" in paths["example.html"]["reason"]
    assert [path for _, path, _ in server.requests].count("/example.html") == 1


def drip(handler, head):
    """Answer one byte at a time, each well inside a socket timeout, for far longer than the limit."""
    handler.wfile.write(head)
    end = time.monotonic() + 8
    try:
        while time.monotonic() < end:
            handler.wfile.write(b"a")
            handler.wfile.flush()
            time.sleep(0.02)
    except OSError:
        pass


@pytest.mark.parametrize("head", [b"HTTP/1.0 200 OK\r\nContent-Type: text/css\r\n\r\n", b"HTTP/1.1 200 OK\r\nX-Slow: "])
def test_collector_gives_up_on_an_answer_that_trickles_in(server, head):
    server.replies["/site-styles.css"] = lambda handler: drip(handler, head)
    started = time.monotonic()
    _, paths = collected(server, "site-styles.css", seconds=0.4)
    assert time.monotonic() - started < 6
    assert paths["site-styles.css"]["result"] == "not observed" and "timeout" in paths["site-styles.css"]["reason"]


def test_collector_limits_bytes_and_notices_a_cut_answer(server):
    server.replies["/site-styles.css"] = lambda handler: send(handler, 200, b"a" * 5000, **{"Content-Type": "text/css"})
    for limit in ({"max_bytes": 1000}, {"total_bytes": 1000}):
        raw, paths = collected(server, "site-styles.css", **limit)
        body = json.loads(raw)["observations"][0]["body"]
        assert (body["size"], body["complete"]) == (1001, False) and paths["site-styles.css"]["result"] == "unexpected"
    server.replies["/site-styles.css"] = lambda handler: send(
        handler, 200, b"body {", **{"Content-Type": "text/css", "Content-Length": "22"})
    _, paths = collected(server, "site-styles.css")
    assert "cut short: 6 of 22 bytes" in paths["site-styles.css"]["reason"]


def test_collector_leaves_files_unasked_when_the_run_is_over_its_limit(server):
    raw, paths = collected(server, total_seconds=0)
    assert server.requests == [] and json.loads(raw)["observations"] == []
    assert {entry["result"] for entry in paths.values()} == {"not observed"}
    raw, paths = collected(server, total_bytes=1)
    assert len(json.loads(raw)["observations"]) < len(EXPECTED.files)


def test_collector_can_ask_for_headers_only(server):
    _, paths = collected(server, method="HEAD")
    assert {method for method, _, _ in server.requests} == {"HEAD"}
    assert "Only the headers" in paths["site-styles.css"]["reason"] and "Status 404" in paths["results/summary.json"]["reason"]


def test_collector_refuses_other_methods_and_origins(server):
    for options, origin in [({"method": "POST", "loopback_test": True}, server.origin),
                            ({}, server.origin),
                            ({}, SITE),
                            ({"loopback_test": True}, "https://127.0.0.1"),
                            ({"loopback_test": True}, SITE),
                            ({"loopback_test": True}, "https://site.no-such-tld")]:
        with pytest.raises(readback.ArtifactError):
            readback.collect(EXPECTED, origin, **options)
    assert server.requests == []


def test_collector_records_an_unreachable_server_as_no_answer():
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{unused.getsockname()[1]}"
    data = readback.collect(EXPECTED, origin, loopback_test=True)
    assert {item["failure"] for item in data["observations"]} == {"connection failed"}


def test_collect_runs_only_when_asked_for_by_name(server, tmp_path, monkeypatch):
    common = ["--release", RELEASE, "--manifest-sha256", PIN, "--origin", server.origin]
    output = tmp_path / "observations.json"
    assert run("collect", *common, "--output", output).returncode == 2 and not output.exists()
    done = run("collect", *common, "--output", output, "--loopback-test")
    assert done.returncode == 0 and "Recorded 12 of 12 files" in done.stdout
    assert run("collect", *common, "--output", output, "--loopback-test").returncode == 2
    assert run().returncode == 2

    def no_network(*arguments, **options):
        raise AssertionError("the report must not open a connection")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(readback, "_request", no_network)
    assert readback.main(["report", *map(str, common), "--observations", str(output), "--output", str(tmp_path / "out")]) == 1
    assert (tmp_path / "out/site-readback.md").read_text().startswith("> **TEST FIXTURE.")
