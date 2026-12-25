"""Report how a public Site answered, file by file, next to the release it should serve.

`report` reads recorded answers and never uses the network. It says which files
came back byte for byte, which pages were redirected to their short address,
which pages carry additions made at the edge, and which are wrong or unknown.
`collect` is optional and is the only part that asks a Site. Neither one
verifies a deployment. verify_demo_readback.py stays the strict comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import http.client
import json
from pathlib import Path, PurePosixPath
import re
import socket
import sys
import threading
import time
from typing import NamedTuple
from urllib.parse import quote, urljoin, urlsplit

from package_demo import (MAX_FILE_BYTES, MAX_FILES, MAX_TOTAL_BYTES, ArtifactError,
                          _json, _read, _relative, sha256)

EXACT, REDIRECTED, EDGE, UNEXPECTED, UNOBSERVED = (
    "exact", "redirected", "edge-modified", "unexpected", "not observed")
RESULTS = (EXACT, REDIRECTED, EDGE, UNEXPECTED, UNOBSERVED)
# When clients disagree about a file, the answer furthest from exact decides.
# A refused client says nothing about the file, so any real answer outranks it.
RANK = {UNOBSERVED: 0, EXACT: 1, REDIRECTED: 2, EDGE: 3, UNEXPECTED: 4}

KIND = "paper2bench-site-observations"
FIXTURE, OBSERVED = "fixture", "observed"
FIXTURE_NOTICE = "TEST FIXTURE. These answers were made for a test. They were not observed on a public Site."
OBSERVED_NOTICE = "The recording says these answers came from a public Site. This command cannot prove that."
LIMITS_NOTICE = ("This report compares recorded answers with a pinned list of files. "
                 "It does not verify a deployment.")
FAILURES = ("timeout", "connection failed", "redirect not followed")
REFUSED = {401, 403, 407, 429}
CANONICAL_REDIRECTS = {301, 302, 307, 308}
HEADERS = {"content-type", "content-length", "content-encoding"}
MAX_REDIRECTS = 10
CONTENT_TYPES = {
    ".html": {"text/html"},
    ".css": {"text/css"},
    ".js": {"text/javascript", "application/javascript", "application/x-javascript"},
    ".json": {"application/json"},
    ".svg": {"image/svg+xml"},
    ".png": {"image/png"},
    ".webp": {"image/webp"},
    ".ico": {"image/x-icon", "image/vnd.microsoft.icon"},
    ".txt": {"text/plain"},
    # Downloads: hosts label these differently and the label changes nothing.
    ".zip": {"application/zip", "application/x-zip-compressed", "application/octet-stream"},
    ".yaml": {"text/yaml", "text/x-yaml", "application/yaml", "application/x-yaml", "text/plain", "application/octet-stream"},
}
CONTENT_TYPES[".yml"] = CONTENT_TYPES[".yaml"]

DIGEST = re.compile(r"[0-9a-f]{64}")
TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z")
# Only what RFC 3986 allows. Browsers read a backslash, a tab or a line break in
# an address differently from urllib, so an address that has one is not trusted.
PLAIN_URL = re.compile(r"(?:[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=]|%[0-9A-Fa-f]{2})+")
# Hosts set aside for tests and examples (RFC 2606 and 6761). Fixtures must use
# one and real observations cannot, so the two cannot be mistaken for each other.
RESERVED_HOST = re.compile(r"(?:.+\.)?(?:test|example|invalid|localhost|example\.(?:com|net|org))|127\.0\.0\.1")


def _shown(text, limit=300):
    """Make recorded text safe to print inside a Markdown code span."""
    text = re.sub(r"[^A-Za-z0-9 \-._~:/?#\[\]@!$&'()*+,;=%\"{}<>]", "?", str(text))
    return text if len(text) <= limit else text[:limit] + "..."


def _safe_location(location):
    """Drop what may be secret in a redirect address, and show that it was there."""
    location = re.sub(r"[?#].*", "?removed", location, flags=re.S)
    return re.sub(r"[/\\]{2}[^/\\]*@", "//removed@", location)


def _file(path):
    if not path.is_file():
        raise ArtifactError(f"{path} is missing or not a regular file")
    try:
        return _read(path.parent, path.name)
    except ArtifactError as error:
        raise ArtifactError(f"{path}: {error}") from error


def _parts(url):
    """Split a plain absolute URL into origin, path and whether it has a query or fragment."""
    if not isinstance(url, str) or not PLAIN_URL.fullmatch(url):
        raise ValueError("is not a plain URL")
    try:
        split = urlsplit(url)
        host, port = split.hostname, split.port
    except ValueError:
        raise ValueError("is not a plain URL") from None
    if "@" in split.netloc:
        raise ValueError("holds a user name or password")
    if not host or split.scheme not in {"https", "http"}:
        raise ValueError("is not an https URL")
    if port in {None, 443 if split.scheme == "https" else 80}:
        origin = f"{split.scheme}://{host}"
    else:
        origin = f"{split.scheme}://{host}:{port}"
    path = re.sub("%..", lambda found: found.group().upper(), split.path)
    return origin, path, "?" in url or "#" in url


def approved_origin(text, *, fixture=False, what="approved origin"):
    """Admit one origin: https and public, or for fixtures a name reserved for tests."""
    try:
        origin, path, extra = _parts(text)
    except ValueError as error:
        raise ArtifactError(f"The {what} {error}") from None
    if path not in {"", "/"} or extra:
        raise ArtifactError(f"The {what} must be a scheme and a host only, such as https://site.example")
    host = urlsplit(origin).hostname
    if origin.startswith("http://") and not (fixture and host == "127.0.0.1"):
        raise ArtifactError(f"The {what} must use https, not plain http")
    if bool(RESERVED_HOST.fullmatch(host)) != fixture:
        raise ArtifactError("Fixtures must use a host reserved for tests, such as site.example or 127.0.0.1" if fixture
                            else "This host is reserved for tests, so its answers cannot be real observations")
    return origin


class Release(NamedTuple):
    """The expected files, bound to the SHA-256 of their manifest."""
    files: dict      # path -> SHA-256, including the manifest itself
    pages: dict      # path -> bytes, for each HTML page present in the release folder
    manifest_sha256: str
    source_commit: str
    source_tree: str

    def names_by_address(self):
        return {_address(name): name for name in self.files}


def load_release(folder, manifest_sha256):
    folder = Path(folder)
    if not isinstance(manifest_sha256, str) or not DIGEST.fullmatch(manifest_sha256):
        raise ArtifactError("Pin the expected release with the full lowercase SHA-256 of its asset-manifest.json")
    raw = _file(folder / "asset-manifest.json")
    if sha256(raw) != manifest_sha256:
        raise ArtifactError("asset-manifest.json does not have the pinned SHA-256")
    manifest = _json(raw)
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
            or not isinstance(manifest.get("files"), dict) or len(manifest["files"]) > MAX_FILES
            or "build-provenance.json" not in manifest["files"] or "asset-manifest.json" in manifest["files"]):
        raise ArtifactError("Invalid asset manifest")
    files = dict(manifest["files"], **{"asset-manifest.json": manifest_sha256})
    for name, digest in files.items():
        _relative(name)
        if PurePosixPath(name).suffix not in CONTENT_TYPES or not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise ArtifactError("The asset manifest has an unsupported file or digest")
    raw = _file(folder / "build-provenance.json")
    if sha256(raw) != files["build-provenance.json"]:
        raise ArtifactError("build-provenance.json does not match the asset manifest")
    provenance = _json(raw)
    source, build = (provenance.get(key) if isinstance(provenance, dict) else None for key in ("source", "build"))
    if (not isinstance(source, dict) or not isinstance(build, dict)
            or provenance.get("kind") != "paper2bench-static-demo"
            or source.get("dirty") is not False or build.get("mode") != "release"
            or not all(isinstance(source.get(key), str) and re.fullmatch(r"[0-9a-f]{40}", source[key])
                       for key in ("commit", "tree"))):
        raise ArtifactError("The expected release must be a clean release build with a full commit and tree")
    pages = {}
    for name in files:
        # Pages are optional evidence: without one, an edge change cannot be told from a broken page.
        if name.endswith(".html") and (folder / name).exists():
            pages[name] = _file(folder / name)
            if sha256(pages[name]) != files[name]:
                raise ArtifactError(f"{name} in the release folder does not match the asset manifest")
    return Release(files, pages, manifest_sha256, source["commit"], source["tree"])


def _address(name):
    return "/" + quote(name)


def _short_address(name):
    """The only address a page may be redirected to: /example for example.html, / for index.html.

    /example/ is not accepted: the pages link to their files relative to their own address.
    """
    address = _address(name)
    if address.endswith("/index.html"):
        return address[:-len("index.html")]
    return address[:-len(".html")] if address.endswith(".html") else None


# Recorded answers ---------------------------------------------------------------------------------------------------


def _fields(value, required, optional, where):
    if not isinstance(value, dict):
        raise ArtifactError(f"{where} must be a JSON object")
    if missing := sorted(required - value.keys()):
        raise ArtifactError(f"{where} lacks: {', '.join(missing)}")
    if unknown := sorted(value.keys() - required - optional):
        raise ArtifactError(f"{where} has a field that may not be recorded: {_shown(', '.join(unknown))}")


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _body(value, where):
    _fields(value, set(), {"sha256", "size", "text", "complete"}, where)
    raw = None
    if "text" in value:
        try:
            raw = value["text"].encode("utf-8")
        except (AttributeError, UnicodeEncodeError):
            raise ArtifactError(f"{where} text must be valid text") from None
        if value.get("sha256", sha256(raw)) != sha256(raw) or value.get("size", len(raw)) != len(raw):
            raise ArtifactError(f"{where} text does not match its recorded digest and size")
    elif not DIGEST.fullmatch(str(value.get("sha256"))) or not _integer(value.get("size"), 0, 2 ** 53):
        raise ArtifactError(f"{where} needs its text, or its SHA-256 and size")
    if type(value.get("complete", True)) is not bool:
        raise ArtifactError(f"{where} complete must be true or false")
    return {"sha256": value.get("sha256") or sha256(raw), "size": value.get("size", len(raw or b"")),
            "complete": value.get("complete", True), "raw": raw}


def _observation(item, where, origin, names):
    """Check one recorded answer. Messages never repeat an address that was refused."""
    _fields(item, {"url", "method", "client", "observed_at"},
            {"redirects", "status", "headers", "body", "failure"}, where)
    try:
        seen_origin, path, extra = _parts(item["url"])
    except ValueError as error:
        raise ArtifactError(f"{where}: its URL {error}") from None
    if seen_origin != origin:
        if seen_origin.startswith("http://"):
            raise ArtifactError(f"{where}: its URL uses plain http")
        raise ArtifactError(f"{where}: its URL is on another site, not the approved origin")
    if extra:
        raise ArtifactError(f"{where}: its URL has a query or fragment; record the plain address")
    if path not in names:
        raise ArtifactError(f"{where}: its URL is not the address of a file in the manifest")
    if item["method"] not in ("GET", "HEAD"):
        raise ArtifactError(f"{where}: only GET and HEAD answers are accepted")
    if not isinstance(item["client"], str) or not item["client"].strip():
        raise ArtifactError(f"{where}: say which client asked")
    try:
        if not TIME.fullmatch(item["observed_at"]):
            raise ValueError
        observed_at = datetime.fromisoformat(item["observed_at"][:19] + "+00:00")
    except (TypeError, ValueError):
        raise ArtifactError(f"{where}: observed_at must be a UTC time such as 2026-01-31T12:00:00Z") from None
    redirects = item.get("redirects", [])
    if not isinstance(redirects, list) or len(redirects) > MAX_REDIRECTS:
        raise ArtifactError(f"{where}: redirects must be a list of at most {MAX_REDIRECTS} steps")
    for step in redirects:
        _fields(step, {"status", "location"}, set(), f"{where} redirect")
        if not _integer(step["status"], 300, 399) or not isinstance(step["location"], str):
            raise ArtifactError(f"{where}: each redirect needs a 3xx status and a location")
    seen = {"name": names[path], "url": origin + path, "method": item["method"], "client": item["client"],
            "observed_at": item["observed_at"], "time": observed_at, "redirects": redirects,
            "failure": item.get("failure"), "status": item.get("status"), "headers": {}, "body": None}
    if "failure" in item:
        if item["failure"] not in FAILURES or {"status", "headers", "body"} & item.keys():
            raise ArtifactError(f"{where}: failure must be one of {', '.join(FAILURES)}, without an answer beside it")
        return seen
    if not _integer(item.get("status"), 100, 599):
        raise ArtifactError(f"{where}: record a final status or a failure")
    headers = item.get("headers", {})
    if not isinstance(headers, dict) or not all(isinstance(value, str) for value in headers.values()):
        raise ArtifactError(f"{where}: headers must be names with text values")
    seen["headers"] = {name.lower(): value for name, value in headers.items()}
    if len(seen["headers"]) != len(headers):
        raise ArtifactError(f"{where}: a header is recorded twice")
    if kept_out := sorted(seen["headers"].keys() - HEADERS):
        raise ArtifactError(f"{where}: remove these headers from the recording, only "
                            f"{', '.join(sorted(HEADERS))} may be kept: {_shown(', '.join(kept_out))}")
    if ("body" in item) != (item["method"] == "GET"):
        raise ArtifactError(f"{where}: a GET answer needs its body, and a HEAD answer has none")
    if "body" in item:
        seen["body"] = _body(item["body"], f"{where} body")
    return seen


def load_observations(raw, origin, release):
    """Return whether the file is a fixture, the admitted origin, and its checked answers."""
    data = _json(raw)
    _fields(data, {"schema_version", "kind", "evidence", "observations"}, {"note"}, "The observations file")
    if data["schema_version"] != 1 or data["kind"] != KIND:
        raise ArtifactError(f"The observations file must have schema_version 1 and kind {KIND}")
    if data["evidence"] not in (FIXTURE, OBSERVED):
        raise ArtifactError(f'The observations file must say whether its evidence is "{FIXTURE}" or "{OBSERVED}"')
    fixture = data["evidence"] == FIXTURE
    origin = approved_origin(origin, fixture=fixture)
    if not isinstance(data["observations"], list):
        raise ArtifactError("observations must be a list")
    names = release.names_by_address()
    return fixture, origin, [_observation(item, f"Observation {number}", origin, names)
                             for number, item in enumerate(data["observations"], 1)]


# Pages changed at the edge ------------------------------------------------------------------------------------------

TAG_END = rb"""(?:[^>"']|"[^"]*"|'[^']*')*>"""
PIECE = re.compile(
    rb"<!--.*?-->"
    rb"|<(script|style|title|textarea|noscript|iframe|xmp|noembed|noframes)(?=[\s/>])" + TAG_END + rb".*?</\1(?=[\s/>])[^>]*>"
    rb"|<[!/?a-z]" + TAG_END + rb"|\s+|[^<\s]+|<", re.I | re.S)
# An addition must be well formed and closed, so it cannot swallow what follows it.
ADDED_COMMENT = re.compile(rb"<!--(?!-?>)(?:(?!--!?>).)*-->", re.S)
ADDED_TAG = re.compile(rb"<(script|meta|link)(?=[\s/>])", re.I)
ATTRIBUTE = re.compile(rb"""\s+([a-z_:][\w:.-]*)(?:\s*=\s*(?:"([^"<>]*)"|'([^'<>]*)'|([^\s"'<>=`]+)))?""", re.I)
AFTER_ATTRIBUTES = {b"script": re.compile(rb"\s*>(?:(?!<!--|</script).)*</script\s*>", re.I | re.S),
                    b"meta": re.compile(rb"\s*/?>"), b"link": re.compile(rb"\s*/?>")}


def _addition(piece, origin, edge_origins):
    """Describe one added piece, or refuse it: it must not move, hide or replace the page."""
    entry = {"kind": "comment", "bytes": len(piece), "sha256": sha256(piece)}
    if ADDED_COMMENT.fullmatch(piece):
        return entry
    found = ADDED_TAG.match(piece)
    if not found:
        tag = re.match(rb"<[!/]?[a-zA-Z][\w-]*", piece)
        raise ValueError(f"has `{_shown(tag.group().decode('ascii'))}>`" if tag else "has other text")
    entry["kind"] = kind = found.group(1).decode().lower()
    attributes, position = {}, found.end()
    while attribute := ATTRIBUTE.match(piece, position):
        name, *values = attribute.groups(b"")
        # Browsers use the first of two equal attributes, so a second one is only there to mislead.
        if attributes.setdefault(name.lower().decode(), values) is not values:
            raise ValueError(f"has a malformed `<{kind}>`")
        position = attribute.end()
    if not AFTER_ATTRIBUTES[kind.encode()].fullmatch(piece, position):
        raise ValueError(f"has a malformed `<{kind}>`")
    attributes = {name: html.unescape(b"".join(values).decode("utf-8", "replace")) for name, values in attributes.items()}
    if kind == "meta" and {"http-equiv", "charset"} & attributes.keys():
        raise ValueError("has an added `<meta>` that can redirect or reinterpret the page")
    if kind == "link" and "stylesheet" in attributes.get("rel", "").lower().split():
        raise ValueError("has an added stylesheet")
    if kind != "script" and any(name.startswith("on") for name in attributes):
        raise ValueError(f"has an added `<{kind}>` with a script in it")
    if kind == "script":
        entry["from"] = "inline"
        if "src" in attributes:
            try:
                script_origin, path, _ = _parts(urljoin(origin + "/", attributes["src"]))
            except ValueError:
                raise ValueError("has an added script whose address is not a plain URL") from None
            if script_origin != origin and script_origin not in edge_origins:
                raise ValueError(f"has an added script from `{_shown(script_origin)}`, which was not given as an edge origin")
            entry["from"] = script_origin + path
    return entry


def edge_additions(page, body, origin, edge_origins=()):
    """List what `body` adds to `page`; raise ValueError unless additions are the only difference.

    Every byte of the page must be in the body, in order, so that taking the
    additions out gives the page back. A piece that fits the page is never
    treated as an addition; that finds the match whenever there is one.
    """
    added, at, position, after_tag, blanks = [], 0, 0, True, 0

    def where():
        newlines = page.count(b"\n", 0, at)
        return f"at line {newlines + 1} of the expected page"

    while position < len(body):
        piece = PIECE.match(body, position).group()
        position += len(piece)
        if page.startswith(piece, at):
            at += len(piece)
        elif piece.isspace():
            before = at
            for blank in piece:
                at += page[at:at + 1] == bytes([blank])
            extra = len(piece) - (at - before)
            if extra and not after_tag and body[position:position + 1] not in {b"<", b""}:
                raise ValueError(f"has changed text {where()}")
            blanks += extra
        else:
            try:
                entry = _addition(piece, origin, edge_origins)
            except ValueError as error:
                raise ValueError(f"{error} {where()}") from None
            if at == 0 and entry["kind"] != "comment":
                raise ValueError("has an element before the doctype, which changes how the page is drawn")
            added.append(entry)
        after_tag = piece.startswith(b"<")
    if at != len(page):
        raise ValueError(f"stops {where()}")
    if blanks:
        added.append({"kind": "blank space", "bytes": blanks})
    return added


# Results ------------------------------------------------------------------------------------------------------------


def _redirect_problem(seen, origin):
    """Say what is wrong with the redirect steps, or return None when they are the expected single one."""
    current, short = seen["url"], _short_address(seen["name"])
    for step in seen["redirects"]:
        try:
            if not PLAIN_URL.fullmatch(step["location"]):
                raise ValueError
            current = urljoin(current, step["location"])
            target, path, extra = _parts(current)
        except ValueError:
            return "Redirects to an address that is not a plain URL."
        if target != origin:
            return f"Redirects away from the site, to `{_shown(target)}`."
    if short is None:
        return "Redirects, but only pages have a short address."
    if len(seen["redirects"]) > 1:
        return f"Takes {len(seen['redirects'])} redirects; one, to `{_shown(short)}`, is expected."
    if path != short or extra:
        return f"Redirects to `{_shown(path)}`; `{_shown(short)}` is expected."
    if seen["redirects"][0]["status"] not in CANONICAL_REDIRECTS:
        return f"Redirects with status {seen['redirects'][0]['status']}."
    return None


def _type_problem(name, headers):
    kind, *parameters = [part.strip().lower() for part in headers.get("content-type", "").split(";")]
    expected = CONTENT_TYPES[PurePosixPath(name).suffix]
    if not kind:
        return "No content type was recorded."
    if kind not in expected:
        return f"Served as `{_shown(kind)}`; `{sorted(expected)[-1]}` is expected."
    for parameter in parameters:
        if parameter.startswith("charset=") and parameter[8:].strip("\"'") not in {"utf-8", "utf8"}:
            return f"Served with `{_shown(parameter)}`; the release is UTF-8."
    return None


def _compare_body(seen, release, origin, edge_origins):
    """Return exact, edge-modified or unexpected for a complete 200 answer, with the reason."""
    name, body = seen["name"], seen["body"]
    if body["sha256"] == release.files[name]:
        return EXACT, "Same bytes as the release.", []
    length = seen["headers"].get("content-length", "")
    if re.fullmatch(r"[0-9]{1,15}", length) and int(length) > body["size"] and "content-encoding" not in seen["headers"]:
        return UNEXPECTED, f"The body is cut short: {body['size']} of {int(length)} bytes.", []
    if not body["complete"]:
        return UNEXPECTED, f"The body is cut short after {body['size']} bytes.", []
    other = next((path for path, digest in release.files.items() if digest == body["sha256"]), None)
    if other:
        return UNEXPECTED, f"The body is another file of the release, `{_shown(other)}`.", []
    encoding = seen["headers"].get("content-encoding", "identity")
    if encoding != "identity":
        return UNEXPECTED, f"The bytes differ from the release. The answer was sent as `{_shown(encoding)}`; record the decoded body.", []
    if not name.endswith(".html"):
        return UNEXPECTED, "The bytes differ from the release.", []
    missing = [text for text, absent in (("the recorded body", body["raw"] is None),
                                         ("the expected page in the release folder", name not in release.pages)) if absent]
    if missing:
        return UNEXPECTED, ("The bytes differ from the release. Whether the edge changed them cannot be told without "
                            + " and ".join(missing) + "."), []
    try:
        added = edge_additions(release.pages[name], body["raw"], origin, edge_origins)
    except ValueError as error:
        return UNEXPECTED, f"The page is not the expected one with edge additions: it {error}.", []
    counts = Counter(entry["kind"] for entry in added)
    return EDGE, "All expected bytes are there, with additions: " + ", ".join(
        kind if kind == "blank space" else f"{count} {kind}{'s' if count > 1 else ''}" for kind, count in counts.items()) + ".", added


def classify(seen, release, origin, edge_origins=()):
    """Put one recorded answer in exactly one class. Redirects are checked before what lies behind them."""
    answer = {"result": UNEXPECTED, "reason": "", "body_behind_redirect": None, "added": []}
    if seen["redirects"] and (problem := _redirect_problem(seen, origin)):
        return dict(answer, reason=problem)
    prefix = f"Expected redirect to `{_shown(_short_address(seen['name']))}`. " if seen["redirects"] else ""
    status = seen["status"]
    if seen["failure"]:
        return dict(answer, result=UNOBSERVED, reason=f"{prefix}No answer was recorded: {seen['failure']}.")
    if status in REFUSED:
        return dict(answer, result=UNOBSERVED, reason=f"{prefix}The client was refused with status {status}.")
    if status != 200:
        return dict(answer, reason=f"{prefix}Status {status}; 200 is expected.")
    if problem := _type_problem(seen["name"], seen["headers"]):
        return dict(answer, reason=prefix + problem)
    if seen["body"] is None:
        return dict(answer, result=UNOBSERVED, reason=f"{prefix}Only the headers were asked for, so the content is unknown.")
    result, reason, added = _compare_body(seen, release, origin, edge_origins)
    if seen["redirects"] and result != UNEXPECTED:
        return dict(answer, result=REDIRECTED, reason=prefix + reason, body_behind_redirect=result, added=added)
    return dict(answer, result=result, reason=prefix + reason, added=added)


def build_report(release, origin, raw_observations, edge_origins=()):
    """Classify every expected file. Refused input raises ArtifactError and gives no report."""
    fixture, origin, observations = load_observations(raw_observations, origin, release)
    edge_origins = {approved_origin(text, fixture=fixture, what="edge origin") for text in edge_origins}
    attempts = {name: [] for name in release.files}
    for seen in sorted(observations, key=lambda seen: seen["time"], reverse=True):
        body = seen["body"] or {}
        attempts[seen["name"]].append(dict(
            {key: seen[key] for key in ("url", "method", "observed_at")}, client=_shown(seen["client"]),
            redirects=[{"status": step["status"], "location": _shown(_safe_location(step["location"]))}
                       for step in seen["redirects"]],
            status=seen["status"], failure=seen["failure"], content_type=_shown(seen["headers"].get("content-type", "")),
            sha256=body.get("sha256"), size=body.get("size"), **classify(seen, release, origin, edge_origins)))
    paths = []
    for name in sorted(release.files):
        entry = {"path": name, "url": origin + _address(name), "expected_sha256": release.files[name],
                 "result": UNOBSERVED, "reason": "No answer was recorded.", "body_behind_redirect": None}
        if attempts[name]:
            decisive = max(attempts[name], key=lambda item: (RANK[item["result"]], item["body_behind_redirect"] == EDGE))
            entry.update({key: decisive[key] for key in ("result", "reason", "body_behind_redirect")})
            others = Counter(item["result"] for item in attempts[name] if item is not decisive)
            if others:
                entry["reason"] += " Other attempts: " + ", ".join(
                    f"{others[result]} {result}" for result in RESULTS if others[result]) + "."
            attempts[name].remove(decisive)
            attempts[name].insert(0, decisive)
        paths.append(dict(entry, attempts=attempts[name]))
    counts = Counter(entry["result"] for entry in paths)
    behind = Counter(entry["body_behind_redirect"] for entry in paths if entry["result"] == REDIRECTED)
    times = sorted((seen["time"], seen["observed_at"]) for seen in observations)
    return {
        "notice": FIXTURE_NOTICE if fixture else OBSERVED_NOTICE,
        "evidence": FIXTURE if fixture else OBSERVED,
        "schema_version": 1, "kind": "paper2bench-site-readback-report",
        "publication_attested_by_this_command": False, "limits": LIMITS_NOTICE,
        "summary": ", ".join(f"{counts[result]} {result}" for result in RESULTS),
        "counts": {result: counts[result] for result in RESULTS},
        "bodies_behind_redirects": {result: behind[result] for result in (EXACT, EDGE)},
        "expected_release": {"manifest_sha256": release.manifest_sha256, "source_commit": release.source_commit,
                             "source_tree": release.source_tree, "files": len(release.files)},
        "origin": origin, "edge_origins": sorted(edge_origins),
        "observations": {"sha256": sha256(raw_observations), "answers": len(observations),
                         "clients": sorted({_shown(seen["client"]) for seen in observations}),
                         "first_observed_at": times[0][1] if times else None,
                         "last_observed_at": times[-1][1] if times else None},
        "paths": paths,
    }


def behind_redirects(report):
    return "Bodies behind the expected redirects: " + ", ".join(
        f"{count} {result}" for result, count in report["bodies_behind_redirects"].items()) + "."


def render_markdown(report):
    """Write the same report for a reader, problems first."""
    lines = [f"> **{report['notice']}**", ""] if report["evidence"] == FIXTURE else []
    release, seen = report["expected_release"], report["observations"]
    lines += ["# Site readback report", "", f"**{report['summary']}**", "", report["limits"], ""]
    if report["counts"][REDIRECTED]:
        lines += [behind_redirects(report), ""]
    lines += [f"- Evidence: {report['notice']}", f"- Site: `{report['origin']}`",
              f"- Expected release: commit `{release['source_commit']}`, {release['files']} files",
              f"- Pinned manifest SHA-256: `{release['manifest_sha256']}`",
              f"- Observations: {seen['answers']} answers, file SHA-256 `{seen['sha256']}`",
              f"- Observed from {seen['first_observed_at']} to {seen['last_observed_at']}" if seen["answers"] else "- Nothing was observed",
              "- Clients: " + (", ".join(f"`{client}`" for client in seen["clients"]) or "none"), "",
              "| File | Result | Answer | Body | Observed | Why |", "| --- | --- | --- | --- | --- | --- |"]
    order = (UNEXPECTED, UNOBSERVED, EDGE, REDIRECTED, EXACT)
    added, others = [], []
    for entry in sorted(report["paths"], key=lambda entry: (order.index(entry["result"]), entry["path"])):
        answer = body = when = "none"
        if entry["attempts"]:
            decisive = entry["attempts"][0]
            steps = [f"{step['status']} to `{step['location']}`" for step in decisive["redirects"]]
            answer = ", then ".join(steps + [str(decisive["status"] or decisive["failure"])])
            when = decisive["observed_at"]
            if decisive["sha256"]:
                body = f"`{decisive['sha256'][:12]}`, {decisive['size']} bytes"
            added += [(entry["path"], piece) for piece in decisive["added"]]
            others += [(entry["path"], attempt) for attempt in entry["attempts"][1:]]
        lines.append(f"| `{_shown(entry['path'])}` | {entry['result']} | {answer} | {body} | {when} | {entry['reason']} |")
    if others:
        lines += ["", "## Other attempts for the same files", ""]
        lines += [f"- `{_shown(path)}`: {attempt['result']}, by `{attempt['client']}`, {attempt['observed_at']}. {attempt['reason']}"
                  for path, attempt in others]
    if added:
        lines += ["", "## Added at the edge", "",
                  "Added scripts were not read or run. A script can still change a page after it loads.", ""]
        for path, piece in added:
            detail = f", from `{_shown(piece['from'])}`" if piece.get("from", "inline") != "inline" else ""
            digest = f", SHA-256 `{piece['sha256'][:12]}`" if "sha256" in piece else ""
            inline = "inline " if piece.get("from") == "inline" else ""
            lines.append(f"- `{_shown(path)}`: {inline}{piece['kind']}, {piece['bytes']} bytes{detail}{digest}")
    return "\n".join(lines) + "\n"


# Optional live collector --------------------------------------------------------------------------------------------

CLIENT = "paper2bench-site-readback"


def _request(origin, path, method, seconds, max_bytes):
    """Send one request without cookies, credentials or redirects. Return its answer, or a failure word."""
    split = urlsplit(origin)
    connect = http.client.HTTPSConnection if split.scheme == "https" else http.client.HTTPConnection
    connection, expired, watchdog = connect(split.hostname, split.port, timeout=seconds), threading.Event(), None
    body, complete, started = bytearray(), True, time.monotonic()
    try:
        connection.connect()
        sock = connection.sock

        def hang_up():
            expired.set()
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        # The socket timeout alone never ends an answer that arrives one byte at a time.
        watchdog = threading.Timer(max(0, seconds - (time.monotonic() - started)), hang_up)
        watchdog.daemon = True
        watchdog.start()
        connection.request(method, path, headers={"User-Agent": CLIENT, "Accept-Encoding": "identity"})
        with connection.getresponse() as answer:
            try:
                while complete and (chunk := answer.read1(min(65536, max_bytes + 1 - len(body)))):
                    body += chunk
                    complete = len(body) <= max_bytes
            except http.client.IncompleteRead:
                complete = False
    except (OSError, http.client.HTTPException) as error:
        return "timeout" if expired.is_set() or isinstance(error, TimeoutError) else "connection failed"
    finally:
        if watchdog:
            watchdog.cancel()
        connection.close()
    if expired.is_set():
        return "timeout"
    headers = {name: answer.getheader(name) for name in sorted(HEADERS) if answer.getheader(name) is not None}
    length = headers.get("content-length", "")
    if method == "GET" and re.fullmatch(r"[0-9]{1,15}", length) and int(length) > len(body):
        complete = False
    return answer.status, headers, answer.getheader("Location"), bytes(body), complete


def collect(release, origin, *, method="GET", loopback_test=False,
            seconds=20, total_seconds=600, max_bytes=MAX_FILE_BYTES, total_bytes=MAX_TOTAL_BYTES):
    """Ask the approved Site once for each expected file and return the observations.

    This is the only function here that uses the network, and nothing calls it by
    default. It sends GET or HEAD to addresses worked out from the manifest, never
    to one the server names: a redirect is followed only when it is a page's own
    short address. When a limit for the whole run is reached, the files that are
    left stay unasked and the report calls them not observed.
    `loopback_test` allows http://127.0.0.1 only, and marks the result as a fixture.
    """
    if method not in {"GET", "HEAD"}:
        raise ArtifactError("The collector sends only GET and HEAD")
    origin = approved_origin(origin, fixture=loopback_test)
    if loopback_test and not re.fullmatch(r"http://127\.0\.0\.1(?::\d+)?", origin):
        raise ArtifactError("The loopback test asks only http://127.0.0.1")
    deadline, received, observations = time.monotonic() + total_seconds, 0, []
    for name in sorted(release.files):
        redirects, address = [], _address(name)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        item = {"url": origin + address, "method": method, "client": CLIENT, "observed_at": now, "redirects": redirects}
        while True:
            left = min(seconds, deadline - time.monotonic())
            if left <= 0 or received >= total_bytes:
                break
            answer = _request(origin, address, method, left, min(max_bytes, total_bytes - received))
            if isinstance(answer, str):
                item["failure"] = answer
                break
            status, headers, location, body, complete = answer
            received += len(body)
            if 300 <= status <= 399 and location is not None:
                redirects.append({"status": status, "location": _safe_location(location)})
                if _redirect_problem(dict(item, name=name), origin) is None:
                    address = _short_address(name)
                    continue
                item["failure"] = "redirect not followed"
                break
            item.update(status=status, headers=headers)
            if method == "GET":
                item["body"] = {"sha256": sha256(body), "size": len(body), "complete": complete}
                if name.endswith(".html") and status == 200:
                    try:
                        item["body"]["text"] = body.decode("utf-8")
                    except UnicodeDecodeError:
                        pass  # The digest is kept; without the text the report cannot call it an edge change.
            break
        if "status" in item or "failure" in item:
            observations.append(item)
    return {"schema_version": 1, "kind": KIND, "evidence": FIXTURE if loopback_test else OBSERVED,
            "observations": observations}


# Command line -------------------------------------------------------------------------------------------------------


def _write_new(path, text):
    try:
        with open(path, "x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError:
        raise ArtifactError(f"{path} already exists; keep it and choose another place") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="Classify recorded answers; does not use the network")
    live = commands.add_parser("collect", help="Ask the approved Site once for each file and record the answers")
    for command in (report, live):
        command.add_argument("--release", required=True, type=Path,
                             help="Approved dist folder: asset-manifest.json, build-provenance.json and the HTML pages")
        command.add_argument("--manifest-sha256", required=True, help="SHA-256 of the approved asset-manifest.json")
        command.add_argument("--origin", required=True, help="The one approved Site, such as https://site.example")
    report.add_argument("--observations", required=True, type=Path, help="File of recorded answers")
    report.add_argument("--edge-origin", action="append", default=[],
                        help="Another origin the host is known to add scripts from; repeat for each")
    report.add_argument("--output", required=True, type=Path, help="Folder for site-readback.json and site-readback.md")
    live.add_argument("--method", choices=("GET", "HEAD"), default="GET")
    live.add_argument("--output", required=True, type=Path, help="New file for the recorded answers")
    live.add_argument("--loopback-test", action="store_true",
                      help="Ask a test server on http://127.0.0.1 instead; the result is marked as a fixture")
    args = parser.parse_args(argv)
    try:
        release = load_release(args.release, args.manifest_sha256)
        if args.command == "collect":
            if args.output.exists():
                raise ArtifactError(f"{args.output} already exists; keep it and choose another place")
            recorded = collect(release, args.origin, method=args.method, loopback_test=args.loopback_test)
            _write_new(args.output, json.dumps(recorded, indent=2, ensure_ascii=False) + "\n")
            print(f"Recorded {len(recorded['observations'])} of {len(release.files)} files in {args.output}")
            return 0
        raw = _file(args.observations)
        result = build_report(release, args.origin, raw, args.edge_origin)
        targets = args.output / "site-readback.json", args.output / "site-readback.md"
        if any(target.exists() for target in targets):
            raise ArtifactError(f"{args.output} already holds a report; keep it and choose another folder")
        args.output.mkdir(parents=True, exist_ok=True)
        _write_new(targets[0], json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        _write_new(targets[1], render_markdown(result))
    except (ArtifactError, OSError) as error:
        print(f"Site readback refused: {error}", file=sys.stderr)
        return 2
    if result["evidence"] == FIXTURE:
        print(FIXTURE_NOTICE)
    print(result["summary"])
    if result["counts"][REDIRECTED]:
        print(behind_redirects(result))
    return 1 if result["counts"][UNEXPECTED] or result["counts"][UNOBSERVED] else 0


if __name__ == "__main__":
    sys.exit(main())
