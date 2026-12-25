"""The page where a person reviews a draft task against its paper.

``build_review`` puts the paper, the draft and the report of a draft check into one
document, and ``review_html`` shows it as a page that works offline. A report is only
shown next to the paper, the requirements and the draft it was made from. Anything else
is refused, because a finding beside the wrong text misleads the reader. Nothing here
judges a draft or calls a model, and a page without errors still needs a person.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from pathlib import Path

import yaml

from .bundles import MAX_CONFIG_NODES, MAX_FILE_BYTES, _read_regular_file, canonical_json, read_json
from .evidence import load_index, sha256
from .grounded_authoring import saved_extraction, split_plan, strip_tags
from .grounding import LIMITATIONS, GroundingError, audit_draft, checked_requirements, requirement_labels
from .page import render_page

SCHEMA = "paper2bench-review/v1"
ARTIFACTS = ("plan", "config", "instruction")
MAX_SAVED_BYTES = 32 * 1024 * 1024
# A code without a title is shown in its own words, so a newer report still opens.
TITLES = {"conflicting_value": "Different value", "unsupported_value": "Value not in the paper", "value_out_of_context": "Value from another setting",
          "wrong_unit": "Wrong unit", "unsupported_name": "Name not in the paper", "unknown_reference": "Figure, table or section does not exist",
          "unverified_identifier": "Identifier nobody checked", "result_leak": "Gives away a result", "omitted_requirement": "Left out",
          "incomplete_requirement": "Only partly there", "reversed_meaning": "Says the opposite",
          "unresolved_requirement": "Not settled in the paper", "unproven_requirement": "Requirement says more than its quote",
          "unknown_requirement": "Tag without a requirement", "mislabelled_citation": "Tag on the wrong line"}


class ReviewError(ValueError):
    """The paper, the draft and the report cannot be shown together."""


def _text(value) -> str:
    """Any value of a report as text that can be written to a file."""
    text = value if isinstance(value, str) else "" if value is None else str(value)
    return text.encode("utf-8", "replace").decode("utf-8")


def _name(value) -> str:
    """A configuration value that can stand as a name. A list or a mapping cannot."""
    return "" if isinstance(value, (dict, list, set, tuple, bytes, bool)) else " ".join(_text(value).split())


def _records(value) -> list:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _counts(value) -> dict:
    return {_text(name): number for name, number in value.items() if type(number) is int and number >= 0} if isinstance(value, dict) else {}


def _sha256(value):
    try:
        return sha256(canonical_json(value))
    except (TypeError, ValueError, RecursionError):
        return None         # Not JSON, so no report can carry its hash.


# -- the draft ------------------------------------------------------------------------

def _refuse_expansion(value):
    """Aliases let a few lines of YAML stand for billions of values. Count them before anything expands them."""
    nodes, characters, waiting = 10 * MAX_CONFIG_NODES, MAX_FILE_BYTES, [value]
    while waiting:
        item = waiting.pop()
        children = [*item.keys(), *item.values()] if isinstance(item, dict) else item if isinstance(item, (list, tuple, set)) else ()
        nodes -= len(children)
        characters -= len(item) if isinstance(item, (str, bytes)) else 0
        if nodes < 0 or characters < 0:
            raise ReviewError("The configuration stands for more values than can be checked")
        waiting.extend(children)


def _value_at(node, path, tried):
    """The YAML node a path such as ``datasets[0].name`` leads to. A key may itself contain dots."""
    if not path:
        return node
    if (id(node), len(path)) in tried:      # Aliases can lead a tree back into itself.
        return None
    tried.add((id(node), len(path)))
    if isinstance(node, yaml.SequenceNode):
        step = re.match(r"\[([0-9]{1,9})\]\.?", path)
        if step and int(step[1]) < len(node.value):
            return _value_at(node.value[int(step[1])], path[step.end():], tried)
    elif isinstance(node, yaml.MappingNode):
        # As in loading, the last of two equal keys wins, and a written key wins over a merged one.
        values = {key.value: value for key, value in node.value if isinstance(key, yaml.ScalarNode)}
        for name in sorted((name for name in values if path.startswith(name)), key=len):
            rest = path[len(name):]
            if rest[:1] in {"", ".", "["}:
                found = _value_at(values[name], rest.removeprefix("."), tried)
                if found is not None:
                    return found
    return None


class _Config:
    """A configuration as it loads, and the line on which each of its values is written."""

    def __init__(self, text):
        try:
            loader = yaml.SafeLoader(text)
            try:
                # One pass, so the lines belong to the very nodes the values were built from.
                self.root = loader.get_single_node()
                self.data = None if self.root is None else loader.construct_document(self.root)
            finally:
                loader.dispose()
        except (yaml.YAMLError, ValueError, TypeError, OverflowError, RecursionError) as error:
            mark = getattr(error, "problem_mark", None)
            raise ReviewError("The configuration is not valid YAML" + (f": see line {mark.line + 1}" if mark else "")) from error
        if not isinstance(self.data, dict):
            raise ReviewError("The configuration must be a mapping of fields")
        _refuse_expansion(self.data)
        self.sha256 = _sha256(self.data)
        if self.sha256 is None:
            raise ReviewError("The configuration holds a value the check cannot compare, such as a date. Put it in quotes")
        self._nodes, self._starts, words, length = {}, [], [], 0
        for line in text.splitlines():
            self._starts.append(length)
            words.append(" ".join(line.split()) + " " if line.strip() else "")
            length += len(words[-1])
        self._words = "".join(words)

    def line(self, location, text=""):
        """The line of a value the checker names, or None.

        A value can run over many lines, and text the agent sees has no path of its
        own. There ``text`` decides, if the configuration holds it exactly once.
        """
        if location not in self._nodes:
            self._nodes[location] = _value_at(self.root, location, set()) if location and len(location) <= 400 else None
        node, first, last = self._nodes[location], 1, len(self._starts)
        if node is not None:
            first, last = node.start_mark.line + 1, min(node.end_mark.line + 1, last)
        if text and (node is None or last > first):
            wanted, end = " ".join(text.split()), self._starts[last] if last < len(self._starts) else len(self._words)
            at = self._words.find(wanted, self._starts[first - 1], end)
            if at >= 0 and self._words.find(wanted, at + 1, end) < 0:
                return bisect_right(self._starts, at)
        return first if node is not None else None


# -- the paper ------------------------------------------------------------------------

class _Paper:
    """The pages of an index, and the place of a quote in them."""

    def __init__(self, index):
        self.pages = {page["page"]: page["text"] for page in index["pages"]}
        self._spans = {span["id"]: span for span in index["spans"]}
        self._found = {}

    def cite(self, entry):
        """Page, character offsets and the exact text there; None if the paper does not hold the quote."""
        quote, start, end = entry.get("quote"), entry.get("start"), entry.get("end")
        if not isinstance(quote, str) or not quote.strip():
            return None
        span, page = self._spans.get(_text(entry.get("span_id"))), entry.get("page")
        if span is not None:
            page = span["page"]
            if type(start) is int and type(end) is int and 0 <= start < end and self.pages[page][span["start"] + start:span["start"] + end] == quote:
                return {"page": page, "start": span["start"] + start, "end": span["start"] + end, "quote": quote}
        key = (quote, page if type(page) is int else None)
        if key not in self._found:
            self._found[key] = self._search(*key)
        return self._found[key]

    def _search(self, quote, page):
        """Look for a quote whose recorded place is missing or wrong, as for a name that a line break splits.

        A few letters turn up anywhere, so finding them would prove nothing.
        """
        letters = re.findall(r"[^\W_]", quote)
        if len(letters) < 7:
            return None
        order = sorted(self.pages, key=lambda number: number != page)
        places = ((number, self.pages[number].find(quote)) for number in order)
        found = next(((number, at, at + len(quote)) for number, at in places if at >= 0), None)
        if found is None and len(letters) <= 200:
            broken = re.compile(r"(?<![^\W_])" + r"[\W_]*".join(map(re.escape, letters)) + r"(?![^\W_])", re.I)
            matches = ((number, broken.search(self.pages[number])) for number in order)
            found = next(((number, *match.span()) for number, match in matches if match), None)
        return found and {"page": found[0], "start": found[1], "end": found[2], "quote": self.pages[found[0]][found[1]:found[2]]}


# -- the document ---------------------------------------------------------------------

def _refuse_other_texts(report, index, requirements, checked, config, texts):
    """A report describes one paper, one list of requirements and one draft."""
    recorded = report.get("draft_sha256") if isinstance(report.get("draft_sha256"), dict) else {}
    # A list saved by the check carries what that version of the checker noted on each item,
    # so its own hash counts as well as the hash of the list as it is read today.
    pairs = [("paper", report.get("index_sha256"), {index["index_sha256"]}), ("paper", report.get("source_sha256"), {index["source"]["sha256"]}),
             ("requirements", report.get("requirements_sha256"), {_sha256(checked), _sha256(requirements)}),
             ("configuration", recorded.get("config"), {config.sha256}),
             *((name, recorded.get(name), {sha256(texts[name].encode("utf-8"))}) for name in ("plan", "instruction"))]
    if any(not isinstance(value, str) for _, value, _ in pairs):
        raise ReviewError("The report does not say which draft it checked. Check the draft again")
    changed = list(dict.fromkeys(name for name, value, actual in pairs if value not in actual))
    if changed:
        raise ReviewError(f"This report was made for other files. Different from what was checked: {', '.join(changed)}. Check the draft again")


def _status(report, errors, warnings, because) -> str:
    """The report's own status, unless it is unknown here or contradicts the findings. Doubt never reads as clean."""
    if errors:
        return "findings"
    if report.get("status") in ("clean", "inconclusive"):
        return "inconclusive" if because else report["status"]
    return "findings" if warnings else "inconclusive"


def _repairs(history, original_report):
    if history is None:
        return None
    rounds = []
    for number, item in enumerate(_records(history), 1):
        decisions, counts = _records(item.get("decisions")), _counts(item)
        accepted = sum(bool(decision.get("accepted")) for decision in decisions)
        rounds.append({"round": counts.get("round", number), "errors_before": counts.get("errors_before"), "errors_after": counts.get("errors_after"),
                       "outcome": _text(item.get("outcome")), "accepted": accepted,
                       "refused": len(_records(item.get("refused_edits"))) + len(decisions) - accepted,
                       "reason": None if item.get("reason") is None else _text(item["reason"])})
    first = original_report if isinstance(original_report, dict) else {}
    counts = _counts(first.get("summary"))
    return {"original": {"status": _text(first.get("status")), **counts} if "errors" in counts else None, "rounds": rounds}


def build_review(index, requirements, config_text, plan, instruction, report, *, history=None, original_report=None) -> dict:
    """Join a paper, a draft and its report into the document behind the review page.

    ``requirements`` is the list the draft was checked against. ``history`` and
    ``original_report`` describe repairs, if there were any. Raises ReviewError if the
    report belongs to other texts.
    """
    texts = {"plan": plan, "config": config_text, "instruction": instruction}
    for name, text in texts.items():
        if not isinstance(text, str):
            raise ReviewError(f"The {name} must be text")
        try:
            text.encode("utf-8")
        except UnicodeError as error:
            raise ReviewError(f"The {name} holds characters that no text file can") from error
    if not isinstance(report, dict) or not isinstance(report.get("findings"), list) or len(_records(report["findings"])) != len(report["findings"]):
        raise ReviewError("This is not the report of a draft check: it has no list of findings")
    try:
        checked = checked_requirements(requirements, index)
    except GroundingError as error:
        raise ReviewError(str(error)) from error
    config = _Config(config_text)
    _refuse_other_texts(report, index, requirements, checked, config, texts)
    if isinstance(original_report, dict) and original_report.get("index_sha256", report["index_sha256"]) != report["index_sha256"]:
        raise ReviewError("The report on the first draft was made for another paper")
    paper, labels = _Paper(index), requirement_labels(checked)
    draft = {name: [{"n": number, "text": line} for number, line in enumerate(text.splitlines(), 1)] for name, text in texts.items()}

    def evidence(item):
        return [cited for entry in _records(item.get("evidence")) if (cited := paper.cite(entry)) is not None]

    def place(item, text=""):
        """Where in the draft an entry points. A line that is not there becomes None, never a wrong one."""
        artifact, location, line = item.get("artifact"), _text(item.get("location")), None
        if artifact in ARTIFACTS:
            numbered = re.fullmatch(r"(?:\w+:)?line ([0-9]{1,9})", location)
            line = item["line"] if type(item.get("line")) is int else int(numbered[1]) if numbered else (
                config.line(location, text) if artifact == "config" else None)
            line = line if line is not None and 1 <= line <= len(draft[artifact]) else None
        else:                   # Such as "requirements", for a remark on that list. It has no line in the draft.
            artifact = _text(artifact) if isinstance(artifact, str) and artifact else "plan"
        return {"artifact": artifact, "line": line, "location": location}

    def where(places):
        found = []
        for name in places if isinstance(places, list) else []:
            artifact, _, location = _text(name).partition(":")
            entry = place({"artifact": artifact, "location": location})
            if artifact in ARTIFACTS and entry not in found:
                found.append(entry)
        return found

    coverage = {item["id"]: item for item in _records(report.get("coverage")) if isinstance(item.get("id"), str)}
    reviewed = []
    for item in checked:
        entry = coverage.get(item["id"], {})
        missing = entry.get("missing")
        reviewed.append({"ref": labels[item["id"]], "id": item["id"], "kind": item["kind"], "critical": item["critical"], "text": item["text"],
                         "status": item["status"], "verdict": _text(entry.get("verdict")) or item["status"],
                         "missing": [_text(name) for name in missing] if isinstance(missing, list) else [],
                         "where": where(entry.get("lines")), "evidence": evidence(item)})

    findings, used = [], set()
    for number, item in enumerate(report["findings"], 1):
        ident, code, text = _text(item.get("id")), _text(item.get("code")), _text(item.get("text"))
        while not ident or ident in used:       # The page links to findings by this name.
            ident, number = f"F{number}", number + 1
        used.add(ident)
        at, reference = place(item, text), item.get("requirement")
        findings.append({"id": ident, "severity": item["severity"] if item.get("severity") in ("error", "warning", "info") else "warning",
                         "code": code, "title": TITLES.get(code) or code.replace("_", " ").strip().capitalize() or "Finding",
                         "message": _text(item.get("message")), "artifact": at["artifact"], "line": at["line"], "location": at["location"],
                         "text": text, "subject": _text(item.get("subject")),
                         "requirement": reference if reference in labels.values() else None,
                         "evidence": evidence(item), "repairable": item.get("repairable") is True})

    support = [{**place(item), "subject": _text(item.get("subject")), "verdict": _text(item.get("verdict")), "evidence": evidence(item)}
               for item in _records(report.get("support"))]
    uncited = [{"page": item["page"], "quote": _text(item.get("quote"))} for item in _records(report.get("uncited_source_passages"))
               if type(item.get("page")) is int and item["page"] in paper.pages]
    given, applicable = _counts(report.get("summary")), [item for item in reviewed if item["critical"] and item["verdict"] != "not_applicable"]
    errors, warnings, notes = (sum(item["severity"] == severity for item in findings) for severity in ("error", "warning", "info"))
    if given.get("errors", errors) != errors:
        raise ReviewError(f"The report contradicts itself: it counts {given['errors']} errors and lists {errors}. Check the draft again")
    summary = {"errors": errors, "warnings": warnings, "notes": notes, "statements_supported": len(support), "critical_requirements": len(applicable),
               "critical_requirements_reflected": sum(item["verdict"] in {"covered", "declared"} for item in applicable),
               "source_settings_not_cited": len(uncited)}
    because = report.get("inconclusive_because")
    because = [_text(item) for item in because] if isinstance(because, list) else []
    status = _status(report, errors, warnings, because)
    limitations = report.get("limitations")
    return {
        "schema_version": 1, "kind": SCHEMA, "task_id": _name(config.data.get("task_id")),
        "title": _name(config.data.get("research_question")) or _name(config.data.get("task_id")) or "Draft review",
        "status": status, "inconclusive_because": because or (["unknown_report_status"] if status == "inconclusive" else []),
        "readiness": "blocked" if errors else "needs_review", "scientific_verdict": "not_assessed",
        "summary": {**summary, **given, "warnings": warnings, "notes": notes},
        "identity": {**{name: report[name] for name in ("source_sha256", "index_sha256", "requirements_sha256")},
                     "draft_sha256": {name: report["draft_sha256"][name] for name in ("config", "plan", "instruction")}},
        "paper": {"pages": [{"page": page, "text": text} for page, text in paper.pages.items()]},
        "requirements": reviewed, "draft": draft, "findings": findings, "support": support, "uncited": uncited,
        "repairs": _repairs(history, original_report),
        "limitations": [_text(item) for item in (limitations if isinstance(limitations, list) and limitations else LIMITATIONS)],
    }


def review_html(index, requirements, config_text, plan, instruction, report, *, history=None, original_report=None, title=None) -> str:
    """The review as one self-contained HTML page. It is for the curator: it shows the paper, its results and the plan."""
    document = build_review(index, requirements, config_text, plan, instruction, report, history=history, original_report=original_report)
    return render_page("review.html", document, title=_name(title) or document["title"])


# -- a task folder --------------------------------------------------------------------

def _read(path, reader):
    """Read one file of a task and say which one is the trouble."""
    try:
        return reader(path)
    except ValueError as error:
        raise ReviewError(f"Cannot use {path.name}: {error if path.exists() else 'it is missing'}") from error


def _saved(path):
    """A file the review can do without: None if it is missing or unreadable."""
    try:
        return read_json(path, limit=MAX_SAVED_BYTES)
    except ValueError:
        return None


def review_task(task_dir, *, index=None, requirements=None) -> dict:
    """The review document of a task folder. Never calls a model.

    The saved report is used only if every file still is what it was made for. After an
    edit by hand the draft is checked again. ``index`` and ``requirements`` replace the
    saved files: each is a path, or the loaded index and the list of requirements.
    """
    from .plan_generator import build_instruction_gt
    task = Path(task_dir)
    folder = task / "grounding"

    def text(path):
        return _read(path, lambda path: _read_regular_file(path, MAX_FILE_BYTES).decode("utf-8"))

    if not isinstance(index, dict):
        index = _read(Path(index or folder / "evidence_index.json"), load_index)
    if isinstance(requirements, (list, dict)):
        given = requirements if isinstance(requirements, dict) else {"requirements": requirements}
        extraction = {"status": given.get("status") or "complete", "requirements": given.get("requirements")}
    else:
        extraction = _read(Path(requirements or folder / "requirements.json"), saved_extraction)
    config_text, instruction, combined = (text(task / name) for name in ("task_config.yaml", "instruction.txt", "instruction_gt.txt"))
    plan = split_plan(instruction, combined)

    report, repairs = _saved(folder / "report.json"), _saved(folder / "repairs.json")
    if isinstance(report, dict):
        plans = [plan]
        try:
            # The check read the plan with its [REQ-3] tags, which the task itself leaves out.
            cited = text(folder / "plan_with_citations.md")
            plans += [cited] if build_instruction_gt(instruction, strip_tags(cited)) == combined else []
        except ReviewError:
            pass
        # The hashes do not cover whether the whole paper had been read.
        complete = extraction.get("status") == "complete"
        reasons = report.get("inconclusive_because")
        if isinstance(reasons, list) and complete == ("extraction_incomplete" not in reasons):
            for checked_plan in plans:
                try:
                    return build_review(index, extraction["requirements"], config_text, checked_plan, instruction, report,
                                        history=repairs.get("rounds") if isinstance(repairs, dict) else None,
                                        original_report=_saved(folder / "original/report.json"))
                except ReviewError:
                    continue        # The files changed since; the repairs describe that earlier draft.
    config = _Config(config_text).data
    report = audit_draft(index, extraction["requirements"], config=config, plan=plan, instruction=instruction,
                         research_question=str(config.get("research_question", "")), extraction=extraction)
    return build_review(index, extraction["requirements"], config_text, plan, instruction, report)
