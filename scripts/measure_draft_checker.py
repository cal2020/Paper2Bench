"""Measure the draft checker on papers with known requirements and planted mistakes.

    python scripts/measure_draft_checker.py examples/draft-checker/development
    python scripts/measure_draft_checker.py examples/draft-checker/holdout -o result.json
    python scripts/measure_draft_checker.py --rounds -o docs/results/draft-checker/track-record.json

Reported separately:
  false alarms  errors and warnings raised on drafts written to be faithful
  detection     planted mistakes that raise a new error, and those that only warn

``--rounds`` runs no checker. It reads the five recorded runs on papers the checker had
never seen and counts how often each kind of finding was right. That decides which kinds
block a draft: see ``blocks`` and ``TRACK_RECORD`` in paper2bench/grounding.py.

The papers and drafts are original synthetic text. Results describe this checker on
these cases. They are not a measurement of any model or of published papers.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper2bench.evidence import index_text, locate_quote  # noqa: E402
from paper2bench.grounding import GROUNDING_PROTOCOL, SourceView, audit_draft, blocks, requirement_labels  # noqa: E402
from paper2bench.instruction_generator import render_instruction  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "docs/results/draft-checker"
PAPERS = ROOT / "examples/draft-checker/development"      # The papers of a round moved here once it was scored.
ROUNDS = (1, 2, 3, 4, 5, 6)
FACTS = frozenset({"conflicting_value", "fabricated_value", "fabricated_name", "wrong_reference", "leaked_result", "omitted"})
# Findings about a value, name or reference itself; any other finding is about a requirement.
DIRECT = frozenset({"conflicting_value", "unsupported_value", "unsupported_name", "unknown_reference", "result_leak",
                    "unverified_identifier", "wrong_unit"})


def load_case(path):
    case = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if case.get("synthetic") is not True:
        raise ValueError(f"{path}: only synthetic cases belong in this corpus")
    index = index_text(case["source"])
    visible = [(span["id"], 0, span["end"] - span["start"]) for span in index["spans"]]
    requirements = []
    for item in case["requirements"]:
        citations = []
        for quote in filter(None, (item["quote"], item.get("also"))):
            citations.extend(locate_quote(index, quote, visible)[0])
        requirements.append({"id": item["id"], "kind": item["kind"], "text": item["text"], "status": item.get("status", "stated"),
                             "critical": item["critical"], "reason": item.get("reason", ""), "evidence": citations})
    return case, index, requirements


def apply_defect(draft, defect):
    """Every edit must change exactly one place, so a stale defect fails loudly."""
    changed = copy.deepcopy(draft)
    for old, new in defect["replace"].get("plan", []):
        if changed["plan"].count(old) != 1:
            raise ValueError(f"{defect['id']}: expected one match for {old!r}, found {changed['plan'].count(old)}")
        changed["plan"] = changed["plan"].replace(old, new)
    for location, value in defect["replace"].get("config", []):
        target = changed["config"]
        *parents, last = [int(part) if part.isdigit() else part for part in location.split(".")]
        for part in parents:
            target = target[part]
        target[last]  # The field must already exist.
        target[last] = value
    if changed == draft:
        raise ValueError(f"{defect['id']}: the edit changed nothing")
    return changed


def audit(case, index, requirements, draft, view):
    return audit_draft(index, requirements, config=draft["config"], plan=draft["plan"],
                       instruction=render_instruction(draft["config"]), research_question=case["research_question"], view=view)


def measure(directory):
    faithful, planted = [], []
    for path in sorted(Path(directory).glob("*.yaml")):
        case, index, requirements = load_case(path)
        view = SourceView(index)
        labels = requirement_labels(requirements)
        drafts = {draft["name"]: draft for draft in case["drafts"]}
        baselines = {}
        for name, draft in drafts.items():
            report = audit(case, index, requirements, draft, view)
            baselines[name] = {finding["fingerprint"]: finding["severity"] for finding in report["findings"]}
            faithful.append({"case": case["id"], "draft": name, "errors": report["summary"]["errors"],
                             "warnings": report["summary"]["warnings"],
                             "statements_supported": report["summary"]["statements_supported"],
                             "critical_requirements": report["summary"]["critical_requirements"],
                             "critical_requirements_reflected": report["summary"]["critical_requirements_reflected"],
                             "alarms": [f"{item['severity']} {item['kind']} {item['location']}: {item['message']}"
                                        for item in report["findings"] if item["severity"] != "info"]})
        for defect in case["defects"]:
            base = defect.get("base", "faithful")
            report = audit(case, index, requirements, apply_defect(drafts[base], defect), view)
            before = baselines[base]
            new = [item for item in report["findings"] if item["severity"] != "info"
                   and before.get(item["fingerprint"]) != item["severity"]]
            errors = [item for item in new if item["severity"] == "error"]
            target = labels.get(defect.get("about"))
            on_target = [item for item in new if item["requirement"] == target or item["code"] in DIRECT]
            outcome = ("error" if errors and any(item["severity"] == "error" for item in on_target)
                       else "warning" if on_target else "off_target" if new else "missed")
            planted.append({"case": case["id"], "defect": defect["id"], "type": defect["type"],
                            "recorded": bool(defect.get("recorded")), "outcome": outcome, "findings": [f"{item['severity']} {item['kind']}: {item['message']}" for item in new]})
    by_type = {}
    for item in planted:
        entry = by_type.setdefault(item["type"], {"planted": 0, "error": 0, "warning": 0})
        entry["planted"] += 1
        if item["outcome"] in entry:
            entry[item["outcome"]] += 1
    return {"schema_version": 1, "protocol": GROUNDING_PROTOCOL, "corpus": Path(directory).name, "synthetic": True,
            "papers": len({item["case"] for item in faithful}),
            "faithful_drafts": {"drafts": len(faithful), "errors": sum(item["errors"] for item in faithful),
                                "warnings": sum(item["warnings"] for item in faithful),
                                "statements_supported": sum(item["statements_supported"] for item in faithful),
                                "critical_requirements": sum(item["critical_requirements"] for item in faithful),
                                "critical_requirements_reflected": sum(item["critical_requirements_reflected"] for item in faithful)},
            "planted_mistakes": {"planted": len(planted), "outcomes": dict(Counter(item["outcome"] for item in planted)), "by_type": by_type},
            "faithful": faithful, "planted": planted}


# -- the recorded rounds -------------------------------------------------------------

# Rounds 1 to 5 hold the message of a finding, not its rule. Rules are told apart by how their messages began in those
# runs. Newer records name the kind itself, such as "reversed_meaning:denial".
_RULES = {
    "reversed_meaning": [
        ("denial", "The paper rules this out"), ("limit", "The paper makes "), ("exchanged", 'The paper says ".*?" here;'),
        ("opposite", "The paper says "), ("unit", "The paper uses "), ("function", "The paper applies "), ("sign", "The paper gives "),
        ("traded", "The draft gives "), ("order", "The draft swaps "), ("only_added", "The paper covers every case"),
        ("only_dropped", "The paper limits this"), ("lost_clause", "Nothing nearby reflects "), ("lost_detail", "The draft leaves out "),
        ("metric", "The paper measures ")],
    "incomplete_requirement": [("missing", ".* It is missing "), ("other_name", ".* It names .*, which the paper never mentions"),
                               ("wording", ".* Check the wording against the quote")]}
_NAME_LISTS = re.compile(r"(?:proposed_method\.name|baselines|analytical_tools|models\.api|(?:datasets|data_sources)(?:\[|\.)[0-9]+\]?\.name)\b")


def _mentions(text, wanted):
    return re.search(r"(?<![\w.])" + re.escape(wanted) + r"(?!\w|\.[0-9])", text) is not None


def recorded_findings(entry, case):
    """Findings of one recorded audit as (severity, kind, right, critical), with the kinds of paper2bench/grounding.py.

    A finding is right when a planted mistake raised it and it is about that mistake: it names the same requirement,
    or flags a value, name or reference. Nothing raised on a correct plan is right.
    """
    defect = next((item for item in case["defects"] if item["id"] == entry.get("defect")), None)
    edits = defect["replace"] if defect else {}
    removed = [old for old, _ in edits.get("plan", [])]
    written = [new for _, new in edits.get("plan", [])] + [yaml.safe_dump(new) for place, new in edits.get("config", []) if not _NAME_LISTS.match(place)]
    seen = Counter()
    for text in entry["findings"] if defect else entry["alarms"]:
        severity, code, rule, place, message = re.match(r"(\w+) (\w+)(?::(\w+))?(?: (line [0-9]+|[^\s:]+))?: (.*)", text, re.S).groups()
        if not rule and code in _RULES:
            rule = next(rule for rule, start in _RULES[code] if re.match(start, message, re.S))
        if not rule and code == "unsupported_name" and severity == "warning":
            name = message.removeprefix("The paper does not mention ").removesuffix(".")
            # The same name can be flagged in running text and again in a list of names, in that order.
            in_text = not _NAME_LISTS.match(place) if place else "," not in name and seen[text] < sum(_mentions(new, name) for new in written)
            rule = "in_text" if in_text else "reworded"
        seen[text] += 1
        label = re.search(r"\bR(?:EQ-)?([0-9]+): ", message)
        about = case["requirements"][int(label[1]) - 1] if label else None
        value = message.removeprefix("The paper uses ").split(" ")[0]
        right = defect is not None and (
            code in DIRECT or about is not None and about["id"] == defect.get("about")
            # "The paper uses 10 for something else" is right when the mistake put that 10 there.
            or code == "value_out_of_context" and any(_mentions(new, value) for new in written) and not any(_mentions(old, value) for old in removed))
        yield severity, f"{code}:{rule}" if rule else code, right, about is None or about["critical"]


def load_rounds():
    cases = {}
    for path in sorted(PAPERS.glob("*.yaml")):
        case = yaml.safe_load(path.read_text(encoding="utf-8"))
        cases[case["id"]] = case
    loaded = []
    for number in ROUNDS:
        record = json.loads((RECORDS / f"round-{number}-holdout.json").read_text(encoding="utf-8"))
        plans = [(item["case"], list(recorded_findings(item, cases[item["case"]]))) for item in record["faithful"]]
        mistakes = [(item, list(recorded_findings(item, cases[item["case"]]))) for item in record["planted"]]
        for item, found in mistakes:
            if caught(found, None) != {"off_target": "missed"}.get(item["outcome"], item["outcome"]):
                raise ValueError(f"round {number}, {item['case']}/{item['defect']}: this reading of the record disagrees with its outcome")
        loaded.append({"round": number, "plans": plans, "mistakes": mistakes})
    return loaded


def count_kinds(rounds):
    """How often each kind of finding was right and wrong, and on how many papers it was right."""
    kinds, papers = defaultdict(Counter), defaultdict(set)
    for entry in rounds:
        for _, found in entry["plans"]:
            for _, kind, _, _ in found:
                kinds[kind]["on_correct_plans"] += 1
        for item, found in entry["mistakes"]:
            for _, kind, right, _ in found:
                kinds[kind]["right" if right else "about_something_else"] += 1
                if right:
                    papers[kind].add(item["case"])
    rows = [{"kind": kind, "right": counts["right"], "wrong": counts["on_correct_plans"] + counts["about_something_else"],
             "wrong_on_correct_plans": counts["on_correct_plans"], "papers": len(papers[kind])} for kind, counts in kinds.items()]
    rows = [dict(row, blocks=blocks(row["right"], row["wrong"], row["papers"])) for row in rows]
    return sorted(rows, key=lambda row: (not row["blocks"], -row["right"] / (row["right"] + row["wrong"]), -row["right"], row["kind"]))


def graded(finding, blocking):
    """The severity a recorded finding has now, or had then when no list of blocking kinds is given."""
    severity, kind, _, critical = finding
    return severity if blocking is None else "error" if critical and kind in blocking else "warning"


def caught(found, blocking):
    # A recorded outcome never credits "the paper uses 10 for something else", so neither does this.
    grades = {graded(item, blocking) for item in found if item[2] and item[1] != "value_out_of_context"}
    return "error" if "error" in grades else "warning" if grades else "missed"


def outcome(rounds, blocking):
    """What a reader is told: how planted mistakes were caught, and what correct plans were accused of."""
    result = {}
    for name, wanted in (("mistakes", lambda kind: True), ("facts", lambda kind: kind in FACTS), ("wording", lambda kind: kind not in FACTS)):
        counts = Counter(caught(found, blocking) for entry in rounds for item, found in entry["mistakes"] if wanted(item["type"]))
        result[name] = {"caught_as_error": counts["error"], "caught_as_warning": counts["warning"], "missed": counts["missed"]}
    plans = [[graded(item, blocking) for item in found] for entry in rounds for _, found in entry["plans"]]
    result["correct_plans"] = {"plans": len(plans), "false_errors": sum(grades.count("error") for grades in plans),
                               "false_warnings": sum(grades.count("warning") for grades in plans),
                               "blocked": sum("error" in grades for grades in plans), "without_a_finding": sum(not grades for grades in plans)}
    return result


def _add(parts):
    return {name: dict(sum((Counter(part[name]) for part in parts), Counter({key: 0 for key in parts[0][name]}))) for name in parts[0]}


def track_record():
    """Count the recorded rounds and grade them again: with the list they give, and with each round left out of its own list."""
    rounds = load_rounds()
    kinds = count_kinds(rounds)
    blocking = {row["kind"] for row in kinds if row["blocks"]}
    left_out = [outcome([entry], {row["kind"] for row in count_kinds([other for other in rounds if other is not entry]) if row["blocks"]})
                for entry in rounds]
    rows = [{"round": entry["round"], "as_recorded": outcome([entry], None), "now": outcome([entry], blocking),
             "now_judged_by_the_other_rounds": other} for entry, other in zip(rounds, left_out)]
    return {"schema_version": 1, "synthetic": True, "rounds": list(ROUNDS), "rule": " ".join(blocks.__doc__.split()), "kinds": kinds,
            "totals": {"as_recorded": outcome(rounds, None), "now": outcome(rounds, blocking), "now_judged_by_the_other_rounds": _add(left_out)},
            "by_round": rows}


def print_track_record(result):
    print("| Kind of finding | Right | Wrong | Papers it was right on | Blocks |\n|---|---|---|---|---|")
    for row in result["kinds"]:
        print(f"| `{row['kind']}` | {row['right']} | {row['wrong']} | {row['papers']} | {'yes' if row['blocks'] else 'no'} |")
    print()
    for name, total in result["totals"].items():
        print_outcome(name.replace("_", " "), total["mistakes"], total["correct_plans"])
        print("    " + "; ".join(f"{group} {total[group]['caught_as_error']}/{total[group]['caught_as_warning']}/{total[group]['missed']}" for group in ("facts", "wording")))


def print_outcome(name, mistakes, plans):
    print(f"  {name}: {sum(mistakes.values())} mistakes, {mistakes['caught_as_error']} caught as an error, {mistakes['caught_as_warning']} as a warning, "
          f"{mistakes['missed']} missed; {plans['plans']} correct plans, {plans['false_errors']} false errors, {plans['false_warnings']} false warnings")


def dump(result):
    """JSON with one case per line, so a record can be read and compared as a diff."""
    parts = []
    for key, value in result.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            rows = ",\n    ".join(json.dumps(item, ensure_ascii=False) for item in value)
            parts.append(f"  {json.dumps(key)}: [\n    {rows}\n  ]")
        else:
            parts.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus", type=Path, nargs="?")
    parser.add_argument("--rounds", action="store_true", help="count the recorded rounds instead of running the checker")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.rounds == bool(args.corpus):
        parser.error("name a folder of papers or pass --rounds")
    if args.rounds:
        result = track_record()
        if args.output:
            args.output.write_text(dump(result), encoding="utf-8")
        print_track_record(result)
        return result
    result = measure(args.corpus)
    if args.output:
        args.output.write_text(dump(result), encoding="utf-8")
    faithful, planted = result["faithful_drafts"], result["planted_mistakes"]
    print(f"{result['corpus']}: {result['papers']} papers")
    outcomes = Counter(planted["outcomes"])
    print_outcome("this checker", {"caught_as_error": outcomes["error"], "caught_as_warning": outcomes["warning"],
                                   "missed": outcomes["missed"] + outcomes["off_target"]},       # Pointing elsewhere is a miss.
                  {"plans": faithful["drafts"], "false_errors": faithful["errors"], "false_warnings": faithful["warnings"]})
    print(f"  correct plans: {faithful['critical_requirements_reflected']}/{faithful['critical_requirements']} critical requirements reflected")
    if args.verbose:
        for item in result["faithful"]:
            for alarm in item["alarms"]:
                print(f"    FALSE ALARM {item['case']}/{item['draft']}: {alarm}")
        for item in result["planted"]:
            print(f"    {item['outcome']:10} {item['case']}/{item['defect']} ({item['type']})")
            for finding in item["findings"]:
                print(f"               {finding[:210]}")
    return result


if __name__ == "__main__":
    main()
