"""Measure the draft checker on papers with known requirements and planted mistakes.

    python scripts/measure_draft_checker.py examples/draft-checker/development
    python scripts/measure_draft_checker.py examples/draft-checker/holdout -o result.json

Reported separately:
  false alarms  errors and warnings raised on drafts written to be faithful
  detection     planted mistakes that raise a new error, and those that only warn

The papers and drafts are original synthetic text. Results describe this checker on
these cases. They are not a measurement of any model or of published papers.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper2bench.evidence import index_text, locate_quote  # noqa: E402
from paper2bench.grounding import GROUNDING_PROTOCOL, SourceView, audit_draft, requirement_labels  # noqa: E402
from paper2bench.instruction_generator import render_instruction  # noqa: E402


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
                             "alarms": [f"{item['severity']} {item['code']} {item['location']}: {item['message']}"
                                        for item in report["findings"] if item["severity"] != "info"]})
        for defect in case["defects"]:
            base = defect.get("base", "faithful")
            report = audit(case, index, requirements, apply_defect(drafts[base], defect), view)
            before = baselines[base]
            new = [item for item in report["findings"] if item["severity"] != "info"
                   and before.get(item["fingerprint"]) != item["severity"]]
            errors = [item for item in new if item["severity"] == "error"]
            target = labels.get(defect.get("about"))
            direct = {"conflicting_value", "unsupported_value", "unsupported_name", "unknown_reference", "result_leak",
                      "unverified_identifier", "wrong_unit"}
            on_target = [item for item in new if item["requirement"] == target or item["code"] in direct]
            outcome = ("error" if errors and any(item["severity"] == "error" for item in on_target)
                       else "warning" if on_target else "off_target" if new else "missed")
            planted.append({"case": case["id"], "defect": defect["id"], "type": defect["type"],
                            "recorded": bool(defect.get("recorded")), "expected": defect.get("severity", "error"),
                            "outcome": outcome, "findings": [f"{item['severity']} {item['code']}: {item['message']}" for item in new]})
    detected = [item for item in planted if item["outcome"] == "error" or item["outcome"] == item["expected"]]
    by_type = {}
    for item in planted:
        entry = by_type.setdefault(item["type"], {"planted": 0, "detected": 0})
        entry["planted"] += 1
        entry["detected"] += item in detected
    return {"schema_version": 1, "protocol": GROUNDING_PROTOCOL, "corpus": Path(directory).name, "synthetic": True,
            "papers": len({item["case"] for item in faithful}),
            "faithful_drafts": {"drafts": len(faithful), "errors": sum(item["errors"] for item in faithful),
                                "warnings": sum(item["warnings"] for item in faithful),
                                "statements_supported": sum(item["statements_supported"] for item in faithful),
                                "critical_requirements": sum(item["critical_requirements"] for item in faithful),
                                "critical_requirements_reflected": sum(item["critical_requirements_reflected"] for item in faithful)},
            "planted_mistakes": {"planted": len(planted), "detected": len(detected),
                                 "outcomes": dict(Counter(item["outcome"] for item in planted)), "by_type": by_type},
            "faithful": faithful, "planted": planted}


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
    parser.add_argument("corpus", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    result = measure(args.corpus)
    if args.output:
        args.output.write_text(dump(result), encoding="utf-8")
    faithful, planted = result["faithful_drafts"], result["planted_mistakes"]
    print(f"{result['corpus']}: {result['papers']} papers")
    print(f"  faithful drafts: {faithful['errors']} false errors, {faithful['warnings']} warnings across {faithful['drafts']} drafts; "
          f"{faithful['critical_requirements_reflected']}/{faithful['critical_requirements']} critical requirements reflected")
    print(f"  planted mistakes: {planted['detected']}/{planted['planted']} detected {planted['outcomes']}")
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
