"""Change one number or reference at a time in the five model-written example plans.

    python scripts/measure_value_changes.py [-o result.json]

The plans in docs/examples were written by a model. Each unchanged plan serves as
its own source text, so every value starts out stated and any alarm on it is a
false alarm. Then one value is changed alone and the checker runs again:

  number     replaced by a value the source never uses
  borrowed   replaced by a value the source uses for something else (harder)
  reference  a figure, table, section or equation number that does not exist

This tests value checking on real model formatting. It does not test the plans
against their papers, which are not in this repository.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from measure_draft_checker import dump  # noqa: E402
from paper2bench.evidence import index_text  # noqa: E402
from paper2bench.grounding import SourceView, audit_draft  # noqa: E402
from paper2bench.source_facts import lex, locators  # noqa: E402


def alarms(index, view, config, plan, question):
    report = audit_draft(index, [], config=config, plan=plan, research_question=question, view=view)
    return {item["fingerprint"]: item for item in report["findings"] if item["severity"] != "info"}


def changed(text, taken):
    """A different number in the same style that the source never uses."""
    decimals = len(text.split(".")[1]) if "." in text else 0
    value = Decimal(text.replace(",", ""))
    for step in range(3, 400):
        candidate = value + Decimal(step).scaleb(-decimals)
        if candidate.normalize() + 0 not in taken:
            return f"{candidate:.{decimals}f}"
    raise ValueError("No unused value nearby")


def measure():
    results, false_alarms = [], 0
    for directory in sorted((ROOT / "docs/examples").iterdir()):
        if not directory.is_dir():
            continue
        config = yaml.safe_load((directory / "task_config.yaml").read_text(encoding="utf-8"))
        plan = (directory / "instruction_gt.txt").read_text(encoding="utf-8").split("\n---\n", 1)[-1]
        question = config.get("research_question", "")
        index = index_text(plan + "\n\n" + yaml.safe_dump(config, allow_unicode=True, width=10**6))
        view = SourceView(index)
        before = alarms(index, view, config, plan, question)
        false_alarms += len(before)
        pointers = locators(plan)
        taken = set(view.by_value)
        edits = [("reference", pointer.start + pointer.text.rindex(pointer.label), pointer.label, str(int(pointer.label) + 40))
                 for pointer in pointers if pointer.label.isdigit() and pointer.label in pointer.text]
        tokens = lex(plan).tokens
        usable = []
        for position, token in enumerate(tokens):
            if position and tokens[position - 1].norm in {"task", "experiment", "step"}:
                continue  # "Task 3" is the plan's own numbering.
            if (token.kind == "number" and not token.spelled and not token.ambiguous and token.readings[0] not in {0, 1, 2}
                    and token.text.replace(",", "").replace(".", "", 1).isdigit()
                    and not any(pointer.start <= token.start < pointer.end for pointer in pointers)):
                edits.append(("number", token.start, token.text, changed(token.text, taken)))
                usable.append(token)
        for token in usable:
            line = plan[:token.start].count("\n")
            others = [other for other in usable if abs(plan[:other.start].count("\n") - line) > 3
                      and other.readings[0] != token.readings[0]]
            if others:
                edits.append(("borrowed", token.start, token.text, others[token.start % len(others)].text))
        for kind, start, old, new in edits:
            assert plan[start:start + len(old)] == old, (old, plan[start:start + 20])
            after = alarms(index, view, config, plan[:start] + new + plan[start + len(old):], question)
            fresh = [item for key, item in after.items() if key not in before]
            line = plan[:start].count("\n") + 1
            severity = "error" if any(item["severity"] == "error" for item in fresh) else "warning" if fresh else "missed"
            results.append({"plan": directory.name, "kind": kind, "line": line, "from": old, "to": new, "outcome": severity})
    summary = {kind: dict(Counter(item["outcome"] for item in results if item["kind"] == kind)) for kind in ("number", "borrowed", "reference")}
    return {"schema_version": 1, "plans": 5, "false_alarms_on_unchanged_plans": false_alarms, "summary": summary, "changes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    outcome = measure()
    if args.output:
        args.output.write_text(dump(outcome), encoding="utf-8")
    print(json.dumps({key: outcome[key] for key in ("plans", "false_alarms_on_unchanged_plans", "summary")}, indent=2))
    for item in outcome["changes"]:
        if item["outcome"] == "missed" and item["kind"] != "borrowed":
            print("missed", item)
