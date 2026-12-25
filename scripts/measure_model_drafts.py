"""Measure whether checking and repairing helps drafts that a real model writes.

    export P2B_LOCAL_MODEL=qwen3-coder:30b      # any installed Ollama model
    python scripts/measure_model_drafts.py --runtime-config examples/runtime.measure-local.yaml \\
        --limit 3 --workdir ./model-drafts -o model-drafts.json

Every paper is drafted twice by the configured author model: by the ordinary
pipeline, and with grounding. Three drafts are then scored: the ordinary one, the
grounded one before any repair, and the grounded one after repair. All three are
scored against the requirements stored with the paper, which the model never sees.

What this can and cannot show:
  - The papers are synthetic and short, and their text is supplied directly, so PDF
    reading is not exercised.
  - The checker that scores the drafts also steered the repairs. The requirement list
    is separate, the rules are not. Judge the A/B pack in WORKDIR/review by hand, with
    key.json closed, before drawing a conclusion.
  - A model or paper that fails is reported as failed, never dropped.

Expect roughly a dozen model calls per paper. Use a local profile to avoid charges.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import paper2bench  # noqa: E402
from measure_draft_checker import load_case  # noqa: E402
from paper2bench.bundles import atomic_json  # noqa: E402
from paper2bench.grounding import GROUNDING_PROTOCOL, SourceView, audit_draft  # noqa: E402
from paper2bench.instruction_generator import render_instruction  # noqa: E402

DRAFTS = ("ordinary", "grounded_before_repair", "grounded_after_repair")


def score(case, index, requirements, view, config, plan):
    """Audit one draft against the stored requirements, not the extracted ones."""
    report = audit_draft(index, requirements, config=config, plan=plan, instruction=render_instruction(config),
                         research_question=case["research_question"], view=view)
    summary = report["summary"]
    return {"errors": summary["errors"], "warnings": summary["warnings"],
            "error_kinds": dict(sorted(Counter(item["code"] for item in report["findings"] if item["severity"] == "error").items())),
            "critical_requirements_reflected": summary["critical_requirements_reflected"],
            "critical_requirements": summary["critical_requirements"]}


def plan_of(result):
    instruction = result.instruction.rstrip()
    return result.instruction_gt[len(instruction):] if result.instruction_gt.startswith(instruction) else result.instruction_gt


def draft(case, workdir, runtime_config, grounding):
    pdf = workdir / "papers" / f"{case['id']}.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 text supplied directly\n" + case["id"].encode())
    parsed = {"text": case["source"], "pages": case["source"].count("--- Page ")}
    started = time.monotonic()
    with mock.patch("paper2bench.pdf_utils._parse_in_worker", lambda data, limits: parsed):
        result = paper2bench.run(pdf=pdf, research_question=case["research_question"], task_id=case["id"],
                                 output_dir=workdir / ("grounded" if grounding else "ordinary"), runtime_config=runtime_config,
                                 model_runs_dir=workdir / "runs", validate_hf_loaders=False, grounding=grounding)
    return result, round(time.monotonic() - started, 1)


def measure_paper(path, workdir, runtime_config):
    case, index, requirements = load_case(path)
    view = SourceView(index)
    entry, plans = {"paper": case["id"], "drafts": {}, "failed": {}, "seconds": {}}, {}

    def record(name, config, plan):
        entry["drafts"][name] = score(case, index, requirements, view, config, plan)
        plans[name] = plan

    for grounding in (False, True):
        arm = "grounded" if grounding else "ordinary"
        try:
            result, entry["seconds"][arm] = draft(case, workdir, runtime_config, grounding)
            if not grounding:
                record("ordinary", result.config, plan_of(result))
                continue
            files = result.extras["grounding"]["files"]
            record("grounded_before_repair", yaml.safe_load(Path(files["original_config"]).read_text(encoding="utf-8")),
                   Path(files["original_plan"]).read_text(encoding="utf-8"))
            record("grounded_after_repair", result.config, plan_of(result))
            entry["own_check"] = {key: result.extras["grounding"][key] for key in ("status", "repair_rounds", "repairs_accepted")}
        except Exception as error:  # A failed draft is a result about the model, so keep it and go on.
            entry["failed"][arm] = f"{type(error).__name__}: {str(error)[:300]}"
    return entry, case, plans


def write_review(directory, reviews, seed):
    """Two plans per paper in random order; which is which is stored apart."""
    rng, key = random.Random(seed), {}
    for case, plans in reviews:
        if not {"ordinary", "grounded_after_repair"} <= set(plans):
            continue
        names = ["ordinary", "grounded_after_repair"]
        rng.shuffle(names)
        folder = directory / case["id"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "paper.txt").write_text(f"Question: {case['research_question']}\n\n{case['source']}", encoding="utf-8")
        for label, name in zip("AB", names):
            (folder / f"{label}.md").write_text(plans[name], encoding="utf-8")
        key[case["id"]] = dict(zip("AB", names))
    atomic_json(directory / "key.json", key)


def totals(papers):
    """Compare only papers for which every draft exists, and say how many that is."""
    complete = [paper for paper in papers if set(paper["drafts"]) == set(DRAFTS)]
    return {"papers": len(papers), "papers_with_every_draft": len(complete),
            "papers_with_a_failed_draft": [paper["paper"] for paper in papers if paper["failed"]],
            **{name: {key: sum(paper["drafts"][name][key] for paper in complete)
                      for key in ("errors", "warnings", "critical_requirements_reflected", "critical_requirements")} for name in DRAFTS}}


def measure(cases, workdir, runtime_config, *, limit=None, seed=0):
    workdir = Path(workdir)
    paths = sorted(Path(cases).glob("*.yaml"))[:limit]
    if not paths:
        raise ValueError("No cases to measure")
    papers, reviews = [], []
    for path in paths:
        entry, case, plans = measure_paper(path, workdir, runtime_config)
        papers.append(entry)
        reviews.append((case, plans))
    write_review(workdir / "review", reviews, seed)
    return {"schema_version": 1, "checker": GROUNDING_PROTOCOL, "synthetic_papers": True, "pdf_reading_exercised": False,
            "scored_against": "requirements stored with each paper, never shown to the model",
            "totals": totals(papers), "by_paper": papers, "human_review": "not_done"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-config", required=True, help="Model routing and budgets, such as examples/runtime.measure-local.yaml")
    parser.add_argument("--cases", default=str(ROOT / "examples/draft-checker/development"))
    parser.add_argument("--limit", type=int, default=3, help="Number of papers (default 3)")
    parser.add_argument("--workdir", default="./model-drafts", help="Drafts, run records and the A/B review pack")
    parser.add_argument("--seed", type=int, default=0, help="Order of A and B in the review pack")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    result = measure(args.cases, args.workdir, args.runtime_config, limit=args.limit, seed=args.seed)
    atomic_json(args.output, result)
    print(json.dumps(result["totals"], indent=2))
    print(f"Review pack: {Path(args.workdir) / 'review'} (keep key.json closed while judging)")


if __name__ == "__main__":
    main()
