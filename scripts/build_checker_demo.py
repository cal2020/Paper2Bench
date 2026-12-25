"""Write docs/checker-demo.js: what the draft check says about one invented paper, for the public site.

    python scripts/build_checker_demo.py            # run the check and write the record
    python scripts/build_checker_demo.py --check    # run it again and compare; writes nothing

The check runs on a correct plan and on the same plan with one mistake planted at a time. No model is
called and nothing is downloaded. Every outcome, message, quote and position in the record comes from
that run, and every measured number is counted from docs/results/draft-checker/round-*.json. The same
input gives the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from measure_draft_checker import apply_defect, audit, load_case  # noqa: E402
from measure_second_reader import FACTS  # noqa: E402
from paper2bench.grounding import GROUNDING_PROTOCOL, SourceView, requirement_labels  # noqa: E402
from paper2bench.instruction_generator import render_instruction  # noqa: E402

KINDS = ("facts", "wording")
CASE = "examples/draft-checker/development/cache-policy.yaml"
ROUNDS = "docs/results/draft-checker"
OUTPUT = "docs/checker-demo.js"
TOGETHER = 3        # Without an independent round, the last rounds are counted together: one alone is too small.
HEADER = ("// What the draft check said about one invented paper, recorded for the site.\n"
          "// Written by scripts/build_checker_demo.py. Do not edit by hand.\n"
          "window.P2B_CHECKER_DEMO = ")

# Mistake in the case file, its label, the requirement it breaks, and the words of the paper it goes against.
MISTAKES = (
    ("wrong-hashes", "8 hash functions instead of 4", "sketch", "4"),
    ("invented-baseline", "A baseline the paper never names", "baselines", "plain LRU, FIFO and ARC"),
    ("missing-baseline", "Two baselines left out", "baselines", "FIFO and ARC"),
    ("leaked-hit-rate", "The paper\u2019s result given away", "gain", "raises the hit rate on W1 from 41.7% to 49.3%"),
    ("inverted-admission", "Admits when the count is lower", "admission", "exceeds"),
    ("latency-unit", "Milliseconds, not microseconds", "latency", "microseconds"),
)
# The page always shows a mistake that the check does not notice: the first of these that it still misses.
MISSES = (
    ("lfu-eviction", "Frequently, not recently used", "eviction", "least recently used"),
    ("byte-hit-rate", "Bytes counted instead of requests", "hit-rate", "fraction of requests"),
)


def only(text, words):
    """The range of words that occur exactly once, so a stale choice fails loudly. A line break counts as a space."""
    found = [match.span() for match in re.finditer(r"(?<!\w)" + r"\s+".join(map(re.escape, words.split())) + r"(?!\w)", text)]
    if len(found) != 1:
        raise ValueError(f"Expected {words!r} once in {text!r}, found it {len(found)} times")
    return list(found[0])


def changed_words(before, after):
    """Ranges of the words that differ, in each of two lines.

    An empty range is a place where words were left out. A plural is not a difference. One unchanged
    word in between joins two ranges.
    """
    words = [list(re.finditer(r"\w+(?:\.\w+)*%?|[^\w\s]", line)) for line in (before, after)]
    matcher = difflib.SequenceMatcher(None, *[[word.group().removesuffix("s") for word in side] for side in words], autojunk=False)
    marks = [], []
    for tag, *ends in matcher.get_opcodes():
        for side, (first, last) in enumerate((ends[:2], ends[2:])):
            if tag == "equal" or side == 0 and first == last:
                continue
            end = words[side][last - 1].end() if last else 0
            start = words[side][first].start() if last > first else end
            line = (before, after)[side]
            if marks[side] and len(re.findall(r"\w+", line[marks[side][-1][1]:start])) <= 1:
                marks[side][-1][1] = end
            else:
                marks[side].append([start, end])
    return marks


def changed_line(before, after):
    """The one line in which two versions of a text differ, or None.

    For an added line ``correct`` is None, and its words are compared with the line above it.
    """
    old, new = before.splitlines(), after.splitlines()
    changes = [entry for entry in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes() if entry[0] != "equal"]
    if not changes:
        return None
    if len(changes) != 1 or changes[0][4] - changes[0][3] != 1 or changes[0][2] - changes[0][1] > 1:
        raise ValueError(f"Expected one changed line, found {changes}")
    _, first, last, number, _ = changes[0]
    text, correct = new[number], old[first] if last > first else None
    marks = changed_words((new[number - 1] if number else "") if correct is None else correct, text)
    return {"number": number + 1, "text": text, "marks": marks[1],
            "correct": None if correct is None else {"text": correct, "marks": marks[0]}}


def in_page(index, entry):
    """A citation with offsets into the text of its page, checked against that text."""
    span = next(span for span in index["spans"] if span["id"] == entry["span_id"])
    page = next(page for page in index["pages"] if page["page"] == span["page"])
    start, end = span["start"] + entry["start"], span["start"] + entry["end"]
    if page["text"][start:end] != entry["quote"]:
        raise ValueError(f"The quote is not at its stated place: {entry['quote']!r}")
    return {"page": span["page"], "start": start, "end": end, "quote": entry["quote"]}


def covered_by(report, requirement, draft):
    """The part of the draft that made the check count a requirement as covered."""
    entry = next(item for item in report["coverage"] if item["id"] == requirement)
    if entry["verdict"] != "covered" or not entry["lines"]:
        return None
    artifact, location = entry["lines"][0].split(":", 1)
    if artifact == "plan":
        text = draft["plan"].splitlines()[int(location.removeprefix("line ")) - 1].strip()
    else:
        text = draft["config"]
        for part in re.findall(r"\w+", location):
            text = text[int(part) if part.isdigit() else part]
    return {"requirement": entry["requirement"], "artifact": artifact, "location": location, "text": text}


class Demo:
    def __init__(self, path):
        self.case, self.index, self.requirements = load_case(path)
        self.view = SourceView(self.index)
        self.correct = self.case["drafts"][0]
        self.defects = {item["id"]: item for item in self.case["defects"]}
        self.baseline = self.run(self.correct)

    def run(self, draft):
        return audit(self.case, self.index, self.requirements, draft, self.view)

    def sentence(self, requirement, words):
        """The sentence of the paper behind a requirement, with the words that matter here."""
        item = next(item for item in self.requirements if item["id"] == requirement)
        cited = in_page(self.index, item["evidence"][0])
        return {**cited, "marks": [only(cited["quote"], words)]}

    def record(self, identity, label, draft, report, **fields):
        findings = [{**{key: item[key] for key in ("id", "severity", "code", "message", "artifact", "location", "line", "text", "requirement")},
                     "evidence": [in_page(self.index, entry) for entry in item["evidence"]]}
                    for item in report["findings"] if item["severity"] != "info"]
        summary = report["summary"]
        return {"id": identity, "label": label, **fields,
                "summary": {key: summary[key] for key in ("errors", "warnings", "statements_supported", "critical_requirements",
                                                          "critical_requirements_reflected")},
                "findings": findings, "draft": {"plan": draft["plan"], "instruction": render_instruction(draft["config"])}}

    def correct_plan(self, like):
        """The plan before any mistake, at the line that the first mistake changes."""
        number = like["line"]["number"]
        text = self.correct["plan"].splitlines()[number - 1]
        tied = [entry for entry in self.baseline["support"] if entry["artifact"] == "plan" and entry["location"] == f"line {number}"]
        quote = in_page(self.index, tied[0]["evidence"][0])
        if any(in_page(self.index, entry["evidence"][0]) != quote for entry in tied):
            raise ValueError(f"Line {number} of the correct plan rests on more than one sentence")
        words = [entry["subject"] for entry in tied]
        return self.record("correct", "The correct plan", self.correct, self.baseline, kind=None, outcome="clean",
                           line={"artifact": "plan", "number": number, "text": text, "marks": [only(text, word) for word in words], "correct": None},
                           paper={**quote, "marks": [only(quote["quote"], word) for word in words]}, covered_by=None)

    def mistake(self, identity, label, requirement, words):
        defect = self.defects[identity]
        draft = apply_defect(self.correct, defect)
        report = self.run(draft)
        severities = {item["severity"] for item in report["findings"]}
        outcome = "error" if "error" in severities else "warning" if "warning" in severities else "missed"
        for artifact, texts in (("plan", (self.correct["plan"], draft["plan"])),
                                ("instruction", [render_instruction(item["config"]) for item in (self.correct, draft)])):
            line = changed_line(*texts)
            if line:
                break
        return self.record(identity, label, draft, report, kind="facts" if defect["type"] in FACTS else "wording", outcome=outcome,
                           line={"artifact": artifact, **line}, paper=self.sentence(requirement, words),
                           covered_by=covered_by(report, requirement, draft) if outcome == "missed" else None)

    def choices(self):
        if self.baseline["summary"]["errors"] or self.baseline["summary"]["warnings"]:
            raise ValueError("The check now flags the correct plan. The page must say so before this record is replaced.")
        planted = [self.mistake(*entry) for entry in MISTAKES]
        missed = next((entry for entry in (self.mistake(*item) for item in MISSES) if entry["outcome"] == "missed"), None)
        if missed is None:
            raise ValueError("The check now notices every mistake in MISSES. Add one that it still misses: the page must show one.")
        return [self.correct_plan(planted[0]), *planted, missed]


def tally(rounds):
    """Counts over recorded rounds. A mistake counts as missed unless the check raised something about it."""
    kinds = {kind: {"planted": 0, "error": 0, "warning": 0, "missed": 0} for kind in KINDS}
    plans = {wording: {"plans": 0, "blocked": 0, "false_errors": 0, "warned": 0} for wording in ("plain", "loose")}
    for record in rounds:
        for item in record["planted"]:
            entry = kinds["facts" if item["type"] in FACTS else "wording"]
            entry["planted"] += 1
            entry[item["outcome"] if item["outcome"] in ("error", "warning") else "missed"] += 1
        for item in record["faithful"]:
            entry = plans["plain" if item["draft"] == "faithful" else "loose"]
            entry["plans"] += 1
            entry["blocked"] += item["errors"] > 0
            entry["false_errors"] += item["errors"]
            entry["warned"] += item["warnings"] > 0
        outcomes = Counter(item["outcome"] for item in record["planted"])
        if (outcomes != Counter(record["planted_mistakes"]["outcomes"]) or record["synthetic"] is not True
                or sum(item["errors"] for item in record["faithful"]) != record["faithful_drafts"]["errors"]):
            raise ValueError(f"Round {record['round']} does not add up")
    return {"rounds": [record["round"] for record in rounds],
            "papers": len({item["case"] for record in rounds for item in record["faithful"]}),
            "planted": sum(entry["planted"] for entry in kinds.values()), **kinds, "correct_plans": plans}


def checker_sha256(root=ROOT):
    """Names one version of the checker, so that a recorded round can say whether it measured the present one."""
    return hashlib.sha256(b"".join((root / name).read_bytes() for name in ("paper2bench/grounding.py", "paper2bench/source_facts.py"))).hexdigest()


def measured(directory, *, checker=None):
    """The round to lead with, and the others.

    The best estimate is the last round on papers written without access to the
    checker. ``current`` says whether it measured the checker as it is now.
    """
    rounds = sorted((json.loads(path.read_text(encoding="utf-8")) for path in Path(directory).glob("round-*.json")), key=lambda item: item["round"])
    blind = [record for record in rounds if record.get("author") == "independent"]
    independent, lead = bool(blind), blind[-1:]
    if not independent:
        if len(rounds) < TOGETHER:
            raise ValueError(f"Expected at least {TOGETHER} recorded rounds in {directory}")
        lead = rounds[-TOGETHER:]
    result, others = tally(lead), [record for record in rounds if record not in lead and record not in blind]
    if others:
        others = tally(others)
        # The page says that the other rounds looked better only when they did, for facts and for wording.
        others["missed_fewer"] = all(others[kind]["missed"] * result[kind]["planted"] < result[kind]["missed"] * others[kind]["planted"]
                                     for kind in KINDS)
    return {"independent": independent, "current": independent and lead[0].get("checker_sha256") == (checker or checker_sha256()), **result,
            "earlier": [tally([record]) for record in reversed(blind[:-1])], "others": others or None}


def build(root=ROOT):
    demo = Demo(root / CASE)
    pages = [{"page": page["page"], "text": page["text"]} for page in demo.index["pages"]]
    result = {"schema_version": 1, "synthetic": demo.case["synthetic"], "case": CASE, "protocol": GROUNDING_PROTOCOL,
              "paper": {"title": pages[0]["text"].splitlines()[0], "pages": pages},
              "requirements": len(requirement_labels(demo.requirements)),
              "choices": demo.choices(), "measured": measured(root / ROUNDS)}
    text = json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False)
    if any(ord(character) > 0xFFFF for character in text):
        raise ValueError("Positions count characters; a browser counts these ones twice")
    return result, (HEADER + text + ";\n").encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Compare with the committed record instead of writing it")
    args = parser.parse_args(argv)
    result, content = build()
    print(f"{result['paper']['title']} (an invented paper, {CASE})")
    for choice in result["choices"]:
        print(f"\n{choice['label']}: {choice['outcome']}")
        for finding in choice["findings"]:
            print(f"  {finding['severity']} at {finding['artifact']} {finding['location']}: {finding['message']}")
    target = ROOT / OUTPUT
    if not args.check:
        target.write_bytes(content)
        print(f"\nWrote {OUTPUT}")
        return 0
    if target.is_file() and target.read_bytes() == content:
        print(f"\n{OUTPUT} is up to date")
        return 0
    print(f"\n{OUTPUT} is out of date. Run: python scripts/build_checker_demo.py", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
