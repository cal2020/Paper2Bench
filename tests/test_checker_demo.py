"""The site's record of the draft check: current, taken from a real run, and honest about what was missed."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_checker_demo as script  # noqa: E402
import measure_draft_checker as measure  # noqa: E402

PAPER = yaml.safe_load((ROOT / script.CASE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def built():
    return script.build()


@pytest.fixture(scope="module")
def record(built):
    return built[0]


def test_the_committed_record_is_current(built):
    committed = (ROOT / script.OUTPUT).read_bytes()
    assert committed == built[1], "docs/checker-demo.js is out of date. Run: python scripts/build_checker_demo.py"


def test_the_same_input_gives_the_same_bytes_in_another_process(built):
    code = "import sys; sys.path.insert(0, 'scripts'); import build_checker_demo as s; sys.stdout.buffer.write(s.build()[1])"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, check=True).stdout == built[1]


def test_the_command_on_the_page_repeats_the_checks_and_writes_nothing(tmp_path, monkeypatch, capsys, built):
    (tmp_path / "docs").mkdir()
    (tmp_path / script.OUTPUT).write_bytes(built[1])
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "build", lambda: built)
    assert script.main(["--check"]) == 0
    shown = capsys.readouterr().out
    for choice in built[0]["choices"]:
        assert f"{choice['label']}: {choice['outcome']}" in shown and all(item["message"] in shown for item in choice["findings"])
    stale = built[1] + b"\n"
    (tmp_path / script.OUTPUT).write_bytes(stale)
    assert script.main(["--check"]) == 1 and "out of date" in capsys.readouterr().err
    assert (tmp_path / script.OUTPUT).read_bytes() == stale


def test_outcomes_agree_with_the_measurement(tmp_path, record):
    """The page and the published figures judge a mistake in the same way."""
    (tmp_path / "case.yaml").write_text((ROOT / script.CASE).read_text(encoding="utf-8"), encoding="utf-8")
    measured = {item["defect"]: item["outcome"] for item in measure.measure(tmp_path)["planted"]}
    planted = [choice for choice in record["choices"] if choice["kind"]]
    assert {choice["id"]: choice["outcome"] for choice in planted} == {choice["id"]: measured[choice["id"]] for choice in planted}


def test_the_correct_plan_draws_nothing_and_one_mistake_is_missed(record):
    first, *planted = record["choices"]
    assert record["synthetic"] is True
    assert first["id"] == "correct" and first["outcome"] == "clean" and first["findings"] == []
    assert first["draft"]["plan"] == PAPER["drafts"][0]["plan"]
    assert len(planted) >= 6 and {choice["kind"] for choice in planted} == {"facts", "wording"}
    missed = [choice for choice in planted if choice["outcome"] == "missed"]
    assert missed and all(choice["findings"] == [] for choice in missed)
    assert all(choice["findings"] for choice in planted if choice["outcome"] != "missed")


def test_every_quote_and_line_is_where_the_record_says(record):
    pages = {page["page"]: page["text"] for page in record["paper"]["pages"]}
    for page in pages.values():
        assert page in PAPER["source"]
    correct = record["choices"][0]["draft"]
    for choice in record["choices"]:
        for cited in [choice["paper"], *(entry for finding in choice["findings"] for entry in finding["evidence"])]:
            assert pages[cited["page"]][cited["start"]:cited["end"]] == cited["quote"]
        line, lines = choice["line"], choice["draft"][choice["line"]["artifact"]].splitlines()
        assert lines[line["number"] - 1] == line["text"]
        assert line["marks"] and choice["paper"]["marks"]
        for text, marks in ((line["text"], line["marks"]), (choice["paper"]["quote"], choice["paper"]["marks"])):
            assert all(0 <= start <= end <= len(text) for start, end in marks)
        if choice["kind"]:
            assert line["text"] not in correct[line["artifact"]].splitlines()
            others = lines[:line["number"] - 1] + ([line["correct"]["text"]] if line["correct"] else []) + lines[line["number"]:]
            assert others == correct[line["artifact"]].splitlines()


def test_a_check_that_notices_everything_stops_the_build(monkeypatch):
    """The page must never lose its missed mistake without somebody choosing another one."""
    monkeypatch.setattr(script, "MISSES", script.MISTAKES[:1])
    with pytest.raises(ValueError, match="still misses"):
        script.Demo(ROOT / script.CASE).choices()


@pytest.mark.parametrize("before, after, correct, changed", [
    ("with 4 hash functions", "with 8 hash functions", ["4"], ["8"]),
    ("Baselines: LRU, FIFO, ARC.", "Baseline: LRU.", [", FIFO, ARC"], [""]),
    ("a filter that counts objects.", "a filter that cuts 41.7% of misses.", ["counts objects"], ["cuts 41.7% of misses"]),
    ("Evict in least-recently-used order.", "Evict the least frequently used object.", ["in least-recently-used order"], ["the least frequently used object"]),
])
def test_only_the_words_that_differ_are_marked(before, after, correct, changed):
    marks = script.changed_words(before, after)
    assert [before[start:end] for start, end in marks[0]] == correct
    assert [after[start:end] for start, end in marks[1]] == changed


def test_a_stale_choice_fails_loudly():
    with pytest.raises(ValueError, match="found it 2 times"):
        script.only("4 of 4 runs", "4")
    with pytest.raises(ValueError, match="one changed line"):
        script.changed_line("a\nb\nc", "x\nb\ny")
    assert script.changed_line("a\nb", "a\nb") is None


def test_measured_numbers_add_up_to_the_recorded_rounds(record):
    """Counted here from the header of each round file, not from the rows that the script reads."""
    rounds = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / script.ROUNDS).glob("round-*.json"))]
    measured = record["measured"]
    for part, files in ((measured, rounds[-3:]), (measured["earlier"], rounds[:-3])):
        assert part["rounds"] == [item["round"] for item in files]
        assert part["papers"] == sum(item["papers"] for item in files)
        assert part["planted"] == sum(item["planted_mistakes"]["planted"] for item in files)
        for kind in ("facts", "wording"):
            types = [entry for item in files for name, entry in item["planted_mistakes"]["by_type"].items()
                     if (name in {"reversed_meaning", "altered_method", "altered_metric"}) == (kind == "wording")]
            assert part[kind]["planted"] == sum(entry["planted"] for entry in types)
            assert part[kind]["error"] == sum(entry["detected"] for entry in types)
            assert part[kind]["error"] + part[kind]["warning"] + part[kind]["missed"] == part[kind]["planted"]
        warnings = sum(item["planted_mistakes"]["outcomes"].get("warning", 0) for item in files)
        assert part["facts"]["warning"] + part["wording"]["warning"] == warnings
        plans = part["correct_plans"]
        assert sum(entry["plans"] for entry in plans.values()) == sum(item["faithful_drafts"]["drafts"] for item in files)
        assert sum(entry["false_errors"] for entry in plans.values()) == sum(item["faithful_drafts"]["errors"] for item in files)
    assert {item["case"] for item in rounds[-1]["planted"]}.isdisjoint(item["case"] for file in rounds[:-1] for item in file["planted"])


def test_a_round_that_does_not_add_up_is_refused():
    broken = json.loads((ROOT / script.ROUNDS / "round-3-holdout.json").read_text(encoding="utf-8"))
    broken["planted"].pop()
    with pytest.raises(ValueError, match="Round 3 does not add up"):
        script.tally([broken])
