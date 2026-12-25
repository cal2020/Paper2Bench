"""What the research agent is told about its files and its own output."""
import json
from types import SimpleNamespace

import pytest

import paper2bench.verify as verify


class Worker:
    def __init__(self, stdout="", stderr=""):
        self.stdout, self.stderr, self.codes = stdout, stderr, []

    def preflight(self):
        return {}

    def execute(self, request):
        self.codes.append(request.code)
        return SimpleNamespace(status="succeeded", exit_code=0, stdout=self.stdout, stderr=self.stderr,
                               duration_seconds=0.1, backend="fixture", isolation="test-double", evidence={}, artifacts={})

    def cancel(self):
        return True


def run(monkeypatch, tmp_path, worker, replies=("```python\nprint(1)\n```", "FINAL CONCLUSION: Done."), **options):
    replies, seen = iter(replies), []

    def chat(**kwargs):
        seen.append([dict(message) for message in kwargs["messages"]])
        return SimpleNamespace(content=next(replies))

    monkeypatch.setattr(verify, "chat", chat)
    instruction = tmp_path / "instruction_gt.txt"
    instruction.write_text("Measure the accuracy.")
    result = verify.run_agent_detailed(str(instruction), executor=worker, run_dir=str(tmp_path / "run"), **options)
    return result, seen


def test_a_result_printed_after_a_long_log_reaches_the_agent(monkeypatch, tmp_path):
    log = "".join(f"step {n} loss 0.5\n" for n in range(3000))
    worker = Worker(stdout="setup ok\n" + log + "accuracy=0.93\n", stderr="warning\n" * 3000 + "last error\n")
    result, seen = run(monkeypatch, tmp_path, worker)
    observation = seen[1][-1]["content"]
    assert "setup ok" in observation and "accuracy=0.93" in observation and "last error" in observation
    assert "characters cut" in observation
    assert len(observation) < 2 * verify.MAX_OBSERVED_CHARS + 200
    record = json.loads((tmp_path / "run/agent_run.json").read_text())["executions"][0]
    assert "accuracy=0.93" in record["stdout"] and len(record["stdout"]) <= verify.MAX_OBSERVED_CHARS


def test_a_short_output_is_shown_unchanged(monkeypatch, tmp_path):
    result, seen = run(monkeypatch, tmp_path, Worker(stdout="accuracy=0.93\n"))
    assert "Block 1: succeeded, exit 0\naccuracy=0.93\n\nSTDERR:\n" in seen[1][-1]["content"]
    assert result.executions[0]["stdout"] == "accuracy=0.93\n"


def test_the_agent_is_told_when_the_file_list_is_not_complete(monkeypatch, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for number in range(60):
        (data / f"part_{number:03d}.csv").write_text("x\n1\n")
    _, seen = run(monkeypatch, tmp_path, Worker(), data_dir=str(data))
    assert seen[0][1]["content"].endswith("part_049.csv\n(and 10 more files)")


@pytest.mark.parametrize("plan", [
    "I will load the data, train, and finish with FINAL CONCLUSION: and a short account.",
    "1. Load the data\n2. Train\n3. FINAL CONCLUSION: summarise the findings",
    "Then I state FINAL CONCLUSION: with the result.\n```python\nprint(1)\n```",
])
def test_a_plan_that_mentions_the_marker_does_not_end_the_run(monkeypatch, tmp_path, plan):
    result, _ = run(monkeypatch, tmp_path, Worker(), [plan, "```python\nprint(2)\n```", "FINAL CONCLUSION: It is 2."])
    assert result.conclusion == "It is 2."
    assert result.status == "completed" and result.turns == 3


@pytest.mark.parametrize("unclosed", ["```python\nprint('FINAL CONCLUSION:', value)\n", "Print it.\n``` py\nprint('FINAL CONCLUSION:', value)",
                                      "```python\nprint(1)\n```\nThen:\n```python\nprint('FINAL CONCLUSION:', value)\n"])
def test_code_in_a_block_that_was_never_closed_is_no_conclusion(monkeypatch, tmp_path, unclosed):
    result, _ = run(monkeypatch, tmp_path, Worker(), ["```python\nvalue = 1\n```", unclosed, "FINAL CONCLUSION: It is 1."])
    assert (result.conclusion, result.status, result.turns) == ("It is 1.", "completed", 3)


@pytest.mark.parametrize("final", ["FINAL CONCLUSION: It is 1.", "**FINAL CONCLUSION:** It is 1.", "## FINAL CONCLUSION:\nIt is 1.",
                                   "**FINAL CONCLUSION**: It is 1.", "The run is complete. FINAL CONCLUSION: It is 1."])
def test_ordinary_ways_to_write_the_conclusion_are_read(monkeypatch, tmp_path, final):
    result, _ = run(monkeypatch, tmp_path, Worker(), ["```python\nprint(1)\n```", final])
    assert (result.conclusion, result.turns) == ("It is 1.", 2)


@pytest.mark.parametrize("message", ["```py\nprint(1)\n```", "```python3\nprint(1)\n```", "``` python\nprint(1)\n```",
                                     "1. Run this:\n   ```python\n   print(1)\n   ```"])
def test_ordinary_ways_to_write_a_code_block_are_run(monkeypatch, tmp_path, message):
    worker = Worker()
    result, _ = run(monkeypatch, tmp_path, worker, [message, "FINAL CONCLUSION: It is 1."])
    assert worker.codes == ["print(1)\n"]
    assert result.execution_verified


def test_other_blocks_are_not_run_and_indentation_inside_code_is_kept(monkeypatch, tmp_path):
    worker = Worker()
    code = "def f():\n    return 1\nprint(f())\n"
    run(monkeypatch, tmp_path, worker, [f"```bash\nls\n```\n```pycon\n>>> 1\n```\n```python\n{code}```", "FINAL CONCLUSION: It is 1."])
    assert worker.codes == [code]
