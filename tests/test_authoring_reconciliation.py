"""A model request without a known outcome: see it, count it as used, and go on. The provider is synthetic."""
import collections
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from paper2bench import api, cli, workflow
from paper2bench.generation import task_output_lock
from paper2bench.journal import JournalError, RunJournal
from paper2bench.llm import chat
from paper2bench.model_runs import durable_runtime_scope
from paper2bench.providers import ProviderError
from test_provider_replies import model_server

ANSWER = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
RESERVED = {"authoring.requests": 1, "authoring.input_tokens": len("plan") + 64, "authoring.output_tokens": 50}


class Provider:
    """Answers every request, except the first one for ``stage``."""
    def __init__(self, stage="plan", status=429, wait=None):
        self.stage, self.status, self.wait, self.asked = stage, status, wait, collections.Counter()

    def __call__(self, request):
        stage = request["messages"][-1]["content"]
        self.asked[stage] += 1
        if stage == self.stage and self.asked[stage] == 1:
            if self.wait:
                self.wait.wait(20)
            return self.status, {}, {"error": "synthetic"}
        return 200, {}, ANSWER


def profile(endpoint):
    pool = {"requests": 20, "input_tokens": 10000, "output_tokens": 10000}
    return {"models": {"hosted": {"provider": "openai_compatible", "model": "synthetic", "endpoint": endpoint}},
            "roles": {role: "hosted" for role in ("author", "reference")}, "budgets": {"authoring": pool, "evaluation": pool}}


def use_stages(patch):
    """Each paid stage sends one request that names it."""
    def asks(stage, value):
        def call(*args, **options):
            chat("ignored", [{"role": "user", "content": stage}], max_tokens=50)
            return value
        return call
    for name, stage, value in (("parse_paper_to_tree", "parse", {"root": "Question"}), ("classify_paper", "classify", {"type": "empirical_study"}),
                               ("extract_yaml_from_pdf", "extract", "research_question: Question\npaper_type: empirical_study\n"),
                               ("generate_supplementary_plan", "plan", "Synthetic plan")):
        patch.setattr(api, name, asks(stage, value))


def start(folder, endpoint):
    paper = Path(folder) / "paper.pdf"
    paper.write_bytes(b"%PDF-synthetic; the stages do not read it")
    return api.run(pdf=paper, research_question="Question", task_id="study", output_dir=Path(folder) / "output",
                   model_runs_dir=Path(folder) / "runs", runtime_config=profile(endpoint), validate_hf_loaders=False)


def only_run(folder):
    journal = RunJournal(Path(folder) / "runs", read_only=True)
    return journal.get(journal.summaries()[0]["id"])


def everything(folder):
    """All files below a folder, and what the journal says."""
    journal = RunJournal(Path(folder) / "runs", read_only=True)
    files = {str(path): path.read_bytes() for path in Path(folder).rglob("*") if path.is_file()}
    return files, [(journal.get(row["id"]), journal.events(row["id"])) for row in journal.summaries()]


def command(capsys, *words):
    capsys.readouterr()
    try:
        code = cli.main(list(words)) or 0
    except SystemExit as stopped:
        code = stopped.code
    shown = capsys.readouterr()
    return code, json.loads(shown.out) if shown.out else None, shown.err


@pytest.mark.parametrize("status, stage_state", [(429, "failed"), (400, "failed"), (503, "unknown")])
def test_a_run_goes_on_after_a_rate_limit_and_pays_no_stage_twice(tmp_path, monkeypatch, capsys, status, stage_state):
    use_stages(monkeypatch)
    provider = Provider(status=status)
    with model_server(provider) as (endpoint, _):
        with pytest.raises(ProviderError):
            start(tmp_path, endpoint)
        run, where = only_run(tmp_path), str(tmp_path / "runs")
        assert run["state"] == "reconciling" and run["budget"]["reserved"] == RESERVED
        assert command(capsys, "resume", "--run", run["id"], "--runs-dir", where)[0] == 2

        before = everything(tmp_path)
        code, shown, _ = command(capsys, "reconcile", "--run", run["id"], "--runs-dir", where)
        assert code == 0 and everything(tmp_path) == before
        assert [request["reserved"] for request in shown["unknown_requests"]] == [RESERVED]
        assert shown["state"] == "reconciling" and shown["controller_active"] is False
        assert shown["stages"] == {"parse": "succeeded", "classify": "succeeded", "extract": "succeeded", "render": "succeeded", "plan": stage_state}
        assert "--count-as-used" in shown["next"]

        code, counted, _ = command(capsys, "reconcile", "--run", run["id"], "--runs-dir", where, "--count-as-used")
        after = only_run(tmp_path)
        assert code == 0 and counted["unknown_requests"] == [] and counted["state"] == after["state"] == after["attempts"][-1]["state"] == "failed"
        assert after["attempts"][-1]["result"] == {"error_type": "ProviderError", "reason": "requests_counted_as_used"}
        assert after["budget"]["reserved"] == {}
        assert after["budget"]["used"] == {name: amount + run["budget"]["used"][name] for name, amount in RESERVED.items()}
        decision, = [event["payload"] for event in RunJournal(where).events(run["id"]) if event["kind"] == "requests_counted_as_used"]
        assert decision["decided_by"] == "person" and decision["requests"] == [shown["unknown_requests"][0]["request"]]

        settled = everything(tmp_path)
        assert command(capsys, "reconcile", "--run", run["id"], "--runs-dir", where, "--count-as-used")[0] == 0
        assert everything(tmp_path)[1] == settled[1]

        code, resumed, _ = command(capsys, "resume", "--run", run["id"], "--runs-dir", where)
    assert code == 0 and resumed["extras"]["resumed_stages"] == ["parse", "classify", "extract", "render"]
    assert provider.asked == {"parse": 1, "classify": 1, "extract": 1, "plan": 2}
    done = only_run(tmp_path)
    assert done["state"] == "succeeded" and done["budget"]["reserved"] == {} and done["budget"]["used"]["authoring.requests"] == 5


def test_requests_of_a_live_program_are_not_counted_and_those_of_a_killed_one_are(tmp_path, capsys):
    answer = threading.Event()
    provider = Provider(wait=answer)
    code = ("import sys\nsys.path[:0] = sys.argv[1:3]\nimport pytest\nimport test_authoring_reconciliation as t\n"
            "t.use_stages(pytest.MonkeyPatch())\nt.start(sys.argv[3], sys.argv[4])\n")
    here = Path(__file__).resolve()
    with model_server(provider) as (endpoint, _):
        program = subprocess.Popen([sys.executable, "-c", code, str(here.parents[1]), str(here.parent), str(tmp_path), endpoint])
        try:
            for _ in range(200):
                if provider.asked["plan"] or program.poll() is not None:
                    break
                threading.Event().wait(0.05)
            run, where = only_run(tmp_path), str(tmp_path / "runs")
            assert run["state"] == "running" and run["budget"]["reserved"] == RESERVED
            assert command(capsys, "reconcile", "--run", run["id"], "--runs-dir", where)[1]["controller_active"] is True
            before = everything(tmp_path)[1]
            code, _, message = command(capsys, "reconcile", "--run", run["id"], "--runs-dir", where, "--count-as-used")
            assert code == 2 and "still working" in message and everything(tmp_path)[1] == before
        finally:
            program.kill()
            program.wait()
            answer.set()
    counted = workflow.reconcile(run["id"], runs_dir=where, count_as_used=True)
    assert counted["state"] == "failed" and counted["stages"]["plan"] == "failed" and counted["budget"]["reserved"] == {}


def test_a_program_that_is_starting_again_keeps_its_requests(tmp_path, monkeypatch):
    use_stages(monkeypatch)
    with model_server(Provider()) as (endpoint, _), pytest.raises(ProviderError):
        start(tmp_path, endpoint)
    run, before = only_run(tmp_path), everything(tmp_path)[1]
    with task_output_lock(tmp_path / "output/tasks/study"):  # Held from before an attempt begins until after it ends.
        with pytest.raises(JournalError, match="still working"):
            workflow.reconcile(run["id"], runs_dir=tmp_path / "runs", count_as_used=True)
    assert everything(tmp_path)[1] == before


def test_a_stop_between_the_two_steps_can_be_repeated(tmp_path, monkeypatch):
    use_stages(monkeypatch)
    with model_server(Provider(status=503)) as (endpoint, _):
        with pytest.raises(ProviderError):
            start(tmp_path, endpoint)
        run_id, runs = only_run(tmp_path)["id"], tmp_path / "runs"
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(RunJournal, "count_as_used", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
            workflow.reconcile(run_id, runs_dir=runs, count_as_used=True)
        with pytest.raises(JournalError, match="reconciled"):  # Nothing is paid before the decision is recorded.
            workflow.resume(run_id, runs_dir=runs)
        assert workflow.reconcile(run_id, runs_dir=runs, count_as_used=True)["state"] == "failed"
        workflow.resume(run_id, runs_dir=runs)
    assert only_run(tmp_path)["state"] == "succeeded"


def test_a_stage_cut_off_after_its_requests_were_counted_can_run_again(tmp_path, monkeypatch):
    """No request is open here, yet 'resume' refuses until a person decides about the stage."""
    use_stages(monkeypatch)
    provider, plan = Provider(stage=None), api.generate_supplementary_plan
    cut_off = [RuntimeError("synthetic")]

    def interrupted(*args, **options):
        value = plan(*args, **options)
        if cut_off:
            raise cut_off.pop()
        return value

    monkeypatch.setattr(api, "generate_supplementary_plan", interrupted)
    with model_server(provider) as (endpoint, _):
        with pytest.raises(RuntimeError):
            start(tmp_path, endpoint)
        run, runs = only_run(tmp_path), tmp_path / "runs"
        assert run["state"] == "failed" and run["budget"]["reserved"] == {}
        with pytest.raises(ValueError, match="reconcile it"):
            workflow.resume(run["id"], runs_dir=runs)
        shown = workflow.reconcile(run["id"], runs_dir=runs)
        assert shown["unknown_requests"] == [] and shown["stages"]["plan"] == "unknown" and "may be billed again" in shown["next"]
        workflow.reconcile(run["id"], runs_dir=runs, count_as_used=True)
        assert only_run(tmp_path)["budget"] == run["budget"]
        workflow.resume(run["id"], runs_dir=runs)
    assert provider.asked == {"parse": 1, "classify": 1, "extract": 1, "plan": 2} and only_run(tmp_path)["state"] == "succeeded"


def test_a_changed_program_is_said_before_anything_is_counted(tmp_path, monkeypatch):
    use_stages(monkeypatch)
    with model_server(Provider()) as (endpoint, _), pytest.raises(ProviderError):
        start(tmp_path, endpoint)
    monkeypatch.setattr("paper2bench.generation.pipeline_identity", lambda: "0" * 64)
    assert "has changed since this run" in workflow.reconcile(only_run(tmp_path)["id"], runs_dir=tmp_path / "runs")["next"]


@pytest.mark.parametrize("kind", ["execution", "scientific"])
def test_other_kinds_of_runs_are_refused_and_left_alone(tmp_path, kind):
    journal = RunJournal(tmp_path / "runs")
    run_id = journal.create({"kind": kind}, limits={"wall_seconds": 5})
    attempt = journal.begin_attempt(run_id)
    journal.reserve(run_id, attempt + ":execution", {"wall_seconds": 5})
    journal.finish(run_id, attempt, "reconciling", {})
    before = everything(tmp_path)
    with pytest.raises(JournalError, match="only for authoring"):
        workflow.reconcile(run_id, runs_dir=tmp_path / "runs", count_as_used=True)
    with pytest.raises(JournalError, match="Only .* authoring"):
        journal.count_as_used(run_id, {attempt + ":execution": {"wall_seconds": 5}}, [])
    assert everything(tmp_path) == before


def test_a_run_without_saved_stages_is_settled_only_after_its_program_ended(tmp_path):
    """A stage command on its own saves no stages, and nothing says whether its program still works."""
    runs = tmp_path / "runs"
    with pytest.raises(RuntimeError):
        with durable_runtime_scope(profile("http://127.0.0.1:9"), runs_dir=runs) as context:
            context.ledger.reserve("author", 68, 50)
            run_id = context.budget_run_id
            assert workflow.reconcile(run_id, runs_dir=runs)["controller_active"] is None
            with pytest.raises(JournalError, match="not known whether"):
                workflow.reconcile(run_id, runs_dir=runs, count_as_used=True)
            raise RuntimeError("synthetic")
    with pytest.raises(JournalError, match="no job to terminate"):
        workflow.reconcile(run_id, runs_dir=runs, terminate=True)
    assert only_run(tmp_path)["state"] == "reconciling"
    counted = workflow.reconcile(run_id, runs_dir=runs, count_as_used=True)
    assert counted["state"] == "failed" and counted["stages"] == {} and "cannot be resumed" in counted["next"]


def test_never_less_than_was_reserved_and_never_less_than_was_measured(tmp_path):
    journal = RunJournal(tmp_path / "runs")
    run_id = journal.create({"kind": "authoring"}, limits={"authoring.requests": 5, "authoring.input_tokens": 100, "authoring.output_tokens": 100})
    attempt = journal.begin_attempt(run_id)
    journal.reserve(run_id, "model:a", {"authoring.requests": 1, "authoring.input_tokens": 10, "authoring.output_tokens": 20})
    journal.event(run_id, "model_usage_overage_unknown", {"key": "model:a", "pool": "authoring", "input_tokens": None, "output_tokens": 30})
    journal.finish(run_id, attempt, "reconciling", {})
    with pytest.raises(JournalError, match="less than"):
        journal.count_as_used(run_id, {"model:a": {"authoring.requests": 1, "authoring.input_tokens": 0, "authoring.output_tokens": 20}}, [])
    with pytest.raises(JournalError, match="changed"):
        journal.count_as_used(run_id, {}, [])
    counted = workflow.reconcile(run_id, runs_dir=tmp_path / "runs", count_as_used=True)
    assert counted["budget"]["used"] == {"authoring.requests": 1, "authoring.input_tokens": 10, "authoring.output_tokens": 30}


def test_counting_does_not_undo_a_cancel(tmp_path, monkeypatch):
    use_stages(monkeypatch)
    with model_server(Provider()) as (endpoint, _), pytest.raises(ProviderError):
        start(tmp_path, endpoint)
    run_id = only_run(tmp_path)["id"]
    RunJournal(tmp_path / "runs").request_cancel(run_id)
    assert "ends as cancelled" in workflow.reconcile(run_id, runs_dir=tmp_path / "runs")["next"]
    counted = workflow.reconcile(run_id, runs_dir=tmp_path / "runs", count_as_used=True)
    assert counted["state"] == "cancelled" and "resume" not in counted["next"]
    with pytest.raises(JournalError, match="[Cc]ancel"):
        workflow.resume(run_id, runs_dir=tmp_path / "runs")


def test_a_finished_run_is_left_as_it_is(tmp_path, monkeypatch):
    """Some servers never say what a request used. Such a run can finish with its requests still open."""
    use_stages(monkeypatch)
    monkeypatch.setitem(ANSWER, "usage", {})
    with model_server(Provider(stage=None)) as (endpoint, _):
        start(tmp_path, endpoint)
    run, before = only_run(tmp_path), everything(tmp_path)
    assert run["state"] == "succeeded" and run["budget"]["reserved"]["authoring.requests"] == 4
    shown = workflow.reconcile(run["id"], runs_dir=tmp_path / "runs", count_as_used=True)
    assert len(shown["unknown_requests"]) == 4 and shown["next"] == "This run is succeeded, so nothing waits for a decision."
    assert everything(tmp_path) == before


def test_the_list_of_runs_names_the_way_out(tmp_path, monkeypatch, capsys):
    from test_runs_page import check_commands, find
    use_stages(monkeypatch)
    with model_server(Provider()) as (endpoint, _):
        with pytest.raises(ProviderError):
            start(tmp_path, endpoint)
        run = find(tmp_path / "runs", only_run(tmp_path)["id"])
        assert run["attention"] == ("A model call ended without a known result, so it may have been billed. Check the usage page of your provider, "
                                    "then count the call as used. After that the run can be tried again: finished steps are kept.")
        assert check_commands(run, tmp_path / "runs", monkeypatch, capsys) == ["Show this run", "Count the call as used"]
        workflow.reconcile(run["id"], runs_dir=tmp_path / "runs", count_as_used=True)
        run = find(tmp_path / "runs", run["id"])
        assert run["attention"] == "The run stopped before it finished. Try again: finished steps are kept."
        assert [item["label"] for item in run["commands"]] == ["Show this run", "Try again"]
