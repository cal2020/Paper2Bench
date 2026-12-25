"""Docker jobs through a scripted command-line client. No Docker engine is used."""
import subprocess
import sys
import threading
import time

import pytest

from paper2bench.executors import DockerExecutor, ExecutionPolicyError, ExecutionRequest
from paper2bench.executors.docker import _restore, _snapshot

# Container state is a folder per name, kept beside the script. Candidate code
# runs as a plain local process, so only harmless fixture code may be passed.
CLIENT = r'''#!PYTHON
import pathlib, shutil, subprocess, sys, time
STATE = pathlib.Path(__file__).resolve().parent / "state"
def setting(name):
    path = STATE / name
    return float(path.read_text()) if path.exists() else 0
def fail(text):
    sys.stderr.write("Error response from daemon: " + text + "\n")
    raise SystemExit(1)
args = sys.argv[1:]
if args[:2] == ["context", "inspect"]:
    print("unix:///fixture.sock")
elif args[0] == "info":
    print("linux")
elif args[:2] == ["image", "inspect"]:
    print("sha256:" + "a" * 64)
elif args[0] == "create":
    # The engine works in its own process: it finishes even if this client is killed.
    engine = """if True:
        import pathlib, sys, time
        state, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
        (state / "engine_started").touch()
        for _ in range(3000):
            if not (state / "engine_is_slow").exists():
                break
            time.sleep(0.01)
        target.mkdir(parents=True)
    """
    target = STATE / args[args.index("--name") + 1] / "workspace"
    subprocess.Popen([sys.executable, "-c", engine, str(STATE), str(target)], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).wait()
    print("c" * 64)
elif args[0] == "start":
    print(args[-1])
elif args[0] == "inspect":
    if not (STATE / args[-1]).exists():
        fail("No such container: " + args[-1])
    print('{"Running": false, "Status": "created"}')
elif args[0] == "exec":
    name, code = args[args.index("/usr/bin/env") - 1], args[-1]
    if not (STATE / name).exists():
        fail("No such container: " + name)
    if "SIGSTOP" in code:
        raise SystemExit(0)  # Never signal the machine that runs the tests.
    work = STATE / name / "workspace"
    raise SystemExit(subprocess.call([sys.executable, "-I", "-u", "-c", code.replace("/workspace", str(work))], cwd=work))
elif args[0] == "rm":
    name = args[-1]
    if (STATE / "refuse_removal").exists():
        fail("the fixture engine is busy")
    if not (STATE / name).exists():
        fail("No such container: " + name)
    try:
        (STATE / (name + ".removing")).mkdir()
    except FileExistsError:
        fail("removal of container " + name + " is already in progress")
    time.sleep(setting("remove_seconds"))
    shutil.rmtree(STATE / name)
    (STATE / (name + ".removing")).rmdir()
    print(name)
else:
    fail("unsupported fixture command")
'''


@pytest.fixture
def client(tmp_path):
    folder = tmp_path / "client"
    (folder / "state").mkdir(parents=True)
    script = folder / "docker"
    script.write_text(CLIENT.replace("PYTHON", sys.executable, 1))
    script.chmod(0o755)
    return script


def containers(client):
    return [path.name for path in (client.parent / "state").iterdir() if path.is_dir()]


def workspace(tmp_path):
    path = tmp_path / "workspace"
    path.mkdir(exist_ok=True)
    return path


def test_cancel_is_confirmed_when_two_removals_of_one_container_overlap(client, tmp_path):
    """Docker refuses a second removal while the first one is still running."""
    (client.parent / "state/remove_seconds").write_text("0.5")
    executor = DockerExecutor(binary=str(client))
    outcome = {}
    code = "open('started', 'w').close()\nimport time; time.sleep(30)"
    job = threading.Thread(target=lambda: outcome.update(result=executor.execute(
        ExecutionRequest(code, workspace(tmp_path)))))
    job.start()
    wait_for(lambda: list(client.parent.glob("state/p2b-*/workspace/started")))
    assert executor.cancel()
    job.join(timeout=20)
    result = outcome["result"]
    assert result.status == "cancelled", result.to_dict()
    assert result.evidence["cleanup_confirmed"] and result.evidence["termination_status"] == "confirmed"
    assert containers(client) == []


@pytest.fixture
def unanswered_create(client, monkeypatch):
    """Stop waiting for ``docker create`` as soon as the fixture engine works on it."""
    import paper2bench.executors.docker as module
    original, state, calls = module._command, client.parent / "state", []
    (state / "engine_is_slow").touch()

    def command(args, **options):
        calls.append(args[1])
        if args[1] != "create":
            return original(args, **options)
        process = subprocess.Popen(args, stdout=subprocess.DEVNULL, start_new_session=True)
        wait_for(lambda: (state / "engine_started").exists())
        process.kill()
        return module._CommandResult(process.wait(), timed_out=True)
    monkeypatch.setattr(module, "_command", command)
    return calls


def wait_for(condition, seconds=25):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the fixture did not get ready"
        time.sleep(0.01)


def test_container_that_appears_after_an_unanswered_create_is_removed(client, tmp_path, unanswered_create):
    executor = DockerExecutor(binary=str(client))
    executor._removal_wait_seconds = 25

    def finish_after_a_failed_removal():
        wait_for(lambda: unanswered_create.count("rm") >= 2)
        (client.parent / "state/engine_is_slow").unlink()
    engine = threading.Thread(target=finish_after_a_failed_removal)
    engine.start()
    result = executor.execute(ExecutionRequest("pass", workspace(tmp_path)))
    engine.join()
    assert unanswered_create.count("rm") >= 2  # One that found nothing, then one that removed it.
    assert result.status == "execution_error" and result.evidence["cleanup_confirmed"], result.to_dict()
    assert containers(client) == []


def test_unanswered_create_is_not_reported_as_cleaned_up(client, tmp_path, unanswered_create):
    """"No such container" is no proof while the engine may still be creating it."""
    executor = DockerExecutor(binary=str(client))
    executor._removal_wait_seconds = 0
    result = executor.execute(ExecutionRequest("pass", workspace(tmp_path)))
    assert result.status == "execution_error" and not result.evidence["cleanup_confirmed"], result.to_dict()
    assert result.evidence["termination_status"] == "unknown"
    (client.parent / "state/engine_is_slow").unlink()
    wait_for(lambda: containers(client))
    assert containers(client) == [result.evidence["container_name"]]
    assert executor.reconcile(result.evidence["container_name"], terminate=True)["cleanup_confirmed"]


def test_refused_create_is_a_known_outcome(client, tmp_path, monkeypatch):
    executor = DockerExecutor(binary=str(client))
    monkeypatch.setattr(executor, "_create_command", lambda *a: [str(client), "refuse"])
    result = executor.execute(ExecutionRequest("pass", workspace(tmp_path)))
    assert result.status == "execution_error" and result.evidence["cleanup_confirmed"], result.to_dict()
    assert "unsupported fixture command" in result.stderr


LONG_NAMES = ["r" * 180 + ".json", "ölçüm-" * 24 + ".json", "/".join(["d" * 90] * 3) + "/metrics.json"]


@pytest.mark.parametrize("name", LONG_NAMES, ids=["long", "long-non-ascii", "deep"])
def test_files_with_long_names_reach_the_job_and_come_back(client, tmp_path, name):
    """One path part may be up to 255 bytes on Linux, and task files up to 240 characters."""
    folder = workspace(tmp_path)
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("input")
    code = ("import pathlib\npath = pathlib.Path(" + repr(name) + ")\n"
            "assert path.read_text() == 'input'\n"
            "path.write_text('output')\npath.with_name('n' * 150 + '.txt').write_text('new')")
    result = DockerExecutor(binary=str(client)).execute(ExecutionRequest(code, folder))
    assert result.status == "succeeded", result.to_dict()
    assert (folder / name).read_text() == "output"
    assert (folder / name).with_name("n" * 150 + ".txt").read_text() == "new"
    assert result.artifacts[name]["bytes"] == 6


def test_file_name_that_is_not_text_is_refused_and_the_run_still_ends(client, tmp_path):
    """Such a name cannot be written to the JSON evidence, so it must not get that far."""
    from paper2bench import workflow
    from paper2bench.bundles import atomic_json, digest
    from paper2bench.journal import RunJournal

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "main.py").write_text("open(b'result-\\xff.json', 'w').close()")
    (bundle / "inputs.json").write_text("{}")
    atomic_json(bundle / "task_manifest.json", {
        "schema_version": 1, "task_id": "fixture", "revision": 1, "task_mode": "from_scratch",
        "readiness": "ready", "entrypoint": "main.py", "inputs": "inputs.json", "predictions": "predictions.json",
        "files": {name: digest((bundle / name).read_bytes()) for name in ("main.py", "inputs.json")}})
    report = workflow.execute(bundle, executor=DockerExecutor(binary=str(client)), runs_dir=tmp_path / "runs")
    assert report["run_state"] == "failed" and report["pass"] is False
    run = RunJournal(tmp_path / "runs").get(report["run_id"])
    assert run["state"] == "failed" and run["budget"]["reserved"] == {}


@pytest.mark.parametrize("cut", [1536, 1700, 3072, 4608], ids=["after-first", "in-second-header", "after-second", "no-end-marker"])
def test_archive_that_stops_between_two_files_does_not_drop_the_rest(tmp_path, cut):
    """tarfile ends such an archive without an error, as if the later files never existed."""
    folder = workspace(tmp_path)
    for name in ("a_model.txt", "b_metrics.json", "c_predictions.json"):
        (folder / name).write_text("x" * 700)  # One header block and two content blocks each.
    request = ExecutionRequest("pass", folder)
    archive = _snapshot(folder, request)
    (folder / "a_model.txt").write_text("before")
    with pytest.raises(ExecutionPolicyError, match="incomplete"):
        _restore(archive[:cut], folder, request)
    assert (folder / "a_model.txt").read_text() == "before"
    assert sorted(_restore(archive, folder, request)) == ["a_model.txt", "b_metrics.json", "c_predictions.json"]


def test_job_with_an_incomplete_output_archive_is_not_a_success(client, tmp_path, monkeypatch):
    folder = workspace(tmp_path)
    (folder / "predictions.json").write_text("[]")
    executor = DockerExecutor(binary=str(client))
    original = executor._exec

    def cut(name, code, **options):
        result = original(name, code, **options)
        if "tarfile.GNU_FORMAT" in code:
            result.stdout = result.stdout[:1536]
        return result
    monkeypatch.setattr(executor, "_exec", cut)
    code = "for name in ('a.json', 'predictions.json'): open(name, 'w').write('1' * 700)"
    result = executor.execute(ExecutionRequest(code, folder))
    assert result.status == "execution_error" and result.artifacts == {}, result.to_dict()
    assert (folder / "predictions.json").read_text() == "[]"


@pytest.mark.parametrize("removed", [True, False])
def test_run_record_after_ctrl_c_says_whether_the_container_is_gone(client, tmp_path, monkeypatch, removed):
    from paper2bench import verify
    from paper2bench.bundles import read_json
    from paper2bench.llm import ChatResponse

    executor = DockerExecutor(binary=str(client))
    original = executor._exec

    def interrupted(name, code, **options):
        if "<candidate>" in code:
            if not removed:
                (client.parent / "state/refuse_removal").touch()
            raise KeyboardInterrupt
        return original(name, code, **options)
    monkeypatch.setattr(executor, "_exec", interrupted)
    monkeypatch.setattr(verify, "chat", lambda *a, **k: ChatResponse("```python\npass\n```"))
    (tmp_path / "instruction.txt").write_text("Measure it.")
    with pytest.raises(KeyboardInterrupt):
        verify.run_agent_detailed(tmp_path / "instruction.txt", executor=executor, run_dir=tmp_path / "run")
    assert read_json(tmp_path / "run/execution_lifecycle.json")[-1]["payload"]["cleanup_confirmed"] is removed
    assert read_json(tmp_path / "run/agent_run.json")["status"] == ("cancelled" if removed else "cancellation_pending")
    assert containers(client) == ([] if removed else [executor._unconfirmed])


def test_cancel_does_not_confirm_a_job_that_is_still_starting(client, tmp_path, monkeypatch):
    executor = DockerExecutor(binary=str(client))
    original, answers = executor.preflight, []

    def preflight(**options):
        answers.append(executor.cancel())
        return original(**options)
    assert executor.cancel()  # Nothing was started, so nothing is left.
    monkeypatch.setattr(executor, "preflight", preflight)
    assert executor.execute(ExecutionRequest("pass", workspace(tmp_path))).status == "succeeded"
    assert answers == [False]
    assert executor.cancel()


def test_removing_an_older_container_does_not_confirm_a_job_that_is_starting(client, tmp_path, monkeypatch):
    executor, refuse = DockerExecutor(binary=str(client)), client.parent / "state/refuse_removal"
    refuse.touch()
    left = executor.execute(ExecutionRequest("pass", workspace(tmp_path)))
    assert not left.evidence["cleanup_confirmed"] and not executor.cancel()
    refuse.unlink()
    original, answers = executor.preflight, []

    def preflight(**options):
        answers.append(executor.cancel())
        return original(**options)
    monkeypatch.setattr(executor, "preflight", preflight)
    assert executor.execute(ExecutionRequest("pass", workspace(tmp_path))).status == "succeeded"
    assert answers == [False] and containers(client) == []
