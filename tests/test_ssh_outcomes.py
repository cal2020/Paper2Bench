"""What the SSH executor reports for unusual output and after a lost job.

The worker is a local subprocess; no SSH client, server or Docker engine is used.
"""
import json
import shlex
import sys

import pytest

from paper2bench.executors import ExecutionPolicyError, ExecutionRequest, RemoteProtocolError, SSHExecutor
from test_advanced_executor import FAKE_WORKER, LocalTransport, ssh_config


def workspace(tmp_path):
    path = tmp_path / "workspace"
    path.mkdir(exist_ok=True)
    (path / "input.json").write_text('{"value":41}')
    return path


class Printing(SSHExecutor):
    """A worker whose candidate printed ``count`` bytes that are not UTF-8."""
    count = 0

    def _command(self):
        printed = f"(bytes([200]) * {self.count}).decode(errors='replace')"
        return [sys.executable, "-u", "-c", FAKE_WORKER.replace('0,"worker", ""', '0,' + printed + ', ""')]


def test_binary_output_within_the_limit_does_not_lose_a_finished_job(tmp_path):
    """One undecodable byte becomes one character, but three bytes of UTF-8."""
    executor = Printing(**ssh_config(tmp_path))
    executor.count = 65536
    request = ExecutionRequest("unused", workspace(tmp_path), output_limit_bytes=65536)
    result = executor.execute(request)
    assert result.status == "succeeded", result.stderr
    assert result.stdout == "\ufffd" * 65536 and result.evidence["cleanup_confirmed"]
    assert json.loads((request.workspace / "output.json").read_text())["value"] == 42


def test_worker_output_above_the_limit_is_still_refused(tmp_path):
    executor = Printing(**ssh_config(tmp_path))
    executor.count = 65536 + 16384 + 1
    result = executor.execute(ExecutionRequest("unused", workspace(tmp_path), output_limit_bytes=65536))
    assert result.status == "execution_error" and not result.stdout


def test_executor_can_be_used_again_once_its_lost_job_is_reconciled(tmp_path):
    journal = {"broken": True}

    def record(event, payload):
        if event == "job_created" and journal["broken"]:
            raise OSError("fixture journal is full")
    executor = LocalTransport(**ssh_config(tmp_path), lifecycle_callback=record)
    request = ExecutionRequest("unused", workspace(tmp_path))
    lost = executor.execute(request)
    name = lost.evidence["container_name"]
    assert lost.status == "execution_error" and name
    journal["broken"] = False
    with pytest.raises(ExecutionPolicyError, match="unreconciled"):
        executor.execute(request)
    # Another job's cleanup says nothing about this one.
    executor.reconcile("p2b-" + "0" * 32, terminate=True)
    with pytest.raises(ExecutionPolicyError, match="unreconciled"):
        executor.execute(request)
    assert executor.reconcile(name, terminate=True)["cleanup_confirmed"]
    assert executor.execute(request).status == "succeeded"


def test_known_hosts_path_with_a_space_stays_one_file(tmp_path, monkeypatch):
    """ssh_config(5): the value is a list of files separated by spaces unless it is quoted."""
    import paper2bench.executors.ssh as module
    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/ssh")
    place = tmp_path / "Application Support"
    place.mkdir()
    config = ssh_config(place)
    arguments = SSHExecutor(**config)._command()
    value = next(item for item in arguments if item.startswith("UserKnownHostsFile=")).split("=", 1)[1]
    assert shlex.split(value) == [str(config["known_hosts"])]


def test_cancel_confirms_only_when_no_remote_job_can_be_left(tmp_path):
    answers = []
    executor = LocalTransport(**ssh_config(tmp_path))
    original = executor.preflight

    def preflight():
        answers.append(executor.cancel())
        return original()
    executor.preflight = preflight
    assert executor.cancel()  # Nothing was started, so nothing is left.
    assert executor.execute(ExecutionRequest("unused", workspace(tmp_path))).status == "cancelled"
    assert answers == [False]
    assert executor.cancel()


def test_failed_connection_repeats_what_ssh_said(tmp_path):
    """Without it, a wrong key, an unknown host and a missing package all look the same."""
    class Refused(SSHExecutor):
        def _command(self):
            said = "Warning: added nothing.\\nresearch@worker.example: \\x1b[31mPermission denied (publickey).\\n"
            return [sys.executable, "-c", "import sys; sys.stderr.write('" + said + "' + ' ' * 9 + '\\n'); sys.exit(255)"]
    with pytest.raises(RemoteProtocolError) as caught:
        Refused(**ssh_config(tmp_path)).preflight()
    message = str(caught.value)
    assert message.endswith("research@worker.example: [31mPermission denied (publickey).")
    assert "exited without a valid final result" in message and message.isprintable()


def test_worker_that_prints_nothing_keeps_the_plain_message(tmp_path):
    class Silent(SSHExecutor):
        def _command(self):
            return [sys.executable, "-c", "raise SystemExit(1)"]
    with pytest.raises(RemoteProtocolError, match="exited without a valid final result$"):
        Silent(**ssh_config(tmp_path)).preflight()


@pytest.mark.parametrize("running", [True, False])
def test_a_running_call_keeps_the_name_of_its_job_after_a_confirmed_cancel(tmp_path, monkeypatch, running):
    """The call compares the name with its own final result; without it a clean cancel looks like a lost job."""
    executor, name = SSHExecutor(**ssh_config(tmp_path)), "p2b-" + "a" * 32
    answer = {"request_id": "fixture", "result": {"container_name": name, "cleanup_confirmed": True}}
    monkeypatch.setattr(executor, "_rpc", lambda *_, **__: answer)
    executor._active, executor._running = name, running
    assert executor.cancel() is True
    assert executor._active == (name if running else None)
