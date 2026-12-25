"""One run that cannot be assigned must not hold up the rest of the remote queue."""

import json

import pytest

from paper2bench.repro.bundles import export_bundle, replay_bundle
from paper2bench.repro.cli import main
from paper2bench.repro.engine import Engine
from paper2bench.repro.remote import RemoteCoordinator

from .test_remote import IMAGE, OTHER_IMAGE, claim, complete, submit


@pytest.fixture
def engine(tmp_path):
    return Engine(tmp_path / "state")


def remove_artifact(engine, reference):
    (engine.artifacts.root / reference[:2] / reference[2:]).unlink()


def update_software(monkeypatch):
    monkeypatch.setattr(
        Engine, "_engine_identity", lambda self: self.artifacts.put_json({"updated": True})
    )


def test_run_frozen_before_a_software_update_is_closed_and_later_runs_proceed(
    engine, tmp_path, monkeypatch
):
    old = submit(engine, "before-update")
    update_software(monkeypatch)
    fresh = submit(engine, "after-update")
    coordinator = RemoteCoordinator(engine)

    assignment = claim(coordinator)
    assert assignment["run_id"] == fresh["run_id"]
    assert complete(coordinator, assignment)["state"] == "completed"

    closed = engine.result(old["run_id"])
    assert closed["run"]["state"] == "invalid"
    assert closed["result"]["assessment"]["verdict"] == "not_tested"
    assert claim(coordinator) is None
    bundle = export_bundle(engine, old["run_id"], tmp_path / "closed.zip")
    assert replay_bundle(bundle)["scores"] == "not_tested"


def test_run_leased_before_a_software_update_is_closed_when_its_worker_asks_again(
    engine, monkeypatch
):
    old = submit(engine, "leased-before-update")
    coordinator = RemoteCoordinator(engine)
    assert claim(coordinator)["run_id"] == old["run_id"]
    update_software(monkeypatch)
    fresh = submit(engine, "after-update")
    assert claim(coordinator)["run_id"] == fresh["run_id"]
    assert engine.runs.get_run(old["run_id"])["state"] == "invalid"


def test_run_with_missing_data_is_closed_and_later_runs_proceed(engine):
    broken = submit(engine, "missing-data", task="knapsack")
    good = submit(engine, "good")
    remove_artifact(engine, engine.load_spec(broken["spec_hash"]).dataset_sha256)
    assert claim(RemoteCoordinator(engine))["run_id"] == good["run_id"]
    assert engine.runs.get_run(broken["run_id"])["state"] == "invalid"


def test_storage_trouble_on_the_server_does_not_close_a_run(engine, monkeypatch):
    run = submit(engine)
    coordinator = RemoteCoordinator(engine)

    def unavailable(*_):
        raise OSError("disk unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_validate", unavailable)
        with pytest.raises(OSError, match="disk unavailable"):
            claim(coordinator)
    assert engine.runs.get_run(run["run_id"])["state"] == "running"
    assert claim(coordinator)["run_id"] == run["run_id"]


def test_unreadable_specification_does_not_hide_other_remote_runs(engine):
    broken = submit(engine, "unreadable", placement="local")
    good = submit(engine, "good")
    remove_artifact(engine, broken["spec_hash"])
    assert claim(RemoteCoordinator(engine))["run_id"] == good["run_id"]


@pytest.mark.parametrize("change", [{"images": (OTHER_IMAGE,)}, {"max_memory_mb": 16}])
def test_restarted_worker_is_not_given_work_it_can_no_longer_run(engine, monkeypatch, change):
    now = [1000.0]
    monkeypatch.setattr("paper2bench.repro.storage.time.time", lambda: now[0])
    run = submit(engine)
    coordinator = RemoteCoordinator(engine)
    first = claim(coordinator, lease_seconds=5)
    now[0] = 1003.0
    # The same worker comes back with another image, or less memory. Its old lease
    # must run out instead of being renewed on every poll.
    assert claim(coordinator, **change) is None
    assert engine.runs.get_run(run["run_id"])["lease_expires_at"] == 1005.0
    now[0] = 1006.0
    assert claim(coordinator, **change) is None
    second = claim(coordinator, worker="worker-b", images=(IMAGE,))
    assert second["run_id"] == run["run_id"] and second["token"] == first["token"] + 1


def test_local_worker_closes_a_run_with_an_unreadable_specification_and_continues(engine, capsys):
    from paper2bench.repro.demo import create_demo

    good_spec = create_demo(engine)
    raw = engine.load_spec(good_spec).model_dump(mode="json")
    broken = engine.submit(engine.freeze({**raw, "title": "Unreadable later"}), "broken")
    good = engine.submit(good_spec, "good")
    remove_artifact(engine, broken["spec_hash"])

    assert main(["--state", str(engine.root), "worker", "--once"]) == 0
    assert engine.runs.get_run(good["run_id"])["state"] == "completed"
    record = engine.result(broken["run_id"])
    assert record["run"]["state"] == "failed"
    assert record["result"]["assessment"]["verdict"] == "not_tested"
    assert json.loads(capsys.readouterr().out.split("\n}\n")[0] + "\n}")["state"] == "failed"
