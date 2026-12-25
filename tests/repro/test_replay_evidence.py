"""Replay compares stored predictions with the evidence kept in the same archive."""

from __future__ import annotations

import hashlib
import json
import zipfile

import pytest

from paper2bench.repro.bundles import export_bundle, replay_bundle
from paper2bench.repro.engine import Engine
from paper2bench.repro.evaluation import evaluate
from paper2bench.repro.models import (
    ExperimentSpec,
    canonical_bytes,
    parse_dataset,
    parse_predictions,
)
from paper2bench.repro.providers import Generation, ProviderClient
from paper2bench.repro.remote import RemoteConflict, RemoteCoordinator

SOURCE = "Synthetic fixture. Classify each row by its sign; accuracy is 1.0."
IMAGE = "sha256:" + "a" * 64
DATASET = {
    "train": [{"id": "n", "x": [-1.0], "y": "neg"}, {"id": "p", "x": [1.0], "y": "pos"}],
    "test": [
        {"id": f"case-{i}", "x": [1.0 if i % 2 else -1.0], "y": "pos" if i % 2 else "neg"}
        for i in range(24)
    ],
}


def freeze(engine, workload, policy):
    return engine.freeze(
        ExperimentSpec.model_validate(
            {
                "title": "replay evidence fixture",
                "source_sha256": engine.artifacts.put(SOURCE.encode()),
                "dataset_sha256": engine.register_dataset(DATASET),
                "evidence": [{"start": 0, "end": len(SOURCE), "quote": SOURCE}],
                "claim": {"target": 1.0},
                "workload": workload,
                "policy": policy,
            }
        )
    )


def model_run(engine, monkeypatch):
    """Every synthetic reply is "neg", so half of the cases are wrong."""
    monkeypatch.setattr(
        ProviderClient,
        "generate",
        lambda *_args, **_kwargs: Generation(text='{"label": "neg"}', model="fixture"),
    )
    profile = engine.register_profile(
        {"name": "local", "base_url": "http://127.0.0.1:9/v1", "location": "local"}
    )
    workload = {
        "kind": "model_classification",
        "provider_profile": profile,
        "model": "fixture",
        "prompt": "Classify the row.",
    }
    return engine.run(freeze(engine, workload, {"max_provider_calls": 24}), "model")


def submit_remote(engine):
    workload = {
        "kind": "python",
        "implementation_sha256": engine.artifacts.put(b"print('never executed here')\n"),
        "image": IMAGE,
    }
    engine.submit(freeze(engine, workload, {"local_only": False, "placement": "remote"}), "remote")
    return RemoteCoordinator(engine)


def report(job, **changes):
    """The synthetic worker also answers "neg" for every case."""
    ids = [row["id"] for row in job["input"]["test"]]
    return {
        "state": "completed",
        **{name: job[name] for name in ("input_sha256", "implementation_sha256", "image")},
        "predictions": {"ids": ids, "labels": ["neg"] * len(ids)},
        "measurements": {
            "runtime": "docker",
            "image": IMAGE,
            "wall_seconds": 0.1,
            "memory_limit_enforced": True,
            "network_used": False,
            "cleanup_confirmed": True,
        },
        **changes,
    }


def remote_run(engine):
    coordinator = submit_remote(engine)
    job = coordinator.claim("worker-a", (IMAGE,), 1024)
    coordinator.complete("worker-a", job["run_id"], job["token"], report(job))
    return engine.runs.get_run(job["run_id"])


def with_perfect_predictions(path, destination, *, drop=()):
    """Rewrite the stored result with correct labels, a matching score and matching hashes."""
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries["manifest.json"])
    record = manifest["record"]
    old = record["run"]["result_hash"]
    result = json.loads(entries.pop(f"artifacts/{old}"))
    removed = {result.pop(field) for field in drop}
    for ref in removed:
        del entries[f"artifacts/{ref}"]
    dataset = parse_dataset(DATASET)
    spec = ExperimentSpec.model_validate_json(entries[f"artifacts/{record['run']['spec_hash']}"])
    answers = {row["id"]: row["y"] for row in DATASET["test"]}
    result["predictions"]["labels"] = [answers[key] for key in result["predictions"]["ids"]]
    result["assessment"] = evaluate(
        dataset, parse_predictions(result["predictions"], dataset), spec.claim
    )
    raw = canonical_bytes(result)
    new = hashlib.sha256(raw).hexdigest()
    entries[f"artifacts/{new}"] = raw
    manifest["artifacts"] = [
        new if ref == old else ref for ref in manifest["artifacts"] if ref not in removed
    ]
    record["run"]["result_hash"], record["result"] = new, result
    entries["manifest.json"] = canonical_bytes(manifest)
    with zipfile.ZipFile(destination, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return destination


def test_model_predictions_must_match_the_retained_replies(tmp_path, monkeypatch):
    engine = Engine(tmp_path / "state")
    run = model_run(engine, monkeypatch)
    path = export_bundle(engine, run["run_id"], tmp_path / "run.zip")
    assert replay_bundle(path)["assessment"]["accuracy"] == 0.5
    with pytest.raises(ValueError, match="model replies"):
        replay_bundle(with_perfect_predictions(path, tmp_path / "changed.zip"))


@pytest.mark.parametrize(
    "drop,message", [((), "differ"), (("remote_completion_sha256",), "worker")]
)
def test_remote_predictions_need_the_matching_worker_receipt(tmp_path, drop, message):
    engine = Engine(tmp_path / "state")
    run = remote_run(engine)
    path = export_bundle(engine, run["run_id"], tmp_path / "run.zip")
    assert replay_bundle(path)["assessment"]["accuracy"] == 0.5
    with pytest.raises(ValueError, match=message):
        replay_bundle(with_perfect_predictions(path, tmp_path / "changed.zip", drop=drop))


def test_report_of_an_earlier_attempt_is_an_expected_part_of_the_archive(tmp_path, monkeypatch):
    now = [1_800_000_000.0]
    monkeypatch.setattr("paper2bench.repro.storage.time.time", lambda: now[0])
    engine = Engine(tmp_path / "state")
    coordinator = submit_remote(engine)
    first = coordinator.claim("worker-a", (IMAGE,), 1024, lease_seconds=5)
    now[0] += 5
    second = coordinator.claim("worker-b", (IMAGE,), 1024)
    late = report(
        first,
        state="cancelled",
        predictions=None,
        error="lease_lost_or_cancelled",
        measurements={"cleanup_confirmed": False, "container_name": "paper2bench-" + "f" * 32},
    )
    with pytest.raises(RemoteConflict):
        coordinator.complete("worker-a", first["run_id"], first["token"], late)
    coordinator.complete("worker-b", second["run_id"], second["token"], report(second))
    record = engine.result(first["run_id"])
    assert len(record["attempt_diagnostics"]) == 1
    assert record["attempt_diagnostics"][0]["artifact_sha256"] != record["run"]["result_hash"]
    path = export_bundle(engine, first["run_id"], tmp_path / "run.zip")
    assert replay_bundle(path)["scores"] == "recomputed"
