"""Replay refuses damaged archives, stray files and scores from unfinished runs."""

from __future__ import annotations

import hashlib
import io
import json
import random
import zipfile

import pytest

from paper2bench.repro.bundles import export_bundle, replay_bundle
from paper2bench.repro.demo import create_demo
from paper2bench.repro.engine import Engine
from paper2bench.repro.models import canonical_bytes
from paper2bench.repro.runtime import BuiltinRunner, ExecutionFailure
from paper2bench.repro.studies import StudySpec, freeze_study, run_study
from paper2bench.repro.study_bundles import export_study, replay_study


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay-strictness")
    engine = Engine(root / "state")
    spec_hash = create_demo(engine)
    run = engine.run(spec_hash, "completed")
    study = StudySpec(
        candidate_spec_hash=spec_hash,
        baseline_spec_hash=spec_hash,
        seeds=(1, 2),
        bootstrap_samples=200,
    )
    result = run_study(engine, freeze_study(engine, study), "study")
    return {
        "run": (replay_bundle, export_bundle(engine, run["run_id"], root / "run.zip")),
        "study": (replay_study, export_study(engine, result["result_hash"], root / "study.zip")),
    }


def read(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def write(path, entries):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


@pytest.mark.parametrize("kind", ["run", "study"])
@pytest.mark.parametrize("damage", ["empty", "not_zip", "truncated"])
def test_unreadable_archive_is_reported_as_an_invalid_archive(archives, tmp_path, kind, damage):
    replay, path = archives[kind]
    raw = path.read_bytes()
    damaged = tmp_path / "damaged.zip"
    damaged.write_bytes({"empty": b"", "not_zip": b"no", "truncated": raw[: len(raw) // 2]}[damage])
    with pytest.raises(ValueError, match="archive"):
        replay(damaged)


@pytest.mark.parametrize("kind", ["run", "study"])
def test_damaged_member_data_is_reported_as_an_invalid_archive(archives, tmp_path, kind):
    replay, path = archives[kind]
    raw = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        member = max(archive.infolist(), key=lambda info: info.compress_size)
    start = member.header_offset + 30 + len(member.filename)
    damaged, rng = tmp_path / "damaged.zip", random.Random(4)
    for _ in range(40):
        data = bytearray(raw)
        data[start + rng.randrange(min(200, member.compress_size))] ^= 0xFF
        damaged.write_bytes(data)
        with pytest.raises(ValueError):
            replay(damaged)


def test_encrypted_member_is_reported_as_an_invalid_archive(archives, tmp_path):
    _replay, path = archives["run"]
    data = bytearray(write(tmp_path / "copy.zip", read(path)).read_bytes())
    for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        data[data.index(signature) + offset] |= 1
    encrypted = tmp_path / "encrypted.zip"
    encrypted.write_bytes(data)
    with pytest.raises(ValueError):
        replay_bundle(encrypted)


def test_unreferenced_artifact_listed_in_the_manifest_is_refused(archives, tmp_path):
    _replay, path = archives["run"]
    entries = read(path)
    manifest = json.loads(entries["manifest.json"])
    stray = b"nothing in this run refers to these bytes"
    ref = hashlib.sha256(stray).hexdigest()
    entries[f"artifacts/{ref}"] = stray
    manifest["artifacts"].append(ref)
    entries["manifest.json"] = canonical_bytes(manifest)
    with pytest.raises(ValueError, match="unexpected"):
        replay_bundle(write(tmp_path / "stray.zip", entries))


def test_score_stored_with_a_failed_run_is_refused(tmp_path, monkeypatch):
    engine = Engine(tmp_path / "state")

    def fail(*_args, **_kwargs):
        raise ExecutionFailure("synthetic failure")

    monkeypatch.setattr(BuiltinRunner, "run", fail)
    run = engine.run(create_demo(engine), "failed")
    assert run["state"] == "failed"
    path = export_bundle(engine, run["run_id"], tmp_path / "failed.zip")
    assert replay_bundle(path)["scores"] == "not_tested"

    entries = read(path)
    manifest = json.loads(entries["manifest.json"])
    old = run["result_hash"]
    result = json.loads(entries.pop(f"artifacts/{old}"))
    result["assessment"] = {"verdict": "supported", "accuracy": 1.0}
    raw = canonical_bytes(result)
    new = hashlib.sha256(raw).hexdigest()
    entries[f"artifacts/{new}"] = raw
    manifest["artifacts"] = [new if ref == old else ref for ref in manifest["artifacts"]]
    manifest["record"]["run"]["result_hash"] = new
    manifest["record"]["result"] = result
    manifest["record"]["attempt_diagnostics"] = []
    entries["manifest.json"] = canonical_bytes(manifest)
    with pytest.raises(ValueError, match="score"):
        replay_bundle(write(tmp_path / "claimed.zip", entries))


def test_intact_archives_still_replay(archives):
    for replay, path in archives.values():
        with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as archive:
            assert archive.testzip() is None
        assert replay(path)["scores"] == "recomputed"
