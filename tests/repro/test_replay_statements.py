"""An archive that was edited and hashed again may not claim more than its evidence. All data is synthetic."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from paper2bench.repro.bundles import export_bundle, replay_bundle
from paper2bench.repro.demo import create_demo
from paper2bench.repro.engine import Engine
from paper2bench.repro.models import canonical_bytes
from paper2bench.repro.runtime import BuiltinRunner, ExecutionFailure
from paper2bench.repro.studies import StudySpec, freeze_study, run_study
from paper2bench.repro.study_bundles import export_study, replay_study


def rewrite(source, target, change):
    """Apply ``change`` to the stored result and make every hash match again."""
    with zipfile.ZipFile(source) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries["manifest.json"])
    study = "study_result_hash" in manifest
    old = manifest["study_result_hash"] if study else manifest["record"]["run"]["result_hash"]
    result = json.loads(entries.pop(f"artifacts/{old}"))
    change(result)
    raw = canonical_bytes(result)
    new = hashlib.sha256(raw).hexdigest()
    entries[f"artifacts/{new}"] = raw
    manifest["artifacts"] = sorted(new if ref == old else ref for ref in manifest["artifacts"])
    if study:
        manifest["study_result_hash"] = new
    else:
        manifest["record"]["run"]["result_hash"] = new
        manifest["record"]["result"] = result
        for item in manifest["record"]["attempt_diagnostics"]:
            if item["artifact_sha256"] == old:
                item.update(artifact_sha256=new, details=result)
    entries["manifest.json"] = canonical_bytes(manifest)
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return target


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay-statements")
    engine = Engine(root / "state")
    spec_hash = create_demo(engine)
    run = engine.run(spec_hash, "completed")
    study = StudySpec(
        candidate_spec_hash=spec_hash, baseline_spec_hash=spec_hash, seeds=(1, 2), bootstrap_samples=200
    )
    result = run_study(engine, freeze_study(engine, study), "study")
    with pytest.MonkeyPatch.context() as patch:

        def fail(*_args, **_kwargs):
            raise ExecutionFailure("synthetic failure")

        patch.setattr(BuiltinRunner, "run", fail)
        failed = engine.run(spec_hash, "failed")
    return {
        "run": (replay_bundle, export_bundle(engine, run["run_id"], root / "run.zip")),
        "failed": (replay_bundle, export_bundle(engine, failed["run_id"], root / "failed.zip")),
        "study": (replay_study, export_study(engine, result["result_hash"], root / "study.zip")),
    }


@pytest.mark.parametrize("kind", ["run", "failed", "study"])
def test_rehashed_archive_without_a_change_still_verifies(archives, tmp_path, kind):
    replay, path = archives[kind]
    assert replay(rewrite(path, tmp_path / "same.zip", lambda result: None))["integrity"] == "verified"


@pytest.mark.parametrize("kind", ["run", "failed", "study"])
def test_added_claim_is_refused(archives, tmp_path, kind):
    replay, path = archives[kind]
    claimed = rewrite(path, tmp_path / "x.zip", lambda result: result.update(paper_reproduced=True))
    with pytest.raises(ValueError, match="cannot check: paper_reproduced"):
        replay(claimed)


@pytest.mark.parametrize("kind", ["run", "study"])
@pytest.mark.parametrize("change", [lambda texts: [], lambda texts: texts[1:], lambda texts: None])
def test_dropped_limitations_are_refused(archives, tmp_path, kind, change):
    replay, path = archives[kind]

    def edit(result):
        result["limitations"] = change(result["limitations"])

    with pytest.raises(ValueError, match="limitations"):
        replay(rewrite(path, tmp_path / "x.zip", edit))


@pytest.mark.parametrize("field, value", [("assumptions", []), ("authoring_receipt_sha256", "a" * 64)])
def test_changed_assumptions_or_receipt_are_refused(archives, tmp_path, field, value):
    replay, path = archives["run"]
    edited = rewrite(path, tmp_path / "x.zip", lambda result: result.update({field: value}))
    with pytest.raises(ValueError):
        replay(edited)


def test_archive_of_an_earlier_release_still_verifies():
    fixture = Path(__file__).parent / "fixtures" / "classification-v1.zip"
    assert replay_bundle(fixture)["scores"] == "recomputed"
