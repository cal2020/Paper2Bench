"""An export that fails half way leaves nothing behind and can simply be repeated."""

from __future__ import annotations

import zipfile

import pytest

from paper2bench.repro.bundles import export_bundle, replay_bundle
from paper2bench.repro.demo import create_demo
from paper2bench.repro.engine import Engine


@pytest.mark.parametrize("error", [OSError("No space left on device"), KeyboardInterrupt()])
def test_failed_export_leaves_no_partial_archive(tmp_path, monkeypatch, error):
    engine = Engine(tmp_path / "state")
    run = engine.run(create_demo(engine), "export")
    destination = tmp_path / "out" / "run.zip"
    write, written = zipfile.ZipFile.writestr, []

    def interrupted(self, name, data, **kwargs):
        written.append(name)
        if len(written) == 3:
            raise error
        return write(self, name, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "writestr", interrupted)
        with pytest.raises(type(error)):
            export_bundle(engine, run["run_id"], destination)
    assert not destination.exists()
    export_bundle(engine, run["run_id"], destination)
    assert replay_bundle(destination)["scores"] == "recomputed"


def test_refused_overwrite_keeps_the_existing_file(tmp_path):
    engine = Engine(tmp_path / "state")
    run = engine.run(create_demo(engine), "export")
    destination = tmp_path / "notes.zip"
    destination.write_bytes(b"something the user already had")
    with pytest.raises(FileExistsError):
        export_bundle(engine, run["run_id"], destination)
    assert destination.read_bytes() == b"something the user already had"
