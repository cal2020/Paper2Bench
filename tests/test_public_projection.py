"""Exports keep private notes, local paths and look-alike file names away from the tested agent."""
import shutil
from pathlib import Path

import pytest
import yaml

from paper2bench.bundles import BundleError, atomic_json, digest, export_bundle, read_json, validate_task

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/tasks/linear-fit"
PRIVATE = "/Users/curator/private/answers"


def bundle(tmp_path, change=None, files=None):
    root = tmp_path / "task"
    shutil.copytree(EXAMPLE, root)
    manifest = read_json(root / "task_manifest.json")
    for name, content in (files or {}).items():
        (root / name).write_text(content)
        manifest["files"][name] = digest(content.encode())
    manifest.update(change or {})
    atomic_json(root / "task_manifest.json", manifest)
    return root


def exported_text(root, tmp_path):
    folder = export_bundle(root, tmp_path / "public").parent
    return "\n".join(path.read_text() for path in sorted(folder.rglob("*")) if path.is_file())


@pytest.mark.parametrize("name", ["task_config.yaml", "task_config.YAML", "Task.Yml", "data.yMl"])
def test_yaml_is_filtered_however_its_extension_is_written(tmp_path, name):
    content = yaml.safe_dump({"research_question": "Synthetic question", "expected_outcome": "42", "reference_implementation": PRIVATE})
    text = exported_text(bundle(tmp_path, files={name: content}), tmp_path)
    assert "Synthetic question" in text and PRIVATE not in text and "expected_outcome" not in text


@pytest.mark.parametrize("source", [PRIVATE + "/paper.pdf", [{"paper_id": "demo", "note": PRIVATE}], {"paper_id": "demo", "note": PRIVATE},
                                    {"paper_id": "demo", "url": "file://" + PRIVATE}, {"paper_id": "demo", "url": PRIVATE}])
def test_only_known_source_fields_are_public(tmp_path, source):
    root = bundle(tmp_path, change={"source": source})
    assert PRIVATE not in exported_text(root, tmp_path)
    public = read_json(tmp_path / "public/task_manifest.json")["source"]
    assert public == ({"paper_id": "demo"} if isinstance(source, dict) else {})


def test_a_public_web_address_is_kept(tmp_path):
    source = {"paper_id": "demo", "url": "https://example.org/paper.pdf"}
    export_bundle(bundle(tmp_path, change={"source": source}), tmp_path / "public")
    assert read_json(tmp_path / "public/task_manifest.json")["source"] == source


def test_file_names_that_differ_only_by_case_are_refused(tmp_path):
    # On a case-insensitive disk, as on most Macs, one of the two would replace the other.
    with pytest.raises(BundleError, match="differ only by letter case: Notes.json"):
        validate_task(bundle(tmp_path, files={"notes.json": "{}", "Notes.json": "[]"}))


@pytest.mark.parametrize("name", ["Predictions.json", "PREDICTIONS.JSON", "predictions.json"])
def test_a_public_file_can_never_be_scored_as_the_submission(tmp_path, name):
    root = bundle(tmp_path, files={name: '{"predictions": [9, 11, 21]}'})
    assert validate_task(root)["readiness"] == "ready"
    with pytest.raises(BundleError, match="new relative JSON artifact"):
        validate_task(root, require_executable=True)


def test_a_changed_file_is_named(tmp_path):
    root = bundle(tmp_path)
    (root / "input.json").write_text("{}")
    with pytest.raises(BundleError, match="file digest mismatch: input.json"):
        validate_task(root)
