"""A draft reply that leaves a setting out must not read as a settled draft."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from paper2bench.repro.authoring import (
    AuthoringError,
    EvidenceValidationError,
    draft_experiment,
    validate_evidence,
)
from paper2bench.repro.models import canonical_bytes

IMAGE = "sha256:" + "a" * 64
SOURCE = "The nearest centroid method attains accuracy 1.0 on this task."
CODE = "import json, sys\nprint(json.dumps({'ids': [], 'labels': []}))\n"
FULL_CLAIM = {
    "metric": "accuracy",
    "target": 1.0,
    "tolerance": 0.05,
    "confidence": 0.9,
    "min_test_examples": 40,
}


class Artifacts:
    def __init__(self):
        self.data = {}

    def put(self, value):
        key = hashlib.sha256(value).hexdigest()
        self.data[key] = value
        return key

    def get(self, key):
        return self.data[key]

    def get_json(self, key):
        return json.loads(self.data[key])


def reply(*omitted, **changes):
    value = {
        "title": "Nearest centroid",
        "evidence": [{"start": 0, "end": len(SOURCE), "quote": SOURCE}],
        "assumptions": ["Euclidean distance is inferred"],
        "unresolved": [],
        "claim": FULL_CLAIM,
        "implementation": CODE,
        **changes,
    }
    return {key: item for key, item in value.items() if key not in omitted}


def draft(value):
    artifacts = Artifacts()
    source = artifacts.put(SOURCE.encode())
    dataset = artifacts.put(
        canonical_bytes(
            {
                "train": [{"id": "a", "x": [0.0], "y": "left"}],
                "test": [{"id": "b", "x": [1.0], "y": "left"}],
            }
        )
    )
    client = SimpleNamespace(
        generate=lambda **_kwargs: SimpleNamespace(text=json.dumps(value), finish_reason="stop")
    )
    stored = set(artifacts.data)
    try:
        return draft_experiment(source, dataset, artifacts, client, "model", True, IMAGE)
    except AuthoringError:
        assert set(artifacts.data) == stored
        raise


@pytest.mark.parametrize("field", ["unresolved", "assumptions"])
def test_reply_without_its_list_of_open_points_is_refused(field):
    # An absent list is not an empty one: freezing is only blocked by listed points.
    with pytest.raises(AuthoringError):
        draft(reply(field))


def test_explicitly_empty_lists_are_accepted():
    spec = draft(reply(assumptions=[], unresolved=[]))
    assert spec.assumptions == () and spec.unresolved == ()


def test_settings_the_reply_left_out_are_listed_as_assumptions():
    spec = draft(reply(claim={"target": 1.0, "confidence": 0.9}))
    assert spec.claim.tolerance == 0.1 and spec.claim.min_test_examples == 20
    assert spec.assumptions[0] == "Euclidean distance is inferred"
    added = spec.assumptions[1:]
    assert len(added) == 2
    assert "claim.tolerance" in added[0] and "0.1" in added[0]
    assert "claim.min_test_examples" in added[1] and "20" in added[1]


def test_fully_stated_claim_adds_no_assumption():
    spec = draft(reply())
    assert spec.claim.model_dump() == FULL_CLAIM
    assert spec.assumptions == ("Euclidean distance is inferred",)


def test_placeholder_target_without_an_open_point_blocks_freezing():
    # The prompt reserves target 0 for a paper whose reported value was not found.
    spec = draft(reply(claim={**FULL_CLAIM, "target": 0}))
    assert len(spec.unresolved) == 1 and "claim.target" in spec.unresolved[0]
    with pytest.raises(EvidenceValidationError, match="Unresolved"):
        validate_evidence(spec, SOURCE)


def test_open_points_of_the_reply_are_kept_as_written():
    spec = draft(reply(claim={**FULL_CLAIM, "target": 0}, unresolved=["No accuracy is reported"]))
    assert spec.unresolved == ("No accuracy is reported",)
    assert draft(reply(unresolved=[])).unresolved == ()
