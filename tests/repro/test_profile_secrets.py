"""A credential typed into the wrong profile field is refused without being repeated."""

from __future__ import annotations

import traceback

import pytest
from pydantic import ValidationError

from paper2bench.repro.engine import Engine

MARKER = "synthetic-credential-4417"


@pytest.mark.parametrize(
    "mistake",
    [
        {"api_key_env": f"sk-{MARKER}"},
        {"api_key": MARKER},
        {"base_url": f"https://user:{MARKER}@provider.invalid/v1"},
        {"base_url": f"https://provider.invalid/v1?key={MARKER}"},
    ],
)
def test_misplaced_credential_is_not_repeated_in_the_error(tmp_path, mistake):
    profile = {"name": "hosted", "base_url": "https://provider.invalid/v1", "location": "cloud"}
    with pytest.raises(ValidationError) as caught:
        Engine(tmp_path / "state").register_profile({**profile, **mistake})
    assert next(iter(mistake)) in str(caught.value)
    shown = "".join(traceback.format_exception(caught.value)) + repr(caught.value)
    assert MARKER not in shown
