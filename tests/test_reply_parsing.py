"""A model reply that is not valid text is a typed evaluation error."""
import pytest

from paper2bench.evaluation import EvaluationError, parse_json_object


@pytest.mark.parametrize("reply", ['{"answer": "\ud83d"}', "\udc00", '```json\n{"a": "\ud800"}\n```'])
def test_half_of_a_character_pair_is_refused_like_any_malformed_reply(reply):
    # A reply cut inside an emoji can end this way; it must not escape as another exception.
    with pytest.raises(EvaluationError, match="not bounded text"):
        parse_json_object(reply)


def test_whole_characters_outside_the_basic_plane_are_kept():
    assert parse_json_object('{"answer": "\U0001f3a3"}') == {"answer": "\U0001f3a3"}
