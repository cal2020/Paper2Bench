"""A failed criterion counts whatever its weight."""
import pytest

from paper2bench.evaluation import weighted_coverage


@pytest.mark.parametrize("weights", [(1, 1e-17), (1e17, 1), (0.1, 1e-30)])
def test_a_failed_criterion_is_never_lost_in_the_rounding_of_weights(weights):
    big, small = weights
    records = [{"id": "main", "verdict": "pass", "weight": big, "critical": True}, {"id": "side", "verdict": "fail", "weight": small}]
    assert big + small == big
    assert weighted_coverage(records)["status"] == "fail"
    assert weighted_coverage(records[:1])["status"] == "pass"
