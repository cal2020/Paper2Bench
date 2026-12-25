"""Limits handed to the Docker command line. No Docker engine is used."""
from fractions import Fraction

import pytest

from paper2bench.executors import DockerExecutor, ExecutionRequest


@pytest.mark.parametrize("cpus", [1, 1.5, 0.29, 1 / 3, 0.1 + 0.2, 2 / 3, 1e-12])
def test_cpu_share_has_the_precision_that_docker_accepts(tmp_path, cpus):
    """Docker refuses a value with more than nine decimals, and reads zero as "no limit"."""
    command = DockerExecutor()._create_command("job", ExecutionRequest("pass", tmp_path, cpus=cpus), "sha256:" + "a" * 64)
    given = Fraction(command[command.index("--cpus") + 1])
    assert given > 0
    if cpus > 1e-9:
        assert (given * 10**9).denominator == 1
        assert abs(given - Fraction(cpus)) < Fraction(1, 10**9)
