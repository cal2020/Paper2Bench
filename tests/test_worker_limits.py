"""Values handed to Docker and the GPU lease. No Docker engine or GPU is used."""
import subprocess
import sys
from fractions import Fraction

import pytest

from paper2bench.executors import DockerExecutor, ExecutionRequest, ExecutionUnavailable
from paper2bench.executors.gpu import GPUDeviceLease

GPU = "GPU-99999999-2222-3333-4444-555555555555"


@pytest.mark.parametrize("cpus", [1, 1.5, 0.29, 1 / 3, 0.1 + 0.2, 2 / 3, 1e-12])
def test_cpu_share_has_the_precision_that_docker_accepts(tmp_path, cpus):
    """Docker refuses a value with more than nine decimals, and reads zero as "no limit"."""
    command = DockerExecutor()._create_command("job", ExecutionRequest("pass", tmp_path, cpus=cpus), "sha256:" + "a" * 64)
    given = Fraction(command[command.index("--cpus") + 1])
    assert given > 0
    if cpus > 1e-9:
        assert (given * 10**9).denominator == 1
        assert abs(given - Fraction(cpus)) < Fraction(1, 10**9)


def test_gpu_lease_is_shared_by_controllers_with_different_temporary_folders(tmp_path):
    """Batch systems give every job its own TMPDIR on the same machine."""
    script = ("import sys\nfrom paper2bench.executors.gpu import GPUDeviceLease\n"
              "with GPUDeviceLease([sys.argv[1]]):\n    print('held', flush=True)\n    sys.stdin.read()\n")
    holder = subprocess.Popen([sys.executable, "-c", script, GPU], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env={"TMPDIR": str(tmp_path), "PATH": "/usr/bin:/bin", "PYTHONPATH": ":".join(sys.path)})
    try:
        assert holder.stdout.readline() == b"held\n"
        with pytest.raises(ExecutionUnavailable, match="leased"):
            with GPUDeviceLease([GPU]):
                pass
    finally:
        holder.communicate(timeout=20)
    with GPUDeviceLease([GPU]):
        pass
