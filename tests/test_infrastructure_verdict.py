"""A fault of the worker is not a result of the submission. The workers here are synthetic."""
import pytest

from paper2bench.executors import ExecutionResult
from paper2bench.scientific_runs import execute_scientific
from test_scientific_runs import Worker, make_task


class OneSeedFails(Worker):
    def __init__(self, exit_code, message):
        super().__init__()
        self.exit_code, self.message = exit_code, message

    def execute(self, request):
        if request.seed != 1:
            return super().execute(request)
        return ExecutionResult("execution_error", self.exit_code, "", self.message, 0.01, evidence={"cleanup_confirmed": True})


@pytest.mark.parametrize("exit_code, message, verdict", [
    (None, "Container creation failed: no space left on device", "inconclusive"),
    (0, "Links and special output files are prohibited", "fail"),  # The submission ran and broke its own output.
    (1, "Artifact export failed or exceeded limits", "fail"),
])
def test_only_a_submission_that_ran_can_fail_the_reproduction(tmp_path, exit_code, message, verdict):
    task, curator = make_task(tmp_path)
    report = execute_scientific(task, evaluation_bundle=curator, executor=OneSeedFails(exit_code, message),
                                runs_dir=tmp_path / "runs")
    assert report["pass"] is False and report["scientific_reproduction"] == verdict
    assert [seed["execution"] for seed in report["seeds"]] == ["pass", verdict, "pass"]
