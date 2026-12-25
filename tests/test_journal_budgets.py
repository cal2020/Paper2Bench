"""Budget arithmetic in the run journal: rounding, extreme numbers and reused keys."""
import pytest

from paper2bench.journal import JournalError, RunJournal


def spend(journal, run, key, amount):
    journal.reserve(run, key, {"cost": amount})
    journal.settle(run, key, {"cost": amount})


def test_rounding_does_not_refuse_the_last_allowed_unit(tmp_path):
    journal = RunJournal(tmp_path)
    run = journal.create({}, limits={"cost": 0.3})
    spend(journal, run, "first", 0.1)
    journal.reserve(run, "last", {"cost": 0.2})  # 0.1 + 0.2 is 0.30000000000000004 in binary floats.
    with pytest.raises(JournalError, match="exhausted"):
        journal.reserve(run, "more", {"cost": 1e-6})


def test_a_retry_may_use_exactly_the_time_that_is_left(tmp_path):
    """Values from the retry arithmetic of a 45 second task on 0.7 CPUs."""
    limit, used = 45 * 2 * 0.7, 49.026919406279546 * 0.7
    journal = RunJournal(tmp_path)
    run = journal.create({}, limits={"cpu_seconds": limit})
    journal.reserve(run, "first", {"cpu_seconds": used})
    journal.reserve(run, "retry", {"cpu_seconds": min(45, (limit - used) / 0.7) * 0.7})


def test_whole_number_budgets_stay_exact(tmp_path):
    journal = RunJournal(tmp_path)
    run = journal.create({}, limits={"tokens": 10 ** 12})
    journal.reserve(run, "all", {"tokens": 10 ** 12})
    with pytest.raises(JournalError, match="exhausted"):
        journal.reserve(run, "one", {"tokens": 1})


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), -1, True, "1", None, pytest.param(10 ** 400, id="huge")])
def test_amounts_that_are_not_ordinary_numbers_are_refused(tmp_path, amount):
    journal = RunJournal(tmp_path)
    with pytest.raises(JournalError, match="finite"):
        journal.create({}, limits={"tokens": amount})
    run = journal.create({}, limits={"tokens": 5})
    with pytest.raises(JournalError, match="finite"):
        journal.reserve(run, "key", {"tokens": amount})
    assert journal.get(run)["budget"]["reserved"] == {}


def test_a_settled_key_cannot_stand_for_a_new_reservation(tmp_path):
    journal = RunJournal(tmp_path)
    run = journal.create({}, limits={"tokens": 5})
    journal.reserve(run, "call", {"tokens": 5})
    journal.settle(run, "call", {"tokens": 5})
    with pytest.raises(JournalError, match="settled"):
        journal.reserve(run, "call", {"tokens": 5})
