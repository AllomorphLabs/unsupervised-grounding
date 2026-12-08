import pytest

from grounding.runs import conditions
from grounding.runs.conditions import check_can_analyse


def test_pilot_can_be_analysed():
    check_can_analyse("pilot")


def test_unknown_conditions_are_refused():
    with pytest.raises(ValueError):
        check_can_analyse("never-registered")


def test_main_conditions_wait_for_the_lock(monkeypatch, tmp_path):
    monkeypatch.setitem(conditions.CONDITIONS, "main-test", True)
    lock = tmp_path / "LOCK"
    with pytest.raises(PermissionError):
        check_can_analyse("main-test", lock)
    lock.write_text("abc123\n")
    check_can_analyse("main-test", lock)


def test_the_lock_records_the_registration():
    # Pre-registration came first: the lock was written only once it was published (8 December
    # 2026), and names the registered documents' commit, the frozen code and the registration.
    fields = dict(
        line.split(" ", 1) for line in conditions.LOCK.read_text().splitlines() if " " in line
    )
    assert fields["commit"] == "12231db6ff2b6f18ef94f9a288cbd88cbc16a28b"
    assert fields["code"].startswith("prereg-v1 ")
    assert fields["registration"] == "https://osf.io/39xfh/"
    assert fields["doi"] == "10.17605/OSF.IO/39XFH"
