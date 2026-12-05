"""The condition registry, and the pre-registration firewall (technical decision 6).

Every condition is listed here. Main conditions can't be analysed until the
pre-registration is published, which ``prereg/LOCK`` records by naming the
commit it was published at. Pilot, calibration and control-tuning work is not
main and can be analysed at any time.
"""

from pathlib import Path

LOCK = Path(__file__).resolve().parents[3] / "prereg" / "LOCK"

# name -> whether it is a main condition. Add every new condition here.
CONDITIONS: dict[str, bool] = {
    "pilot": False,
    "pilot-grid": False,  # phase 3, step 1: grid video in the pilot world
    "pilot-grid-actor": False,  # the same, with the acting agent's cell marked (entry 66)
    "pilot-lured": False,  # the pilot world with the places' mirror strongly broken (entry 84)
    "pilot-grid-lured": False,  # the same world, observed as grid video
    "pilot-grid-facts": False,  # pilot-grid-lured pairs, frames redrawn from their facts (entry 99)
    # The lured world, with the observer's stream lacking the stone: tests the overlap sweep's
    # method (spare words, decision 35) on a pilot-derived world, never a main one.
    "pilot-grid-overlap": False,
    "pilot-grid-overlap-facts": False,  # its facts copy (entry 99)
    # The calibration world (decision 33): checks the frozen method once, used for nothing else.
    "calibration-grid": False,
    "calibration-grid-facts": False,  # its facts copy, which the calibration searches run on
    # The rehearsal world: main-sized, only to check the frozen method's size before registering.
    "rehearsal-grid": False,
    "rehearsal-grid-facts": False,
    "rehearsal-state": False,
    # The cipher control (decision 27) in the lured pilot world, for developing it.
    "pilot-lured-cipher": False,
}


def check_can_analyse(condition: str, lock: Path = LOCK) -> None:
    """Raise unless results of ``condition`` may be looked at now."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; register it in runs/conditions.py")
    if CONDITIONS[condition] and not lock.exists():
        raise PermissionError(
            f"{condition!r} is a main condition: its results can't be analysed until the "
            "pre-registration is published and prereg/LOCK records its commit"
        )
