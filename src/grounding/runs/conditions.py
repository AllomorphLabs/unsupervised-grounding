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
    # The second calibration and rehearsal worlds (decision 61): check the frozen exact method once
    # each, used for nothing else; a grid pair keeps its drawn corpus under "-drawn"
    # (grounding.runs.pair).
    "calibration-b-grid": False,
    "calibration-b-grid-drawn": False,
    "rehearsal-b-grid": False,
    "rehearsal-b-grid-drawn": False,
    "rehearsal-b-state": False,
    # THE MAIN CONDITIONS (pre-registration §2.4; configs/conditions/): locked until registration.
    "cipher": True,  # language only (grounding.align.cipher; configs/conditions/cipher.yaml)
    "exact-symmetries": True,
    "flow-1": True,
    "flow-1-drawn": True,
    "flow-2": True,
    "flow-2-drawn": True,
    "flow-3": True,
    "flow-3-drawn": True,
    "grammar-only": True,
    "grammar-only-drawn": True,
    "intervention-1": True,
    "intervention-1-drawn": True,
    "intervention-2": True,
    "intervention-2-drawn": True,
    "intervention-3": True,
    "intervention-3-drawn": True,
    "ladder-1": True,
    "ladder-1-drawn": True,
    "ladder-2": True,
    "ladder-2-drawn": True,
    "ladder-3": True,
    "ladder-3-drawn": True,
    "ladder-4": True,
    "ladder-4-drawn": True,
    "noise-floor": True,
    "noise-floor-drawn": True,
    "objects-1": True,
    "objects-1-drawn": True,
    "objects-2": True,
    "objects-2-drawn": True,
    "objects-3": True,
    "objects-3-drawn": True,
    "overlap-1": True,
    "overlap-1-drawn": True,
    "overlap-2": True,
    "overlap-2-drawn": True,
    "overlap-3": True,
    "overlap-3-drawn": True,
    "overlap-4": True,
    "overlap-4-drawn": True,
    "richness-richer": True,
    "richness-richer-drawn": True,
    "richness-smaller": True,
    "richness-smaller-drawn": True,
    "scrambled": True,
    "scrambled-drawn": True,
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
