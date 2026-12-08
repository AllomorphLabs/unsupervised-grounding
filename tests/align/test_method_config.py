"""The method's config files hold every setting it reads (technical decision 63): the search's in an
``exact:`` section, which the decipher config ignores; nothing is left to code defaults or flags.
"""

from dataclasses import asdict
from pathlib import Path

from grounding.align.decipher import DecipherConfig
from grounding.align.exact.run import ExactSettings

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FROZEN = {
    "tau": 0.001, "kappa": 0.2, "chunk": 4, "top": 32, "passes": 4, "margin_z": 3.0,
    "cancel_n": 100, "cancel_ctx": 32, "cancel_sent": 12, "cache": False, "sampler": "v2",
    "fused": True, "estep": "exact", "settled_z": 10.0, "torch_deterministic": True,
    "verify": True, "tie_tests": 2,
}  # fmt: skip


def test_the_search_settings_come_from_the_method_files():
    for name in ("exact-method.yaml", "exact-method-state.yaml"):
        assert asdict(ExactSettings.from_yaml(CONFIGS / name)) == FROZEN


def test_the_two_files_differ_only_in_the_structure_setting():
    grid = asdict(DecipherConfig.from_yaml(CONFIGS / "exact-method.yaml"))
    state = asdict(DecipherConfig.from_yaml(CONFIGS / "exact-method-state.yaml"))
    assert {k for k in grid if grid[k] != state[k]} == {"structure"}
    assert grid["update_wait_moves"] and grid["recent_change"] and grid["deterministic"]
    assert grid["inverse_support"] and grid["inverse_tau"] == 0.05
