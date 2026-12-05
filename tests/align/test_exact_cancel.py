"""The package's cancellation matrix is the diagnostic script's (tiny pair, CPU)."""

import subprocess
import sys
from pathlib import Path

import torch

from grounding.align.exact.cancel import cancellation_matrix
from grounding.data.load import load_lang
from grounding.models.train import load_model
from tests.align.test_decipher_grid import pair  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def test_cancel_matches_the_script(pair, tmp_path):  # noqa: F811
    out = tmp_path / "cancel.pt"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/diagnostics/cancel_matrix.py"),
            str(pair),
            "n=12",
            "n_ctx=6",
            "ctx_sent=3",
            "batch=64",
            "device=cpu",
            f"out={out}",
        ],
        check=True,
        capture_output=True,
        cwd=ROOT,
    )
    want = torch.load(out, weights_only=False)
    lm = load_model(pair / "models" / "lang-ps", "cpu").eval()
    got = cancellation_matrix(
        load_lang(pair / "data"), lm, n=12, n_ctx=6, ctx_sent=3, batch=64, dev="cpu"
    )
    assert got["cands"] == want["cands"] and got["words"] == want["words"]
    assert torch.equal(got["R"], want["R"]) and torch.equal(got["r"], want["r"])
