"""One pair through the exact engine, from the raw streams: the matching search, the final fit,
and the score episodes decoded. Writes ``<pair>/align/<name>/`` in the format the decipher scorer
reads (``summary.json``, ``finalist-0.npz``, ``finalist-0.pt``), with the run record (config,
seed, commit).
No truth is read here; scoring is separate (``grounding.analysis.score.score_decipher``, behind the
pre-registration firewall).

    uv run python -m grounding.align.exact.run PAIR CONFIG [name] [--device cuda]

The search's settings come from the config's ``exact:`` section (``configs/exact-method.yaml``); a
flag overrides one of them, for diagnosis. The registered runs go through ``grounding.runs.pair``,
which gives no flags.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer
from grounding.align.exact.search import held_out_both, prepare, search
from grounding.runs.record import make_record, read_record, write_record


@dataclass(frozen=True)
class ExactSettings:
    tau: float = 1e-3  # graph pruning: changes below this share of their state's best are dropped
    kappa: float = 0.2  # the summary's weight against the words
    chunk: int = 4  # episodes decoded at once
    top: int = 32  # candidates by count mismatch whose single swaps are resolved
    passes: int = 2  # search passes
    margin_z: float = 3.0  # a swap must win by this many standard errors (decision 56)
    cancel_n: int = 100  # cancellation matrix: candidate sentences
    cancel_ctx: int = 32  # contexts
    cancel_sent: int = 12  # sentences per context
    cache: bool = True  # keep each sentence's evidence between the passes (memory for speed)
    sampler: str = "v1"  # sampled histories: v1, or v2 (incoming-change table; decision 57)
    fused: bool = False  # the forward and backward passes in fused GPU kernels (decision 57)
    estep: str = "sampled"  # the word tables' E-step: sampled histories, or "exact" (estep.py)
    # a later pass skips a swap rejected earlier by more than this many standard errors, both slots
    # unchanged (None: test every swap in every pass)
    settled_z: float | None = None
    # PyTorch's deterministic algorithms for the whole process (warnings only): without them the
    # GPU's ordinary additions vary in their last digits, and a fit can then end in a different
    # optimum depending on what ran before it in the process (log entry 138)
    torch_deterministic: bool = False
    # a pass's combined move is kept only if its fit from scratch scores higher than the pass's
    # starting reading (otherwise its swaps one at a time, strongest first); log entry 140
    verify: bool = False
    # a near-tie is settled by fits from scratch at most this many times while its two slots hold
    # the same two names; later passes don't refit it (0: no limit; log entry 143)
    tie_tests: int = 0

    @classmethod
    def from_yaml(cls, path: Path) -> ExactSettings:
        """The ``exact:`` section of a method config (``configs/exact-method.yaml``): the method's
        search settings, so none is left to these defaults or to flags. Every key must be one of
        this class's fields."""
        import yaml

        data = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("exact")
        if data is None:
            raise ValueError(f"{path} has no 'exact:' section")
        return cls(**data)


def set_deterministic(settings: ExactSettings) -> None:
    """Switch on PyTorch's deterministic algorithms if the method asks for them (warnings only, so
    an operation with no deterministic version is reported, not refused), without their NaN fill of
    new memory: a guard against reading memory never written, which no part of the method does (a
    fit with the guard on came out the same, bit for bit) and which cost about 14% of a search's
    time (log entry 138)."""
    if settings.torch_deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.utils.deterministic.fill_uninitialized_memory = False


def save_prepared(P, out: Path) -> None:
    """The pieces a later fit needs to reproduce this search's fits exactly (the scoring stage,
    ``grounding.analysis.measures``): the world graph's changes and the cancellation matrix."""
    torch.save({"src": P.G.src.cpu(), "dst": P.G.dst.cpu(), "Tval": P.G.Tval.cpu()},
               out / "support.pt")  # fmt: skip
    if P.inverse is not None:
        inv = P.inverse
        torch.save({"cands": inv.cands, "words": inv.words, "R": inv.R.cpu()}, out / "cancel.pt")


def run_exact(
    pair: Path,
    cfg: DecipherConfig,
    name: str = "exact",
    settings=ExactSettings(),
    device: str = "cuda",
    log=print,
    support_cache=None,
    cancel=None,
    keep: dict | None = None,
) -> dict:
    pair = Path(pair)
    out = pair / "align" / name
    set_deterministic(settings)
    root = read_record(pair / "data").seed
    write_record(out, make_record({"exact": asdict(settings), "decipher": asdict(cfg)}, root))
    t0 = time.time()
    D = GridDecipherer(pair, cfg, device)
    cargs = {"n": settings.cancel_n, "n_ctx": settings.cancel_ctx, "ctx_sent": settings.cancel_sent}
    P = prepare(
        D, tau=settings.tau, support_cache=support_cache, cancel=cancel, cancel_args=cargs, log=log
    )
    log(f"prepared: {P.G.K} states, {len(P.G.src)} changes ({time.time() - t0:.0f}s)")
    save_prepared(P, out)
    eps: dict = {}
    m, f, dec, g, decisions = search(
        P,
        episode_scores=eps,
        top=settings.top,
        passes=settings.passes,
        margin_z=settings.margin_z,
        settled_z=settings.settled_z,
        verify=settings.verify,
        tie_tests=settings.tie_tests,
        seed=root,
        log=log,
        kappa=settings.kappa,
        chunk=settings.chunk,
        cache=settings.cache,
        sampler=settings.sampler,
        fused=settings.fused,
        estep=settings.estep,
    )
    sel, ll, n = held_out_both(dec, g, P.select)
    np.savez_compressed(out / "select.npz", ll=ll, n=n)
    # every reading the search fitted from scratch, with its held-aside episodes' scores (the
    # scoring stage reuses them: the same deterministic fits)
    np.savez_compressed(
        out / "cold.npz",
        **{
            ",".join(map(str, k.things)) + ";" + ",".join(map(str, k.places)): v
            for k, v in eps.items()
        },
    )
    dec.set_summary(g)
    frames, positions = [], []
    for bt in P.score:
        for e, pk in enumerate(dec.decode(bt)):
            frames.append(P.G.rep_frames[np.array(pk)])
            positions.append(bt.ends[e][: len(pk)])
    np.savez_compressed(
        out / "finalist-0.npz", frames=np.concatenate(frames), positions=np.concatenate(positions)
    )
    state = {k: v for k, v in f.__dict__.items() if k not in ("D", "focus_mask")}
    state["gauss"] = g
    torch.save(state, out / "finalist-0.pt")
    summary = {
        "matching": {"things": list(m.things), "places": list(m.places)},
        "finalists": [
            {
                "finalist": 0,
                "score": sel,
                "matching": {"things": list(m.things), "places": list(m.places)},
            }
        ],
        "selected": 0,
        "decisions": [dict(d, swap=list(d["swap"])) if "swap" in d else d for d in decisions],
        "seconds": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if keep is not None:  # the prepared pieces, for the scoring stage in the same process
        keep["P"] = P
    log(f"done: matching {m.things} {m.places}, held-out {sel:.4f} ({time.time() - t0:.0f}s)")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("name", nargs="?", default="exact")
    ap.add_argument("--device", default="cuda")
    # The method's search settings come from the config's "exact:" section; a flag given here
    # overrides one of them (diagnosis only; the registered runs give none: grounding.runs.pair)
    ap.add_argument("--top", type=int, default=None)
    ap.add_argument("--sampler", default=None, choices=("v1", "v2"))
    ap.add_argument("--fused", action="store_true", default=None)
    ap.add_argument("--estep", default=None, choices=("sampled", "exact"))
    ap.add_argument("--no-cache", action="store_true", help="don't keep each sentence's evidence")
    ap.add_argument("--support", type=Path, default=None, help="the world graph's support cache")
    ap.add_argument("--cancel", type=Path, default=None, help="a saved cancellation matrix")
    ap.add_argument(
        "--settled", type=float, default=None, help="skip swaps rejected earlier by this many SE"
    )
    ap.add_argument("--passes", type=int, default=None, help="search passes (at most)")
    ap.add_argument("--verify", action="store_true", default=None, help="check each pass's move")
    ap.add_argument("--tie-tests", type=int, default=None, help="tests per near-tie (0: no limit)")
    ap.add_argument("--lang-model", default=None, help="the pair's language model (models/<name>)")
    ap.add_argument("--frame-model", default=None, help="the pair's frame model (models/<name>)")
    a = ap.parse_args(argv)
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)

    try:
        settings = ExactSettings.from_yaml(a.config)
    except ValueError:  # (an older config with no "exact:" section: the class's defaults)
        settings = ExactSettings()
    given = {"top": a.top, "sampler": a.sampler, "fused": a.fused, "estep": a.estep,
             "settled_z": a.settled, "cache": False if a.no_cache else None,
             "passes": a.passes, "verify": a.verify, "tie_tests": a.tie_tests}  # fmt: skip
    settings = replace(settings, **{k: v for k, v in given.items() if v is not None})
    cancel = torch.load(a.cancel, weights_only=False) if a.cancel else None
    cfg = DecipherConfig.from_yaml(a.config)
    if a.lang_model or a.frame_model:
        cfg = replace(
            cfg,
            lang_model=a.lang_model or cfg.lang_model,
            frame_model=a.frame_model or cfg.frame_model,
        )
    run_exact(
        a.pair, cfg, a.name, settings, a.device, log,
        support_cache=a.support, cancel=cancel,
    )  # fmt: skip


if __name__ == "__main__":
    main()
