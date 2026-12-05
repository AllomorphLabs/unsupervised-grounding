"""GPU memory and time of one joint EM round, phase by phase, on the package engine (Phase C:
what fills an 8 GB card at the main worlds' size, before changing anything). No truth used.

Loads a saved fit (``out=`` of the prototype or the package), the pair's cached batches and world
graph, then runs: the summary features; one fit batch decoded (forward-backward with sampled
histories); one full joint round (joint decode for the summary sums, words-only decode with samples,
the table update, the priors, the summary M-step with the cavity step). For each phase: the peak
memory allocated, what stays allocated after it, and the seconds.

    uv run python scripts/diagnostics/memory_profile.py PAIR CONFIG "things;places" STATE
        BATCH_CACHE SUPPORT_CACHE [CANCEL] [device=cuda] [kappa_dir=1] [cache=0]
"""

import sys
import time
from pathlib import Path

import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching, make_fit
from grounding.align.exact.decode import Decoder
from grounding.align.exact.fit import ExactFit
from grounding.align.exact.graph import build_graph
from grounding.align.exact.inverse import InversePrior
from grounding.align.exact.summary import SummaryFitter
from grounding.data.load import load_obs

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
pair, config, match, state, batches, support = args[:6]
cancel = args[6] if len(args) > 6 else None
dev = opt.get("device", "cuda")
gpu = dev == "cuda"
rows = []


def mb(x):
    return f"{x / 2**20:8.0f} MB"


class phase:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t = time.time()

    def __exit__(self, *exc):
        if gpu:
            torch.cuda.synchronize()
            peak, now = torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
        else:
            peak = now = reserved = 0
        rows.append((self.name, peak, now, reserved, time.time() - self.t))
        print(
            f"{self.name:42s} peak {mb(peak)}  after {mb(now)}  reserved {mb(reserved)}  "
            f"{time.time() - self.t:7.1f} s",
            flush=True,
        )


th, pl = match.split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
cfg = DecipherConfig.from_yaml(Path(config))
with phase("decipherer (units, frame model)"):
    D = GridDecipherer(Path(pair), cfg, dev)
with phase("world graph (from the support cache)"):
    G = build_graph(
        D, load_obs(Path(pair) / "data"), support_cache=Path(support), log=lambda s: None
    )
print(f"  {G.K} states, {len(G.src)} changes, {D.U} facts")
with phase("batches (fit, score, select)"):
    B = torch.load(batches, map_location=dev, weights_only=False)
    fitb = B["fitb"]
with phase("fit state and decoder"):
    s = torch.load(state, map_location=dev, weights_only=False)["fit"]
    f = make_fit(D, m)
    f.__dict__.update(s)
    dec = Decoder(G, f, chunk=int(opt.get("chunk", 4)), kappa=0.2, cache=opt.get("cache") == "1")
with phase("summary features (Phi) and sums"):
    sf = SummaryFitter(G, fitb, s["gauss"].pairs)
    dec.set_summary(s["gauss"], sf.Phi)
inv = None
if cancel:
    with phase("inverse prior (cancellation matrix)"):
        inv = InversePrior(torch.load(cancel, weights_only=False), G, dev)
bt = fitb[0]
Tm, Be = bt.real.shape
n_up = cfg.update_paths
smp = {
    "n": n_up,
    "node": torch.zeros(Be, n_up, Tm, dtype=torch.long, device=dev),
    "moved": torch.zeros(Be, cfg.update_paths, Tm, dtype=torch.bool, device=dev),
    "gen": torch.Generator(device=dev).manual_seed(1),
}
with phase(f"one fit batch: joint decode ({Be} episodes, {Tm} sentences)"):
    st = (torch.zeros(G.K, device=dev), torch.zeros(G.K, sf.dz, device=dev))
    dec.decode(bt, st)
with phase("one fit batch: words-only decode + samples"):
    dec.set_summary(None)
    dec.decode(bt, None, samples=smp)
    dec.set_summary(s["gauss"], sf.Phi)
ef = ExactFit(
    D, m, f, dec, sf, fitb, inverse=inv, kappa_dir=opt.get("kappa_dir") == "1", log=lambda s: None
)
# one joint round, step by step (the same steps as ExactFit.round)
g0 = s["gauss"]
stats = (torch.zeros(G.K, device=dev), torch.zeros(G.K, sf.dz, device=dev))
paths = []
with phase(f"round: decodes over all {len(fitb)} fit batches"):
    for bi, bt_ in enumerate(fitb):
        Tm_, Be_ = bt_.real.shape
        n_s = cfg.update_paths
        smp_ = {
            "n": n_s,
            "node": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
            "moved": torch.zeros(Be_, n_s, Tm_, dtype=torch.bool, device=dev),
            "gen": torch.Generator(device=dev).manual_seed(7000 + bi),
        }
        dec.set_summary(g0, sf.Phi)
        dec.decode(bt_, stats)
        dec.set_summary(None)
        dec.decode(bt_, None, samples=smp_)
        full = smp_["node"][:, torch.arange(cfg.particles, device=dev) % n_s]
        mvf = smp_["moved"][:, torch.arange(cfg.particles, device=dev) % n_s]
        paths.append((bt_, ef.rep_t[full.reshape(-1, Tm_)], mvf.reshape(-1, Tm_)))
with phase("round: table update from the sampled histories"):
    f.update(paths, 0)
    del paths
with phase("round: priors (inverse, backgrounds)"):
    ef.priors()
with phase("round: summary M-step with the cavity step"):
    sf.mstep(stats, g0, dec, D.units.units, cavity=True)
if gpu:
    print("\n" + torch.cuda.memory_summary(abbreviated=True))
    total = torch.cuda.get_device_properties(0).total_memory
    worst = max(rows, key=lambda r: r[1])
    print(
        f"card {mb(total)}; highest peak: '{worst[0]}' {mb(worst[1])} "
        f"({worst[1] / total:.0%} of the card)"
    )
