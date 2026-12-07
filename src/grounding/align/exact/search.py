"""The exact engine end to end: one pair's shared pieces (language batches, world graph,
cancellation
matrix), a fit for one matching, the held-out score, and the matching search. No truth inside.

The search (design note, 5 December): every matching the word classes allow, ranked by count
mismatch
(the method's existing ranking); the top one is the current best, and the choices to resolve are the
single swaps that turn it into another of the top candidates. After a full fit of the current best,
each
swap is compared on equal footing with the current best: both refitted from that fit with exactly
the
swap's slots reset, scored on the held-out selection episodes. Swaps that win are kept
(non-overlapping),
and the search repeats once from the new best.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import numpy as np
import torch

from grounding.align.decipher import (
    NO_LM,
    GridMatching,
    make_batches,
    make_fit,
    sample,
    standardise,
)
from grounding.align.exact.cancel import cancellation_matrix, follows
from grounding.align.exact.decode import Decoder
from grounding.align.exact.graph import build_graph
from grounding.align.exact.inverse import InversePrior
from grounding.align.exact.relabel import relabel
from grounding.align.exact.schedule import DEFAULT, Stage, cold_start, run
from grounding.align.exact.summary import SummaryFitter
from grounding.data.load import load_obs
from grounding.models.train import load_model
from grounding.runs.record import read_record

# A swap's refits: 1 words-only round and 1 joint round (technical decision 56). On both tuning
# pairs they rejected every clearly wrong swap (8 of 8; 2 + 2 rounds missed one), 45% faster.
REFIT = (
    Stage(em=1, summary=False, kind=True),
    Stage(em=1, summary=True, kind=True, inverse=True, event=True),
)


@dataclass
class Pair:
    D: object
    G: object
    fitb: list
    score: list
    select: list
    inverse: InversePrior | None
    pairs: torch.Tensor


def prepare(
    D, tau: float = 1e-3, support_cache=None, cancel=None, cancel_args=None, log=print
) -> Pair:
    """The pieces every fit of this pair shares: batches (with the language model's summaries),
    the world
    graph and the cancellation matrix."""
    dev, cfg = D.dev, D.cfg
    data = D.pair / "data"
    eps = sample(D.lang, read_record(data).seed, cfg)
    # (the co-occurrence control) lang_model "none": no language model, so no summaries and no prior
    lm = None if cfg.lang_model == NO_LM else load_model(D.pair / "models" / cfg.lang_model, dev)
    fitb = make_batches(D.lang, eps["fit"], cfg, lm, dev)
    mu, sd = standardise(fitb)
    score = make_batches(D.lang, eps["score"], cfg, lm, dev)
    standardise(score, mu, sd)
    select = make_batches(D.lang, eps["select"], cfg, lm, dev)
    standardise(select, mu, sd)
    if cancel is None and lm is not None:
        cancel = cancellation_matrix(D.lang, lm.eval(), dev=dev, **(cancel_args or {}))
    del lm
    if cancel is not None and cfg.inverse_support and "follows" not in cancel:
        cancel = {**cancel, "follows": follows(D.lang, cancel["cands"])}
    G = build_graph(D, load_obs(data), tau=tau, support_cache=support_cache, log=log)
    return Pair(
        D,
        G,
        fitb,
        score,
        select,
        InversePrior(cancel, G, dev) if cancel is not None else None,
        torch.triu_indices(D.U, D.U, 1, device=dev),
    )


def new_fit(
    P: Pair,
    m,
    kappa: float = 0.2,
    chunk: int = 4,
    cache: bool = True,
    sampler: str = "v1",
    fused: bool = False,
    estep: str = "sampled",
):
    f = make_fit(P.D, m)
    cold_start(f)
    dec = Decoder(P.G, f, chunk=chunk, kappa=kappa, cache=cache, sampler=sampler, fused=fused)
    dec.estep = estep  # the tables' E-step: "sampled" (Monte Carlo EM) or "exact" (estep.py)
    return f, dec


def fit_matching(P: Pair, m, stages=DEFAULT, log=print, **kw):
    """A full cold fit of matching ``m``: (fit, decoder, summary model)."""
    f, dec = new_fit(P, m, **kw)
    sf = SummaryFitter(P.G, P.fitb, P.pairs)
    g = run(P.D, m, f, dec, sf, P.fitb, stages, inverse=P.inverse, log=log)
    return f, dec, g


def held_out(dec, g, batches) -> float:
    """The held-out joint log-likelihood per sentence (the plain summary weight, no
    per-direction weights)."""
    keep = dec.kappa_vec
    dec.kappa_vec = None
    dec.set_summary(g)
    acc = [0.0, 0]
    try:
        for bt in batches:
            dec.decode(bt, ll_out=acc)
    finally:
        dec.kappa_vec = keep
    return acc[0] / acc[1]


def refit(P: Pair, base, m0, m1, reset_things=(), reset_places=(), stages=REFIT, log=print, **kw):
    """``base`` (a fit of ``m0``) moved to ``m1`` with the given slots reset, refitted, and
    scored per held-out episode: (log-likelihoods, sentence counts)."""
    f, dec = new_fit(P, m1, **kw)
    f.__dict__.update(
        {k: copy.deepcopy(v) for k, v in base.__dict__.items() if k not in ("D", "focus_mask")}
    )
    relabel(
        P.D,
        f,
        m0,
        m1,
        P.G.views,
        reset=True,
        reset_things=reset_things,
        reset_places=reset_places,
        log=log,
    )
    sf = SummaryFitter(P.G, P.fitb, P.pairs)
    g = run(P.D, m1, f, dec, sf, P.fitb, stages, inverse=P.inverse, log=log)
    return held_out_episodes(dec, g, P.select)


def held_out_episodes(dec, g, batches):
    """Each held-out episode's joint log-likelihood and sentence count (as ``held_out``)."""
    keep = dec.kappa_vec
    dec.kappa_vec = None
    dec.set_summary(g)
    lls, ns = [], []
    try:
        for bt in batches:
            ll = torch.zeros(bt.real.shape[1], dtype=torch.float64, device=bt.real.device)
            dec.decode(bt, ll_eps=ll)
            lls.append(ll.cpu())
            ns.append(bt.real.sum(0).cpu())
    finally:
        dec.kappa_vec = keep
    return torch.cat(lls).numpy(), torch.cat(ns).double().numpy()


def margin_test(ll_a, ll_c, n, z: float = 3.0, boot: int = 2000, seed: int = 0):
    """Candidate ``a`` against control ``c`` on the same held-out episodes: the difference in
    log-likelihood per sentence, its standard error by a paired bootstrap over episodes, and
    whether ``a`` wins by more than ``z`` standard errors (decision 56)."""
    d = ll_a.sum() / n.sum() - ll_c.sum() / n.sum()
    idx = np.random.default_rng(seed).integers(0, len(n), size=(boot, len(n)))
    bs = (ll_a[idx].sum(1) - ll_c[idx].sum(1)) / n[idx].sum(1)
    se = float(bs.std())
    return float(d), se, bool(d > z * se)


def swap(m, i, j):
    v = list(m.things) + list(m.places)
    v[i], v[j] = v[j], v[i]
    n = len(m.things)
    return GridMatching(tuple(v[:n]), tuple(v[n:]))


def search(
    P: Pair,
    top: int = 32,
    passes: int = 2,
    margin_z: float = 3.0,
    seed: int = 0,
    log=print,
    settled_z: float | None = None,
    verify: bool = False,
    **kw,
):
    """The matching search; returns (matching, its fit, decoder, summary model, a log of
    decisions).

    ``settled_z``: a later pass does not test again a swap an earlier pass rejected by more than
    this many standard errors, if the two slots still hold the same names (the same candidate;
    only other slots' names have changed since). None: every swap is tested in every pass.

    ``verify``: a pass's swaps, each tested alone from the same reading, are applied together only
    if the combined reading's fit from scratch scores higher on the held-out episodes than the
    pass's own (the rule decision 56 uses for near-ties); otherwise the pass's winning swaps are
    tried one at a time, strongest first, and the first whose fit from scratch scores higher is
    taken; if none does, the search stops. Without it, swaps that each help alone could conflict
    when applied together, and the last pass's move was never checked (log entry 140). The fit that
    wins starts the next pass, so a check that succeeds costs nothing extra."""
    D = P.D
    ranked = sorted(D.matchings(), key=D.count_mismatch)
    best, pool = ranked[0], set(ranked[:top])
    n_th = len(best.things)
    n_slots = n_th + len(best.places)
    decisions = []
    settled = {}  # (i, j, name at i, name at j) -> rejected by this many standard errors
    # (near-ties) each matching's cold fit's held-out score; cold fits of a near-tie's winner kept
    # to start the next pass from (a cold fit is deterministic under exact EM)
    cold, reuse = {}, {}

    def cold_score(m, fit=None):
        if m not in cold:
            fm, dm, gm = fit if fit is not None else fit_matching(P, m, log=log, **kw)
            cold[m] = held_out(dm, gm, P.select)
            if fit is None:
                reuse[m] = (fm, dm, gm)
        return cold[m]

    f = dec = g = None
    for p in range(passes):
        swaps = [
            (i, j) for i, j in itertools.combinations(range(n_slots), 2) if swap(best, i, j) in pool
        ]
        f, dec, g = reuse.pop(best) if best in reuse else fit_matching(P, best, log=log, **kw)
        reuse.clear()
        if not swaps:
            break
        kept, controls = [], {}
        names = list(best.things) + list(best.places)
        for i, j in swaps:
            key = (i, j, names[i], names[j])
            if settled_z is not None and settled.get(key, 0.0) > settled_z:
                decisions.append(
                    {"pass": p + 1, "swap": (i, j), "verdict": "settled", "z": settled[key]}
                )
                log(
                    f"pass {p + 1} swap {i}<->{j}: settled (rejected earlier by "
                    f"{settled[key]:.0f} SE; both slots unchanged)"
                )
                continue
            rt = tuple(s for s in (i, j) if s < n_th)
            rp = tuple(s - n_th for s in (i, j) if s >= n_th)
            if (rt, rp) not in controls:
                controls[(rt, rp)] = refit(P, f, best, best, rt, rp, log=log, **kw)
            ll_c, n = controls[(rt, rp)]
            ll_a, _ = refit(P, f, best, swap(best, i, j), rt, rp, log=log, **kw)
            d, se, win = margin_test(ll_a, ll_c, n, z=margin_z)
            # a swap wins if it beats the control by more than margin_z standard errors and loses if
            # it trails by more; anything closer is undecided (where the world is ambiguous:
            # reported for H3) and settled by evidence below
            verdict = "keep" if win else ("undecided" if d > -margin_z * se else "reject")
            tie = None
            if verdict == "undecided":
                # a near-tie: both namings fitted from cold on equal footing, the higher held-out
                # score kept (proposal §4.3: a tie is settled by the evidence, not by numbering or
                # a coin). For an exact symmetry the swap rate stays at one half by design (the
                # streams share no episodes; names and appearances are drawn at random per pair);
                # the score difference is the exact-symmetry tie that H3 tests (decision 56)
                cand = swap(best, i, j)
                tie = cold_score(cand) - cold_score(best, (f, dec, g))
                win = tie > 0
                verdict = "undecided: swapped" if win else "undecided: kept"
            decisions.append(
                {
                    "pass": p + 1,
                    "swap": (i, j),
                    "difference": d,
                    "se": se,
                    "verdict": verdict,
                    "score": float(ll_a.sum() / n.sum()),
                    "control": float(ll_c.sum() / n.sum()),
                    "cold_tie": tie,
                }
            )
            extra = f"; cold fits {tie:+.4f}" if tie is not None else ""
            log(f"pass {p + 1} swap {i}<->{j}: {d:+.4f} (SE {se:.4f}){extra} -> {verdict}")
            if verdict == "reject" and se > 0:
                settled[key] = -d / se
            if win:
                kept.append((i, j, d / se if se > 0 else float("inf")))
        used, new, applied = set(), best, []
        for i, j, _z in kept:
            if i in used or j in used:
                continue
            used |= {i, j}
            new = swap(new, i, j)
            applied.append((i, j))
        if verify and new != best:
            base = cold_score(best, (f, dec, g))
            if cold_score(new) > base:
                log(f"pass {p + 1}: combined move checked ({cold[new] - base:+.4f})")
            else:
                log(
                    f"pass {p + 1}: combined move loses ({cold[new] - base:+.4f}); "
                    "one swap at a time"
                )
                new, applied = best, []
                for i, j, _z in sorted(kept, key=lambda k: -k[2]):
                    cand = swap(best, i, j)
                    if cold_score(cand) > base:
                        log(f"pass {p + 1}: swap {i}<->{j} alone ({cold[cand] - base:+.4f})")
                        new, applied = cand, [(i, j)]
                        break
            for k in [k for k in reuse if k != new]:
                del reuse[k]  # only the next pass's starting fit is kept (GPU memory)
            # the swaps this pass applied (what the scoring stage's replay follows)
            decisions.append({"pass": p + 1, "verify": True, "applied": [list(s) for s in applied]})
        if new == best:
            break
        best = new
    else:
        f, dec, g = reuse.pop(best) if best in reuse else fit_matching(P, best, log=log, **kw)
    return best, f, dec, g, decisions
