"""Shared word tables and backgrounds for the exact engine.

Kind tying: the word tables of things of the same STRUCTURAL kind (the same set of unit kinds, the
same number of carrying partners and of appearance channels, read from the frame stream's units
alone, with no test of the dynamics) are tied, their appearance channels paired by the language's
own
words-only likelihood. Symmetries in the proposal are broken through the dynamics, which leave kinds
unchanged, so the method is the same whether a symmetry holds or not. Each decision starts from the
matching's own ties, and a pairing the language can't tell apart from another is left untied (no
default to the renderer's channel order).

The operations follow the prototype (``kind_perms``, ``orbit_tie``, ``kind_tie``,
``shared_background``, ``content_background`` in ``scripts/diagnostics/joint_exact.py``).
"""

from __future__ import annotations

import itertools

import numpy as np
import torch


def kind_perms(units, U: int, dev) -> dict:
    """Relabellings swapping two things of the same structural kind: {(a, b): [(appearance map, unit
    permutation), ...]}."""
    index = {u: j for j, u in enumerate(units)}
    partners, kinds_, looks = {}, {}, {}
    for j, u in enumerate(units):
        if u[0] == "with":
            partners.setdefault(u[1], set()).add(u[2])
            partners.setdefault(u[2], set()).add(u[1])
        if u[0] in ("at", "looks", "gone"):
            kinds_.setdefault(u[1], set()).add(u[0])
        if u[0] == "looks":
            looks.setdefault(u[1], []).append(j)
    things_ = sorted(kinds_)
    sig = {
        k: (tuple(sorted(kinds_[k])), len(partners.get(k, ())), len(looks.get(k, ())))
        for k in things_
    }
    out = {}
    for a_, b_ in itertools.combinations(things_, 2):
        if sig[a_] != sig[b_]:
            continue
        la, lb = looks.get(a_, []), looks.get(b_, [])
        for lmap in itertools.permutations(range(len(lb))):
            sw = {a_: b_, b_: a_}
            perm = list(range(U))
            for j, u in enumerate(units):
                if u[0] == "looks" and u[1] in sw:
                    i_ = (la if u[1] == a_ else lb).index(j)
                    tgt = lb if u[1] == a_ else la
                    inv = list(lmap) if u[1] == a_ else [lmap.index(x) for x in range(len(lmap))]
                    perm[j] = tgt[inv[i_]]
                elif u[0] in ("at", "gone"):
                    perm[j] = index.get((u[0], sw.get(u[1], u[1]), *u[2:]), j)
                elif u[0] == "with":
                    x, y = sw.get(u[1], u[1]), sw.get(u[2], u[2])
                    perm[j] = index.get(("with", x, y), index.get(("with", y, x), j))
            out.setdefault((a_, b_), []).append((lmap, torch.tensor(perm, device=dev)))
    return out


def orbit_tie(fit, perms, U: int):
    """Merge the table kinds of facts that are images of each other under ``perms`` (state, on and
    off features of each unit; role classes keep each fact's own words), then re-project."""
    g_, K_, size_, G_, n_cls_ = fit.tying_
    ids = g_.tolist()
    parent = {x: x for x in set(ids)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for perm in perms:
        for typ in range(3):
            for a_, b_ in zip(range(U), perm.tolist(), strict=True):
                ra, rb = find(ids[a_ + typ * U]), find(ids[b_ + typ * U])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    g_ = torch.tensor([find(x) for x in ids], device=g_.device, dtype=g_.dtype)
    fit.tying_ = (g_, K_, size_, G_, n_cls_)
    fit.project()


def shared_background(fit):
    """One background distribution for every sentence position (counts pooled over positions)."""
    p0 = fit.t.p0.mean(0, keepdim=True).expand_as(fit.t.p0).clone()
    fit.t.p0 = p0 / p0.sum(-1, keepdim=True).clamp(min=1e-30)


def content_background(fit, m, V: int):
    """Names and place words are never background (their background probability set to zero)."""
    named = [w for w in list(m.things) + list(m.places) if 0 <= w < V]
    p0 = fit.t.p0.clone()
    p0[:, named] = 0.0
    fit.t.p0 = p0 / p0.sum(-1, keepdim=True).clamp(min=1e-30)


def words_ll(decoder, batches) -> float:
    """The words-only log-likelihood per sentence of ``batches`` (exact)."""
    keep = (decoder.g, decoder.MA, decoder.mq)
    decoder.g, decoder.MA, decoder.mq = None, None, None
    acc = [0.0, 0]
    try:
        for bt in batches:
            decoder.decode(bt, ll_out=acc)
    finally:
        decoder.g, decoder.MA, decoder.mq = keep
    return acc[0] / acc[1]


def kind_tie(D, m, fit, decoder, judge, tol: float = 1e-4, log=print, backgrounds=None):
    """Tie same-kind things' tables, each pairing chosen by the words-only likelihood on ``judge``;
    pairings closer than ``tol`` (nats per sentence) are left untied. ``backgrounds``: called after,
    as the fit's background rules are applied after every change of tying."""
    U = D.U
    groups = kind_perms(D.units.units, U, decoder.dev)
    base = D.tying(m)
    chosen = []
    for (a_, b_), cands in groups.items():
        if len(cands) == 1:
            chosen.append(cands[0][1])
            log(f"kind tying: things {a_}<->{b_} (one pairing)")
            continue
        scores = []
        for lmap, perm in cands:
            fit.tying_ = base
            orbit_tie(fit, chosen + [perm], U)
            scores.append(words_ll(decoder, judge))
            log(
                f"kind tying: things {a_}<->{b_}, appearance map {lmap}: "
                f"words-only log-likelihood {scores[-1]:.4f}"
            )
        order = np.argsort(scores)[::-1]
        if scores[order[0]] - scores[order[1]] < tol:
            log(f"kind tying: things {a_}<->{b_}: pairings indistinguishable; left untied")
            continue
        k = int(order[0])
        chosen.append(cands[k][1])
        log(f"kind tying: things {a_}<->{b_}: kept appearance map {cands[k][0]}")
    fit.tying_ = base
    orbit_tie(fit, chosen, U)
    if backgrounds is not None:
        backgrounds()
