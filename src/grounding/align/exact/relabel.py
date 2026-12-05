"""Moving a fit from one matching to another, for the search's refits.

A fit made under matching ``m0`` learned its predicate words (verbs, suffixes) independently of the
matching; only its name and place words depend on it. So its word counts (and background) are
permuted
from ``m0``'s name and place words to ``m1``'s and the tying reset; then the facts whose names
differ
between the matchings (their things, and location facts at places whose names differ), plus any
forced
ones (so two candidates can be compared on equal footing), are reset to ``m1``'s fresh starting
counts
and their summary effects removed (their own rows and every pairs row involving them; the bias
absorbs
the removed rows' mean contribution over the graph's states).

The operations follow the prototype (``relabel_from=`` with ``reset=1`` in
``scripts/diagnostics/joint_exact.py``).
"""

from __future__ import annotations

import torch

from grounding.align.decipher import Gauss, make_fit


def relabel(D, fit, m0, m1, views, reset: bool = True, reset_things=(), reset_places=(), log=print):
    dev = fit.t.cs.device
    U = D.U
    src_w = list(m0.things) + list(m0.places)
    tgt_w = list(m1.things) + list(m1.places)
    perm_w = torch.arange(D.V, device=dev)
    for a_w, b_w in zip(src_w, tgt_w, strict=True):
        perm_w[b_w] = a_w
    fit.t.cs = fit.t.cs[..., perm_w]
    fit.t.cc = fit.t.cc[..., perm_w]
    fit.t.p0 = fit.t.p0[..., perm_w]
    fit.tying_ = D.tying(m1)
    if reset:
        ch_things = {
            i for i, (a_w, b_w) in enumerate(zip(m0.things, m1.things, strict=True)) if a_w != b_w
        }
        ch_places = {
            i for i, (a_w, b_w) in enumerate(zip(m0.places, m1.places, strict=True)) if a_w != b_w
        }
        ch_things |= set(reset_things)
        ch_places |= set(reset_places)
        units = D.units.units
        thing_ids = sorted({u[1] for u in units if u[0] in ("at", "looks", "gone")})
        ch_ids = {thing_ids[i] for i in ch_things if i < len(thing_ids)}
        reset_u = [
            j
            for j, u in enumerate(units)
            if (u[0] in ("at", "looks", "gone") and u[1] in ch_ids)
            or (u[0] == "with" and (u[1] in ch_ids or u[2] in ch_ids))
            or (u[0] == "at" and len(u) > 2 and u[2] in ch_places)
        ]
        f0 = make_fit(D, m1)
        ru = torch.tensor(reset_u, dtype=torch.long, device=dev)
        if len(ru):
            fit.t.cs[:, ru] = f0.t.cs[:, ru]
            fit.t.cc[:, ru] = f0.t.cc[:, ru]
            fit.t.cc[:, U + ru] = f0.t.cc[:, U + ru]
            if fit.gauss is not None:
                Wr = fit.gauss.Wb.clone()
                rows = torch.zeros(Wr.shape[0], dtype=torch.bool, device=dev)
                rows[ru] = True
                if fit.gauss.pairs is not None:
                    in_r = torch.zeros(U, dtype=torch.bool, device=dev)
                    in_r[ru] = True
                    pr = fit.gauss.pairs
                    rows[U : U + pr.shape[1]] = in_r[pr[0]] | in_r[pr[1]]
                mphi = Gauss.features(views, fit.gauss.pairs).mean(0)
                Wr[-1] += mphi[rows] @ Wr[rows]
                Wr[rows] = 0.0
                fit.gauss = Gauss(Wr, fit.gauss.A, fit.gauss.pairs)
            if getattr(fit, "VB", None) is not None:
                # (event summary) the reset facts' event effects, switching on and off, start fresh
                # too: they were learned under the old names, and kept they would favour them
                VB = fit.VB.clone()
                VB[ru] = 0.0
                VB[U + ru] = 0.0
                fit.VB = VB
        del f0
        log(
            f"differential refit: reset {len(reset_u)} facts "
            f"(things {sorted(ch_things)}, places {sorted(ch_places)})"
        )
    fit.project()
