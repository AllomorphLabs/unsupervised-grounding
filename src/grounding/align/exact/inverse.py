"""Interventional inverse completion: a fact's ending is seeded with the sentences that UNDO its
onset in
the trained language model (the measured cancellation matrix, from inserting sentences into real
contexts; no labels), weighted by how completely they undo it. Causal attribution by intervention
instead of co-occurrence; no truth and no symmetry.

For each fact switching on whose sentence the tables give confidently (judged over the bundle of
transitions the world model says always change with it), the sentences that cancel that onset are
added
as pseudo-counts to the fact's switching-off transition and to the transitions that always accompany
it, scaled to the fact's own evidence (``beta``) and by how completely the best canceller undoes the
onset (``strength``: share left 0 -> 1, 0.5 or more -> 0).

The operations follow the prototype (``inverse_prior`` in ``scripts/diagnostics/joint_exact.py``).
With ``support`` (the method's setting) a candidate counts as an ending only if the corpus shows it
directly after the onset sentence at least once (log entry 139).
"""

from __future__ import annotations

import torch


class InversePrior:
    def __init__(self, cancel: dict, G, dev):
        """``cancel``: the cancellation matrix file's contents (candidate sentences, their
        words, R)."""
        self.cands, self.words, self.R = cancel["cands"], cancel["words"], cancel["R"].to(dev)
        # (support) how often each candidate directly follows each other one in the corpus
        self.F = cancel["follows"].to(dev) if "follows" in cancel else None
        views, src, dst, Tval = G.views, G.src, G.dst, G.Tval
        dl = views[dst] - views[src]
        ind = torch.cat([(dl > 0).float(), (dl < 0).float()], 1)  # changes x 2U (on u, off u)
        wsum = (Tval[:, None] * ind).sum(0)
        self.co = (ind * Tval[:, None]).T @ ind / wsum[:, None].clamp(min=1e-30)  # P(g | f)
        self.occ = wsum > 1e-9
        self.dev = dev

    def apply(
        self,
        fit,
        U: int,
        beta: float = 1.0,
        tau: float = 0.05,
        strength_on: bool = True,
        graph: bool = False,
        compat: bool = False,
        support: bool = False,
        units=None,
        log=None,
    ):
        dev, cands, R, co = self.dev, self.cands, self.R, self.co
        N = len(cands)
        J_ = fit.t.pc.shape[0]
        lift = torch.zeros(N, 2 * U, device=dev)
        for i, sent in enumerate(cands):
            for j, w in enumerate(list(sent)[:J_]):
                l0, l1 = float(fit.t.lam[j, 0]), float(fit.t.lam[j, 1])
                lift[i] += torch.log(l0 * fit.t.p0[j][w] + l1 * fit.t.pc[j][: 2 * U, w] + 1e-12)
        lift = torch.where(self.occ[None], lift, torch.full_like(lift, -1e9))
        post = torch.softmax(lift, 1)
        best_fact = post.argmax(1)
        added = []
        for u in range(U):
            if graph and not bool(self.occ[U + u]):
                continue  # the world graph never switches this fact off: no sentence can end it
            bundle = torch.nonzero((co[u] > 0.5) & (co[:, u] > 0.5)).flatten()
            bundle = torch.unique(torch.cat([bundle, torch.tensor([u], device=dev)]))
            inb = torch.zeros(2 * U, dtype=torch.bool, device=dev)
            inb[bundle] = True
            col = post[:, bundle].sum(1)
            s_on = int(col.argmax())
            if float(col[s_on]) < 0.5 or not bool(inb[best_fact[s_on]]):
                continue
            r = R[s_on].clone()
            r[inb[best_fact]] = float("inf")
            if support:
                # an ending counts only where the data show it directly after the onset: elsewhere
                # the model's response to the insertion is unconstrained (log entry 139)
                r[self.F[s_on] == 0] = float("inf")
                if not bool(torch.isfinite(r).any()):
                    continue
            if compat:
                # an ending must be a change the world graph allows as the fact switches off: each
                # candidate's own reading (the tables' best transition) must accompany the fact's
                # switching off, or be it (log entry 139)
                ok = co[U + u] > 0
                ok[U + u] = True
                r[~ok[best_fact]] = float("inf")
                if not bool(torch.isfinite(r).any()):
                    continue
            w = torch.softmax((1 - r).clamp(min=0, max=1) / tau, 0)
            strength = float((1 - 2 * r.min()).clamp(min=0, max=1)) if strength_on else 1.0
            targets = [U + u] + [
                int(g_) for g_ in torch.nonzero(co[U + u] > 0.5).flatten() if int(g_) != U + u
            ]
            for tgt in targets:
                scale = beta * strength * float(fit.t.cc[:, tgt].sum()) / J_
                for ci in torch.nonzero(w > 0.01).flatten().tolist():
                    for j, wd in enumerate(list(cands[ci])[:J_]):
                        fit.t.cc[j, tgt, wd] += scale * float(w[ci])
            if log is not None and units is not None:
                top = torch.argsort(-w)[:2].tolist()
                added.append(
                    f"{'/'.join(map(str, units[u]))}: onset '{self.words[s_on]}' "
                    f"(P {float(col[s_on]):.2f}) ends by "
                    + ", ".join(f"'{self.words[k]}' {float(w[k]):.2f}" for k in top)
                    + f" -> {len(targets)} transitions, strength {strength:.2f}"
                )
        fit.project()
        if log is not None:
            for a_ in added:
                log(f"inverse: {a_}")
        return added
