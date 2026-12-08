"""The summary model: the language model's summary at each sentence as a Gaussian around a linear
(or
pairs) function of the state's facts, fitted by weighted regression on exact posterior sums.

- From the words: the first summary model, fitted to the posteriors of the words alone.
- The M-step: refitted to the joint posteriors; with the cavity step, each agent's appearance
effects
  (and every pair involving them) are re-estimated from posteriors computed WITHOUT them, so a
  fact's
  summary effect can't confirm itself (the bias keeps the expected summary unchanged when they are
  removed).

The operations follow the prototype (``summary_init=words``, ``em_once``'s M-step, ``estep_stats``,
``agents_and_looks``, ``without_appearances`` in ``scripts/diagnostics/joint_exact.py``).
"""

from __future__ import annotations

import torch

from grounding.align.decipher import Gauss
from grounding.align.exact.decode import graph_features


def agents_and_looks(units):
    """Agents (things that can carry several different things, from the carrying units alone)
    and each
    thing's appearance units in channel order."""
    partners: dict[int, set] = {}
    for u in units:
        if u[0] == "with":
            partners.setdefault(u[1], set()).add(u[2])
            partners.setdefault(u[2], set()).add(u[1])
    looks: dict[int, list] = {}
    for j, u in enumerate(units):
        if u[0] == "looks":
            looks.setdefault(u[1], []).append((u[2], j))
    looks = {k: [j for _, j in sorted(v)] for k, v in looks.items()}
    agents = sorted(k for k, v in partners.items() if len(v) >= 3 and len(looks.get(k, [])) == 2)
    return agents, looks


def _regression_sums(Phi, st):
    """The weighted regression's sums X'WX and X'WY, in double precision, from the features and
    the posterior sums ``st``. (log entry 147) The features are converted to double here only, for
    the sums themselves (kept, they held 1.6 GB at the main state-vector size through the cavity
    decodes); and the allocator's cached blocks are handed back before and after, since these two
    1.6 GB temporaries fit none of the decodes' blocks (the reserve grew from 5.5 to 8.6 GB and
    spilled), nor the decodes theirs. The same numbers either way."""
    cuda = Phi.is_cuda
    if cuda:
        torch.cuda.empty_cache()
    Pd = Phi.double()
    XtX = Pd.T @ (st[0].double()[:, None] * Pd)
    XtY = Pd.T @ st[1].double()
    del Pd
    if cuda:
        torch.cuda.empty_cache()
    return XtX, XtY


class SummaryFitter:
    def __init__(self, G, fitb, pairs: torch.Tensor | None):
        self.G, self.fitb, self.pairs = G, fitb, pairs
        self.U = G.views.shape[1]
        self.Phi = graph_features(G, pairs)
        if fitb[0].z is None:  # (the co-occurrence control) no language model, so no summaries
            self.YtY, self.N, self.dz = None, 0, 0
            return
        Zf = torch.cat([bt.z[bt.real] for bt in fitb])
        self.YtY, self.N = Zf.T @ Zf, len(Zf)
        self.dz = Zf.shape[1]

    def stats(self, decoder, gm):
        """Exact posterior sums over the fit episodes under summary model ``gm`` (None:
        words only)."""
        keep = (decoder.g, decoder.MA, decoder.mq)
        decoder.set_summary(gm, self.Phi)
        st = (
            torch.zeros(self.G.K, device=self.Phi.device),
            torch.zeros(self.G.K, self.dz, device=self.Phi.device),
        )
        try:
            for bt in self.fitb:
                decoder.decode(bt, st, preds=False)
        finally:
            decoder.g, decoder.MA, decoder.mq = keep
        return st

    def _finish(self, Wb, XtX, XtY) -> Gauss:
        dev = Wb.device
        RtR = self.YtY.double() - Wb.T @ XtY - XtY.T @ Wb + Wb.T @ XtX @ Wb
        Sig = (RtR + RtR.T) / (2 * self.N) + 1e-3 * torch.eye(
            self.dz, device=dev, dtype=torch.float64
        )
        ev, evec = torch.linalg.eigh(Sig)
        Sig = evec @ torch.diag(ev.clamp(min=1e-3)) @ evec.T
        return Gauss(Wb.float(), torch.linalg.inv(torch.linalg.cholesky(Sig)).T.float(), self.pairs)

    def from_words(self, decoder) -> Gauss:
        """The first summary model, from the words' posteriors (no summary yet)."""
        st = self.stats(decoder, None)
        XtX, XtY = _regression_sums(self.Phi, st)
        Wb = torch.linalg.solve(
            XtX + 1e-2 * torch.eye(XtX.shape[0], device=XtX.device, dtype=torch.float64), XtY
        )
        return self._finish(Wb, XtX, XtY)

    def without_appearances(self, gm: Gauss, weights, agents, looks) -> Gauss:
        """``gm`` with every agent's appearance effects (and the pairs involving them) removed."""
        U, Phi = self.U, self.Phi
        rows = torch.zeros(Phi.shape[1], dtype=torch.bool, device=Phi.device)
        for a_ in agents:
            la = torch.tensor(looks[a_], device=Phi.device)
            rows[la] = True
            if self.pairs is not None:
                ina = torch.zeros(U, dtype=torch.bool, device=Phi.device)
                ina[la] = True
                rows[U : U + self.pairs.shape[1]] |= ina[self.pairs[0]] | ina[self.pairs[1]]
        mphi = (weights / weights.sum()) @ Phi
        W_c = gm.Wb.clone()
        W_c[-1] += mphi[rows] @ W_c[rows]
        W_c[rows] = 0
        return Gauss(W_c, gm.A, self.pairs)

    def mstep(self, stats, g0: Gauss, decoder, units, cavity: bool = True, log=None) -> Gauss:
        """The summary model refitted to the joint posterior sums ``stats`` (from model ``g0``)."""
        U, Phi = self.U, self.Phi
        eye = torch.eye(Phi.shape[1], device=Phi.device, dtype=torch.float64)

        def regress(st_):
            XtX_, XtY_ = _regression_sums(Phi, st_)
            return torch.linalg.solve(XtX_ + 1e-2 * eye, XtY_), XtX_, XtY_

        Wb, XtX, XtY = regress(stats)
        if cavity:
            agents, looks = agents_and_looks(units)
            if cavity == "all":  # every thing, and all its facts (place, appearance, carrying)
                things = sorted({u[1] for u in units if u[0] in ("at", "looks", "gone")})
                looks = {
                    t_: [j for j, u in enumerate(units) if u[0] != "with" and u[1] == t_]
                    + [j for j, u in enumerate(units) if u[0] == "with" and t_ in u[1:3]]
                    for t_ in things
                }
                agents = things
            mphi = ((stats[0] / stats[0].sum()) @ Phi).double()
            for a_ in agents:
                rows = torch.zeros(Phi.shape[1], dtype=torch.bool, device=Phi.device)
                la = torch.tensor(looks[a_], device=Phi.device)
                rows[la] = True
                if self.pairs is not None:
                    ina = torch.zeros(U, dtype=torch.bool, device=Phi.device)
                    ina[la] = True
                    rows[U : U + self.pairs.shape[1]] = ina[self.pairs[0]] | ina[self.pairs[1]]
                W_c = g0.Wb.double().clone()
                W_c[-1] += mphi[rows] @ W_c[rows]
                W_c[rows] = 0
                st_c = self.stats(decoder, Gauss(W_c.float(), g0.A, self.pairs))
                Wb_c, _, _ = regress(st_c)
                Wb[rows] = Wb_c[rows]
                if log is not None:
                    log(
                        f"  cavity: thing {a_}'s appearance effects re-estimated without themselves"
                    )
        return self._finish(Wb, XtX, XtY)  # XtX, XtY: the joint sums' (regress(stats) above)
