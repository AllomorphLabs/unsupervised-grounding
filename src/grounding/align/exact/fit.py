"""One EM round of the exact engine, in the prototype's order (``em_once`` in
``scripts/diagnostics/joint_exact.py``, with ``recent=1 tables=1 tables_from=words``):

1. Each fit batch decoded with the summary model (posterior sums for the summary M-step), then
decoded
   with the words alone, drawing exact sampled histories (split learning: the words' own evidence
   can't be overruled when the tables learn).
2. The word tables (and, with ``tables_mix``, the mixture and focus shares) updated from those
histories.
3. The interventional inverse prior and the background rules applied.
4. Per-direction summary weights from the residuals' lag-1 correlation (optional).
5. The summary model refitted to the posterior sums (with the cavity step).
"""

from __future__ import annotations

import dataclasses

import torch

from grounding.align.exact.estep import apply_counts, exact_counts
from grounding.align.exact.tying import content_background, shared_background


class ExactFit:
    def __init__(
        self,
        D,
        m,
        fit,
        decoder,
        summary,
        fitb,
        inverse=None,
        tables_mix=True,
        bg_shared=True,
        bg_content=True,
        kappa_dir=False,
        cavity=True,
        inv_beta=1.0,
        inv_strength=True,
        event=False,
        sample_seed=0,
        log=print,
    ):
        # The update reads each sentence as the decoder does (its E-step): a sentence staying after
        # a change still reads the change (recent_change), and a step to an identical frame is a
        # move (update_wait_moves; the prototype's wait_fix=1). The package had left the second at
        # its default, so its updates disagreed with its own decoder on those steps.
        if not (D.cfg.recent_change and D.cfg.update_wait_moves):
            D.cfg = dataclasses.replace(D.cfg, recent_change=True, update_wait_moves=True)
        self.D, self.m, self.f, self.dec, self.sf, self.fitb = D, m, fit, decoder, summary, fitb
        self.inverse, self.tables_mix, self.kappa_dir, self.cavity = (
            inverse,
            tables_mix,
            kappa_dir,
            cavity,
        )
        self.bg_shared, self.bg_content = bg_shared, bg_content
        self.inv_beta, self.inv_strength, self.log = inv_beta, inv_strength, log
        # (event summary) the joint pass also samples histories, and each sentence ARRIVING by a
        # change gives the summary's residual from its state: the event effects' sums
        self.event = event
        # every sampler generator offset by this x 1,000,000: the same fit with other random draws,
        # to measure how much a fit varies with its random numbers alone (0: unchanged)
        self.seed_off = 1_000_000 * int(sample_seed)
        self.rep_t = torch.tensor(decoder.G.rep_frames, dtype=torch.uint8, device=decoder.dev)

    def backgrounds(self):
        if self.bg_shared:
            shared_background(self.f)
        if self.bg_content:
            content_background(self.f, self.m, self.D.V)

    def priors(self):
        """What a fit applies after every change of its tables: the inverse prior, then the
        backgrounds."""
        if self.inverse is not None:
            self.inverse.apply(
                self.f,
                self.D.U,
                beta=self.inv_beta,
                strength_on=self.inv_strength,
                tau=self.D.cfg.inverse_tau,
                graph=self.D.cfg.inverse_graph,
                compat=self.D.cfg.inverse_compat,
                support=self.D.cfg.inverse_support,
            )
        self.backgrounds()

    def round(self, g0, it: int):
        """One EM round from summary model ``g0`` (None: words only); returns the new
        summary model."""
        D, f, dec, dev = self.D, self.f, self.dec, self.dec.dev
        cfg = D.cfg
        K = dec.K
        stats = (torch.zeros(K, device=dev), torch.zeros(K, self.sf.dz, device=dev))
        paths = []
        U = D.U
        evacc = None
        if self.event:
            evacc = (
                torch.zeros(2 * U, 2 * U, device=dev),
                torch.zeros(2 * U, self.sf.dz, device=dev),
            )
        if self.kappa_dir and g0 is not None:
            Tmax = max(bt.real.shape[0] for bt in self.fitb)
            dec.resid = {
                "mean": self.sf.Phi @ g0.Wb,
                "pred": torch.zeros(Tmax, dec.chunk, self.sf.dz, device=dev),
                "num_d": torch.zeros(self.sf.dz, device=dev),
                "den_d": torch.zeros(self.sf.dz, device=dev),
            }
        M_ev = None
        for bi, bt in enumerate(self.fitb):
            Tm_, Be_ = bt.real.shape
            n_s = cfg.update_paths
            smp = {
                "n": n_s,
                "node": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                "moved": torch.zeros(Be_, n_s, Tm_, dtype=torch.bool, device=dev),
                "gen": torch.Generator(device=dev).manual_seed(
                    7000 + 100 * it + bi + self.seed_off
                ),
            }
            exact = getattr(dec, "estep", "sampled") == "exact"
            if g0 is None:  # the words-only stage: one pass gives the samples
                if not exact:
                    dec.set_summary(None)
                    dec.decode(bt, None, samples=smp, preds=False)
            else:
                # split learning: posterior sums under the summary model,
                # samples from the words alone
                dec.set_summary(g0, self.sf.Phi)
                if self.event and exact:
                    # (exact EM) the event effects' sums from the joint posterior's arrivals
                    if M_ev is None:
                        M_ev = self.sf.Phi @ g0.Wb
                    dec.decode(bt, stats, preds=False, event_acc=(evacc[0], evacc[1], M_ev))
                elif self.event:
                    smp_ev = {
                        "n": n_s,
                        "node": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                        "moved": torch.zeros(Be_, n_s, Tm_, dtype=torch.bool, device=dev),
                        "kind": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                        "idx": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                        "gen": torch.Generator(device=dev).manual_seed(
                            5000 + 100 * it + bi + self.seed_off
                        ),
                    }
                    dec.decode(bt, stats, samples=smp_ev, preds=False)
                    mv_ = smp_ev["moved"] & (smp_ev["kind"] == 1)  # Be x n x Tm
                    b_i, _, t_i = torch.nonzero(mv_, as_tuple=True)
                    e_i = smp_ev["idx"][mv_]
                    r_ = (
                        bt.z[t_i, b_i] - self.sf.Phi[dec.G.dst[e_i]] @ g0.Wb
                    )  # from the state's mean
                    X_ = torch.zeros(len(e_i), 2 * U + 1, device=dev).scatter_(
                        1, dec.event_flips()[e_i], 1.0
                    )[:, : 2 * U]
                    evacc[0].add_(X_.T @ X_ / n_s)
                    evacc[1].add_(X_.T @ r_ / n_s)
                else:
                    dec.decode(bt, stats, preds=False)
                if not exact:
                    dec.set_summary(None)
                    dec.decode(bt, None, samples=smp, preds=False)
            if exact:
                continue
            Np = cfg.particles
            nodes = smp["node"]
            Be_, n_s, Tm_ = nodes.shape
            full = nodes[:, torch.arange(Np, device=dev) % n_s]
            mvf = smp["moved"][:, torch.arange(Np, device=dev) % n_s]
            traj = self.rep_t[full.reshape(-1, Tm_)]
            paths.append((bt, traj, mvf.reshape(-1, Tm_)))
        if getattr(dec, "estep", "sampled") == "exact":
            # (exact EM) the tables from the words-only posterior's expected sums, no samples
            dec.set_summary(None)
            acc = exact_counts(dec, self.fitb)
            dec.set_summary(g0, self.sf.Phi)
            apply_counts(f, acc, 0 if self.tables_mix else 10_000)
        else:
            dec.set_summary(g0, self.sf.Phi)
            f.update(paths, 0 if self.tables_mix else 10_000)
        del paths
        self.priors()
        if dec.resid is not None:
            rho_d = dec.resid["num_d"] / dec.resid["den_d"].clamp(min=1e-12)
            dec.kappa_vec = ((1 - rho_d) / (1 + rho_d)).clamp(min=0.02, max=1.0)
            dec.resid = None
        if g0 is None:
            return None
        g = self.sf.mstep(stats, g0, dec, D.units.units, cavity=self.cavity, log=self.log)
        if evacc is not None and float(evacc[0].trace()) > 0:
            dec.VB = torch.linalg.solve(evacc[0] + 1e-2 * torch.eye(2 * U, device=dev), evacc[1])
            self.log(
                f"  event effects: |E| median {float(dec.VB.norm(dim=1).median()):.3f}, max "
                f"{float(dec.VB.norm(dim=1).max()):.3f} over {2 * U} on/off features "
                f"({float(evacc[0].trace()):.0f} arrivals)"
            )
        return g
