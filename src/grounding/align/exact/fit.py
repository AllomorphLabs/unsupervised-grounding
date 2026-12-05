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

import torch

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
        log=print,
    ):
        self.D, self.m, self.f, self.dec, self.sf, self.fitb = D, m, fit, decoder, summary, fitb
        self.inverse, self.tables_mix, self.kappa_dir, self.cavity = (
            inverse,
            tables_mix,
            kappa_dir,
            cavity,
        )
        self.bg_shared, self.bg_content = bg_shared, bg_content
        self.inv_beta, self.inv_strength, self.log = inv_beta, inv_strength, log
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
            self.inverse.apply(self.f, self.D.U, beta=self.inv_beta, strength_on=self.inv_strength)
        self.backgrounds()

    def round(self, g0, it: int):
        """One EM round from summary model ``g0`` (None: words only); returns the new
        summary model."""
        D, f, dec, dev = self.D, self.f, self.dec, self.dec.dev
        cfg = D.cfg
        K = dec.K
        stats = (torch.zeros(K, device=dev), torch.zeros(K, self.sf.dz, device=dev))
        paths = []
        if self.kappa_dir and g0 is not None:
            Tmax = max(bt.real.shape[0] for bt in self.fitb)
            dec.resid = {
                "mean": self.sf.Phi @ g0.Wb,
                "pred": torch.zeros(Tmax, dec.chunk, self.sf.dz, device=dev),
                "num_d": torch.zeros(self.sf.dz, device=dev),
                "den_d": torch.zeros(self.sf.dz, device=dev),
            }
        for bi, bt in enumerate(self.fitb):
            Tm_, Be_ = bt.real.shape
            n_s = cfg.update_paths
            smp = {
                "n": n_s,
                "node": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                "moved": torch.zeros(Be_, n_s, Tm_, dtype=torch.bool, device=dev),
                "gen": torch.Generator(device=dev).manual_seed(7000 + 100 * it + bi),
            }
            if g0 is None:  # the words-only stage: one pass gives the samples
                dec.set_summary(None)
                dec.decode(bt, None, samples=smp, preds=False)
            else:
                # split learning: posterior sums under the summary model,
                # samples from the words alone
                dec.set_summary(g0, self.sf.Phi)
                dec.decode(bt, stats, preds=False)
                dec.set_summary(None)
                dec.decode(bt, None, samples=smp, preds=False)
            Np = cfg.particles
            nodes = smp["node"]
            Be_, n_s, Tm_ = nodes.shape
            full = nodes[:, torch.arange(Np, device=dev) % n_s]
            mvf = smp["moved"][:, torch.arange(Np, device=dev) % n_s]
            traj = self.rep_t[full.reshape(-1, Tm_)]
            paths.append((bt, traj, mvf.reshape(-1, Tm_)))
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
        return self.sf.mstep(stats, g0, dec, D.units.units, cavity=self.cavity, log=self.log)
