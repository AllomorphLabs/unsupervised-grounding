"""Exact inference on the world-state graph: each sentence's evidence (its words under the fit's
word
tables, and its summary under the summary model), the recent-change forward-backward pass, and exact
samples of whole histories for the table update.

States are the last change (from a to b), or a start state not yet left. A sentence that stays after
a change still reads that change, so a change's evidence is the same whether arriving by it or
staying
after it. The operations follow the prototype (``decode_batch_recent`` and ``ffbs`` in
``scripts/diagnostics/joint_exact.py``, with the sparse change-fact product) one for one.
"""

from __future__ import annotations

import torch

from grounding.align.decipher import Gauss
from grounding.align.exact.graph import WorldGraph


class Decoder:
    def __init__(
        self,
        G: WorldGraph,
        fit,
        chunk: int = 4,
        kappa: float = 0.2,
        store=torch.float16,
        cache: bool = False,
    ):
        self.G, self.f = G, fit
        self.dev = G.views.device
        self.chunk, self.kappa, self.store, self.cache = chunk, kappa, store, cache
        views, src, dst = G.views, G.src, G.dst
        self.K, self.U = views.shape
        self.fs = views / views.sum(1, keepdim=True).clamp(min=1)
        on = (views[dst] - views[src]).clamp(min=0)
        off = (views[src] - views[dst]).clamp(min=0)
        none = ((on.sum(1) + off.sum(1)) == 0).float()[:, None]
        dc = torch.cat([on, off, none], 1)
        self.dc = dc / dc.sum(1, keepdim=True)
        self.self_loop = src == dst
        lonely = torch.zeros(
            self.K, dtype=torch.bool, device=self.dev
        )  # every state may stay or change
        self.qn = torch.where(lonely, 1.0, G.q)
        self.g, self.MA, self.mq = None, None, None
        self.kappa_vec = None
        self.resid = None  # (per-direction weights) residual sums, accumulated during an E-step

    def set_summary(self, g: Gauss | None, Phi: torch.Tensor | None = None):
        """The summary model the evidence uses (None: words only)."""
        self.g = g
        if g is None:
            self.MA = self.mq = None
            return
        if Phi is None:
            Phi = Gauss.features(self.G.views, g.pairs)
        self.MA = Phi @ g.Wb @ g.A
        self.mq = 0.5 * (self.MA * self.MA).sum(1)

    @torch.no_grad()
    def word_vectors(self, tok):
        """Per sentence: the word probability given each focus feature, staying and changing."""
        f = self.f
        n = tok.shape[0]
        actw = torch.full((n,), f.D.V, dtype=torch.long, device=self.dev)
        out = []
        for moved in (False, True):
            mv = torch.full((n,), moved, dtype=torch.bool, device=self.dev)
            a_, b_, c_, scale, ok_ = f._per_feature(tok, actw, mv)
            P = (a_[:, None] + b_ + c_[:, None]) * scale[:, None]  # n x F x J
            P = torch.where(ok_[:, None], P, torch.ones_like(P))
            out.append(P.prod(-1))
        return out  # (stay n x F, change n x F)

    @torch.no_grad()
    def decode(self, bt, stats=None, ll_out=None, samples=None, ll_eps=None):
        """Posterior decode of batch ``bt``: the most probable state at each sentence;
        optionally the posterior sums for the summary model (``stats``), the log-likelihood
        (``ll_out``: forward only), the log-likelihood per episode (``ll_eps``, a tensor added to
        in place: forward only) and exact sampled histories (``samples``)."""
        fwd_only = ll_out is not None or ll_eps is not None
        G, U, K, dev = self.G, self.U, self.K, self.dev
        src, dst, Tval, q = G.src, G.dst, G.Tval, G.q
        fs, dc, qn = self.fs, self.dc, self.qn
        s0, s1 = (self.f.sig / self.f.sig.sum()).tolist()
        g, MA, mq, kappa, KV = self.g, self.MA, self.mq, self.kappa, self.kappa_vec
        Tm, Be = bt.real.shape
        preds = [[] for _ in range(Be)]
        TW_ = ((1 - q) * Tval)[:, None]
        QN_ = qn[:, None]
        QD_ = qn[dst][:, None]
        for e0 in range(0, Be, self.chunk):
            sl = slice(e0, min(Be, e0 + self.chunk))
            real = bt.real[:, sl]
            B = real.shape[1]

            def emissions(t):  # (used only within this chunk's iteration)
                Pst, Pmv = self.word_vectors(bt.tok[t, sl])  # noqa: B023
                Est = fs @ Pst[:, :U].T  # K x B
                Emv = s0 * (fs @ Pmv[:, :U].T)[dst] + s1 * (dc @ Pmv[:, U:].T)
                Esty = torch.where(self.self_loop[:, None], Est[src], Emv)  # staying after a change
                if MA is not None:
                    ZA = bt.z[t, sl] @ g.A  # noqa: B023
                    if KV is not None:  # each whitened direction weighed by its own
                        lz = (ZA * KV) @ MA.T - 0.5 * (MA * MA * KV).sum(1)[None]
                    else:
                        lz = kappa * (
                            ZA @ MA.T - mq[None] - 0.5 * (ZA * ZA).sum(1, keepdim=True) + g.norm
                        )
                    S = lz.T
                else:
                    S = torch.zeros(K, B, device=dev)  # noqa: B023
                return Est, Emv, Esty, S

            an, ae = None, None
            stored = []
            ecache = {} if self.cache else None
            for t in range(Tm):
                Est, Emv, Esty, S = emissions(t)
                if ecache is not None and not fwd_only:
                    ecache[t] = (Est, Emv, Esty, S)
                if an is None:
                    pn, pe = G.pi0[:, None] * Est, torch.zeros(len(src), B, device=dev)
                else:
                    mass = an + torch.zeros_like(an).index_add_(0, dst, ae)
                    pn = QN_ * an * Est
                    pe = QD_ * ae * Esty + TW_ * mass[src] * Emv
                ln = torch.log(pn.clamp(min=1e-38)) + S
                le = torch.log(pe.clamp(min=1e-38)) + S[dst]
                mx = torch.maximum(ln.max(0, keepdim=True).values, le.max(0, keepdim=True).values)
                nn_, ne_ = torch.exp(ln - mx), torch.exp(le - mx)
                z_ = nn_.sum(0, keepdim=True) + ne_.sum(0, keepdim=True)
                if ll_out is not None:
                    ll_out[0] += float(((torch.log(z_) + mx)[0] * real[t]).sum())
                    ll_out[1] += int(real[t].sum())
                if ll_eps is not None:
                    ll_eps[e0 : e0 + B] += ((torch.log(z_) + mx)[0] * real[t]).to(ll_eps.dtype)
                nn_, ne_ = nn_ / z_, ne_ / z_
                if an is not None:
                    keep = real[t][None]
                    nn_, ne_ = torch.where(keep, nn_, an), torch.where(keep, ne_, ae)
                an, ae = nn_, ne_
                if not fwd_only:
                    stored.append((an, ae.to(self.store)))
            if fwd_only:
                continue
            bn = torch.ones(K, B, device=dev)
            be = torch.ones(len(src), B, device=dev)
            post = [None] * Tm
            for t in range(Tm - 1, -1, -1):
                if t < Tm - 1:
                    Est, Emv, Esty, S = ecache[t + 1] if ecache is not None else emissions(t + 1)
                    lbn = torch.log(bn.clamp(min=1e-38)) + S
                    lbe = torch.log(be.clamp(min=1e-38)) + S[dst]
                    mx = torch.maximum(
                        lbn.max(0, keepdim=True).values, lbe.max(0, keepdim=True).values
                    )
                    xn, xe = torch.exp(lbn - mx), torch.exp(lbe - mx)
                    m_ = torch.zeros(K, B, device=dev).index_add_(0, src, TW_ * Emv * xe)
                    nb_n = QN_ * Est * xn + m_
                    nb_e = QD_ * Esty * xe + m_[dst]
                    z_ = nb_n.sum(0, keepdim=True) + nb_e.sum(0, keepdim=True)
                    nb_n, nb_e = nb_n / z_.clamp(min=1e-38), nb_e / z_.clamp(min=1e-38)
                    keep = real[t + 1][None]
                    bn = torch.where(keep, nb_n, torch.ones_like(nb_n))
                    be = torch.where(keep, nb_e, torch.ones_like(nb_e))
                an_t, ae_t = stored[t]
                gam = an_t * bn + torch.zeros(K, B, device=dev).index_add_(
                    0, dst, ae_t.float() * be
                )
                post[t] = gam.argmax(0)
                if stats is not None:
                    w_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38) * real[t][None]
                    stats[0].add_(w_.sum(1))
                    stats[1].add_(w_ @ bt.z[t, sl])
                if self.resid is not None and g is not None:
                    pn_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38)
                    self.resid["pred"][t] = pn_.T @ self.resid["mean"]
            if self.resid is not None and g is not None:
                r_ = bt.z[:, sl] - self.resid["pred"][: real.shape[0], : real.shape[1]]
                both = real[1:] & real[:-1]
                a1, b1 = r_[:-1][both], r_[1:][both]
                aw, bw = a1 @ g.A, b1 @ g.A
                self.resid["num_d"] += (aw * bw).sum(0)
                self.resid["den_d"] += 0.5 * ((aw * aw).sum(0) + (bw * bw).sum(0))
            if self.cache:  # one copy off the device instead of one per sentence (the same numbers)
                post_c = torch.stack(post).cpu().numpy()
                n_c = real.sum(0).cpu().numpy()
                for j in range(B):
                    preds[e0 + j] = [int(x) for x in post_c[: int(n_c[j]), j]]
            else:
                for j in range(B):
                    n = int(real[:, j].sum())
                    preds[e0 + j] = [int(post[t][j]) for t in range(n)]
            if samples is not None:
                self._ffbs(
                    samples,
                    stored,
                    (lambda t_: ecache[t_]) if ecache is not None else emissions,  # noqa: B023
                    real,
                    e0,
                    B,
                )
        return preds

    @torch.no_grad()
    def _ffbs(self, samples, stored, emissions, real, e0, B):
        """Exact posterior samples of whole histories (forward filtering, backward sampling)."""
        G, K, dev = self.G, self.K, self.dev
        src, dst, Tval, q, qn = G.src, G.dst, G.Tval, G.q, self.qn
        n_s = samples["n"]
        Tm = real.shape[0]
        P = B * n_s
        bidx = torch.arange(B, device=dev).repeat_interleave(n_s)
        last = (real.sum(0) - 1).long()[bidx]
        kind = torch.zeros(P, dtype=torch.long, device=dev)
        idx = torch.zeros(P, dtype=torch.long, device=dev)
        node = torch.zeros(P, Tm, dtype=torch.long, device=dev)
        moved = torch.zeros(P, Tm, dtype=torch.bool, device=dev)
        kinds = torch.zeros(P, Tm, dtype=torch.long, device=dev)
        idxs = torch.zeros(P, Tm, dtype=torch.long, device=dev)
        gen = samples["gen"]
        for t in range(Tm - 1, -1, -1):
            an_t, ae_t = stored[t]
            ae_t = ae_t.float()
            start = last == t
            cont = last > t
            if start.any():
                sb = bidx[start]
                w = torch.cat([an_t[:, sb], ae_t[:, sb]], 0).T
                pick = torch.multinomial(w.clamp(min=0) + 1e-30, 1, generator=gen)[:, 0]
                kind[start] = (pick >= K).long()
                idx[start] = torch.where(pick >= K, pick - K, pick)
            if cont.any():
                Est, Emv, Esty, S = emissions(t + 1)
                edge = cont & (kind == 1)
                if edge.any():
                    ei = torch.nonzero(edge).flatten()
                    eb, e_ = bidx[ei], idx[ei]
                    a_, b_ = src[e_], dst[e_]
                    mass = an_t + torch.zeros_like(an_t).index_add_(0, dst, ae_t)
                    w_stay = ae_t[e_, eb] * qn[b_] * Esty[e_, eb]
                    w_move = mass[a_, eb] * (1 - q) * Tval[e_] * Emv[e_, eb]
                    u_ = torch.rand(len(ei), device=dev, generator=gen)
                    mv_ = u_ * (w_stay + w_move) < w_move
                    moved[ei[mv_], t + 1] = True
                    mi = ei[mv_]
                    if len(mi):
                        ma, mb = a_[mv_], eb[mv_]
                        into = (dst[:, None] == ma[None]).float() * ae_t[:, mb]
                        w = torch.cat([an_t[ma, mb][None], into], 0).T
                        pick = torch.multinomial(w.clamp(min=0) + 1e-30, 1, generator=gen)[:, 0]
                        kind[mi] = (pick > 0).long()
                        idx[mi] = torch.where(pick > 0, pick - 1, ma)
            cur = torch.where(kind == 1, dst[idx], idx)
            node[:, t] = torch.where(t <= last, cur, node[:, t])
            kinds[:, t], idxs[:, t] = kind, idx
        samples["node"][e0 : e0 + B] = node.reshape(B, n_s, Tm)
        samples["moved"][e0 : e0 + B] = moved.reshape(B, n_s, Tm)
