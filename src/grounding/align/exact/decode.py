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

import os

import torch

from grounding.align.decipher import Gauss, _index_add
from grounding.align.exact.graph import WorldGraph

# (log entry 144) the paired products with the fact matrix made as one; GROUNDING_MERGE_FS=0 makes
# them separately (for checking that the merged products give the same numbers, bit for bit)
MERGE_FS = os.environ.get("GROUNDING_MERGE_FS", "1") != "0"


def _on_off(G: WorldGraph):
    """Each change's facts switched on and switched off (changes x U each)."""
    v = G.views
    return (v[G.dst] - v[G.src]).clamp(min=0), (v[G.src] - v[G.dst]).clamp(min=0)


def graph_parts(G: WorldGraph) -> dict:
    """What every decoder of graph ``G`` reads and nothing changes, made once and kept with the
    graph (log entry 147): each state's fact weights, which changes stay, each state's stay weight;
    later the kernels' tables, the event flip lists and the incoming-change table, on first use.
    Before, each decoder made its own copies, and kept two changes x facts matrices that the fused
    kernels never read: about 2 GB per decoder at the main state-vector size, where a search holds
    two decoders (its fit and a refit)."""
    p = getattr(G, "_decoder_parts", None)
    if p is None:
        views = G.views
        lonely = torch.zeros(len(views), dtype=torch.bool, device=views.device)
        p = {
            "fs": views / views.sum(1, keepdim=True).clamp(min=1),
            "self_loop": G.src == G.dst,
            "qn": torch.where(lonely, 1.0, G.q),  # every state may stay or change
        }
        G._decoder_parts = p
    return p


def graph_features(G: WorldGraph, pairs) -> torch.Tensor:
    """Each state's summary features (its facts, their pairs, a constant), made once per graph and
    set of pairs and shared by every fit (log entry 147): nothing changes them, and at the main
    state-vector size each copy is about 0.8 GB."""
    p = graph_parts(G)
    hit = p.get("phi")
    if hit is None or not (
        hit[0] is pairs or (pairs is not None and hit[0] is not None and torch.equal(hit[0], pairs))
    ):
        p["phi"] = (pairs, Gauss.features(G.views, pairs))
    return p["phi"][1]


class Decoder:
    def __init__(
        self,
        G: WorldGraph,
        fit,
        chunk: int = 4,
        kappa: float = 0.2,
        store=torch.float16,
        cache: bool = False,
        sampler: str = "v1",
        fused: bool = False,
    ):
        self.G, self.f = G, fit
        self.dev = G.views.device
        self.chunk, self.kappa, self.store, self.cache = chunk, kappa, store, cache
        self.sampler = sampler
        self.fused = fused  # the forward pass in fused Triton kernels (kernels.py)
        self._T = None
        self._inc = None  # (sampler v2) each state's incoming changes, padded with -1
        # (log entry 147) what depends on the graph alone is made once per graph and shared by
        # every decoder of it (``graph_parts``): the same values, so every fit is unchanged
        self._parts = graph_parts(G)
        self.K, self.U = G.views.shape
        self.fs, self.self_loop, self.qn = (self._parts[k] for k in ("fs", "self_loop", "qn"))
        self.g, self.MA, self.mq = None, None, None
        # (event summary) each on/off fact's effect on the summary when a sentence arrives by a
        # change that switches it (2U x summary size; learned by ExactFit), and each change's
        # switching facts as a short list (index 2U: none)
        self._evf = None
        self.kappa_vec = None
        # (exact EM, fused) the expected sums from the kernels (False: in PyTorch, for checks)
        self.fused_sums = True
        self.resid = None  # (per-direction weights) residual sums, accumulated during an E-step

    @property
    def dc(self):
        """Each change's switching facts as a normalised changes x (2U + 1) matrix (on u, off u,
        none). Only the plain (unfused) path reads it, so it is made on first use: the fused
        kernels read the short lists of ``EdgeTables`` instead (log entry 147)."""
        p = self._parts
        if "dc" not in p:
            on, off = _on_off(self.G)
            none = ((on.sum(1) + off.sum(1)) == 0).float()[:, None]
            dc = torch.cat([on, off, none], 1)
            p["dc"] = dc / dc.sum(1, keepdim=True)
        return p["dc"]

    def tables(self):
        """(fused) The kernels' per-change tables, made once per graph."""
        p = self._parts
        if "T" not in p:
            from grounding.align.exact.kernels import EdgeTables

            p["T"] = EdgeTables(self.G, *_on_off(self.G), self.qn)  # on, off freed after
            if self.dev.type == "cuda":  # (log entry 147) the build's freed blocks handed back
                torch.cuda.empty_cache()
        return p["T"]

    def set_summary(self, g: Gauss | None, Phi: torch.Tensor | None = None):
        """The summary model the evidence uses (None: words only)."""
        self.g = g
        if g is None:
            self.MA = self.mq = None
            return
        if Phi is None:
            Phi = graph_features(self.G, g.pairs)  # (log entry 147) shared, not made again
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
    def decode(
        self,
        bt,
        stats=None,
        ll_out=None,
        samples=None,
        ll_eps=None,
        preds=True,
        event_acc=None,
        counts=None,
    ):
        """Posterior decode of batch ``bt``: the most probable state at each sentence;
        optionally the posterior sums for the summary model (``stats``), the log-likelihood
        (``ll_out``: forward only), the log-likelihood per episode (``ll_eps``, a tensor added to
        in place: forward only) and exact sampled histories (``samples``).

        ``preds=False``: the most probable states aren't wanted (the E-steps and the sampler only
        use the sums and the samples), so they aren't read out, and a pass that only samples skips
        the backward pass, which the sampler doesn't use. The same numbers either way."""
        fwd_only = ll_out is not None or ll_eps is not None
        EV = self._event_terms()  # (event summary) None, or (C padded, direction weights, EVC)
        # (exact EM) ``event_acc`` = (sums of X'X, sums of X'r, each state's mean summary): the
        # event effects' sums; ``counts``: the word tables' sums (estep.py), from the posterior
        fused = self.fused
        if fused:
            from grounding.align.exact.kernels import backward_step as bwd_step
            from grounding.align.exact.kernels import forward_step as fwd_step
            from grounding.align.exact.kernels import posterior as post_k

            if self._T is None:
                self._T = self.tables()
            T = self._T
        backward = (
            preds
            or stats is not None
            or counts is not None
            or (self.resid is not None and self.g is not None)
        )
        G, U, K, dev = self.G, self.U, self.K, self.dev
        src, dst, Tval, q = G.src, G.dst, G.Tval, G.q
        fs, qn = self.fs, self.qn
        s0, s1 = (self.f.sig / self.f.sig.sum()).tolist()
        g, MA, mq, kappa, KV = self.g, self.MA, self.mq, self.kappa, self.kappa_vec
        Tm, Be = bt.real.shape
        want, preds = preds, [[] for _ in range(Be)]
        TW_ = ((1 - q) * Tval)[:, None]
        QN_ = qn[:, None]
        QD_ = qn[dst][:, None]
        # (per-direction weights) a constant of the decode, made once
        mkv = 0.5 * (MA * MA * KV).sum(1) if (MA is not None and KV is not None) else None
        for e0 in range(0, Be, self.chunk):
            # (log entry 147) chunks of episodes sorted by length have arrays of different sizes,
            # which fit few of the blocks the allocator keeps from earlier chunks: at the main
            # state-vector size the reserve grew to 9 GB for 5.7 GB in use, and spilled. More than
            # 1 GB kept unused is handed back before each chunk (the same numbers).
            if (
                dev.type == "cuda"
                and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 2**30
            ):
                torch.cuda.empty_cache()
            sl = slice(e0, min(Be, e0 + self.chunk))
            real = bt.real[:, sl]
            B = real.shape[1]
            # (log entry 144) this chunk's own longest episode, from the batch's sentence ends on
            # the computer's side: the steps past it hold padding only, whose messages stay as
            # they are and whose sums are exact zeros, so they are skipped (they were 13-17% of
            # all steps, each a full pass over the graph)
            Tc = min(Tm, max(len(bt.ends[e]) for e in range(e0, e0 + B)))
            if (
                samples is not None
            ):  # (sampled histories) unchanged: their draws run over every step
                Tc = Tm

            # every sentence's word vectors at once (one call per chunk, not one per sentence)
            tk = bt.tok[:, sl]
            WV = [w_.reshape(Tm, B, -1) for w_ in self.word_vectors(tk.reshape(Tm * B, -1))]

            def emissions(t):  # (used only within this chunk's iteration)
                Pst, Pmv = WV[0][t], WV[1][t]  # noqa: B023
                Est = fs @ Pst[:, :U].T  # K x B
                Emv = s0 * (fs @ Pmv[:, :U].T)[dst] + s1 * (
                    self.dc @ Pmv[:, U:].T
                )  # (made on first use)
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
                    if EV is not None:
                        # EVENT-AWARE SUMMARY: a sentence ARRIVING by a change reads the state's
                        # summary plus the change's own event effect (what was just said); staying
                        # after it reads the state's alone (Esty was taken above). The factor is
                        # exp(log N(z; M + E) - log N(z; M)).
                        Y_ = (ZA * EV[1]) @ EV[0].T  # B x (2U + 1)
                        dl = Y_[:, self._evf].sum(-1) - EV[2][None]
                        if KV is None:
                            dl = kappa * dl
                        Emv = Emv * torch.exp(dl.clamp(min=-50.0, max=50.0)).T
                else:
                    S = None  # words only: no summary term (adding zeros changes nothing)
                return Est, Emv, Esty, S

            small_memo = {}  # (fused) each sentence's small parts, made once per batch of episodes

            def small(t):  # the forward pass, the backward pass and the sums all read them
                if t not in small_memo:  # noqa: B023
                    small_memo[t] = small_make(t)  # noqa: B023
                return small_memo[t]  # noqa: B023

            def small_make(t):  # (fused) the node-sized parts of a sentence's evidence
                Pst, Pmv = WV[0][t], WV[1][t]  # noqa: B023
                if MERGE_FS:  # one product reads the fact matrix once (log entry 144)
                    nb = Pst.shape[0]
                    EA = fs @ torch.cat([Pst[:, :U], Pmv[:, :U]], 0).T
                    Est, Amv = EA[:, :nb], EA[:, nb:]
                else:
                    Est = fs @ Pst[:, :U].T
                    Amv = fs @ Pmv[:, :U].T
                S, evt = None, None
                if MA is not None:
                    ZA = bt.z[t, sl] @ g.A  # noqa: B023
                    if KV is not None:
                        lz = (ZA * KV) @ MA.T - mkv[None]
                    else:
                        lz = kappa * (
                            ZA @ MA.T - mq[None] - 0.5 * (ZA * ZA).sum(1, keepdim=True) + g.norm
                        )
                    S = lz.T.contiguous()
                    if EV is not None:  # (event summary) the kernels' inputs for this sentence
                        Y_ = ((ZA * EV[1]) @ EV[0].T).contiguous()
                        evt = (Y_, EV[2], kappa if KV is None else 1.0)
                return Est.contiguous(), Amv.contiguous(), Pmv[:, U:].contiguous(), S, evt

            def evid(t):  # every state's and change's evidence at sentence t, either path
                if fused:
                    Est, Amv, Pc, S_, evt = small(t)
                    Emv0 = self._emv_flips(Amv, Pc, s0, s1, None)
                    Emv = self._emv_flips(Amv, Pc, s0, s1, evt) if evt is not None else Emv0
                    # staying after a change reads the words alone, without the event factor
                    # (only an arrival carries it), as the kernels and emissions() do
                    return Est, Emv, torch.where(self.self_loop[:, None], Est[src], Emv0), S_
                return ecache[t] if ecache is not None else emissions(t)  # noqa: B023

            an, ae = None, None
            iz = None
            stored = []
            lls, cnts = [], []  # (ll_out) read off the device once per chunk, added in order
            ecache = {} if self.cache else None
            for t in range(Tc):
                if fused and an is not None:
                    Est, Amv, Pc, S_, evt = small(t)
                    an, ae, ae16, iz, llc = fwd_step(
                        T,
                        an,
                        ae,
                        iz,
                        Est,
                        Amv,
                        Pc,
                        S_,
                        s0,
                        s1,
                        real[t],
                        store16=not fwd_only,
                        store=self.store,
                        ev=evt,
                    )
                    if ll_out is not None:
                        lls.append((llc * real[t]).sum())
                        cnts.append(real[t].sum())
                    if ll_eps is not None:
                        ll_eps[e0 : e0 + B] += (llc * real[t]).to(ll_eps.dtype)
                    if not fwd_only:
                        stored.append((an, ae16))
                    # (log entry 147) made again in the backward pass (the same numbers): kept,
                    # every step's evidence stayed until the batch ended (0.7 GB at the main
                    # state-vector size)
                    small_memo.pop(t, None)  # noqa: B023
                    continue
                Est, Emv, Esty, S = emissions(t)
                if ecache is not None and not fwd_only:
                    ecache[t] = (Est, Emv, Esty, S)
                if an is None:
                    pn, pe = G.pi0[:, None] * Est, torch.zeros(len(src), B, device=dev)
                else:
                    mass = an + torch.zeros_like(an).index_add_(0, dst, ae)
                    pn = QN_ * an * Est
                    pe = QD_ * ae * Esty + TW_ * mass[src] * Emv
                ln = torch.log(pn.clamp(min=1e-38))
                le = torch.log(pe.clamp(min=1e-38))
                if S is not None:
                    ln, le = ln + S, le + S[dst]
                mx = torch.maximum(ln.max(0, keepdim=True).values, le.max(0, keepdim=True).values)
                nn_, ne_ = torch.exp(ln - mx), torch.exp(le - mx)
                z_ = nn_.sum(0, keepdim=True) + ne_.sum(0, keepdim=True)
                if ll_out is not None:
                    lls.append(((torch.log(z_) + mx)[0] * real[t]).sum())
                    cnts.append(real[t].sum())
                if ll_eps is not None:
                    ll_eps[e0 : e0 + B] += ((torch.log(z_) + mx)[0] * real[t]).to(ll_eps.dtype)
                nn_, ne_ = nn_ / z_, ne_ / z_
                if an is not None:
                    keep = real[t][None]
                    nn_, ne_ = torch.where(keep, nn_, an), torch.where(keep, ne_, ae)
                an, ae = nn_, ne_
                iz = torch.ones(B, device=dev)
                if not fwd_only:
                    stored.append((an, ae.to(self.store)))
            if ll_out is not None:  # the same additions, in the same order, as one per sentence
                for v_, c_ in zip(
                    torch.stack(lls).tolist(), torch.stack(cnts).tolist(), strict=True
                ):
                    ll_out[0] += v_
                    ll_out[1] += int(c_)
            if fwd_only:
                continue
            if not backward:
                if samples is not None:
                    (self._ffbs2 if self.sampler == "v2" else self._ffbs)(
                        samples,
                        stored,
                        small
                        if fused and self.sampler == "v2"
                        else ((lambda t_: ecache[t_]) if ecache is not None else emissions),  # noqa: B023
                        real,
                        e0,
                        B,
                    )
                continue
            bn = torch.ones(K, B, device=dev)
            be = torch.ones(len(src), B, device=dev)
            post = [None] * Tm
            cnt_items = []  # (exact EM) each sentence's expected responsibilities
            # (fused; posterior sums) each sentence's state weights, added to the sums in one
            # product per batch of episodes rather than one per sentence (each wrote the whole
            # states x summary matrix); rounding only
            st_w, st_z = [], []
            # each state's posterior is needed only for predictions, posterior sums or residuals
            need_gam = want or stats is not None or (self.resid is not None and g is not None)
            ev_W = torch.zeros(len(src), device=dev) if event_acc is not None else None
            if stats is not None and fused:
                # the skipped steps' zero weights kept in their places, so the batch's one product
                # has the same shape (and so the same order of additions) as before
                for t in range(Tm - 1, Tc - 1, -1):
                    st_w.append(torch.zeros(K, B, device=dev))
                    st_z.append(bt.z[t, sl])
            for t in range(Tc - 1, -1, -1):
                if fused:
                    if t < Tc - 1:
                        Est, Amv, Pc, S_, evt = small(t + 1)
                        bn, be = bwd_step(T, bn, be, Est, Amv, Pc, S_, s0, s1, real[t + 1], ev=evt)
                    if need_gam:
                        an_t, ae_t = stored[t]
                        gam = post_k(T, an_t, ae_t.contiguous(), bn, be)
                elif t < Tc - 1:
                    Est, Emv, Esty, S = ecache[t + 1] if ecache is not None else emissions(t + 1)
                    lbn = torch.log(bn.clamp(min=1e-38))
                    lbe = torch.log(be.clamp(min=1e-38))
                    if S is not None:
                        lbn, lbe = lbn + S, lbe + S[dst]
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
                if not fused and need_gam:
                    an_t, ae_t = stored[t]
                    gam = an_t * bn + torch.zeros(K, B, device=dev).index_add_(
                        0, dst, ae_t.float() * be
                    )
                if want:
                    post[t] = gam.argmax(0)
                if stats is not None:
                    w_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38) * real[t][None]
                    if fused:  # (summed once per batch of episodes, below)
                        st_w.append(w_)
                        st_z.append(bt.z[t, sl])
                    else:  # the prototype's order of additions (decision 53)
                        stats[0].add_(w_.sum(1))
                        stats[1].add_(w_ @ bt.z[t, sl])
                if counts is not None:
                    cnt_items.append(
                        self._table_sums(
                            t,
                            small(t) if fused and self.fused_sums else evid(t),
                            stored,
                            bn,
                            be,
                            WV,
                            tk,
                            real,
                            s0,
                            s1,
                        )
                    )
                if event_acc is not None and t > 0 and fused and self.fused_sums:
                    # (exact EM, fused) the same from the kernels (kernels.arrivals)
                    self._arrivals_fused(t, small(t), stored, bn, be, WV, real, bt.z[t, sl],
                                         event_acc, ev_W, s0, s1)  # fmt: skip
                elif event_acc is not None and t > 0:
                    # (exact EM) each change's posterior probability of being arrived by at t
                    Est_t, Emv_t, Esty_t, S_t = evid(t)
                    an_p, ae_p = stored[t - 1]
                    ae_p = ae_p.float()
                    mass_p = an_p + torch.zeros_like(an_p).index_add_(0, dst, ae_p)
                    c_ = torch.maximum(Est_t.amax(0), Emv_t.amax(0)).clamp(min=1e-38)[None]
                    eS = torch.exp(S_t - S_t.amax(0, keepdim=True)) if S_t is not None else 1.0
                    eSd = eS[dst] if S_t is not None else 1.0
                    node_ = QN_ * an_p * (Est_t / c_) * eS * bn
                    stay_ = QD_ * ae_p * (Esty_t / c_) * eSd * be
                    arr_ = TW_ * mass_p[src] * (Emv_t / c_) * eSd * be
                    Zp = (node_.sum(0) + stay_.sum(0) + arr_.sum(0)).clamp(min=1e-38)
                    w_arr = arr_ / Zp * real[t][None]
                    self._event_sums_t(w_arr, bt.z[t, sl], event_acc)
                    ev_W += w_arr.sum(1)
                if self.resid is not None and g is not None:
                    pn_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38)
                    self.resid["pred"][t] = pn_.T @ self.resid["mean"]
                # (log entry 147) step t + 1's evidence and step t's forward messages are not read
                # again (step t - 1 reads its own and step t - 2's): freed as the pass goes
                small_memo.pop(t + 1, None)
                if samples is None:  # (the sampler, after this loop, reads every step's)
                    stored[t] = None
            if st_w:
                W_c = torch.cat(st_w, 1)
                stats[0].add_(W_c.sum(1))
                stats[1].add_(W_c @ torch.cat(st_z, 0))
                del W_c, st_w, st_z
            if cnt_items:  # one update call per chunk (its small operations batched)
                from grounding.align.exact.estep import _add

                # the real sentences picked once per chunk (picking them per sentence made the CPU
                # wait for the GPU at every sentence); the same items in the same order
                tok_c, r_c, rmv_c, ok_c = (torch.cat([x[k] for x in cnt_items]) for k in range(4))
                _add(
                    self.f,
                    counts,
                    tok_c[ok_c],
                    r_c[ok_c],
                    rmv_c[ok_c],
                    float(self.f.D.cfg.update_paths),
                )
            if ev_W is not None:
                self._event_sums_edges(ev_W, event_acc)
            if self.resid is not None and g is not None:
                r_ = bt.z[:, sl] - self.resid["pred"][: real.shape[0], : real.shape[1]]
                both = real[1:] & real[:-1]
                a1, b1 = r_[:-1][both], r_[1:][both]
                aw, bw = a1 @ g.A, b1 @ g.A
                self.resid["num_d"] += (aw * bw).sum(0)
                self.resid["den_d"] += 0.5 * ((aw * aw).sum(0) + (bw * bw).sum(0))
            if not want:
                pass
            elif self.cache:  # one copy off the device, not one per sentence (the same numbers)
                post_c = torch.stack(post).cpu().numpy()
                n_c = real.sum(0).cpu().numpy()
                for j in range(B):
                    preds[e0 + j] = [int(x) for x in post_c[: int(n_c[j]), j]]
            else:
                for j in range(B):
                    n = int(real[:, j].sum())
                    preds[e0 + j] = [int(post[t][j]) for t in range(n)]
            if samples is not None:
                (self._ffbs2 if self.sampler == "v2" else self._ffbs)(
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
        if "kind" in samples:  # (event summary) each history's state: a start state or a change
            samples["kind"][e0 : e0 + B] = kinds.reshape(B, n_s, Tm)
            samples["idx"][e0 : e0 + B] = idxs.reshape(B, n_s, Tm)

    def _incoming(self):
        """Each state's incoming changes (staying included, as ``_ffbs``), a K x max-in-degree
        table padded with -1."""
        if self._inc is None and "inc" in self._parts:  # (log entry 147) once per graph
            self._inc = self._parts["inc"]
        if self._inc is None:
            G, K = self.G, self.K
            e = torch.arange(len(G.dst), device=self.dev)
            d = G.dst
            order = torch.argsort(d, stable=True)
            e, d = e[order], d[order]
            deg = torch.bincount(d, minlength=K)
            first = torch.cumsum(deg, 0) - deg
            slot = torch.arange(len(e), device=self.dev) - first[d]
            inc = torch.full((K, max(int(deg.max()), 1)), -1, dtype=torch.long, device=self.dev)
            inc[d, slot] = e
            self._inc = self._parts["inc"] = inc
        return self._inc

    @torch.no_grad()
    def _ffbs2(self, samples, stored, emissions, real, e0, B):
        """Exact posterior samples of whole histories, as ``_ffbs`` (the same distribution, other
        random numbers): a moved history's previous state is drawn among the at most a few dozen
        changes into its source state, not across every change; the starts are drawn once per
        episode; and no step waits for the device."""
        s0, s1 = (self.f.sig / self.f.sig.sum()).tolist()  # once, not at every sentence
        G, K, dev = self.G, self.K, self.dev
        src, dst, Tval, q, qn = G.src, G.dst, G.Tval, G.q, self.qn
        n_s = samples["n"]
        Tm = real.shape[0]
        P = B * n_s
        gen = samples["gen"]
        inc = self._incoming()
        bidx = torch.arange(B, device=dev).repeat_interleave(n_s)
        lasts = (real.sum(0) - 1).long()
        last = lasts[bidx]
        # the start of each history (at its episode's last sentence), drawn for all at once
        lt = lasts.tolist()
        w0 = torch.stack(
            [torch.cat([stored[lt[j]][0][:, j], stored[lt[j]][1][:, j].float()]) for j in range(B)]
        )
        pick0 = torch.multinomial(w0.clamp(min=0) + 1e-30, n_s, replacement=True, generator=gen)
        pick0 = pick0.reshape(-1)
        kind0, idx0 = (pick0 >= K).long(), torch.where(pick0 >= K, pick0 - K, pick0)
        kind = torch.zeros(P, dtype=torch.long, device=dev)
        idx = torch.zeros(P, dtype=torch.long, device=dev)
        node = torch.zeros(P, Tm, dtype=torch.long, device=dev)
        moved = torch.zeros(P, Tm, dtype=torch.bool, device=dev)
        kinds = torch.zeros(P, Tm, dtype=torch.long, device=dev)
        idxs = torch.zeros(P, Tm, dtype=torch.long, device=dev)
        top = max(lt)
        for t in range(Tm - 1, -1, -1):
            if t > top:
                continue
            an_t, ae_t = stored[t]
            start = last == t
            kind, idx = torch.where(start, kind0, kind), torch.where(start, idx0, idx)
            if t < top:
                edge = (last > t) & (kind == 1)
                e_ = torch.where(edge, idx, 0)
                a_, b_ = src[e_], dst[e_]
                ev = emissions(t + 1)
                if len(ev) == 5:  # fused: (Est, Amv, Pc, S, event inputs)
                    Est, Amv, Pc, _, evt = ev
                    T = self._T
                    fl = T.flips[e_].long()
                    dcp = (T.kinv[e_, None] * Pc[bidx[:, None], fl.clamp(min=0)] * (fl >= 0)).sum(1)
                    emv = s0 * Amv[b_, bidx] + s1 * dcp
                    esty = torch.where(src[e_] == b_, Est[a_, bidx], emv)
                    if evt is not None:  # (event summary) as the kernels' factor
                        Y_, EVC, evs = evt
                        yl = (Y_[bidx[:, None], fl.clamp(min=0)] * (fl >= 0)).sum(1)
                        emv = emv * torch.exp((evs * (yl - EVC[e_])).clamp(min=-50.0, max=50.0))
                else:
                    Est, Emv, Esty, S = ev
                    emv, esty = Emv[e_, bidx], Esty[e_, bidx]
                ia = inc[a_]  # P x d: the changes into the source state
                ok = ia >= 0
                ae_in = torch.where(ok, ae_t[ia.clamp(min=0), bidx[:, None]].float(), 0.0)
                an_a = an_t[a_, bidx]
                w_stay = ae_t[e_, bidx].float() * qn[b_] * esty
                w_move = (an_a + ae_in.sum(1)) * (1 - q) * Tval[e_] * emv
                u = torch.rand(P, device=dev, generator=gen)
                mv = edge & (u * (w_stay + w_move) < w_move)
                moved[:, t + 1] = mv
                w = torch.cat([an_a[:, None], ae_in], 1).clamp(min=0)
                cw = torch.cumsum(w, 1)
                u2 = torch.rand(P, device=dev, generator=gen) * cw[:, -1]
                pick = (cw <= u2[:, None]).sum(1).clamp(max=w.shape[1] - 1)
                prev = torch.where(
                    pick > 0, ia.gather(1, (pick - 1).clamp(min=0)[:, None])[:, 0], a_
                )
                kind = torch.where(mv, (pick > 0).long(), kind)
                idx = torch.where(mv, prev, idx)
            cur = torch.where(kind == 1, dst[idx], idx)
            node[:, t] = torch.where(t <= last, cur, node[:, t])
            kinds[:, t], idxs[:, t] = kind, idx
        samples["node"][e0 : e0 + B] = node.reshape(B, n_s, Tm)
        samples["moved"][e0 : e0 + B] = moved.reshape(B, n_s, Tm)
        if "kind" in samples:
            samples["kind"][e0 : e0 + B] = kinds.reshape(B, n_s, Tm)
            samples["idx"][e0 : e0 + B] = idxs.reshape(B, n_s, Tm)

    @property
    def VB(self):
        """(event summary) the event effects, kept on the fit, so that a copy of the fit (a
        refit's starting point, a saved state) carries them."""
        return getattr(self.f, "VB", None)

    @VB.setter
    def VB(self, v):
        self.f.VB = v

    def event_flips(self):
        """Each change's switching facts (on: 0..U-1, off: U..2U-1) as a short list, padded with
        2U (no fact), as the prototype's ``EVF``."""
        if self._evf is None:
            p = self._parts  # (log entry 147) once per graph
            if "evf" not in p:
                U = self.U
                dcf = torch.cat(_on_off(self.G), 1) > 0
                nf = max(int(dcf.sum(1).max()), 1)
                order = torch.argsort((~dcf).to(torch.int8), dim=1, stable=True)[:, :nf]
                p["evf"] = torch.where(dcf.gather(1, order), order, torch.full_like(order, 2 * U))
            self._evf = p["evf"]
        return self._evf

    def _event_terms(self):
        """(event summary) For this decode: each fact's effect C = VB A (a zero row last, for no
        fact), the direction weights, and each change's constant EVC = M[dst] . E + |E|^2 / 2
        under those weights, as the prototype computes them (from the short lists)."""
        if self.VB is None or self.MA is None:
            return None
        evf, g, dev, dst = self.event_flips(), self.g, self.dev, self.G.dst
        Cp = torch.cat([self.VB @ g.A, torch.zeros(1, g.A.shape[1], device=dev)])
        if self.kappa_vec is not None:
            KVw = self.kappa_vec
        else:
            KVw = torch.ones(g.A.shape[1], device=dev)
        MC = (self.MA * KVw) @ Cp.T
        GG = (Cp * KVw) @ Cp.T
        EVC = torch.empty(len(dst), device=dev)
        for c0 in range(0, len(dst), 262144):
            f_ = evf[c0 : c0 + 262144]
            EVC[c0 : c0 + 262144] = MC[dst[c0 : c0 + 262144, None], f_].sum(1) + 0.5 * GG[
                f_[:, :, None], f_[:, None, :]
            ].sum((1, 2))
        return Cp, KVw, EVC

    def _event_sums_t(self, w, z, acc):
        """(exact EM) Sentence t's part of the event effects' sums: sum w X'z (the summary at t),
        X a change's switching facts, w its posterior probability of being arrived by."""
        A0, A1, M = acc
        evf, U = self.event_flips(), self.U
        A = torch.zeros(2 * U + 1, w.shape[1], device=w.device)
        for j in range(evf.shape[1]):
            A.index_add_(0, evf[:, j], w)
        A1.add_((A @ z)[: 2 * U])

    def _event_sums_edges(self, W, acc):
        """(exact EM) The parts that depend only on the change, from each change's arrival weight
        summed over a chunk's sentences ``W``: sum W X'X and -sum W X' M[dst] (the sampled version
        adds each sampled arrival's, averaged over the histories)."""
        A0, A1, M = acc
        evf, U, K, dst = self.event_flips(), self.U, self.K, self.G.dst
        if self.fused and W.is_cuda:  # (fused) from each fact's fixed list of changes (kernels.py)
            from grounding.align.exact.kernels import event_edge_sums, fact_lists

            if getattr(self, "_evf_lists", None) is None:
                self._evf32 = evf.to(torch.int32).contiguous()
                self._dst32 = dst.to(torch.int32).contiguous()
                self._evf_lists = fact_lists(self._evf32, 2 * U)
            pairs, means = event_edge_sums(self._evf_lists, self._evf32, W, self._dst32, M, 2 * U)
            A0.add_(pairs)
            A1.sub_(means)
            return
        P1 = 2 * U + 1
        nf = evf.shape[1]
        pairs = torch.zeros(P1 * P1, device=W.device)
        Y = torch.zeros(K * P1, device=W.device)
        det = self.f.D.cfg.deterministic  # a fixed order of additions on the GPU (decision 57)
        for j in range(nf):
            _index_add(Y, 0, dst * P1 + evf[:, j], W, det)
            for k in range(nf):
                _index_add(pairs, 0, evf[:, j] * P1 + evf[:, k], W, det)
        A0.add_(pairs.reshape(P1, P1)[: 2 * U, : 2 * U])
        A1.sub_((Y.reshape(K, P1).T @ M)[: 2 * U])

    def _emv_flips(self, Amv, Pc, s0, s1, evt):
        """(fused path) Each change's evidence when arriving by it, from its flipped facts' short
        list (the kernels' arithmetic, in PyTorch), with the event factor if ``evt``."""
        T, dst = self._T, self.G.dst
        fl = T.flips.long()
        ok = (fl >= 0)[..., None]
        flc = fl.clamp(min=0)
        dcp = (T.kinv[:, None, None] * Pc.T[flc] * ok).sum(1)
        Emv = s0 * Amv[dst] + s1 * dcp
        if evt is not None:
            Y_, EVC, evs = evt
            yl = (Y_.T[flc] * ok).sum(1)
            Emv = Emv * torch.exp((evs * (yl - EVC[:, None])).clamp(min=-50.0, max=50.0))
        return Emv

    def _arrivals_fused(self, t, ev, stored, bn, be, WV, real, z, acc, ev_W, s0, s1):
        """(exact EM, fused) Sentence t's part of the event sums (``_event_sums_t``) and each
        change's arrival weight added to ``ev_W``, from ``kernels.arrivals``."""
        from grounding.align.exact.kernels import arrivals

        U = self.U
        Est, Amv, Pc, S_, evt = ev
        Pst, Pmv = WV[0][t], WV[1][t]
        ic = (1.0 / torch.maximum(Pst.amax(1), Pmv.amax(1)).clamp(min=1e-30)).float().contiguous()
        an_p, ae_p = stored[t - 1]
        arr, col, Zp = arrivals(self._T, an_p, ae_p, bn, be, Est, Amv, Pc, S_, ic, s0, s1, evt)
        sc = real[t].float() / Zp.clamp(min=1e-38)
        acc[1].add_(((col * sc[None])[: 2 * U]) @ z)
        from grounding.align.exact.kernels import add_arrivals

        add_arrivals(arr, sc, ev_W)

    def _table_sums_fused(self, t, ev, stored, bn, be, Pst, Pmv, c_, tk, real, s0, s1):
        """(exact EM, fused) ``_table_sums`` from the kernels' sums (``kernels.table_sums``)."""
        from grounding.align.exact.kernels import table_sums

        U, fs, T = self.U, self.fs, self._T
        Est, Amv, Pc, _S, evt = ev
        ic = (1.0 / c_).float().contiguous()
        if t == 0:
            w_state = self.G.pi0[:, None] * bn
            Z = (w_state * Est * ic[None]).sum(0)
            to_dst = torch.zeros_like(w_state)
            dcg = torch.zeros(T.PC, bn.shape[1], device=bn.device)
        else:
            an_p, ae_p = stored[t - 1]
            w_state, to_dst, dcg, Z = table_sums(
                T, an_p, ae_p, bn, be, Est, Amv, Pc, ic, s0, s1, evt
            )
        Z = Z.clamp(min=1e-300)
        if MERGE_FS:  # one product reads the fact matrix once (log entry 144)
            nb = w_state.shape[1]
            FR = fs.T @ torch.cat([w_state, to_dst], 1)
            r_st = Pst[:, :U] * FR[:, :nb].T
            r_mv_s = s0 * Pmv[:, :U] * FR[:, nb:].T
        else:
            r_st = Pst[:, :U] * (fs.T @ w_state).T
            r_mv_s = s0 * Pmv[:, :U] * (fs.T @ to_dst).T
        r_mv_c = s1 * Pmv[:, U:] * dcg.T
        r_mv = torch.cat([r_mv_s, r_mv_c], 1) / Z[:, None]
        r = torch.cat([r_st, torch.zeros_like(r_mv_c)], 1) / Z[:, None] + r_mv
        return tk[t], r, r_mv, real[t]

    def _table_sums(self, t, ev, stored, bn, be, WV, tk, real, s0, s1):
        """(exact EM) Add sentence t's expected responsibilities to the word tables' sums (as
        estep.exact_counts, from this pass's own messages; their per-column scales cancel)."""
        G, U, K = self.G, self.U, self.K
        src, dst, q, Tval, dev = G.src, G.dst, G.q, G.Tval, self.dev
        qn, loop, fs = self.qn, self.self_loop, self.fs
        # s0, s1: the pass's own (``decode``), not read off the GPU again at every sentence, which
        # made the computer wait for the GPU at each step (log entry 144)
        Pst, Pmv = WV[0][t], WV[1][t]
        c_ = torch.maximum(Pst.amax(1), Pmv.amax(1)).clamp(min=1e-300)  # per episode (cancels)
        Pst, Pmv = Pst / c_[:, None], Pmv / c_[:, None]
        if len(ev) == 5:  # (fused) the node-sized evidence; the kernels do the rest
            return self._table_sums_fused(t, ev, stored, bn, be, Pst, Pmv, c_, tk, real, s0, s1)
        Est, Emv, Esty, _ = ev
        Est, Emv, Esty = Est / c_[None], Emv / c_[None], Esty / c_[None]
        B = bn.shape[1]
        if t == 0:
            w_node = G.pi0[:, None] * bn
            stay_e = torch.zeros(len(src), B, device=dev)
            move_e = torch.zeros(len(src), B, device=dev)
        else:
            an_p, ae_p = stored[t - 1]
            ae_p = ae_p.float()
            mass_p = an_p + torch.zeros_like(an_p).index_add_(0, dst, ae_p)
            w_node = qn[:, None] * an_p * bn
            stay_e = qn[dst][:, None] * ae_p * be
            move_e = ((1 - q) * Tval)[:, None] * mass_p[src] * be
        Z = (w_node * Est).sum(0) + (stay_e * Esty).sum(0) + (move_e * Emv).sum(0)
        Z = Z.clamp(min=1e-300)
        w_state = w_node + torch.zeros(K, B, device=dev).index_add_(
            0, src, torch.where(loop[:, None], stay_e, 0.0)
        )
        g_m = move_e + torch.where(loop[:, None], 0.0, stay_e)
        r_st = Pst[:, :U] * (fs.T @ w_state).T
        to_dst = torch.zeros(K, B, device=dev).index_add_(0, dst, g_m)
        r_mv_s = s0 * Pmv[:, :U] * (fs.T @ to_dst).T
        if self._T is not None:  # the change part from the flipped facts' lists
            T = self._T
            fl = T.flips.long()
            PC = T.PC
            flc = torch.where(fl >= 0, fl, torch.full_like(fl, PC))
            bins = torch.zeros(PC + 1, B, device=dev)
            gk = g_m * T.kinv[:, None]
            for j in range(fl.shape[1]):
                bins.index_add_(0, flc[:, j], gk)
            dcg = bins[:PC]
        else:
            dcg = self.dc.T @ g_m
        r_mv_c = s1 * Pmv[:, U:] * dcg.T
        r_mv = torch.cat([r_mv_s, r_mv_c], 1) / Z[:, None]
        r = torch.cat([r_st, torch.zeros_like(r_mv_c)], 1) / Z[:, None] + r_mv
        return tk[t], r, r_mv, real[t]
