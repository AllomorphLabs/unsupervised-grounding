"""The word tables' E-step, sampled or exact.

The tables are refitted each round from which fact each sentence's words describe. The method
has done this from sampled histories (``update_paths`` per episode): Monte Carlo EM, whose
sampling noise carries from round to round, so a fit's end point depended on its random draws.
Here the same sums are also computed exactly, from the words-only posterior (Baum-Welch): no
samples, no seed.

For a sentence in state s, the words' focus is fact f with probability r_f(s) = pi_f(s) P_f /
Z(s), where pi is the state's focus weights (its facts when staying; its facts and the change's
flipped facts when moving), P_f the words' probability under f's tables and Z(s) the sentence's
evidence in s. The evidence cancels against the posterior's own factor, so the expected
responsibility needs only the forward message before the sentence, the backward message at it,
and the same products the evidence step uses. The rest of the update (each word's split into
background and focus) depends on the words and f alone, so it applies to expected
responsibilities unchanged.

- ``sampled_counts``: the sums of ``GridFit.update`` from sampled histories (the method so far);
- ``exact_counts``: the same sums, exact, scaled to the same number of histories per sentence;
- ``apply_counts``: the tables, mixture and focus shares from the sums (``GridFit.update``'s
  end).
"""

from __future__ import annotations

import torch

from grounding.align.decipher import _index_add


def _empty(D):
    J, V, U = D.J, D.V, D.U
    dev = D.dev
    return {
        "c0": torch.zeros(J, V, device=dev),
        "cT": torch.zeros(J, 3 * U + 1, V, device=dev),
        "lamc": torch.zeros(J, 3, device=dev),
        "sigc": torch.zeros(2, device=dev),
    }


def _add(fit, acc, tok, r, r_mv, weight: float = 1.0):
    """Add items (sentences ``tok``, responsibilities ``r`` over features, and the part ``r_mv``
    from moving readings) to the sums, as ``GridFit.update`` does for each sampled item."""
    D = fit.D
    V = D.V
    actw = torch.full((tok.shape[0],), V, dtype=torch.long, device=D.dev)
    mv = torch.ones(tok.shape[0], dtype=torch.bool, device=D.dev)
    a, b, c, scale, ok = fit._per_feature(tok, actw, mv)
    Pn = torch.where(ok[:, None], a[:, None] + b + c[:, None], torch.ones_like(b))
    okf = ok.float()
    wc = tok.clamp(max=V - 1)
    r, r_mv = r * weight, r_mv * weight
    rb = r[..., None] * b / Pn
    ra = (r[..., None] * a[:, None] / Pn).sum(1)
    rb_mv = r_mv[..., None] * b / Pn
    ra_mv = (r_mv[..., None] * a[:, None] / Pn).sum(1)
    det = D.cfg.deterministic
    for j in range(D.J):
        _index_add(acc["c0"][j], 0, wc[:, j], ra[:, j] * okf[:, j], det)
        _index_add(acc["cT"][j], 1, wc[:, j], (rb[:, :, j] * okf[:, j, None]).T, det)
        acc["lamc"][j] += torch.stack(
            [
                (ra_mv[:, j] * okf[:, j]).sum(),
                (rb_mv[:, :, j].sum(1) * okf[:, j]).sum(),
                torch.zeros((), device=D.dev),
            ]
        )
    U = D.U
    acc["sigc"] += torch.stack([r_mv[:, :U].sum(), r_mv[:, U:].sum()])


def sampled_counts(fit, paths):
    """``GridFit.update``'s sums from sampled histories (its items, responsibilities and per-word
    split, unchanged)."""
    D = fit.D
    acc = _empty(D)
    for tok, prev, cur, m, actw, _z in fit._items(paths):
        w, _ = fit._weights(tok, prev, cur, m, actw)
        r = torch.nan_to_num(w / w.sum(1, keepdim=True).clamp(min=1e-300))
        _add(fit, acc, tok, r, r * m[:, None].float())
    return acc


def apply_counts(fit, acc, it: int = 0):
    """The tables, the mixture and the focus shares from the sums (``GridFit.update``'s end; the
    path-based summary refit and count memory are not used by the exact engine)."""
    D, t = fit.D, fit.t
    sm = D.cfg.smooth
    U = D.U
    t.cs, t.cc = acc["cT"][:, :U], acc["cT"][:, U:]
    t.p0 = (acc["c0"] + sm) / (acc["c0"] + sm).sum(-1, keepdim=True)
    if it < D.cfg.freeze_mixture:
        t.lam = (acc["lamc"] + 1.0) / (acc["lamc"] + 1.0).sum(-1, keepdim=True)
        fit.sig = (acc["sigc"] + 1.0) / (acc["sigc"] + 1.0).sum()
    fit.project()


@torch.no_grad()
def exact_counts(dec, batches, acc=None):
    """The sums ``sampled_counts`` would reach with infinitely many histories, from the words-only
    posterior, scaled to ``update_paths`` histories per sentence (so the smoothing and priors weigh
    as before)."""
    f = dec.f
    D, G = f.D, dec.G
    if acc is None:
        acc = _empty(D)
    U, K, dev = D.U, dec.K, dec.dev
    src, dst, q, Tval = G.src, G.dst, G.q, G.Tval
    fs, dc, qn, loop = dec.fs, dec.dc, dec.qn, dec.self_loop
    s0, s1 = (f.sig / f.sig.sum()).tolist()
    QN_, QD_, TW_ = qn[:, None], qn[dst][:, None], ((1 - q) * Tval)[:, None]
    weight = float(D.cfg.update_paths)
    for bt in batches:
        Tm, Be = bt.real.shape
        for e0 in range(0, Be, dec.chunk):
            sl = slice(e0, min(Be, e0 + dec.chunk))
            real = bt.real[:, sl]
            B = real.shape[1]
            tk = bt.tok[:, sl]
            Pst, Pmv = (w_.reshape(Tm, B, -1) for w_ in dec.word_vectors(tk.reshape(Tm * B, -1)))
            # each item's word vectors scaled by a common factor (cancels in r; keeps sums in range)
            cmax = torch.maximum(Pst.amax(-1), Pmv.amax(-1)).clamp(min=1e-300)[..., None]
            Pst, Pmv = Pst / cmax, Pmv / cmax

            def ev(t):
                Est = fs @ Pst[t, :, :U].T  # noqa: B023
                Emv = s0 * (fs @ Pmv[t, :, :U].T)[dst] + s1 * (dc @ Pmv[t, :, U:].T)  # noqa: B023
                return Est, Emv, torch.where(loop[:, None], Est[src], Emv)

            # forward (words only), normalised, every sentence kept
            stored, an, ae = [], None, None
            for t in range(Tm):
                Est, Emv, Esty = ev(t)
                if an is None:
                    pn, pe = G.pi0[:, None] * Est, torch.zeros(len(src), B, device=dev)
                else:
                    mass = an + torch.zeros_like(an).index_add_(0, dst, ae)
                    pn = QN_ * an * Est
                    pe = QD_ * ae * Esty + TW_ * mass[src] * Emv
                z = (pn.sum(0) + pe.sum(0)).clamp(min=1e-300)
                nn_, ne_ = pn / z, pe / z
                if an is not None:
                    keep = real[t][None]
                    nn_, ne_ = torch.where(keep, nn_, an), torch.where(keep, ne_, ae)
                an, ae = nn_, ne_
                stored.append((an, ae))
            # backward, and each real sentence's expected responsibilities
            bn = torch.ones(K, B, device=dev)
            be = torch.ones(len(src), B, device=dev)
            items_tok, items_r, items_rmv = [], [], []
            for t in range(Tm - 1, -1, -1):
                if t < Tm - 1:
                    Est, Emv, Esty = ev(t + 1)
                    m_ = torch.zeros(K, B, device=dev).index_add_(0, src, TW_ * Emv * be)
                    nb_n = QN_ * Est * bn + m_
                    nb_e = QD_ * Esty * be + m_[dst]
                    zb = (nb_n.sum(0, keepdim=True) + nb_e.sum(0, keepdim=True)).clamp(min=1e-300)
                    keep = real[t + 1][None]
                    bn = torch.where(keep, nb_n / zb, torch.ones_like(nb_n))
                    be = torch.where(keep, nb_e / zb, torch.ones_like(nb_e))
                Est, Emv, Esty = ev(t)
                if t == 0:
                    w_node = G.pi0[:, None] * bn  # posterior / Est (start states)
                    stay_e = torch.zeros(len(src), B, device=dev)
                    move_e = torch.zeros(len(src), B, device=dev)
                else:
                    an_p, ae_p = stored[t - 1]
                    mass_p = an_p + torch.zeros_like(an_p).index_add_(0, dst, ae_p)
                    w_node = QN_ * an_p * bn
                    stay_e = QD_ * ae_p * be  # posterior / Esty (staying on a change)
                    move_e = TW_ * mass_p[src] * be  # posterior / Emv (arriving by it)
                # the posterior's total mass, to normalise (the evidence put back once)
                Z = (w_node * Est).sum(0) + (stay_e * Esty).sum(0) + (move_e * Emv).sum(0)
                Z = Z.clamp(min=1e-300)
                # readings of a state: start states, and staying after a stay-change
                w_state = w_node + torch.zeros(K, B, device=dev).index_add_(
                    0, src, torch.where(loop[:, None], stay_e, 0.0)
                )
                # readings of a change: arriving by any change, or staying after a real one
                g_m = move_e + torch.where(loop[:, None], 0.0, stay_e)
                r_st = Pst[t, :, :U] * (fs.T @ w_state).T  # B x U
                r_mv_s = (
                    s0
                    * Pmv[t, :, :U]
                    * (fs.T @ torch.zeros(K, B, device=dev).index_add_(0, dst, g_m)).T
                )
                r_mv_c = s1 * Pmv[t, :, U:] * (dc.T @ g_m).T  # B x (2U + 1)
                r_mv = torch.cat([r_mv_s, r_mv_c], 1) / Z[:, None]
                r = torch.cat([r_st, torch.zeros_like(r_mv_c)], 1) / Z[:, None] + r_mv
                ok_t = real[t]
                items_tok.append(tk[t][ok_t])
                items_r.append(r[ok_t])
                items_rmv.append(r_mv[ok_t])
            if items_tok:
                _add(f, acc, torch.cat(items_tok), torch.cat(items_r), torch.cat(items_rmv), weight)
    return acc
