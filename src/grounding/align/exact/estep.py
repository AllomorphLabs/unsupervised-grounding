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
    posterior (the decoder's summary must be off), scaled to ``update_paths`` histories per sentence
    (so the smoothing and priors weigh as before). Computed in the decoder's own pass
    (``Decoder.decode(counts=...)``), fused or not."""
    if acc is None:
        acc = _empty(dec.f.D)
    for bt in batches:
        dec.decode(bt, None, preds=False, counts=acc)
    return acc
