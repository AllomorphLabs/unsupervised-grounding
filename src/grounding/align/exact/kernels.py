# ruff: noqa: E501  (kernel signatures are laid out by hand)
"""Fused GPU kernels (Triton) for the exact engine's forward pass.

The forward pass in ``decode.py`` makes about 25 separate passes over the changes (1.5 million on
the main worlds) at every sentence, and multiplies a dense change-by-fact matrix (79 columns, of
which a change uses at most 7). Here one sentence's step is three kernels:

1. ``_node_fwd``: per state, the mass that can leave it (its own message plus every change into it,
   read from a table of incoming changes, so the sum's order is fixed) and its log-evidence.
2. ``_edge_fwd``: per change, its evidence (each change's flipped facts read from a short list) and
   log-probability; the per-column maximum.
3. ``_exp``: exponentiated against the maximum, the new messages written, with block sums.

Messages are carried unnormalised: each column's scale is divided out when the next step reads it,
which saves a pass and gives the same quantities up to rounding. A method change by rounding (the
order of additions differs from the dense product), so tested as one; Shane approved such changes
for speed on 5 December 2026.
"""

from __future__ import annotations

import os

if os.name == "nt":  # Triton on Windows: Python 3.15's headers need MSVC (the bundled tcc can't)
    if "CC" not in os.environ:
        try:
            from triton.windows_utils import find_msvc

            _cl = find_msvc(False)[0]
            if _cl:
                os.environ["CC"] = (
                    _cl if _cl.lower().endswith("cl.exe") else os.path.join(_cl, "cl.exe")
                )
        except Exception:  # noqa: BLE001 (no MSVC: Triton reports its own error when used)
            pass
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")  # no fused multiply-adds: plain rounding

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

BLOCK = 256


@triton.jit
def _node_fwd(
    an, ae, inc, Est, S, QN, iz, mass, ln, colmax, K, DEG: tl.constexpr, B: tl.constexpr,
    HAS_S: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    qn = tl.load(QN + k, mask=ok, other=0.0)
    for b in tl.static_range(B):
        izb = tl.load(iz + b)
        a = tl.load(an + k * B + b, mask=ok, other=0.0) * izb
        m = a
        for j in tl.static_range(DEG):
            e = tl.load(inc + k * DEG + j, mask=ok, other=-1)
            m += tl.where(e >= 0, tl.load(ae + e * B + b, mask=ok & (e >= 0), other=0.0) * izb, 0.0)
        tl.store(mass + k * B + b, m, mask=ok)
        p = qn * a * tl.load(Est + k * B + b, mask=ok, other=0.0)
        lg = tl.log(tl.maximum(p, 1e-38))
        if HAS_S:
            lg += tl.load(S + k * B + b, mask=ok, other=0.0)
        tl.store(ln + k * B + b, lg, mask=ok)
        tl.atomic_max(colmax + b, tl.max(tl.where(ok, lg, -3.0e38), 0))


@triton.jit
def _event_factor(e, ok, b, flips, Yp, EVC, evs, NF: tl.constexpr, PC: tl.constexpr,
                  BLOCK: tl.constexpr):  # fmt: skip
    """(event summary) A change's factor exp(log N(z; M + E) - log N(z; M)) for a sentence arriving
    by it: its switching facts' projections summed, less its constant, clamped as decode does."""
    yl = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(NF):
        f = tl.load(flips + e * NF + j, mask=ok, other=-1)
        yl += tl.where(f >= 0, tl.load(Yp + b * PC + f, mask=ok & (f >= 0), other=0.0), 0.0)
    dl = evs * (yl - tl.load(EVC + e, mask=ok, other=0.0))
    return tl.exp(tl.minimum(tl.maximum(dl, -50.0), 50.0))


@triton.jit
def _edge_fwd(
    ae, src, dst, loop, flips, kinv, QD, TW, Amv, Pc, Est, mass, S, iz, le, colmax, E, s0, s1,
    Yp, EVC, evs,
    NF: tl.constexpr, PC: tl.constexpr, B: tl.constexpr, HAS_S: tl.constexpr, HAS_EV: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    a_ = tl.load(src + e, mask=ok, other=0)
    d_ = tl.load(dst + e, mask=ok, other=0)
    lp = tl.load(loop + e, mask=ok, other=0)
    qd = tl.load(QD + e, mask=ok, other=0.0)
    tw = tl.load(TW + e, mask=ok, other=0.0)
    ki = tl.load(kinv + e, mask=ok, other=0.0)
    for b in tl.static_range(B):
        izb = tl.load(iz + b)
        dcp = tl.zeros([BLOCK], dtype=tl.float32)
        for j in tl.static_range(NF):
            f = tl.load(flips + e * NF + j, mask=ok, other=-1)
            dcp += tl.where(
                f >= 0, ki * tl.load(Pc + b * PC + f, mask=ok & (f >= 0), other=0.0), 0.0
            )
        emv = s0 * tl.load(Amv + d_ * B + b, mask=ok, other=0.0) + s1 * dcp
        esty = tl.where(lp != 0, tl.load(Est + a_ * B + b, mask=ok, other=0.0), emv)
        if HAS_EV:
            emv = emv * _event_factor(e, ok, b, flips, Yp, EVC, evs, NF, PC, BLOCK)
        x = tl.load(ae + e * B + b, mask=ok, other=0.0) * izb
        p = qd * x * esty + tw * tl.load(mass + a_ * B + b, mask=ok, other=0.0) * emv
        lg = tl.log(tl.maximum(p, 1e-38))
        if HAS_S:
            lg += tl.load(S + d_ * B + b, mask=ok, other=0.0)
        tl.store(le + e * B + b, lg, mask=ok)
        tl.atomic_max(colmax + b, tl.max(tl.where(ok, lg, -3.0e38), 0))


@triton.jit
def _exp(lx, mx, real, old, iz, out, out16, psum, N, B: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < N
    for b in tl.static_range(B):
        v = tl.exp(tl.load(lx + i * B + b, mask=ok, other=-3.0e38) - tl.load(mx + b))
        v = tl.where(ok, v, 0.0)
        r = tl.load(real + b)
        keep = tl.load(old + i * B + b, mask=ok, other=0.0) * tl.load(iz + b)
        w = tl.where(r != 0, v, keep)
        tl.store(out + i * B + b, w, mask=ok)
        if out16 is not None:
            tl.store(out16 + i * B + b, w.to(out16.dtype.element_ty), mask=ok)
        tl.store(psum + tl.program_id(0) * B + b, tl.sum(v, 0))


class EdgeTables:
    """What the kernels read for every change, made once per graph."""

    def __init__(self, G, dc_raw_on, dc_raw_off, qn):
        dev = G.src.device
        K, U = G.views.shape[0], G.views.shape[1]
        E = len(G.src)
        self.K, self.E, self.U = K, E, U
        self.src = G.src.to(torch.int32).contiguous()
        self.dst = G.dst.to(torch.int32).contiguous()
        self.loop = (G.src == G.dst).to(torch.int32).contiguous()
        raw = torch.cat(
            [dc_raw_on, dc_raw_off, ((dc_raw_on.sum(1) + dc_raw_off.sum(1)) == 0).float()[:, None]],
            1,
        )
        cnt = raw.sum(1)
        self.kinv = (1.0 / cnt).float().contiguous()  # the dense matrix's value in each used column
        nz = raw > 0
        self.NF = int(nz.sum(1).max())
        order = torch.argsort((~nz).to(torch.int8), dim=1, stable=True)[:, : self.NF]
        fl = torch.where(nz.gather(1, order), order, torch.full_like(order, -1))
        self.flips = fl.to(torch.int32).contiguous()
        self.PC = 2 * U + 1
        self.QD = qn[G.dst].float().contiguous()
        self.TW = ((1 - G.q) * G.Tval).float().contiguous()
        self.QN = qn.float().contiguous()
        e = torch.arange(E, device=dev)
        order = torch.argsort(G.dst, stable=True)
        d = G.dst[order]
        deg = torch.bincount(d, minlength=K)
        first = torch.cumsum(deg, 0) - deg
        slot = torch.arange(E, device=dev) - first[d]
        self.DEG = int(deg.max())
        inc = torch.full((K, self.DEG), -1, dtype=torch.int32, device=dev)
        inc[d, slot] = e[order].to(torch.int32)
        self.inc = inc.contiguous()
        order = torch.argsort(
            G.src, stable=True
        )  # each state's outgoing changes (staying included)
        a = G.src[order]
        deg = torch.bincount(a, minlength=K)
        first = torch.cumsum(deg, 0) - deg
        slot = torch.arange(E, device=dev) - first[a]
        self.ODEG = int(deg.max())
        out = torch.full((K, self.ODEG), -1, dtype=torch.int32, device=dev)
        out[a, slot] = e[order].to(torch.int32)
        self.out = out.contiguous()


@torch.no_grad()
def forward_step(
    T: EdgeTables,
    an,
    ae,
    iz,
    Est,
    Amv,
    Pc,
    S,
    s0,
    s1,
    real,
    store16=True,
    store=torch.float16,
    ev=None,
):
    """(``ev``: the event summary's (Y, EVC, scale) for this sentence, or None.)
    One sentence of the forward pass (not the first): from the previous (unnormalised) messages
    ``an`` (K x B), ``ae`` (E x B) and each column's inverse scale ``iz`` (B), the new messages
    (unnormalised), their fp16 copy, the next inverse scales, and each column's log-likelihood
    term (the log of the normaliser, as ``decode``'s ``log(z) + mx``). ``real``: columns with a
    sentence here (the others keep their messages)."""
    K, E, B = T.K, T.E, an.shape[1]
    dev = an.device
    colmax = torch.full((B,), -3.0e38, device=dev)
    mass = torch.empty(K, B, device=dev)
    ln = torch.empty(K, B, device=dev)
    le = torch.empty(E, B, device=dev)
    has_s = S is not None
    Sx = S.contiguous() if has_s else Est
    gk, ge = (triton.cdiv(K, BLOCK),), (triton.cdiv(E, BLOCK),)
    _node_fwd[gk](an, ae, T.inc, Est, Sx, T.QN, iz, mass, ln, colmax, K, DEG=T.DEG, B=B,
                  HAS_S=has_s, BLOCK=BLOCK)  # fmt: skip
    Yp, EVC, evs = ev if ev is not None else (Pc, T.kinv, 1.0)
    _edge_fwd[ge](ae, T.src, T.dst, T.loop, T.flips, T.kinv, T.QD, T.TW, Amv, Pc, Est, mass, Sx, iz,
                  le, colmax, E, float(s0), float(s1), Yp, EVC, float(evs), NF=T.NF, PC=T.PC, B=B,
                  HAS_S=has_s, HAS_EV=ev is not None, BLOCK=BLOCK)  # fmt: skip
    rl = real.to(torch.int32).contiguous()
    an_new, ae_new = torch.empty_like(an), torch.empty_like(ae)
    ae16 = torch.empty(E, B, dtype=store, device=dev) if store16 else None
    ps_n = torch.empty(gk[0], B, device=dev)
    ps_e = torch.empty(ge[0], B, device=dev)
    _exp[gk](ln, colmax, rl, an, iz, an_new, None, ps_n, K, B=B, BLOCK=BLOCK)
    _exp[ge](le, colmax, rl, ae, iz, ae_new, ae16, ps_e, E, B=B, BLOCK=BLOCK)
    z = ps_n.sum(0) + ps_e.sum(0)
    llc = torch.log(z) + colmax
    # the next step's inverse scales: kept columns were rescaled to sum 1 as they were copied
    iz_next = torch.where(real, 1.0 / z, torch.ones_like(z))
    return an_new, ae_new, ae16, iz_next, llc


@triton.jit
def _emv(e, ok, b, d_, a_, lp, ki, flips, Pc, Amv, Est, s0, s1, Yp, EVC, evs, NF: tl.constexpr,
         PC: tl.constexpr, B: tl.constexpr, HAS_EV: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """A change's evidence when arriving by it (emv) and when staying after it (esty)."""
    dcp = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(NF):
        f = tl.load(flips + e * NF + j, mask=ok, other=-1)
        dcp += tl.where(f >= 0, ki * tl.load(Pc + b * PC + f, mask=ok & (f >= 0), other=0.0), 0.0)
    emv = s0 * tl.load(Amv + d_ * B + b, mask=ok, other=0.0) + s1 * dcp
    esty = tl.where(lp != 0, tl.load(Est + a_ * B + b, mask=ok, other=0.0), emv)
    if HAS_EV:
        emv = emv * _event_factor(e, ok, b, flips, Yp, EVC, evs, NF, PC, BLOCK)
    return emv, esty


@triton.jit
def _node_blog(bn, S, ln, colmax, K, B: tl.constexpr, HAS_S: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    for b in tl.static_range(B):
        lg = tl.log(tl.maximum(tl.load(bn + k * B + b, mask=ok, other=1.0), 1e-38))
        if HAS_S:
            lg += tl.load(S + k * B + b, mask=ok, other=0.0)
        tl.store(ln + k * B + b, lg, mask=ok)
        tl.atomic_max(colmax + b, tl.max(tl.where(ok, lg, -3.0e38), 0))


@triton.jit
def _edge_blog(be, dst, S, le, colmax, E, B: tl.constexpr, HAS_S: tl.constexpr,
               BLOCK: tl.constexpr):  # fmt: skip
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    d_ = tl.load(dst + e, mask=ok, other=0)
    for b in tl.static_range(B):
        lg = tl.log(tl.maximum(tl.load(be + e * B + b, mask=ok, other=1.0), 1e-38))
        if HAS_S:
            lg += tl.load(S + d_ * B + b, mask=ok, other=0.0)
        tl.store(le + e * B + b, lg, mask=ok)
        tl.atomic_max(colmax + b, tl.max(tl.where(ok, lg, -3.0e38), 0))


@triton.jit
def _edge_bmid(le, colmax, src, dst, loop, flips, kinv, QD, TW, Amv, Pc, Est, g, h, E, s0, s1,
               Yp, EVC, evs, NF: tl.constexpr, PC: tl.constexpr, B: tl.constexpr,
               HAS_EV: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    a_ = tl.load(src + e, mask=ok, other=0)
    d_ = tl.load(dst + e, mask=ok, other=0)
    lp = tl.load(loop + e, mask=ok, other=0)
    ki = tl.load(kinv + e, mask=ok, other=0.0)
    qd = tl.load(QD + e, mask=ok, other=0.0)
    tw = tl.load(TW + e, mask=ok, other=0.0)
    for b in tl.static_range(B):
        emv, esty = _emv(e, ok, b, d_, a_, lp, ki, flips, Pc, Amv, Est, s0, s1, Yp, EVC, evs, NF,
                         PC, B, HAS_EV, BLOCK)  # fmt: skip
        xe = tl.exp(tl.load(le + e * B + b, mask=ok, other=-3.0e38) - tl.load(colmax + b))
        tl.store(g + e * B + b, tw * emv * xe, mask=ok)  # to the change's source state
        tl.store(h + e * B + b, qd * esty * xe, mask=ok)  # staying on the change


@triton.jit
def _node_bnew(ln, colmax, out, g, Est, QN, real, bn, m_, K, ODEG: tl.constexpr, B: tl.constexpr,
               BLOCK: tl.constexpr):  # fmt: skip
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    qn = tl.load(QN + k, mask=ok, other=0.0)
    for b in tl.static_range(B):
        m = tl.zeros([BLOCK], dtype=tl.float32)
        for j in tl.static_range(ODEG):
            e = tl.load(out + k * ODEG + j, mask=ok, other=-1)
            m += tl.where(e >= 0, tl.load(g + e * B + b, mask=ok & (e >= 0), other=0.0), 0.0)
        xn = tl.exp(tl.load(ln + k * B + b, mask=ok, other=-3.0e38) - tl.load(colmax + b))
        v = qn * tl.load(Est + k * B + b, mask=ok, other=0.0) * xn + m
        r = tl.load(real + b)
        tl.store(m_ + k * B + b, m, mask=ok)
        tl.store(bn + k * B + b, tl.where(r != 0, v, 1.0), mask=ok)


@triton.jit
def _edge_bnew(h, m_, dst, real, be, E, B: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    d_ = tl.load(dst + e, mask=ok, other=0)
    for b in tl.static_range(B):
        v = tl.load(h + e * B + b, mask=ok, other=0.0) + tl.load(
            m_ + d_ * B + b, mask=ok, other=0.0
        )
        r = tl.load(real + b)
        tl.store(be + e * B + b, tl.where(r != 0, v, 1.0), mask=ok)


@triton.jit
def _node_post(an, ae16, bn, be, inc, gam, K, DEG: tl.constexpr, B: tl.constexpr,
               BLOCK: tl.constexpr):  # fmt: skip
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    for b in tl.static_range(B):
        v = tl.load(an + k * B + b, mask=ok, other=0.0) * tl.load(
            bn + k * B + b, mask=ok, other=0.0
        )
        for j in tl.static_range(DEG):
            e = tl.load(inc + k * DEG + j, mask=ok, other=-1)
            on = ok & (e >= 0)
            x = tl.load(ae16 + e * B + b, mask=on, other=0.0).to(tl.float32)
            v += tl.where(on, x * tl.load(be + e * B + b, mask=on, other=0.0), 0.0)
        tl.store(gam + k * B + b, v, mask=ok)


@torch.no_grad()
def backward_step(T: EdgeTables, bn, be, Est, Amv, Pc, S, s0, s1, real_next, ev=None):
    """One sentence of the backward pass: from the messages after sentence t + 1 (``bn`` K x B,
    ``be`` E x B; unnormalised) and that sentence's evidence, the messages after sentence t
    (columns without a sentence at t + 1 reset to 1, as ``decode``)."""
    K, E, B = T.K, T.E, bn.shape[1]
    dev = bn.device
    colmax = torch.full((B,), -3.0e38, device=dev)
    ln = torch.empty(K, B, device=dev)
    le = torch.empty(E, B, device=dev)
    has_s = S is not None
    Sx = S.contiguous() if has_s else Est
    gk, ge = (triton.cdiv(K, BLOCK),), (triton.cdiv(E, BLOCK),)
    _node_blog[gk](bn, Sx, ln, colmax, K, B=B, HAS_S=has_s, BLOCK=BLOCK)
    _edge_blog[ge](be, T.dst, Sx, le, colmax, E, B=B, HAS_S=has_s, BLOCK=BLOCK)
    g, h = torch.empty(E, B, device=dev), torch.empty(E, B, device=dev)
    Yp, EVC, evs = ev if ev is not None else (Pc, T.kinv, 1.0)
    _edge_bmid[ge](le, colmax, T.src, T.dst, T.loop, T.flips, T.kinv, T.QD, T.TW, Amv, Pc, Est, g, h,
                   E, float(s0), float(s1), Yp, EVC, float(evs), NF=T.NF, PC=T.PC, B=B,
                   HAS_EV=ev is not None, BLOCK=BLOCK)  # fmt: skip
    rl = real_next.to(torch.int32).contiguous()
    bn_new, m_ = torch.empty(K, B, device=dev), torch.empty(K, B, device=dev)
    _node_bnew[gk](ln, colmax, T.out, g, Est, T.QN, rl, bn_new, m_, K, ODEG=T.ODEG, B=B,
                   BLOCK=BLOCK)  # fmt: skip
    be_new = torch.empty(E, B, device=dev)
    _edge_bnew[ge](h, m_, T.dst, rl, be_new, E, B=B, BLOCK=BLOCK)
    return bn_new, be_new


@torch.no_grad()
def posterior(T: EdgeTables, an, ae16, bn, be):
    """Each state's (unnormalised) posterior weight at one sentence: its own forward and backward
    messages, plus every change into it (read from the incoming table, in a fixed order)."""
    K, B = T.K, an.shape[1]
    gam = torch.empty(K, B, device=an.device)
    _node_post[(triton.cdiv(K, BLOCK),)](an, ae16, bn, be, T.inc, gam, K, DEG=T.DEG, B=B,
                                         BLOCK=BLOCK)  # fmt: skip
    return gam
