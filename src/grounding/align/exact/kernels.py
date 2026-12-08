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
    an, ae, inc, ideg, Est, S, QN, iz, mass, ln, colmax, K, DEG: tl.constexpr, B: tl.constexpr,
    BP: tl.constexpr, HAS_S: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # (each state's columns together: an incoming change's index read once, not once a column)
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    kb = k[:, None] * B + bb[None, :]
    qn = tl.load(QN + k, mask=ok, other=0.0)
    izb = tl.load(iz + bb, mask=okb, other=0.0)[None, :]
    a = tl.load(an + kb, mask=m2, other=0.0) * izb
    m = a
    for j in range(0, tl.max(tl.load(ideg + k, mask=ok, other=0), 0)):  # the block's largest
        e = tl.load(inc + k * DEG + j, mask=ok, other=-1)
        on = ok & (e >= 0)
        x = tl.load(ae + e[:, None] * B + bb[None, :], mask=on[:, None] & okb[None, :], other=0.0)
        m += tl.where((e >= 0)[:, None], x * izb, 0.0)
    tl.store(mass + kb, m, mask=m2)
    p = qn[:, None] * a * tl.load(Est + kb, mask=m2, other=0.0)
    lg = tl.log(tl.maximum(p, 1e-38))
    if HAS_S:
        lg += tl.load(S + kb, mask=m2, other=0.0)
    tl.store(ln + kb, lg, mask=m2)
    tl.atomic_max(colmax + bb, tl.max(tl.where(m2, lg, -3.0e38), 0), mask=okb)


@triton.jit
def _event_factor(e, ok, bb, okb, flips, Yp, EVC, evs, NF: tl.constexpr, PC: tl.constexpr,
                  BLOCK: tl.constexpr, BP: tl.constexpr):  # fmt: skip
    """(event summary) A change's factor exp(log N(z; M + E) - log N(z; M)) for a sentence arriving
    by it, every episode column at once: its switching facts' projections summed, less its
    constant, clamped as decode does."""
    yl = tl.zeros([BLOCK, BP], dtype=tl.float32)
    for j in tl.static_range(NF):
        f = tl.load(flips + e * NF + j, mask=ok, other=-1)
        on = (ok & (f >= 0))[:, None] & okb[None, :]
        y = tl.load(Yp + bb[None, :] * PC + f[:, None], mask=on, other=0.0)
        yl += tl.where((f >= 0)[:, None], y, 0.0)
    dl = evs * (yl - tl.load(EVC + e, mask=ok, other=0.0)[:, None])
    return tl.exp(tl.minimum(tl.maximum(dl, -50.0), 50.0))


@triton.jit
def _edge_fwd(
    ae, src, dst, loop, flips, kinv, QD, TW, Amv, Pc, Est, mass, S, iz, le, colmax, E, s0, s1,
    Yp, EVC, evs,
    NF: tl.constexpr, PC: tl.constexpr, B: tl.constexpr, BP: tl.constexpr, HAS_S: tl.constexpr,
    HAS_EV: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    a_ = tl.load(src + e, mask=ok, other=0)
    d_ = tl.load(dst + e, mask=ok, other=0)
    lp = tl.load(loop + e, mask=ok, other=0)
    qd = tl.load(QD + e, mask=ok, other=0.0)[:, None]
    tw = tl.load(TW + e, mask=ok, other=0.0)[:, None]
    ki = tl.load(kinv + e, mask=ok, other=0.0)
    izb = tl.load(iz + bb, mask=okb, other=0.0)[None, :]
    emv, esty = _emv(e, ok, bb, okb, d_, a_, lp, ki, flips, Pc, Amv, Est, s0, s1, Yp, EVC, evs, NF,
                     PC, B, HAS_EV, BLOCK, BP)  # fmt: skip
    eb = e[:, None] * B + bb[None, :]
    x = tl.load(ae + eb, mask=m2, other=0.0) * izb
    p = qd * x * esty + tw * tl.load(mass + a_[:, None] * B + bb[None, :], mask=m2, other=0.0) * emv
    lg = tl.log(tl.maximum(p, 1e-38))
    if HAS_S:
        lg += tl.load(S + d_[:, None] * B + bb[None, :], mask=m2, other=0.0)
    tl.store(le + eb, lg, mask=m2)
    tl.atomic_max(colmax + bb, tl.max(tl.where(m2, lg, -3.0e38), 0), mask=okb)


@triton.jit
def _exp(lx, mx, real, old, iz, out, out16, psum, N, B: tl.constexpr, BP: tl.constexpr,
         BLOCK: tl.constexpr):  # fmt: skip
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < N
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    ib = i[:, None] * B + bb[None, :]
    mxb = tl.load(mx + bb, mask=okb, other=0.0)[None, :]
    v = tl.exp(tl.load(lx + ib, mask=m2, other=-3.0e38) - mxb)
    v = tl.where(m2, v, 0.0)
    r = tl.load(real + bb, mask=okb, other=0)[None, :]
    # (log entry 148) the previous message is read only where it is kept: columns with no sentence
    # here (a real column takes v); every step of a full batch read it for nothing
    keep = (
        tl.load(old + ib, mask=m2 & (r == 0), other=0.0)
        * tl.load(iz + bb, mask=okb, other=0.0)[None, :]
    )
    w = tl.where(r != 0, v, keep)
    tl.store(out + ib, w, mask=m2)
    if out16 is not None:
        tl.store(out16 + ib, w.to(out16.dtype.element_ty), mask=m2)
    tl.store(psum + tl.program_id(0) * B + bb, tl.sum(v, 0), mask=okb)


class EdgeTables:
    """What the kernels read for every change, made once per graph."""

    def __init__(self, G, dc_raw_on, dc_raw_off, qn):
        dev = G.src.device
        K, U = G.views.shape[0], G.views.shape[1]
        E = len(G.src)
        self.K, self.E, self.U = K, E, U
        self.src = G.src.to(torch.int32).contiguous()
        self.dst = G.dst.to(torch.int32).contiguous()
        # (log entry 144) 8-bit: a 0/1 flag, read by every change-sized kernel at every step
        self.loop = (G.src == G.dst).to(torch.int8).contiguous()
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
        # 8-bit where the columns fit (2U + 1 <= 127; the same values, a quarter of the reads)
        self.flips = fl.to(torch.int8 if 2 * U + 1 <= 127 else torch.int32).contiguous()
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
        # each state's number of incoming changes: a block's loop stops at its own largest, not the
        # graph's (the padded slots add exact zeros; log entry 144)
        self.ideg = deg.to(torch.int32).contiguous()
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
        self.odeg = deg.to(torch.int32).contiguous()
        out = torch.full((K, self.ODEG), -1, dtype=torch.int32, device=dev)
        out[a, slot] = e[order].to(torch.int32)
        self.out = out.contiguous()
        # each state's own staying change (src = dst), or -1: the only change whose staying weight
        # isn't zero among its outgoing ones (one per state on the grid worlds' graphs)
        lp = G.src == G.dst
        lloop = torch.full((K,), -1, dtype=torch.int32, device=dev)
        lloop[G.src[lp]] = e[lp].to(torch.int32)
        self.lloop = lloop.contiguous()
        self.one_loop = bool(torch.bincount(G.src[lp], minlength=K).max() <= 1)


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
    _node_fwd[gk](an, ae, T.inc, T.ideg, Est, Sx, T.QN, iz, mass, ln, colmax, K, DEG=T.DEG, B=B,
                  BP=triton.next_power_of_2(B), HAS_S=has_s, BLOCK=BLOCK)  # fmt: skip
    Yp, EVC, evs = ev if ev is not None else (Pc, T.kinv, 1.0)
    _edge_fwd[ge](ae, T.src, T.dst, T.loop, T.flips, T.kinv, T.QD, T.TW, Amv, Pc, Est, mass, Sx, iz,
                  le, colmax, E, float(s0), float(s1), Yp, EVC, float(evs), NF=T.NF, PC=T.PC, B=B,
                  HAS_S=has_s, HAS_EV=ev is not None, BP=triton.next_power_of_2(B), BLOCK=BLOCK)  # fmt: skip
    rl = real.to(torch.int32).contiguous()
    an_new, ae_new = torch.empty_like(an), torch.empty_like(ae)
    ae16 = torch.empty(E, B, dtype=store, device=dev) if store16 else None
    ps_n = torch.empty(gk[0], B, device=dev)
    ps_e = torch.empty(ge[0], B, device=dev)
    _exp[gk](ln, colmax, rl, an, iz, an_new, None, ps_n, K, B=B,
             BP=triton.next_power_of_2(B), BLOCK=BLOCK)  # fmt: skip
    _exp[ge](le, colmax, rl, ae, iz, ae_new, ae16, ps_e, E, B=B,
             BP=triton.next_power_of_2(B), BLOCK=BLOCK)  # fmt: skip
    z = ps_n.sum(0) + ps_e.sum(0)
    llc = torch.log(z) + colmax
    # the next step's inverse scales: kept columns were rescaled to sum 1 as they were copied
    iz_next = torch.where(real, 1.0 / z, torch.ones_like(z))
    return an_new, ae_new, ae16, iz_next, llc


@triton.jit
def _emv(e, ok, bb, okb, d_, a_, lp, ki, flips, Pc, Amv, Est, s0, s1, Yp, EVC, evs,
         NF: tl.constexpr, PC: tl.constexpr, B: tl.constexpr, HAS_EV: tl.constexpr,
         BLOCK: tl.constexpr, BP: tl.constexpr):  # fmt: skip
    """A change's evidence when arriving by it (emv) and when staying after it (esty), every
    episode column at once (BLOCK x BP): its flipped facts read once, not once a column."""
    m2 = ok[:, None] & okb[None, :]
    dcp = tl.zeros([BLOCK, BP], dtype=tl.float32)
    for j in tl.static_range(NF):
        f = tl.load(flips + e * NF + j, mask=ok, other=-1)
        on = (ok & (f >= 0))[:, None] & okb[None, :]
        x = tl.load(Pc + bb[None, :] * PC + f[:, None], mask=on, other=0.0)
        dcp += tl.where((f >= 0)[:, None], ki[:, None] * x, 0.0)
    emv = s0 * tl.load(Amv + d_[:, None] * B + bb[None, :], mask=m2, other=0.0) + s1 * dcp
    lpb = (lp != 0)[:, None]  # (log entry 148) read only at loops, the only changes that use it
    esty = tl.where(
        lpb, tl.load(Est + a_[:, None] * B + bb[None, :], mask=m2 & lpb, other=0.0), emv
    )
    if HAS_EV:
        emv = emv * _event_factor(e, ok, bb, okb, flips, Yp, EVC, evs, NF, PC, BLOCK, BP)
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
def _edge_blog(be, dst, S, colmax, E, B: tl.constexpr, BP: tl.constexpr, HAS_S: tl.constexpr,
               BLOCK: tl.constexpr):  # fmt: skip
    # (log entry 148) only each column's maximum: the log values were written for ``_edge_bmid`` to
    # read back, and it now makes them again from ``be`` by the same operations (``_edge_blv``)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    eb = e[:, None] * B + bb[None, :]
    lg = _edge_blv(be, dst, S, e, ok, bb, eb, m2, B, HAS_S)
    tl.atomic_max(colmax + bb, tl.max(tl.where(m2, lg, -3.0e38), 0), mask=okb)


@triton.jit
def _edge_blv(be, dst, S, e, ok, bb, eb, m2, B: tl.constexpr, HAS_S: tl.constexpr):
    """A change's log backward message (plus the summary term of the state it arrives in)."""
    lg = tl.log(tl.maximum(tl.load(be + eb, mask=m2, other=1.0), 1e-38))
    if HAS_S:
        d_ = tl.load(dst + e, mask=ok, other=0)
        lg += tl.load(S + d_[:, None] * B + bb[None, :], mask=m2, other=0.0)
    return lg


@triton.jit
def _edge_bmid(be, S, colmax, src, dst, loop, flips, kinv, QD, TW, Amv, Pc, Est, g, h, E, s0, s1,
               Yp, EVC, evs, NF: tl.constexpr, PC: tl.constexpr, B: tl.constexpr,
               BP: tl.constexpr, HAS_S: tl.constexpr, HAS_EV: tl.constexpr,
               BLOCK: tl.constexpr):  # fmt: skip
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    a_ = tl.load(src + e, mask=ok, other=0)
    d_ = tl.load(dst + e, mask=ok, other=0)
    lp = tl.load(loop + e, mask=ok, other=0)
    ki = tl.load(kinv + e, mask=ok, other=0.0)
    qd = tl.load(QD + e, mask=ok, other=0.0)[:, None]
    tw = tl.load(TW + e, mask=ok, other=0.0)[:, None]
    emv, esty = _emv(e, ok, bb, okb, d_, a_, lp, ki, flips, Pc, Amv, Est, s0, s1, Yp, EVC, evs, NF,
                     PC, B, HAS_EV, BLOCK, BP)  # fmt: skip
    eb = e[:, None] * B + bb[None, :]
    cm = tl.load(colmax + bb, mask=okb, other=0.0)[None, :]
    xe = tl.exp(_edge_blv(be, dst, S, e, ok, bb, eb, m2, B, HAS_S) - cm)  # (stores masked below)
    tl.store(g + eb, tw * emv * xe, mask=m2)  # to the change's source state
    tl.store(h + eb, qd * esty * xe, mask=m2)  # staying on the change


@triton.jit
def _node_bnew(ln, colmax, out, odeg, g, Est, QN, real, bn, m_, K, ODEG: tl.constexpr,
               B: tl.constexpr,
               BP: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    kb = k[:, None] * B + bb[None, :]
    qn = tl.load(QN + k, mask=ok, other=0.0)
    m = tl.zeros([BLOCK, BP], dtype=tl.float32)
    for j in range(0, tl.max(tl.load(odeg + k, mask=ok, other=0), 0)):
        e = tl.load(out + k * ODEG + j, mask=ok, other=-1)
        on = ok & (e >= 0)
        x = tl.load(g + e[:, None] * B + bb[None, :], mask=on[:, None] & okb[None, :], other=0.0)
        m += tl.where((e >= 0)[:, None], x, 0.0)
    cm = tl.load(colmax + bb, mask=okb, other=0.0)[None, :]
    xn = tl.exp(tl.load(ln + kb, mask=m2, other=-3.0e38) - cm)
    v = qn[:, None] * tl.load(Est + kb, mask=m2, other=0.0) * xn + m
    r = tl.load(real + bb, mask=okb, other=0)[None, :]
    tl.store(m_ + kb, m, mask=m2)
    tl.store(bn + kb, tl.where(r != 0, v, 1.0), mask=m2)


@triton.jit
def _edge_bnew(h, m_, dst, real, be, E, B: tl.constexpr, BP: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    d_ = tl.load(dst + e, mask=ok, other=0)
    eb = e[:, None] * B + bb[None, :]
    v = tl.load(h + eb, mask=m2, other=0.0) + tl.load(
        m_ + d_[:, None] * B + bb[None, :], mask=m2, other=0.0
    )
    r = tl.load(real + bb, mask=okb, other=0)[None, :]
    tl.store(be + eb, tl.where(r != 0, v, 1.0), mask=m2)


@triton.jit
def _node_post(an, ae16, bn, be, inc, ideg, gam, K, DEG: tl.constexpr, B: tl.constexpr,
               BP: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    kb = k[:, None] * B + bb[None, :]
    v = tl.load(an + kb, mask=m2, other=0.0) * tl.load(bn + kb, mask=m2, other=0.0)
    for j in range(0, tl.max(tl.load(ideg + k, mask=ok, other=0), 0)):  # the block's largest
        e = tl.load(inc + k * DEG + j, mask=ok, other=-1)
        on = (ok & (e >= 0))[:, None] & okb[None, :]
        eb = e[:, None] * B + bb[None, :]
        x = tl.load(ae16 + eb, mask=on, other=0.0).to(tl.float32)
        v += tl.where(on, x * tl.load(be + eb, mask=on, other=0.0), 0.0)
    tl.store(gam + kb, v, mask=m2)


@torch.no_grad()
def backward_step(T: EdgeTables, bn, be, Est, Amv, Pc, S, s0, s1, real_next, ev=None):
    """One sentence of the backward pass: from the messages after sentence t + 1 (``bn`` K x B,
    ``be`` E x B; unnormalised) and that sentence's evidence, the messages after sentence t
    (columns without a sentence at t + 1 reset to 1, as ``decode``)."""
    K, E, B = T.K, T.E, bn.shape[1]
    dev = bn.device
    colmax = torch.full((B,), -3.0e38, device=dev)
    ln = torch.empty(K, B, device=dev)
    has_s = S is not None
    Sx = S.contiguous() if has_s else Est
    gk, ge = (triton.cdiv(K, BLOCK),), (triton.cdiv(E, BLOCK),)
    _node_blog[gk](bn, Sx, ln, colmax, K, B=B, HAS_S=has_s, BLOCK=BLOCK)
    _edge_blog[ge](
        be, T.dst, Sx, colmax, E, B=B, HAS_S=has_s, BP=triton.next_power_of_2(B), BLOCK=BLOCK
    )
    g, h = torch.empty(E, B, device=dev), torch.empty(E, B, device=dev)
    Yp, EVC, evs = ev if ev is not None else (Pc, T.kinv, 1.0)
    _edge_bmid[ge](be, Sx, colmax, T.src, T.dst, T.loop, T.flips, T.kinv, T.QD, T.TW, Amv, Pc, Est, g,
                   h, E, float(s0), float(s1), Yp, EVC, float(evs), NF=T.NF, PC=T.PC, B=B,
                   HAS_S=has_s, HAS_EV=ev is not None, BP=triton.next_power_of_2(B),
                   BLOCK=BLOCK)  # fmt: skip
    rl = real_next.to(torch.int32).contiguous()
    bn_new, m_ = torch.empty(K, B, device=dev), torch.empty(K, B, device=dev)
    _node_bnew[gk](ln, colmax, T.out, T.odeg, g, Est, T.QN, rl, bn_new, m_, K, ODEG=T.ODEG, B=B,
                   BP=triton.next_power_of_2(B),
                   BLOCK=BLOCK)  # fmt: skip
    be_new = torch.empty(E, B, device=dev)
    _edge_bnew[ge](h, m_, T.dst, rl, be_new, E, B=B, BP=triton.next_power_of_2(B), BLOCK=BLOCK)
    return bn_new, be_new


@torch.no_grad()
def posterior(T: EdgeTables, an, ae16, bn, be):
    """Each state's (unnormalised) posterior weight at one sentence: its own forward and backward
    messages, plus every change into it (read from the incoming table, in a fixed order)."""
    K, B = T.K, an.shape[1]
    gam = torch.empty(K, B, device=an.device)
    _node_post[(triton.cdiv(K, BLOCK),)](an, ae16, bn, be, T.inc, T.ideg, gam, K, DEG=T.DEG, B=B,
                                         BP=triton.next_power_of_2(B),
                                         BLOCK=BLOCK)  # fmt: skip
    return gam


# (exact EM) the word tables' expected sums at one sentence (``Decoder._table_sums``), fused: every
# sum is read from a fixed list (incoming, outgoing, or each fact column's changes), never added
# atomically, so the result does not depend on the order threads finish in.


def col_lists(T: EdgeTables):
    """Each change column's changes, in order (a column = a flipped fact or 'none'): (start offsets,
    the changes' indices). Made once per graph."""
    if getattr(T, "_cols", None) is None:
        fl = T.flips.long()
        e = torch.arange(T.E, device=fl.device)[:, None].expand_as(fl)
        on = fl >= 0
        c, ee = fl[on], e[on]
        order = torch.argsort(c * T.E + ee)
        c, ee = c[order], ee[order]
        cnt = torch.bincount(c, minlength=T.PC)
        ptr = torch.zeros(T.PC + 1, dtype=torch.int64, device=fl.device)
        ptr[1:] = torch.cumsum(cnt, 0)
        T._cols = (ptr.to(torch.int32).contiguous(), ee.to(torch.int32).contiguous())
    return T._cols


@triton.jit
def _node_mass(an, ae16, inc, ideg, mass, K, DEG: tl.constexpr, B: tl.constexpr, BP: tl.constexpr,
               BLOCK: tl.constexpr):  # fmt: skip
    """Each state's forward mass: its own message plus every change into it."""
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    kb = k[:, None] * B + bb[None, :]
    v = tl.load(an + kb, mask=m2, other=0.0)
    for j in range(0, tl.max(tl.load(ideg + k, mask=ok, other=0), 0)):  # the block's largest
        e = tl.load(inc + k * DEG + j, mask=ok, other=-1)
        on = (ok & (e >= 0))[:, None] & okb[None, :]
        x = tl.load(ae16 + e[:, None] * B + bb[None, :], mask=on, other=0.0).to(tl.float32)
        v += tl.where(on, x, 0.0)
    tl.store(mass + kb, v, mask=m2)


@triton.jit
def _cnt_edge(mass, ae16, be, src, dst, loop, flips, kinv, QD, TW, Amv, Pc, Est, ic, gm, ls, psum,
              E, s0, s1, Yp, EVC, evs, NF: tl.constexpr, PC: tl.constexpr, B: tl.constexpr,
              BP: tl.constexpr, HAS_EV: tl.constexpr, ONE_LOOP: tl.constexpr,
              BLOCK: tl.constexpr):  # fmt: skip
    """Per change: the weight of moving by it (gm; staying on a change that moves the frame counts
    as moving) and of staying on a loop (ls); the evidence's block sums (psum). With ``ONE_LOOP``
    (at most one loop per state) ``ls`` is per state (K x B), written only at each state's loop: the
    only entries ever read (log entry 144)."""
    pid = tl.program_id(0)
    e = pid * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    a_ = tl.load(src + e, mask=ok, other=0)
    d_ = tl.load(dst + e, mask=ok, other=0)
    lp = tl.load(loop + e, mask=ok, other=0)
    ki = tl.load(kinv + e, mask=ok, other=0.0)
    qd = tl.load(QD + e, mask=ok, other=0.0)[:, None]
    tw = tl.load(TW + e, mask=ok, other=0.0)[:, None]
    emv, esty = _emv(e, ok, bb, okb, d_, a_, lp, ki, flips, Pc, Amv, Est, s0, s1, Yp, EVC, evs, NF,
                     PC, B, HAS_EV, BLOCK, BP)  # fmt: skip
    eb = e[:, None] * B + bb[None, :]
    icb = tl.load(ic + bb, mask=okb, other=0.0)[None, :]
    bev = tl.load(be + eb, mask=m2, other=0.0)
    st = qd * tl.load(ae16 + eb, mask=m2, other=0.0).to(tl.float32) * bev
    mv = tw * tl.load(mass + a_[:, None] * B + bb[None, :], mask=m2, other=0.0) * bev
    z = st * (esty * icb) + mv * (emv * icb)
    lpb = (lp != 0)[:, None]
    tl.store(gm + eb, mv + tl.where(lpb, 0.0, st), mask=m2)
    if ONE_LOOP:
        tl.store(ls + a_[:, None] * B + bb[None, :], st, mask=m2 & lpb)
    else:
        tl.store(ls + eb, tl.where(lpb, st, 0.0), mask=m2)
    tl.store(psum + pid * B + bb, tl.sum(tl.where(m2, z, 0.0), 0), mask=okb)


@triton.jit
def _cnt_node(an, bn, Est, QN, ls, gm, out, odeg, lloop, inc, ideg, ic, ws, td, psum, K,
              ODEG: tl.constexpr,
              DEG: tl.constexpr, B: tl.constexpr, BP: tl.constexpr, ONE_LOOP: tl.constexpr,
              BLOCK: tl.constexpr):  # fmt: skip
    """Per state: its weight when staying (its own, plus staying on its loops: ws), the moves into
    it (td), and the evidence's block sums (psum)."""
    pid = tl.program_id(0)
    k = pid * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    kb = k[:, None] * B + bb[None, :]
    qn = tl.load(QN + k, mask=ok, other=0.0)
    wn = qn[:, None] * tl.load(an + kb, mask=m2, other=0.0) * tl.load(bn + kb, mask=m2, other=0.0)
    icb = tl.load(ic + bb, mask=okb, other=0.0)[None, :]
    z = wn * (tl.load(Est + kb, mask=m2, other=0.0) * icb)
    tl.store(psum + pid * B + bb, tl.sum(tl.where(m2, z, 0.0), 0), mask=okb)
    w = wn
    if ONE_LOOP:  # only the state's own staying change can add here (the others' weights are 0)
        e = tl.load(lloop + k, mask=ok, other=-1)
        on = (ok & (e >= 0))[:, None] & okb[None, :]
        w += tl.where(on, tl.load(ls + kb, mask=on, other=0.0), 0.0)  # (ls per state)
    else:
        for j in range(0, tl.max(tl.load(odeg + k, mask=ok, other=0), 0)):
            e = tl.load(out + k * ODEG + j, mask=ok, other=-1)
            on = (ok & (e >= 0))[:, None] & okb[None, :]
            w += tl.where(on, tl.load(ls + e[:, None] * B + bb[None, :], mask=on, other=0.0), 0.0)
    tl.store(ws + kb, w, mask=m2)
    m = tl.zeros([BLOCK, BP], dtype=tl.float32)
    for j in range(0, tl.max(tl.load(ideg + k, mask=ok, other=0), 0)):  # the block's largest
        e = tl.load(inc + k * DEG + j, mask=ok, other=-1)
        on = (ok & (e >= 0))[:, None] & okb[None, :]
        m += tl.where(on, tl.load(gm + e[:, None] * B + bb[None, :], mask=on, other=0.0), 0.0)
    tl.store(td + kb, m, mask=m2)


@triton.jit
def _cnt_col(gm, kinv, ptr, cedge, part, PC, B: tl.constexpr, BP: tl.constexpr, W_K: tl.constexpr,
             SPAN: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """Per change column and span of its list: the moves by its changes (every episode column at
    once), each weighted by its share of the change (if ``W_K``); the spans' sums are added in a
    fixed order afterwards."""
    c = tl.program_id(0)
    sp = tl.program_id(1)
    hi0 = tl.load(ptr + c + 1)
    lo = tl.load(ptr + c) + sp * SPAN
    hi = tl.minimum(hi0, lo + SPAN)
    bb = tl.arange(0, BP)
    okb = bb < B
    acc = tl.zeros([BLOCK, BP], dtype=tl.float32)
    for i in range(lo, hi, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        m = idx < hi
        e = tl.load(cedge + idx, mask=m, other=0)
        x = tl.load(gm + e[:, None] * B + bb[None, :], mask=m[:, None] & okb[None, :], other=0.0)
        if W_K:
            x = x * tl.load(kinv + e, mask=m, other=0.0)[:, None]
        acc += tl.where(m[:, None], x, 0.0)
    tl.store(part + (sp * PC + c) * B + bb, tl.sum(acc, 0), mask=okb)


COL_SPAN = 2048  # entries of a column's list per program


def col_sums(T: EdgeTables, x, w_k: bool):
    """Each change column's sum of ``x`` (E x B) over its changes (times each change's share of it
    if ``w_k``): spans of the lists in parallel, then the spans added in order (PC x B)."""
    ptr, cedge = col_lists(T)
    B = x.shape[1]
    if getattr(T, "_col_nspan", None) is None:
        T._col_nspan = max(1, -(-int((ptr[1:] - ptr[:-1]).max()) // COL_SPAN))
    part = torch.empty(T._col_nspan, T.PC, B, device=x.device)
    _cnt_col[(T.PC, T._col_nspan)](x, T.kinv, ptr, cedge, part, T.PC, B=B,
                                   BP=triton.next_power_of_2(B), W_K=w_k, SPAN=COL_SPAN,
                                   BLOCK=256)  # fmt: skip
    return part.sum(0)


@torch.no_grad()
def table_sums(T: EdgeTables, an_p, ae16_p, bn, be, Est, Amv, Pc, ic, s0, s1, ev=None):
    """(exact EM) One sentence's parts of the word tables' sums, from the forward messages before it
    (``an_p``, ``ae16_p``), the backward messages at it and its evidence (each column's scaled by
    ``ic``): (staying weights K x B, moves into each state K x B, moves by each change column
    PC x B, the evidence B)."""
    K, E, B = T.K, T.E, bn.shape[1]
    dev = bn.device
    gk, ge = triton.cdiv(K, BLOCK), triton.cdiv(E, BLOCK)
    ae16_p = ae16_p.contiguous()
    mass = torch.empty(K, B, device=dev)
    _node_mass[(gk,)](
        an_p,
        ae16_p,
        T.inc,
        T.ideg,
        mass,
        K,
        DEG=T.DEG,
        B=B,
        BP=triton.next_power_of_2(B),
        BLOCK=BLOCK,
    )
    gm = torch.empty(E, B, device=dev)
    ls = torch.empty(K if T.one_loop else E, B, device=dev)  # per state with one loop each
    pe = torch.empty(ge, B, device=dev)
    Yp, EVC, evs = ev if ev is not None else (Pc, T.kinv, 1.0)
    _cnt_edge[(ge,)](mass, ae16_p, be, T.src, T.dst, T.loop, T.flips, T.kinv, T.QD, T.TW, Amv, Pc, Est,
                     ic, gm, ls, pe, E, float(s0), float(s1), Yp, EVC, float(evs), NF=T.NF, PC=T.PC,
                     B=B, HAS_EV=ev is not None, BP=triton.next_power_of_2(B), ONE_LOOP=T.one_loop,
                     BLOCK=BLOCK)  # fmt: skip
    ws, td = torch.empty(K, B, device=dev), torch.empty(K, B, device=dev)
    pn = torch.empty(gk, B, device=dev)
    _cnt_node[(gk,)](an_p, bn, Est, T.QN, ls, gm, T.out, T.odeg, T.lloop, T.inc, T.ideg, ic, ws, td, pn, K, ODEG=T.ODEG,
                     BP=triton.next_power_of_2(B),
                     DEG=T.DEG, B=B, ONE_LOOP=T.one_loop, BLOCK=BLOCK)  # fmt: skip
    dcg = col_sums(T, gm, True)
    return ws, td, dcg, pe.sum(0) + pn.sum(0)


# (exact EM, event summary) each change's posterior weight of being arrived by at one sentence
# (``Decoder.decode(event_acc=...)``), fused as above.


@triton.jit
def _ev_edge(mass, ae16, be, src, dst, loop, flips, kinv, QD, TW, Amv, Pc, Est, S, smax, ic, arr,
             psum, E, s0, s1, Yp, EVC, evs, NF: tl.constexpr, PC: tl.constexpr, B: tl.constexpr,
             BP: tl.constexpr, HAS_S: tl.constexpr, HAS_EV: tl.constexpr,
             BLOCK: tl.constexpr):  # fmt: skip
    """Per change: the (unnormalised) weight of arriving by it (arr); the block sums of arriving and
    staying, for the evidence (psum)."""
    pid = tl.program_id(0)
    e = pid * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    a_ = tl.load(src + e, mask=ok, other=0)
    d_ = tl.load(dst + e, mask=ok, other=0)
    lp = tl.load(loop + e, mask=ok, other=0)
    ki = tl.load(kinv + e, mask=ok, other=0.0)
    qd = tl.load(QD + e, mask=ok, other=0.0)[:, None]
    tw = tl.load(TW + e, mask=ok, other=0.0)[:, None]
    emv, esty = _emv(e, ok, bb, okb, d_, a_, lp, ki, flips, Pc, Amv, Est, s0, s1, Yp, EVC, evs, NF,
                     PC, B, HAS_EV, BLOCK, BP)  # fmt: skip
    eb = e[:, None] * B + bb[None, :]
    sc = tl.load(ic + bb, mask=okb, other=0.0)[None, :]
    if HAS_S:
        smb = tl.load(smax + bb, mask=okb, other=0.0)[None, :]
        sc = sc * tl.exp(tl.load(S + d_[:, None] * B + bb[None, :], mask=m2, other=0.0) - smb)
    bev = tl.load(be + eb, mask=m2, other=0.0)
    st = qd * tl.load(ae16 + eb, mask=m2, other=0.0).to(tl.float32) * (esty * sc) * bev
    a = tw * tl.load(mass + a_[:, None] * B + bb[None, :], mask=m2, other=0.0) * (emv * sc) * bev
    tl.store(arr + eb, a, mask=m2)
    tl.store(psum + pid * B + bb, tl.sum(tl.where(m2, st + a, 0.0), 0), mask=okb)


@triton.jit
def _ev_node(an, bn, Est, QN, S, smax, ic, psum, K, B: tl.constexpr, HAS_S: tl.constexpr,
             BLOCK: tl.constexpr):  # fmt: skip
    """Per state: the block sums of staying in it, for the evidence (psum)."""
    pid = tl.program_id(0)
    k = pid * BLOCK + tl.arange(0, BLOCK)
    ok = k < K
    qn = tl.load(QN + k, mask=ok, other=0.0)
    for b in tl.static_range(B):
        sc = tl.load(ic + b)
        if HAS_S:
            sc = sc * tl.exp(tl.load(S + k * B + b, mask=ok, other=0.0) - tl.load(smax + b))
        v = (
            qn
            * tl.load(an + k * B + b, mask=ok, other=0.0)
            * (tl.load(Est + k * B + b, mask=ok, other=0.0) * sc)
            * tl.load(bn + k * B + b, mask=ok, other=0.0)
        )
        tl.store(psum + pid * B + b, tl.sum(tl.where(ok, v, 0.0), 0))


@torch.no_grad()
def arrivals(T: EdgeTables, an_p, ae16_p, bn, be, Est, Amv, Pc, S, ic, s0, s1, ev=None):
    """(exact EM) One sentence's arrival weights: (each change's unnormalised weight E x B, their
    sums over each change column PC x B, the evidence B; divide both by the evidence)."""
    K, E, B = T.K, T.E, bn.shape[1]
    dev = bn.device
    gk, ge = triton.cdiv(K, BLOCK), triton.cdiv(E, BLOCK)
    ae16_p = ae16_p.contiguous()
    mass = torch.empty(K, B, device=dev)
    _node_mass[(gk,)](
        an_p,
        ae16_p,
        T.inc,
        T.ideg,
        mass,
        K,
        DEG=T.DEG,
        B=B,
        BP=triton.next_power_of_2(B),
        BLOCK=BLOCK,
    )
    has_s = S is not None
    Sx = S.contiguous() if has_s else Est
    smax = S.amax(0).contiguous() if has_s else ic
    arr = torch.empty(E, B, device=dev)
    pe = torch.empty(ge, B, device=dev)
    Yp, EVC, evs = ev if ev is not None else (Pc, T.kinv, 1.0)
    _ev_edge[(ge,)](mass, ae16_p, be, T.src, T.dst, T.loop, T.flips, T.kinv, T.QD, T.TW, Amv, Pc, Est,
                    Sx, smax, ic, arr, pe, E, float(s0), float(s1), Yp, EVC, float(evs), NF=T.NF,
                    PC=T.PC, B=B, HAS_S=has_s, HAS_EV=ev is not None, BP=triton.next_power_of_2(B), BLOCK=BLOCK)  # fmt: skip
    pn = torch.empty(gk, B, device=dev)
    _ev_node[(gk,)](an_p, bn, Est, T.QN, Sx, smax, ic, pn, K, B=B, HAS_S=has_s, BLOCK=BLOCK)
    col = col_sums(T, arr, False)
    return arr, col, pe.sum(0) + pn.sum(0)


# (exact EM, event summary) the event effects' per-change sums over a batch of episodes
# (``Decoder._event_sums_edges``): every sum read from each fact's fixed list of changes, not added
# with sorted index additions (fixed order, but 42 sorts of every change per batch on the main worlds).


def fact_lists(evf: torch.Tensor, n_facts: int):
    """Each switched fact's changes, in order (from the changes' short lists ``evf``, padded with
    ``n_facts``): (start offsets, the changes' indices). Made once per graph."""
    E = evf.shape[0]
    e = torch.arange(E, device=evf.device)[:, None].expand_as(evf)
    on = evf < n_facts
    c, ee = evf[on].long(), e[on]
    order = torch.argsort(c * E + ee)
    c, ee = c[order], ee[order]
    cnt = torch.bincount(c, minlength=n_facts)
    ptr = torch.zeros(n_facts + 1, dtype=torch.int64, device=evf.device)
    ptr[1:] = torch.cumsum(cnt, 0)
    return ptr.to(torch.int32).contiguous(), ee.to(torch.int32).contiguous()


@triton.jit
def _ev_means(W, dst, M, ptr, cedge, out, DZ, DB: tl.constexpr, BLOCK: tl.constexpr):
    """Per switched fact c: the sum over its changes of each change's weight times the mean summary
    of the state it arrives in."""
    c = tl.program_id(0)
    d = tl.program_id(1) * DB + tl.arange(0, DB)
    okd = d < DZ
    lo = tl.load(ptr + c)
    hi = tl.load(ptr + c + 1)
    acc = tl.zeros([BLOCK, DB], dtype=tl.float32)
    for i in range(lo, hi, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        m = idx < hi
        e = tl.load(cedge + idx, mask=m, other=0)
        w = tl.load(W + e, mask=m, other=0.0)
        k = tl.load(dst + e, mask=m, other=0)
        x = tl.load(M + k[:, None] * DZ + d[None, :], mask=m[:, None] & okd[None, :], other=0.0)
        acc += tl.where(m[:, None], w[:, None] * x, 0.0)
    tl.store(out + c * DZ + d, tl.sum(acc, 0), mask=okd)


@triton.jit
def _ev_pairs(W, evf, ptr, cedge, out, NF: tl.constexpr, NC: tl.constexpr, PP: tl.constexpr,
              BLOCK: tl.constexpr):  # fmt: skip
    """Per switched fact c: for every fact c2, the summed weight of the changes switching both."""
    c = tl.program_id(0)
    cols = tl.arange(0, PP)
    lo = tl.load(ptr + c)
    hi = tl.load(ptr + c + 1)
    acc = tl.zeros([PP], dtype=tl.float32)
    for i in range(lo, hi, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        m = idx < hi
        e = tl.load(cedge + idx, mask=m, other=0)
        w = tl.where(m, tl.load(W + e, mask=m, other=0.0), 0.0)
        for j in tl.static_range(NF):
            f = tl.load(evf + e * NF + j, mask=m, other=-1)
            acc += tl.sum(tl.where(f[:, None] == cols[None, :], w[:, None], 0.0), 0)
    tl.store(out + c * NC + cols, acc, mask=cols < NC)


@torch.no_grad()
def event_edge_sums(lists, evf, W, dst, M, n_facts: int):
    """(exact EM) sum_e W_e X_e'X_e and sum_e W_e X_e' M[dst_e] over the switched facts
    (n_facts x n_facts, n_facts x summary size), each in a fixed order of additions."""
    ptr, cedge = lists
    DZ = M.shape[1]
    Mc = M.float().contiguous()
    Wc = W.float().contiguous()
    pairs = torch.empty(n_facts, n_facts, device=W.device)
    means = torch.empty(n_facts, DZ, device=W.device)
    DB = min(64, triton.next_power_of_2(DZ))
    _ev_means[(n_facts, triton.cdiv(DZ, DB))](Wc, dst, Mc, ptr, cedge, means, DZ, DB=DB, BLOCK=128)
    _ev_pairs[(n_facts,)](Wc, evf, ptr, cedge, pairs, NF=evf.shape[1], NC=n_facts,
                          PP=triton.next_power_of_2(n_facts), BLOCK=128)  # fmt: skip
    return pairs, means


@triton.jit
def _add_arrivals(arr, sc, acc, E, B: tl.constexpr, BP: tl.constexpr, BLOCK: tl.constexpr):
    """acc[e] += sum over episode columns of arr[e, b] * sc[b], in one pass."""
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < E
    bb = tl.arange(0, BP)
    okb = bb < B
    m2 = ok[:, None] & okb[None, :]
    x = tl.load(arr + e[:, None] * B + bb[None, :], mask=m2, other=0.0)
    x = x * tl.load(sc + bb, mask=okb, other=0.0)[None, :]
    a = tl.load(acc + e, mask=ok, other=0.0)
    tl.store(acc + e, a + tl.sum(tl.where(m2, x, 0.0), 1), mask=ok)


@torch.no_grad()
def add_arrivals(arr, sc, acc):
    """``acc += (arr * sc[None]).sum(1)`` (E x B weights, B scales) without the temporaries."""
    E, B = arr.shape
    _add_arrivals[(triton.cdiv(E, BLOCK),)](arr, sc.float().contiguous(), acc, E, B=B,
                                            BP=triton.next_power_of_2(B), BLOCK=BLOCK)  # fmt: skip
