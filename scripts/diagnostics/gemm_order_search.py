"""Probe, round 2 (decision 32): search for the library's summation order in the frame sampler's
second and third matrix products.

Round 1 (``gemm_order_probe.py``) found the first product (frame x first layer) reproduced by a
plain running sum, and named the library kernels of the other two: ``sgemm_32x32_sliced1x4``
(the sum split across 4 warps) and cuBLAS's ``gemvx`` (a matrix-vector product split across
lanes). This searches a family of split orders for each, all expressible as:

- the terms are dealt to ``S`` groups in runs of ``v`` (term ``k`` to group ``(k // v) % S``);
- within a group, either one running sum, or (``sub``) ``v`` running sums, one per position in
  the run, combined in order at the end;
- each running sum adds by fused multiply-add (``fma``) or by separate multiply and add;
- the groups' sums are combined by a halving tree (group ``i`` takes ``i + S/2``, then ``i + S/4``
  ...: what a shuffle-down or shared-memory tree gives for the first lane), in order, or by a
  doubling tree (neighbours first).

For each product, at two values of the frame (one with 4 and one with 5 new units, if both
occur), prints every hypothesis that reproduces all outputs bit for bit, or the best few if none
does. GPU only; well under a minute.

    uv run python scripts/diagnostics/gemm_order_search.py [pair]
"""

import itertools
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from grounding.models.train import load_model

R = Path(__file__).resolve().parents[2]
pair = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "runs/pilot-grid-facts/pair-001"
fm = load_model(pair / "models/obs-joint", "cuda")
fm.eval()
j = fm.joint
d = fm.frame_size
n = 8192
gen = torch.Generator(device="cuda").manual_seed(0)
h = torch.randn(n, fm.embed.weight.shape[0], device="cuda", generator=gen)
plan, wo = fm._sample_plan()

SRC = r"""
extern "C" __global__ void hyp(const float* A, const float* B, float* C, int M, int K, int N,
                               int S, int v, int sub, int fma, int comb) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)M * N) return;
    int m = i / N, c = i % N;
    const float* a = A + (long)m * K;
    const float* b = B + (long)c * K;
    float g[128];
    for (int s = 0; s < S; ++s) {
        float acc[32];
        int na = sub ? v : 1;
        for (int q = 0; q < na; ++q) acc[q] = 0.0f;
        for (int k = 0; k < K; ++k) {
            if ((k / v) % S != s) continue;
            int q = sub ? (k % v) : 0;
            acc[q] = fma ? fmaf(a[k], b[k], acc[q]) : __fadd_rn(acc[q], __fmul_rn(a[k], b[k]));
        }
        for (int q = 1; q < na; ++q) acc[0] = acc[0] + acc[q];
        g[s] = acc[0];
    }
    float r;
    if (comb == 0) {                 // halving tree
        for (int off = S / 2; off > 0; off /= 2)
            for (int s = 0; s < off; ++s) g[s] = g[s] + g[s + off];
        r = g[0];
    } else if (comb == 1) {          // in order
        r = g[0];
        for (int s = 1; s < S; ++s) r = r + g[s];
    } else {                         // doubling tree
        for (int w = 1; w < S; w *= 2)
            for (int s = 0; s + w < S; s += 2 * w) g[s] = g[s] + g[s + w];
        r = g[0];
    }
    C[i] = r;
}
"""
kernel = torch.cuda._compile_kernel(SRC, "hyp")
HYPS = [
    (S, v, sub, fma, comb)
    for S, v, sub, fma, comb in itertools.product(
        (1, 2, 4, 8, 16, 32, 64, 128), (1, 2, 4, 8, 16, 32, 64, 128), (0, 1), (1, 0), (0, 1, 2)
    )
    if not (S == 1 and comb) and not (v == 1 and sub) and not (sub and v > 32)
]
COMB = ("halving", "in order", "doubling")


def state_at(stop):
    with torch.no_grad():
        x = torch.zeros(n, d, device="cuda")
        c1, c2, co = j.c1(h), j.c2(h), j.co(h)
        a1 = torch.zeros(n, j.l1.weight.shape[0], device="cuda")
        a2 = torch.zeros(n, j.l2.weight.shape[0], device="cuda")
        g = torch.Generator(device="cuda").manual_seed(1)
        for v in range(stop):
            g1, w1g, b1g, g2, w2g, b2g = plan[v]
            if g1 is not None:
                a1[:, g1] = F.gelu(x @ w1g.T + b1g + c1[:, g1])
            if g2 is not None:
                a2[:, g2] = F.gelu(a1 @ w2g.T + b2g + c2[:, g2])
            logit = a2 @ wo[v] + j.out.bias[v] + co[:, v]
            x[:, v] = (torch.rand(n, device="cuda", generator=g) < torch.sigmoid(logit)).float()
        return a1, a2


sizes = {}
for v in range(1, d):
    g2 = plan[v][3]
    if g2 is not None and plan[v][0] is not None:
        sizes.setdefault(len(g2), v)
# The first product is also tested late in the frame, where its units have most terms.
late = [v for v in (130, 200, d - 1) if v < d and plan[v][0] is not None]
for size, v in sorted(sizes.items()) + [(None, v) for v in late]:
    a1, a2 = state_at(v)
    w2g = plan[v][4]
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        lib2 = a1 @ w2g.T
        lib3 = (a2 @ wo[v])[:, None]
        torch.cuda.synchronize()
    names = [e.key[:70] for e in prof.key_averages() if e.self_device_time_total > 0]
    print(f"\nvalue {v} ({size} new second-layer units); kernels: {names}", flush=True)
    # The first product with a dense random frame: the sampler's real frames have so few ones
    # that most orders give the same sums, so they can't tell orders apart.
    g1, w1g = plan[v][0], plan[v][1]
    xd = (torch.rand(n, d, device="cuda", generator=gen) < 0.5).float()
    with profile(activities=[ProfilerActivity.CUDA]) as prof1:
        lib1 = xd @ w1g.T
        torch.cuda.synchronize()
    names1 = [e.key[:70] for e in prof1.key_averages() if e.self_device_time_total > 0]
    print(f"  first product ({len(g1)} units), dense frame; kernels: {names1}", flush=True)
    for label, A, B, ref in (
        ("frame x first layer (dense)", xd, w1g, lib1),
        ("first x second layer", a1, w2g, lib2),
        ("second layer x output", a2, wo[v][None], lib3),
    ):
        A, B = A.contiguous(), B.contiguous()
        M, K = A.shape
        N = B.shape[0]
        rows = min(M, 1024)  # enough outputs to tell orders apart, and fast
        A, ref = A[:rows].contiguous(), ref[:rows]
        scores = []
        # Also contiguous chunks: K split into S runs of ceil(K / S) (as a kernel splitting the
        # sum across S slices of the K dimension would), for S up to 8.
        chunked = [
            (S, -(-K // S), 0, fma, comb)
            for S in range(2, 9)
            for fma in (1, 0)
            for comb in (0, 1, 2)
        ]
        for S, vv, sub, fma, comb in HYPS + chunked:
            out = torch.empty(rows, N, device="cuda")
            kernel(
                grid=((rows * N + 127) // 128, 1, 1),
                block=(128, 1, 1),
                args=[A, B, out, rows, K, N, S, vv, sub, fma, comb],
            )
            torch.cuda.synchronize()
            scores.append((int((out == ref).sum()), (S, vv, sub, fma, comb)))
        scores.sort(key=lambda s: -s[0])
        full = [s for s in scores if s[0] == rows * N]
        print(f"  {label} ({rows} x {K} times {K} x {N}):")
        for same, (S, vv, sub, fma, comb) in full or scores[:5]:
            print(
                f"    {'MATCH' if same == rows * N else 'best '} {same}/{rows * N}: S={S} v={vv} "
                f"sub={sub} fma={fma} combine={COMB[comb]}",
                flush=True,
            )
