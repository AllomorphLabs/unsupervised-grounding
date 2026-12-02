"""The edit proposals' frame-model pass, once per distinct particle (decision 32).

Each filter step scores about 10 edited frames for each of 6,144 particles with
``FrameModel.log_prob_next``: the joint head over about 61,000 rows. Its three context projections
are the same for a particle's 10 rows, and after resampling only about 15% of particles are
distinct, so most of this work repeats. The library's products can't be run on fewer rows and
give the same bits (their order depends on the number of rows), but at this shape every one of
them forms each output as one running multiply-add sum over its inputs, in order, with the bias
added after (``scripts/diagnostics/lognext_order_probe.py``). A tiled kernel that sums in that
order gives each row the same bits whatever the number of rows. So the logits are computed here
for the rows given (one particle's context for each block of ``ne`` edited frames), copied out to
every row, and PyTorch's own loss and row sum are then applied at the original shape.

Masked weights are exactly zero and add nothing to a running sum (``fmaf(a, 0, s) == s`` for any
finite ``a`` and non-zero ``s``; a zero ``s`` stays a zero, and only its sign could differ, which
adding a non-zero bias erases), so each tile of outputs visits only its range of inputs with
non-zero weights. Checked bit for bit by
``scripts/diagnostics/lognext_kernel_exact.py``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SRC = r"""
__device__ __forceinline__ float gelu(float s) {
    return s * 0.5f * (1.0f + erff(s * 0.70710678118654752440f));
}
// C[m, n] = sum_k A[m, k] * B[n, k] as one running fused multiply-add sum in order of k, then
// (+ bias[n]); mode 1: gelu(that + X[m / ne, n]); mode 2: that + X[m / ne, n]. Tiles of 64 x 64
// outputs, 16 inputs at a time; thread (ty, tx) holds rows ty*4.., columns tx*4.. of its tile.
// KLO/KHI: per tile of 64 columns, the range of k with any non-zero weight.
extern "C" __global__ void seq_gemm(const float* __restrict__ A, const float* __restrict__ B,
                                    const float* __restrict__ bias,
                                    const int* __restrict__ KLO, const int* __restrict__ KHI,
                                    const float* __restrict__ X, int ne, int mode,
                                    float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[16][64 + 4];
    __shared__ float Bs[16][64 + 4];
    const int tx = threadIdx.x, ty = threadIdx.y, t = ty * 16 + tx;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    const int klo = KLO[blockIdx.x] & ~15, khi = KHI[blockIdx.x];
    for (int k0 = klo; k0 < khi; k0 += 16) {
        // 64 x 16 of each operand: thread t loads 4 of each (row t / 4, inputs (t % 4) * 4..)
        {
            int r = t >> 2, c = (t & 3) * 4;
            for (int e = 0; e < 4; ++e) {
                int k = k0 + c + e;
                int m = m0 + r, n = n0 + r;
                As[c + e][r] = (m < M && k < K) ? A[(long)m * K + k] : 0.0f;
                Bs[c + e][r] = (n < N && k < K) ? B[(long)n * K + k] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty * 4 + i];
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx * 4 + j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        int m = m0 + ty * 4 + i;
        if (m >= M) continue;
        for (int j = 0; j < 4; ++j) {
            int n = n0 + tx * 4 + j;
            if (n >= N) continue;
            float s = acc[i][j] + bias[n];
            if (mode) s = s + X[(long)(m / ne) * N + n];
            if (mode == 1) s = gelu(s);
            C[(long)m * N + n] = s;
        }
    }
}
"""

_K: dict = {}


def _kernel():
    if "k" not in _K:
        _K["k"] = torch.cuda._compile_kernel(SRC, "seq_gemm", nvcc_options=["--fmad=false"])
    return _K["k"]


def _ranges(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per tile of 64 output columns, the first and one past the last input with a non-zero
    weight (an empty tile: 0, 0)."""
    N, K = W.shape
    nz = W != 0
    lo, hi = [], []
    for n0 in range(0, N, 64):
        ks = nz[n0 : n0 + 64].any(0).nonzero().flatten()
        lo.append(int(ks[0]) if len(ks) else 0)
        hi.append(int(ks[-1]) + 1 if len(ks) else 0)
    dev = W.device
    return (
        torch.tensor(lo, dtype=torch.int32, device=dev),
        torch.tensor(hi, dtype=torch.int32, device=dev),
    )


def plan(fm) -> dict:
    """The joint head's weights as the library uses them (masked weights as ``weight * mask``),
    with each layer's input ranges; made once per model."""
    p = getattr(fm, "_lognext_plan", None)
    if p is None:
        j = fm.joint
        p = {}
        for name, lin in (("c1", j.c1), ("c2", j.c2), ("co", j.co)):
            W = lin.weight.detach().contiguous()
            p[name] = (W, lin.bias.detach().contiguous(), *_ranges(W))
        for name, lin in (("l1", j.l1), ("l2", j.l2), ("out", j.out)):
            W = (lin.weight * lin.mask).detach().contiguous()
            p[name] = (W, lin.bias.detach().contiguous(), *_ranges(W))
        fm._lognext_plan = p
    return p


def _gemm(A, layer, X=None, ne=1, mode=0):
    W, b, lo, hi = layer
    M, K = A.shape
    N = W.shape[0]
    C = torch.empty(M, N, device=A.device)
    if M == 0:
        return C
    _kernel()(
        grid=((N + 63) // 64, (M + 63) // 64, 1),
        block=(16, 16, 1),
        args=[A.contiguous(), W, b, lo, hi, X if X is not None else b, ne, mode, C, M, N, K],
    )
    return C


@torch.no_grad()
def logits(fm, h: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    """``fm.next_logits(h.repeat_interleave(ne, 0), nxt)`` for ``ne = len(nxt) // len(h)``: the
    contexts' projections once per row of ``h``, the masked layers once per row of ``nxt``."""
    p = plan(fm)
    ne = len(nxt) // max(len(h), 1)
    h = h.contiguous()
    c1, c2, co = (_gemm(h, p[k]) for k in ("c1", "c2", "co"))
    a1 = _gemm(nxt, p["l1"], c1, ne, 1)
    a2 = _gemm(a1, p["l2"], c2, ne, 1)
    return _gemm(a2, p["out"], co, ne, 2)


def supported(fm, h: torch.Tensor) -> bool:
    return getattr(fm, "joint", None) is not None and h.is_cuda


def log_prob(logits: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    """``FrameModel.log_prob_next``'s last step, from the logits."""
    return -F.binary_cross_entropy_with_logits(logits, nxt, reduction="none").sum(-1)
