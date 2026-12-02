"""The split step's log-likelihood with its row reductions fused (decision 32).

``latent._loglik_fused`` makes about 13 passes over each chunk x views matrix (190 MB at a real
split step's size): it writes the log terms ``t``, reads them for the row maxima, writes two sets
of exponentials and reads each for a row sum, then writes the responsibilities. Here the log
terms are never stored: each pass recomputes them from the matrix product ``ZA @ MA.T`` with the
same formula (the same operations in the same order, so the same numbers), and

1. one kernel finds each row's maximum of ``t`` (a maximum doesn't depend on order);
2. one kernel computes both exponentials and both row sums, adding in the exact order of
   PyTorch's own row sum (``ATen/native/cuda/Reduce.cuh``: one block of 32 x 16 threads per row,
   four-float vector loads after a head of unaligned elements, four running sums per thread,
   stride 512 vectors, a tail, a warp shuffle-down tree, then a tree across the 16 warps;
   reproduced bit for bit by ``scripts/diagnostics/reduce_order_probe.py``);
3. one fused element-wise kernel writes the responsibilities.

About 7 passes instead of 13, with every number the same (``scripts/diagnostics/
loglik_rows_exact.py``). The transcription holds only for the configuration PyTorch picks for
these shapes (at least 8,161 views, at least 16 rows, no split across blocks); other shapes use
``_loglik_fused``.
"""

from __future__ import annotations

import os

import torch

SRC = r"""
__device__ __forceinline__ float tterm(float X, float hsq, float m2h, float logp) {
    return logp - ((hsq - X) + m2h);
}

extern "C" __global__ void row_max(const float* __restrict__ G, const float* __restrict__ hsq,
                                   const float* __restrict__ m2h, const float* __restrict__ logp,
                                   float* __restrict__ out, int rows, int K) {
    __shared__ float sh[512];
    int row = blockIdx.x;
    int tid = threadIdx.x + threadIdx.y * 32;
    const float* g = G + (long)row * K;
    float h = hsq[row];
    float m = -__int_as_float(0x7f800000);  // minus infinity
    for (int k = tid; k < K; k += 512) {
        float t = tterm(g[k], h, m2h[k], logp[k]);
        if (isnan(t) || t > m) m = isnan(m) ? m : t;
    }
    sh[tid] = m;
    __syncthreads();
    for (int off = 256; off > 0; off >>= 1) {
        if (tid < off) {
            float o = sh[tid + off];
            float a = sh[tid];
            if (isnan(o) || o > a) sh[tid] = isnan(a) ? a : o;
        }
        __syncthreads();
    }
    if (tid == 0) out[row] = sh[0];
}

// Both row sums, each in PyTorch's order for a float32 row sum of this shape (see the module).
extern "C" __global__ void row_sums(const float* __restrict__ G, const float* __restrict__ hsq,
                                    const float* __restrict__ m2h, const float* __restrict__ logp,
                                    const float* __restrict__ normp,
                                    const float* __restrict__ m_lp, const float* __restrict__ m_t,
                                    float* __restrict__ s_lp, float* __restrict__ s_t,
                                    int rows, int K) {
    __shared__ float sha[16 * 32];
    __shared__ float shb[16 * 32];
    int row = blockIdx.x;
    int lane = threadIdx.x, warp = threadIdx.y;
    const float norm = normp[0];
    const float h = hsq[row], ml = m_lp[row], mt = m_t[row];
    long rowbase = (long)row * K;   // element offset of the row in an aligned contiguous array
    int end = K;
    float va = 0.0f, vb = 0.0f;
    int shift = (int)(rowbase % 4);
    long base = rowbase;            // element index of data[0]
    const bool tail_ok = (warp == 0);
#define TERM(idx, A, B) do { long i_ = (idx); int k_ = (int)(i_ - rowbase); \
        float t_ = tterm(G[i_], h, m2h[k_], logp[k_]); \
        A = expf((t_ + norm) - ml); B = expf(t_ - mt); } while (0)
    if (shift > 0) {
        base -= shift;
        end += shift;
        if (lane >= shift && lane < 4 && tail_ok) {
            float a, b;
            TERM(base + lane, a, b);
            va = va + a;
            vb = vb + b;
        }
        end -= 4;
        base += 4;
        shift = 4 - shift;
    }
    int idx = lane + warp * 32;
    float aa[4], bb[4];
    aa[0] = va; bb[0] = vb;
    for (int i = 1; i < 4; ++i) { aa[i] = 0.0f; bb[i] = 0.0f; }
    while (idx * 4 + 3 < end) {
        for (int i = 0; i < 4; ++i) {
            float a, b;
            TERM(base + idx * 4 + i, a, b);
            aa[i] = aa[i] + a;
            bb[i] = bb[i] + b;
        }
        idx += 512;
    }
    int tail_start = end - end % 4;
    if (tail_ok) {
        int t = tail_start + lane;
        if (t < end) {
            float a, b;
            TERM(base + t, a, b);
            aa[0] = aa[0] + a;
            bb[0] = bb[0] + b;
        }
    }
    for (int i = 1; i < 4; ++i) { aa[0] = aa[0] + aa[i]; bb[0] = bb[0] + bb[i]; }
    float a = aa[0], b = bb[0];
    for (int off = 16; off > 0; off >>= 1) {
        a = a + __shfl_down_sync(0xffffffff, a, off);
        b = b + __shfl_down_sync(0xffffffff, b, off);
    }
    sha[lane + warp * 32] = a;
    shb[lane + warp * 32] = b;
    for (int off = 8; off > 0; off >>= 1) {
        __syncthreads();
        if (warp < off) {
            a = a + sha[lane + (warp + off) * 32];
            b = b + shb[lane + (warp + off) * 32];
            sha[lane + warp * 32] = a;
            shb[lane + warp * 32] = b;
        }
    }
    if (lane == 0 && warp == 0) { s_lp[row] = a; s_t[row] = b; }
}

// The responsibilities' column sums and their product with the summaries, without storing them
// (LATENT_COLS=1): one thread per column, the chunk's rows in order. The column sum in PyTorch's
// order for this shape (Reduce.cuh: 16 warps, each taking every 16th row into 4 running sums in
// turn, combined in order, then a tree across the warps: classes row % 16 and (row / 16) % 4);
// the product in the library's (sgemm_64x64_nt: two runs of rows, split at ``split``, each a
// running fused multiply-add sum, then added). Each responsibility is recomputed with the formula
// the stored ones were made with: exp((logp - ((hsq - X) + m2h)) - lse).
extern "C" __global__ void col_pass(const float* __restrict__ G, const float* __restrict__ hsq,
                                    const float* __restrict__ m2h, const float* __restrict__ logp,
                                    const float* __restrict__ lse, const float* __restrict__ zc,
                                    float* __restrict__ csum, float* __restrict__ rz,
                                    int rows, int K, int split) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const float lp = logp[k], mk = m2h[k];
    float acc[64];
    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
    float s[64];
    for (int d = 0; d < 64; ++d) s[d] = 0.0f;
    for (int row = 0; row < rows; ++row) {
        if (row == split) {  // the first run of rows is done: keep its sums, start the second
            for (int d = 0; d < 64; ++d) { rz[(long)k * 64 + d] = s[d]; s[d] = 0.0f; }
        }
        float r = expf((lp - ((hsq[row] - G[(long)row * K + k]) + mk)) - lse[row]);
        int cls = (row % 16) * 4 + (row / 16) % 4;
        acc[cls] = acc[cls] + r;
        const float* z = zc + (long)row * 64;
        for (int d = 0; d < 64; ++d) s[d] = fmaf(r, z[d], s[d]);
    }
    if (split < rows) {
        for (int d = 0; d < 64; ++d) rz[(long)k * 64 + d] = rz[(long)k * 64 + d] + s[d];
    } else {
        for (int d = 0; d < 64; ++d) rz[(long)k * 64 + d] = s[d];
    }
    float v[16];
    for (int y = 0; y < 16; ++y)
        v[y] = ((acc[y * 4] + acc[y * 4 + 1]) + acc[y * 4 + 2]) + acc[y * 4 + 3];
    for (int off = 8; off > 0; off >>= 1)
        for (int y = 0; y < off; ++y) v[y] = v[y] + v[y + off];
    csum[k] = v[0];
}
"""

_K: dict = {}


def _kernels() -> dict:
    if not _K:
        from torch.cuda.jiterator import _create_jit_fn

        _K["max"] = torch.cuda._compile_kernel(SRC, "row_max", nvcc_options=["--fmad=false"])
        _K["sums"] = torch.cuda._compile_kernel(SRC, "row_sums", nvcc_options=["--fmad=false"])
        _K["cols"] = torch.cuda._compile_kernel(SRC, "col_pass", nvcc_options=["--fmad=false"])
        _K["r"] = _create_jit_fn(
            "template <typename T> T resp(T X, T hsq, T m2h, T logp, T lse) {"
            " return exp((logp - ((hsq - X) + m2h)) - lse); }"
        )
    return _K


# The column pass (LATENT_COLS=1; off until checked bit for bit against the stored path).
COLS = os.environ.get("LATENT_COLS") == "1"


# The library's order for the product over a chunk's rows is known for full chunks of 2,048 rows
# only (two runs of 1,024: split_order_probe.py); shorter last chunks (it splits them otherwise)
# keep the stored responsibilities.
FULL_CHUNK = 2048


def rz_split(rows: int) -> int:
    return rows // 2


def applies(rows: int, K: int) -> bool:
    """Whether PyTorch's row sum takes the configuration transcribed here for this shape."""
    return K >= 8161 and rows >= 16 and K < 130_000


def _finite_or_zero(m: torch.Tensor) -> torch.Tensor:
    return m.masked_fill(m.abs() == float("inf"), 0)


def loglik_rows(z, views, logp, g, chunk: int):
    """``latent._loglik_fused`` (temperature 1, on the GPU), bit for bit, in fewer passes."""
    k = _kernels()
    M = g.mean(views)
    MA = M @ g.A
    m2h = (0.5 * (MA * MA).sum(1)).contiguous()
    logp = logp.contiguous()
    norm = torch.as_tensor(g.norm, dtype=torch.float32, device=z.device).reshape(1)
    total = torch.zeros((), dtype=torch.float64, device=z.device)
    R_sum = torch.zeros(len(views), device=z.device)
    RZ = torch.zeros(len(views), z.shape[1], device=z.device)
    K = len(views)
    for i in range(0, len(z), chunk):
        zc = z[i : i + chunk]
        ZA = zc @ g.A
        hsq = 0.5 * (ZA * ZA).sum(1, keepdim=True)
        X = (ZA @ MA.T).contiguous()
        rows = X.shape[0]
        hs = hsq.reshape(-1).contiguous()
        m_t = torch.empty(rows, device=z.device)
        k["max"](grid=(rows, 1, 1), block=(32, 16, 1), args=[X, hs, m2h, logp, m_t, rows, K])
        m_t = m_t[:, None]
        m_lp = _finite_or_zero(m_t + g.norm)
        m_t = _finite_or_zero(m_t)
        s_lp = torch.empty(rows, device=z.device)
        s_t = torch.empty(rows, device=z.device)
        k["sums"](
            grid=(rows, 1, 1),
            block=(32, 16, 1),
            args=[
                X,
                hs,
                m2h,
                logp,
                norm,
                m_lp.reshape(-1).contiguous(),
                m_t.reshape(-1).contiguous(),
                s_lp,
                s_t,
                rows,
                K,
            ],
        )
        ll = s_lp.log_().add_(m_lp[:, 0])
        lse_t = s_t[:, None].log_().add_(m_t)
        total = total + ll.sum().double()
        if COLS and zc.shape[1] == 64 and rows == FULL_CHUNK:
            csum = torch.empty(K, device=z.device)
            rz = torch.empty(K, 64, device=z.device)
            k["cols"](
                grid=((K + 127) // 128, 1, 1),
                block=(128, 1, 1),
                args=[
                    X,
                    hs,
                    m2h,
                    logp,
                    lse_t.reshape(-1).contiguous(),
                    zc.contiguous(),
                    csum,
                    rz,
                    rows,
                    K,
                    rz_split(rows),
                ],
            )
            R_sum += csum
            RZ += rz
        else:
            r = k["r"](X, hsq, m2h[None], logp[None], lse_t)
            R_sum += r.sum(0)
            RZ += r.T @ zc
    return float(total) / len(z), R_sum, RZ
