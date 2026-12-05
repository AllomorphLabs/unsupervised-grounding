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
// order (Reduce.cuh: BH warps, each taking every BH-th row into 4 running sums in turn, combined
// in order, then a tree across the warps: classes row % BH and (row / BH) % 4; BH is 16 when one
// column a thread, 8 when two); the product in the library's (a running fused multiply-add sum
// over the rows, or two, split at ``split``, then added). Each responsibility is recomputed with
// the formula the stored ones were made with: exp((logp - ((hsq - X) + m2h)) - lse). Which
// configuration the library takes depends on the shape, so it is found by comparison
// (``loglik_rows``).
extern "C" __global__ void col_pass(const float* __restrict__ G, const float* __restrict__ hsq,
                                    const float* __restrict__ m2h, const float* __restrict__ logp,
                                    const float* __restrict__ lse, const float* __restrict__ zc,
                                    float* __restrict__ csum, float* __restrict__ rz,
                                    int rows, int K, int split, int BH) {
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
        int cls = (row % BH) * 4 + (row / BH) % 4;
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
    for (int y = 0; y < BH; ++y)
        v[y] = ((acc[y * 4] + acc[y * 4 + 1]) + acc[y * 4 + 2]) + acc[y * 4 + 3];
    for (int off = BH / 2; off > 0; off >>= 1)
        for (int y = 0; y < off; ++y) v[y] = v[y] + v[y + off];
    csum[k] = v[0];
}

// col_pass with the work spread out: a block of 32 columns x 4 groups of 16 summary dimensions
// (threadIdx.y), so each thread keeps 16 running products instead of 64, and the column sum's
// classes (fixed BH, rows taken in whole rounds of 4 BH) are indexed statically, so its 4 BH
// running sums stay in registers; only group 0 keeps them. The same sums in the same orders as
// col_pass. ``split`` must be ``rows`` or a multiple of 4 BH.
template <int BH>
__device__ __forceinline__ void col2_body(const float* __restrict__ G,
        const float* __restrict__ hsq, const float* __restrict__ m2h,
        const float* __restrict__ logp, const float* __restrict__ lse,
        const float* __restrict__ zc, float* __restrict__ csum, float* __restrict__ rz,
        int rows, int K, int split) {
    const int k = blockIdx.x * 32 + threadIdx.x, g = threadIdx.y;
    if (k >= K) return;
    const float lp = logp[k], mk = m2h[k];
    float acc[4 * BH];
    #pragma unroll
    for (int i = 0; i < 4 * BH; ++i) acc[i] = 0.0f;
    float s[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) s[d] = 0.0f;
    float* out = rz + (long)k * 64 + g * 16;
    for (int base = 0; base < rows; base += 4 * BH) {
        if (base == split) {  // the first run of rows is done: keep its sums, start the second
            #pragma unroll
            for (int d = 0; d < 16; ++d) { out[d] = s[d]; s[d] = 0.0f; }
        }
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int y = 0; y < BH; ++y) {
                const int row = base + a * BH + y;
                if (row < rows) {
                    float r = expf((lp - ((hsq[row] - G[(long)row * K + k]) + mk)) - lse[row]);
                    if (g == 0) acc[y * 4 + a] = acc[y * 4 + a] + r;
                    const float* z = zc + (long)row * 64 + g * 16;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) s[d] = fmaf(r, z[d], s[d]);
                }
            }
        }
    }
    if (split < rows) {
        #pragma unroll
        for (int d = 0; d < 16; ++d) out[d] = out[d] + s[d];
    } else {
        #pragma unroll
        for (int d = 0; d < 16; ++d) out[d] = s[d];
    }
    if (g == 0) {
        float v[BH];
        #pragma unroll
        for (int y = 0; y < BH; ++y)
            v[y] = ((acc[y * 4] + acc[y * 4 + 1]) + acc[y * 4 + 2]) + acc[y * 4 + 3];
        #pragma unroll
        for (int off = BH / 2; off > 0; off >>= 1) {
            #pragma unroll
            for (int y = 0; y < off; ++y) v[y] = v[y] + v[y + off];
        }
        csum[k] = v[0];
    }
}

#define COLS2_ARGS const float* __restrict__ G, const float* __restrict__ hsq, \
    const float* __restrict__ m2h, const float* __restrict__ logp, const float* __restrict__ lse, \
    const float* __restrict__ zc, float* __restrict__ csum, float* __restrict__ rz, int rows, \
    int K, int split
extern "C" __global__ void col_pass2_16(COLS2_ARGS) {
    col2_body<16>(G, hsq, m2h, logp, lse, zc, csum, rz, rows, K, split);
}
extern "C" __global__ void col_pass2_8(COLS2_ARGS) {
    col2_body<8>(G, hsq, m2h, logp, lse, zc, csum, rz, rows, K, split);
}
extern "C" __global__ void col_pass2_4(COLS2_ARGS) {
    col2_body<4>(G, hsq, m2h, logp, lse, zc, csum, rz, rows, K, split);
}
"""

_K: dict = {}


def _kernels() -> dict:
    if not _K:
        from torch.cuda.jiterator import _create_jit_fn

        _K["max"] = torch.cuda._compile_kernel(SRC, "row_max", nvcc_options=["--fmad=false"])
        _K["sums"] = torch.cuda._compile_kernel(SRC, "row_sums", nvcc_options=["--fmad=false"])
        _K["cols"] = torch.cuda._compile_kernel(SRC, "col_pass", nvcc_options=["--fmad=false"])
        for bh in (16, 8, 4):
            _K[f"cols2_{bh}"] = torch.cuda._compile_kernel(
                SRC, f"col_pass2_{bh}", nvcc_options=["--fmad=false"]
            )
        _K["r"] = _create_jit_fn(
            "template <typename T> T resp(T X, T hsq, T m2h, T logp, T lse) {"
            " return exp((logp - ((hsq - X) + m2h)) - lse); }"
        )
    return _K


# The column pass (LATENT_COLS=1; off until a whole split step is checked bit for bit). For each
# shape (rows, views) it is used only once a comparison on the first chunk of that shape has found
# a configuration that gives every column sum and every product exactly as the stored path does
# (``_cols_config``); otherwise that shape keeps the stored path.
COLS = os.environ.get("LATENT_COLS") == "1"
_COLS_FOUND: dict = {}


# The library's order for the product over a chunk's rows is known for full chunks of 2,048 rows
# only (two runs of 1,024: split_order_probe.py); shorter last chunks (it splits them otherwise)
# keep the stored responsibilities.
FULL_CHUNK = 2048


def rz_split(rows: int) -> int:
    return rows // 2


def _target_blocks() -> int:
    """The number of blocks PyTorch's reductions aim to fill the GPU with (``Reduce.cuh``:
    multiprocessors x blocks of 512 threads each can hold)."""
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return p.multi_processor_count * (p.max_threads_per_multi_processor // 512)


def applies(rows: int, K: int) -> bool:
    """Whether PyTorch's row sum takes the configuration transcribed here for this shape.

    From 130,561 views each thread has at least 256 values to add, and PyTorch would split a row
    across blocks (a different order) if there were no more rows than its target number of blocks;
    with more rows than that it keeps one block a row, as here (checked bit for bit at the main
    worlds' 122,902 and 241,205 views: ``loglik_rows_exact.py``)."""
    if K < 8161 or rows < 16:
        return False
    return K < 130_561 or rows > _target_blocks()


def _finite_or_zero(m: torch.Tensor) -> torch.Tensor:
    return m.masked_fill(m.abs() == float("inf"), 0)


COLS2 = os.environ.get("LATENT_COLS2", "1") == "1"  # the spread-out column pass, where it applies


def _cols(k, X, hs, m2h, logp, lse_t, zc, rows, K, split, BH):
    csum = torch.empty(K, device=X.device)
    rz = torch.empty(K, 64, device=X.device)
    lse = lse_t.reshape(-1).contiguous()
    if COLS2 and (split == rows or split % (4 * BH) == 0):
        k[f"cols2_{BH}"](
            grid=((K + 31) // 32, 1, 1),
            block=(32, 4, 1),
            args=[X, hs, m2h, logp, lse, zc.contiguous(), csum, rz, rows, K, split],
        )
        return csum, rz
    k["cols"](
        grid=((K + 127) // 128, 1, 1),
        block=(128, 1, 1),
        args=[X, hs, m2h, logp, lse, zc.contiguous(), csum, rz, rows, K, split, BH],
    )
    return csum, rz


def _cols_config(k, X, hs, hsq, m2h, logp, lse_t, zc, rows, K):
    """The column pass's configuration (product split, warps of the column sum) that gives this
    chunk's column sums and products bit for bit as the stored path does, or None."""
    r = k["r"](X, hsq, m2h[None], logp[None], lse_t)
    want_s, want_z = r.sum(0), r.T @ zc
    del r
    for split in (rows, rows // 2):
        for BH in (16, 8, 4):
            cs, rz = _cols(k, X, hs, m2h, logp, lse_t, zc, rows, K, split, BH)
            if torch.equal(cs, want_s) and torch.equal(rz, want_z):
                return split, BH
    return None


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
        conf = None
        if COLS and zc.shape[1] == 64 and rows >= 256:
            key = (rows, K)
            if key not in _COLS_FOUND:
                _COLS_FOUND[key] = _cols_config(k, X, hs, hsq, m2h, logp, lse_t, zc, rows, K)
            conf = _COLS_FOUND[key]
        if conf is not None:
            csum, rz = _cols(k, X, hs, m2h, logp, lse_t, zc, rows, K, *conf)
            R_sum += csum
            RZ += rz
        else:
            r = k["r"](X, hsq, m2h[None], logp[None], lse_t)
            R_sum += r.sum(0)
            RZ += r.T @ zc
    return float(total) / len(z), R_sum, RZ
