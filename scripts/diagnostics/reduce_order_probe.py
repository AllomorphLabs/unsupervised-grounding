"""Probe (decision 32): can our own kernel reproduce ``torch.sum`` along rows bit for bit?

The split step's log-likelihood sums exponentials along each row of a chunk x views matrix
(2,048 x about 23,000). Fusing those sums with the steps that make their terms would cut the
step's memory traffic roughly in half, and is exact only if the fused kernel adds the terms in
PyTorch's own order. That order is fixed by PyTorch's reduction code (``ATen/native/cuda/
Reduce.cuh``, shipped with the install): for a row sum over the contiguous dimension, one block
of 32 x 16 threads per row (here); vectorised loads of ``vec`` floats, with a head of unaligned
elements taken first by lanes of the first warp; ``vec`` running sums per thread, stride 512
vectors; a tail taken by the first warp; the running sums combined in order; then a warp
shuffle-down tree (offsets 16 to 1) and a tree across the 16 warps (offsets 8 to 1).

This transcribes that, for ``vec`` = 4 and 8 (which one ``torch.sum`` uses for float32 isn't in
the headers), and compares with ``torch.sum(x, 1)`` on random and exponentiated data at the
real width and at a few others. GPU only; seconds.

    uv run python scripts/diagnostics/reduce_order_probe.py
"""

import torch

SRC = r"""
template <int VEC>
__device__ void row_sum(const float* x, float* out, int rows, int cols) {
    __shared__ float shared[16 * 32];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* data = x + (long)row * cols;
    int lane = threadIdx.x, warp = threadIdx.y;
    int end = cols;
    float value = 0.0f;
    const int align_elements = VEC;  // alignof(aligned_vector<float, VEC>) / sizeof(float)
    int shift = (int)(((unsigned long long)data) % (align_elements * 4) / 4);
    bool tail_ok = (warp == 0);      // should_reduce_tail: block_y reduce, no global reduce
    if (shift > 0) {
        data -= shift;
        end += shift;
        if (lane >= shift && lane < align_elements && tail_ok) value = value + data[lane];
        end -= align_elements;
        data += align_elements;
        shift = align_elements - shift;
    }
    int idx = lane * 1 + warp * 32;  // input_idx: input_mult = {1, 32, 0}
    const int stride = 512;          // step_input
    float acc[VEC];
    acc[0] = value;
    for (int i = 1; i < VEC; ++i) acc[i] = 0.0f;
    while (idx * VEC + VEC - 1 < end) {
        for (int i = 0; i < VEC; ++i) acc[i] = acc[i] + data[idx * VEC + i];
        idx += stride;
    }
    int tail_start = end - end % VEC;
    if (tail_ok) {
        int t = tail_start + lane;
        if (t < end) acc[0] = acc[0] + data[t];
    }
    for (int i = 1; i < VEC; ++i) acc[0] = acc[0] + acc[i];
    float v = acc[0];
    for (int off = 16; off > 0; off >>= 1) v = v + __shfl_down_sync(0xffffffff, v, off);
    shared[lane + warp * 32] = v;
    for (int off = 8; off > 0; off >>= 1) {
        __syncthreads();
        if (warp < off) {
            v = v + shared[lane + (warp + off) * 32];
            shared[lane + warp * 32] = v;
        }
    }
    if (lane == 0 && warp == 0) out[row] = v;
}
extern "C" __global__ void row_sum4(const float* x, float* out, int rows, int cols) {
    row_sum<4>(x, out, rows, cols);
}
extern "C" __global__ void row_sum8(const float* x, float* out, int rows, int cols) {
    row_sum<8>(x, out, rows, cols);
}
"""
kernels = {v: torch.cuda._compile_kernel(SRC, f"row_sum{v}") for v in (4, 8)}
gen = torch.Generator(device="cuda").manual_seed(0)
print(
    f"device: {torch.cuda.get_device_name()}, "
    f"{torch.cuda.get_device_properties(0).multi_processor_count} SMs"
)
for cols in (23183, 23184, 20000, 4096):
    for kind in ("randn", "exp"):
        x = torch.randn(2048, cols, device="cuda", generator=gen)
        if kind == "exp":
            x = torch.exp(x * 3 - 6)
        ref = torch.sum(x, 1)
        for vec, k in kernels.items():
            out = torch.empty(2048, device="cuda")
            k(grid=(2048, 1, 1), block=(32, 16, 1), args=[x, out, 2048, cols])
            torch.cuda.synchronize()
            same = int((out == ref).sum())
            print(f"cols {cols:6d} {kind:5s} vec {vec}: {same} of 2048 rows identical")
