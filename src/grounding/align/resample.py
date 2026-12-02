"""Resampling the particle filter's state by copying only what has been written (decision 32).

After each step the filter resamples its particles: every particle's history, path and attention
cache is replaced by its parent's. PyTorch's indexing copies every row whole, but a row's later
positions (history and cache positions past the step reached, path columns past the current
sentence) have never been written in either the old or the new copy, so they are zero in both.
Copying only each row's written prefix into a second buffer, swapped with the first at every step,
leaves every number the same; it moves less memory. Pure copies, no arithmetic.
"""

from __future__ import annotations

import torch

SRC = r"""
extern "C" __global__ void prefix4(const unsigned int* __restrict__ src,
                                   const long long* __restrict__ idx,
                                   unsigned int* __restrict__ dst, int O, int F, int P) {
    // Row r, block of its outer index o: dst[r][o][0:P] = src[idx[r]][o][0:P] (4-byte elements).
    long r = blockIdx.x, o = blockIdx.y;
    const unsigned int* s = src + ((long)idx[r] * O + o) * F;
    unsigned int* d = dst + (r * O + o) * F;
    for (int i = threadIdx.x; i < P; i += blockDim.x) d[i] = s[i];
}
extern "C" __global__ void prefix1(const unsigned char* __restrict__ src,
                                   const long long* __restrict__ idx,
                                   unsigned char* __restrict__ dst, int O, int F, int P) {
    long r = blockIdx.x, o = blockIdx.y;
    const unsigned char* s = src + ((long)idx[r] * O + o) * F;
    unsigned char* d = dst + (r * O + o) * F;
    for (int i = threadIdx.x; i < P; i += blockDim.x) d[i] = s[i];
}
"""

_K: dict = {}


def _kernels() -> dict:
    if not _K:
        _K[4] = torch.cuda._compile_kernel(SRC, "prefix4")
        _K[1] = torch.cuda._compile_kernel(SRC, "prefix1")
    return _K


def gather_prefix(src: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor, prefix: int) -> None:
    """``dst[r, ..., :prefix] = src[idx[r], ..., :prefix]`` along ``src``'s last-but-one axis for a
    (rows, outer, positions, inner) layout, or the second axis for (rows, positions, inner): each
    row's first ``prefix`` positions, all of their inner values. ``dst`` must already hold zeros
    past the prefix wherever ``src`` does."""
    if src.dim() == 4:
        rows, outer, T, inner = src.shape
    else:
        rows, T, inner = src.shape
        outer = 1
    full, part = T * inner, min(prefix, T) * inner
    k = _kernels()[src.element_size()]
    k(
        grid=(rows, outer, 1),
        block=(256, 1, 1),
        args=[src, idx.to(torch.int64).contiguous(), dst, outer, full, part],
    )
