"""Profile (decision 32): where does a sampler kernel's time go, phase by phase?

Instruments a sampler kernel's source (version 5): within each frame value, every
``__syncthreads()`` closes a phase, and thread 0 of each block adds the GPU cycles since the last
one to that phase's total. Runs one call at the filter's size (2,048 contexts, 4 candidates each)
and prints each phase's share of a block's cycles, and the cycles per value. Timing only; the
samples aren't checked.

    uv run python scripts/diagnostics/sampler_phase_clock.py [5]
"""

import importlib
import sys

import torch

from grounding.models.sampler_kernel import ORDERS, kernel_plan
from grounding.models.train import load_model

version = sys.argv[1] if len(sys.argv) > 1 else "5"
mod = importlib.import_module(f"grounding.models.sampler_kernel{version}")
src = mod.SRC
name = f"sample{version}"
loop = "for (int v = 0; v < D; ++v) {"
i = src.index(loop) + len(loop)
j = src.rindex("__syncthreads();") + len("__syncthreads();")  # the last value's end
body = src[i:j]
parts = body.split("__syncthreads();")
inst = parts[0]
for p in parts[1:]:
    inst += (
        "__syncthreads(); if (threadIdx.x == 0 && threadIdx.y == 0) "
        "{ long long c = clock64(); TT[seg] += c - last; last = c; ++seg; }" + p
    )
src = (
    src[:i]
    + "\n int seg = 0; if (threadIdx.x == 0 && threadIdx.y == 0) last = clock64();"
    + inst
    + src[j:]
)
src = src.replace("int n, int D, int H,", "long long* __restrict__ TCLK, int n, int D, int H,", 1)
# per-thread phase totals, written out at the end of the kernel
k0 = src.index("{", src.index(f"void {name}(")) + 1
src = (
    src[:k0]
    + "\n long long TT[32]; for (int q = 0; q < 32; ++q) TT[q] = 0; long long last = 0;"
    + src[k0:]
)
end = src.rindex("}")
src = (
    src[:end] + " if (threadIdx.x == 0 && threadIdx.y == 0)"
    " for (int q = 0; q < 32; ++q) TCLK[blockIdx.x * 32 + q] = TT[q];\n" + src[end:]
)
k = torch.cuda._compile_kernel(src, name, nvcc_options=["--fmad=false"])

fm = load_model("runs/pilot-grid-facts/pair-001/models/obs-joint", "cuda")
fm.eval()
fm.share_context = True
h = torch.randn(2048, fm.embed.weight.shape[0], device="cuda")
kp = kernel_plan(fm)
split, halves, lanes = ORDERS[(fm.frame_size, fm.joint.l1.weight.shape[0])]
c1, c2, co = fm._contexts(h, 4)
n, d, H = c1.shape[0], fm.frame_size, c1.shape[1]
C1T, C2T, COT = c1.T.contiguous(), c2.T.contiguous(), co.T.contiguous()
U = torch.rand(d, n, device="cuda")
nb = (n + 31) // 32
A1 = torch.empty(nb, H, 32, device="cuda")
A2 = torch.empty(nb, H, 32, device="cuda")
ONES = torch.empty(nb, d, 32, dtype=torch.int32, device="cuda")
NONE = torch.empty(n, dtype=torch.int32, device="cuda")
XT = torch.empty(d, n, device="cuda")
TCLK = torch.zeros(nb * 32, dtype=torch.int64, device="cuda")
args = [kp[x] for x in ("W1", "B1", "W2", "B2", "WO", "BO")] + [C1T, C2T, COT, U]
args += [kp[x] for x in ("G1", "G2", "I2", "O2", "I3", "O3")]
args += [kp["G1"], A1, A2, ONES, NONE, XT, TCLK, n, d, H, 0, split, int(halves), lanes]
for _rep in range(2):
    TCLK.zero_()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    k(grid=(nb, 1, 1), block=(32, 8, 1), args=args)
    en.record()
    torch.cuda.synchronize()
tot = TCLK.reshape(nb, 32).double().mean(0)
print(f"version {version}: {st.elapsed_time(en):.1f} ms a call; per block, cycles per value:")
for q in range(32):
    if tot[q] > 0:
        print(f"  phase {q:2d}: {tot[q] / d:9.0f}  ({100 * tot[q] / tot.sum():.1f}%)")
print(f"  all:      {tot.sum() / d:9.0f}")
