"""Drift diagnostic (entry 116): run the decipher CLI with PyTorch's deterministic mode on.

DET=warn  flags each nondeterministic CUDA operation (once per call site) and carries on.
DET=on    uses deterministic versions where PyTorch has them (errors where it hasn't).
DET=off   plain run, for comparison.
"""

import os
import runpy
import sys
import traceback
import warnings

import torch

mode = os.environ.get("DET", "off")
if mode != "off":
    torch.use_deterministic_algorithms(True, warn_only=(mode == "warn"))
    seen = set()

    def show(message, category, filename, lineno, file=None, line=None):
        stack = [f for f in traceback.extract_stack() if "grounding" in f.filename]
        where = stack[-1] if stack else None
        key = (str(message)[:80], where.lineno if where else 0)
        if key in seen:
            return
        seen.add(key)
        loc = f"{where.filename.split('grounding')[-1]}:{where.lineno}" if where else "?"
        print(f"NONDET {loc}: {str(message).splitlines()[0][:160]}", flush=True)

    warnings.showwarning = show
sys.argv = ["decipher", *sys.argv[1:]]
runpy.run_module("grounding.align.decipher", run_name="__main__")
