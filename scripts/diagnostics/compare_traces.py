"""Diagnostic (decision 32): do two runs of the same split step make the same decisions?

Compares two trial traces (LATENT_TRACE) of the same checkpoint, trial by trial: which facts were
tried, whether each trial was accepted, and how far the scores differ.

    uv run python scripts/diagnostics/compare_traces.py runs/traces/a.jsonl runs/traces/b.jsonl
"""

import json
import sys

a = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
b = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8")]
print(f"trials: {len(a)} and {len(b)}")
same_order = [x["facts"] for x in a] == [y["facts"] for y in b]
print("same trials in the same order:", same_order)
n = min(len(a), len(b))
diff_acc = [i for i in range(n) if a[i]["accepted"] != b[i]["accepted"]]
print("trials accepted differently:", diff_acc[:10], f"({len(diff_acc)} in all)")
gaps = [abs(a[i]["final"] - b[i]["final"]) for i in range(n)]
print(f"largest difference in a trial's final score: {max(gaps):.2e}")
rounds_a = sum(len(x["trajectory"]) for x in a)
rounds_b = sum(len(y["trajectory"]) for y in b)
print(f"fitting rounds: {rounds_a} and {rounds_b}")
print(f"final best score: {a[-1]['best']:.6f} and {b[-1]['best']:.6f}")
