"""Statistics (option 4, fewer split orders): from past search logs, how often does each order of
the weak facts give the best split step, and how often does a round after the first gain?

Reads the queue's logs (runs/queue/*.log) for split steps with several orders, takes each order's
final likelihood (the last "improved to" of its block, or the start if none improved) and reports
how often the best is order 1, how much the best beats order 1 by, and how often a second round
changed anything. CPU; seconds.

    uv run python scripts/diagnostics/split_orders_stats.py
"""

import re
from pathlib import Path

steps = []
for log in sorted(Path("runs/queue").glob("*.log")):
    cur = None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"split moves: start loglik ([-\d.]+)", line)
        if m:
            cur = {"log": log.name, "start": float(m.group(1)), "orders": [], "round2": []}
            continue
        if cur is None:
            continue
        if re.search(r"order \d+/\d+:", line):
            cur["orders"].append(cur["start"])
            cur["round2"].append(False)
            cur["in2"] = False
        elif "round 2" in line and cur["orders"]:
            cur["in2"] = True
        m = re.search(r"improved to ([-\d.]+)", line)
        if m and cur["orders"]:
            cur["orders"][-1] = float(m.group(1))
            if cur.get("in2"):
                cur["round2"][-1] = True
        m = re.search(r"best over orders: ([-\d.]+)", line)
        if m:
            cur["best"] = float(m.group(1))
            if len(cur["orders"]) > 1:
                steps.append(cur)
            cur = None
print(f"{len(steps)} split steps with several orders, from "
      f"{len({s['log'] for s in steps})} logs")  # fmt: skip
first = sum(1 for s in steps if s["orders"][0] >= max(s["orders"]) - 1e-4)
print(f"order 1 best (or tied within 1e-4): {first} ({first / len(steps):.0%})")
gaps = sorted(max(s["orders"]) - s["orders"][0] for s in steps)
n = len(gaps)
print(f"best minus order 1: median {gaps[n // 2]:.4f}, 90% {gaps[int(n * 0.9)]:.4f}, "
      f"max {gaps[-1]:.4f}")  # fmt: skip
big = sum(1 for g in gaps if g > 0.01)
print(f"steps where another order beat order 1 by more than 0.01: {big} ({big / n:.0%})")
r2 = sum(any(s["round2"]) for s in steps)
print(f"steps where a second round gained in some order: {r2} ({r2 / n:.0%})")
three = [s for s in steps if len(s["orders"]) >= 3]
o3 = sum(1 for s in three if s["orders"][2] > max(s["orders"][:2]) + 0.01)
print(f"of {len(three)} steps with 3 orders, order 3 beat orders 1-2 by more than 0.01: {o3} "
      f"({o3 / max(1, len(three)):.0%})")  # fmt: skip
