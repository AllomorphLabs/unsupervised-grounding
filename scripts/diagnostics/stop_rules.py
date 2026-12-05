"""Stopping rules, tuned offline (seconds, CPU). Reads joint_exact.py logs that carry, per round,
the
method's own truth-free signals ("SELECTROUND k: joint J words W", from select_every=1) and the
round's accuracy ("RESULT EM iteration k: ... accuracy up to symmetry A"; truth used ONLY to grade a
rule, never by it). A run starts at a "---" or "===" header line. For each run and each candidate
rule:
the round the rule stops at, its accuracy, and the regret against the run's best round.

    uv run python scripts/diagnostics/stop_rules.py LOG [LOG ...] [eps=0.002,0.005,0.01] [show=1]

Rules (all use only the SELECTROUND signals):
  best-joint   : the round with the highest held-out joint likelihood (keep every round's state)
  best-words   : the same with the words-only likelihood
  plateau-e    : the first round whose joint gain over the previous round is below e
  fixed-k      : always round k
"""

import re
import sys

args = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
eps_list = [float(x) for x in opt.get("eps", "0.002,0.005,0.01,0.02").split(",")]
show = opt.get("show") == "1"

runs = []
cur = None
re_acc = re.compile(r"RESULT EM iteration (\d+):.*accuracy up to symmetry ([0-9.]+)")
re_sel = re.compile(r"SELECTROUND (\d+): joint (-?[0-9.]+|nan) words (-?[0-9.]+)")
for path in args:
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("---") or line.startswith("==="):
            cur = {
                "name": f"{path.rsplit('/', 1)[-1]}: {line.strip()[:90]}",
                "acc": {},
                "joint": {},
                "words": {},
            }
            runs.append(cur)
            continue
        if cur is None:
            continue
        m = re_acc.search(line)
        if m:
            cur["acc"][int(m.group(1))] = float(m.group(2))
        m = re_sel.search(line)
        if m:
            k = int(m.group(1))
            cur["joint"][k] = float(m.group(2))
            cur["words"][k] = float(m.group(3))
runs = [r for r in runs if r["joint"] and r["acc"]]
if not runs:
    sys.exit("no runs with SELECTROUND lines")


def rules(r):
    ks = sorted(set(r["joint"]) & set(r["acc"]))
    out = {}
    finite = [k for k in ks if r["joint"][k] == r["joint"][k]]  # not nan
    if finite:
        out["best-joint"] = max(finite, key=lambda k: r["joint"][k])
    out["best-words"] = max(ks, key=lambda k: r["words"][k])
    for e in eps_list:
        stop = ks[-1]
        for a, b in zip(ks, ks[1:], strict=False):
            if r["joint"][b] - r["joint"][a] < e:
                stop = a
                break
        out[f"plateau-{e:g}"] = stop
    for k in ks:
        out[f"fixed-{k}"] = k
    return out, ks


tot = {}
for r in runs:
    chosen, ks = rules(r)
    best_k = max(ks, key=lambda k: r["acc"][k])
    best = r["acc"][best_k]
    if show:
        print(
            f"\n{r['name']}\n  rounds: "
            + "  ".join(
                f"{k}: acc {r['acc'][k]:.3f} joint {r['joint'][k]:.4f} words {r['words'][k]:.4f}"
                for k in ks
            )
        )
        print(
            f"  best round {best_k} ({best:.3f}); "
            + "; ".join(f"{n} -> {k} ({r['acc'][k]:.3f})" for n, k in chosen.items())
        )
    for n, k in chosen.items():
        tot.setdefault(n, []).append(best - r["acc"][k])
print(
    f"\n{len(runs)} runs; mean regret (accuracy points lost against each run's best round), worst:"
)
for n, v in sorted(tot.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
    print(
        f"  {n:16s} mean {100 * sum(v) / len(v):5.2f}  worst {100 * max(v):5.2f}  (runs {len(v)})"
    )
