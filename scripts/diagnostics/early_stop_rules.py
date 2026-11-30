"""Diagnostic (decision 32): would stopping a split-step trial early ever have changed a decision?

Reads trial trajectories recorded with LATENT_TRACE (``latent._try``): each trial's
log-likelihood at every fitting round, the score it had to beat, and whether it was accepted.
For a stopping rule, a trial is stopped at the first round where, at the true temperature, even
``factor`` times a geometric bound on the gain still to come can't lift it past the score to beat.
A rule is safe only if it never stops a trial that was accepted. Stopping a trial that would have
lost changes nothing, so a safe rule gives exactly the same result.

    uv run python scripts/diagnostics/early_stop_rules.py runs/traces/*.jsonl
"""

import json
import sys

MARGIN = 1e-4  # the acceptance margin in latent._try


def stop_round(traj, best, factor, min_rounds):
    """The round at which the rule stops this trial, or None if it runs to the end."""
    ll = [x for x, _ in traj]
    temps = [t for _, t in traj]
    for i in range(max(min_rounds, 2), len(ll)):
        if temps[i] > 1.0 or temps[i - 1] > 1.0 or temps[i - 2] > 1.0:
            continue
        d1, d2 = ll[i] - ll[i - 1], ll[i - 1] - ll[i - 2]
        if d1 < 0 or d2 <= 0:
            continue  # not yet in a steady climb: never stop here
        r = d1 / d2
        if r >= 1.0:
            continue  # gains not shrinking: no bound
        remaining = d1 * r / (1 - r)
        if ll[i] + factor * remaining <= best + MARGIN:  # can't pass the acceptance test
            return i
    return None


rows = [json.loads(line) for path in sys.argv[1:] for line in open(path, encoding="utf-8")]
total = sum(len(r["trajectory"]) for r in rows)
acc = [r for r in rows if r["accepted"]]
print(f"{len(rows)} trials, {len(acc)} accepted, {total} rounds in all")
for factor in (3, 10, 30, 100, 1000):
    for min_rounds in (3, 5, 10):
        wrong = saved = stopped = 0
        for r in rows:
            k = stop_round(r["trajectory"], r["best"], factor, min_rounds)
            if k is None:
                continue
            stopped += 1
            saved += len(r["trajectory"]) - (k + 1)
            wrong += r["accepted"]
        print(
            f"factor {factor:5d}, min rounds {min_rounds:2d}: stops {stopped:4d} trials,"
            f" wrongly {wrong}, saves {saved / total:6.1%} of rounds"
        )
# How close did each accepted trial come to being stopped? Its smallest safe factor.
need = []
for r in acc:
    lo, hi = 1.0, 1e9
    if stop_round(r["trajectory"], r["best"], hi, 3) is not None:
        need.append(float("inf"))
        continue
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if stop_round(r["trajectory"], r["best"], mid, 3) is None:
            hi = mid
        else:
            lo = mid
    need.append(hi)
need.sort(reverse=True)
print("accepted trials' smallest safe factor (largest first):", [round(x, 1) for x in need[:10]])
