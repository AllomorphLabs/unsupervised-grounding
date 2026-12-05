"""Prototype matching search around the exact engine (joint_exact.py); design note in the scratchpad
(design-note-search.md). No truth inside: the true matching, if given, is only printed beside the
result.

1. Every matching the word classes allow, ranked by count mismatch (the method's existing ranking).
2. The top one is the current best; the choices to resolve are the single swaps (two slots
exchanged)
   that turn it into another of the top ``top`` candidates.
3. A full cold fit of the current best (engine driver schedule).
4. Equal footing: one refit of the current best with the union of all swap slots reset (the shared
   control) and one refit per swap with that swap applied and the same reset; each scored by the
   engine's held-out joint log-likelihood. Swaps that beat the control are kept.
5. If any was kept: a full fit of the new matching and one more pass of step 4; then stop.

    uv run python scripts/diagnostics/search_exact.py PAIR RAW_PAIR CONFIG LOG [top=32] [passes=2]
        [true="things;places"] [dry=1] ENGINE_OPTIONS...  (passed to every engine run: caches etc.)
"""

import itertools
import re
import subprocess
import sys
import time
from pathlib import Path

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching

pair, raw, config, log_path = sys.argv[1:5]
own = {"top", "passes", "true", "dry", "full", "refit", "work"}
opt = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a and a.split("=", 1)[0] in own)
engine_opts = [a for a in sys.argv[5:] if not ("=" in a and a.split("=", 1)[0] in own)]
top = int(opt.get("top", 32))
passes = int(opt.get("passes", 2))
work = Path(opt.get("work", Path(log_path).parent))
# the schedules (engine stage options); defaults are the cold pipeline and the equal-footing refit
FULL = opt.get(
    "full",
    "s1.kind=0 s1.summary=none s1.em=8 s2.kind=1 s2.summary=fit s2.summary_init=words "
    "s2.em=3 s2.tables_from=words s2.cavity=1",
).split()
REFIT = opt.get(
    "refit",
    "kind=1 s1.summary=none s1.em=2 s2.summary=fit s2.summary_init=words s2.em=2 "
    "s2.tables_from=words s2.cavity=1",
).split()
t0 = time.time()
logf = open(log_path, "a", encoding="utf-8")


def say(s):
    line = f"SEARCH [{time.time() - t0:6.0f}s] {s}"
    print(line, flush=True)
    logf.write(line + "\n")
    logf.flush()


def mstr(m):
    return ",".join(map(str, m.things)) + ";" + ",".join(map(str, m.places))


def swap(m, i, j):
    v = list(m.things) + list(m.places)
    v[i], v[j] = v[j], v[i]
    n = len(m.things)
    return GridMatching(tuple(v[:n]), tuple(v[n:]))


def engine(matching, tables, extra, tag):
    """One engine run; returns its held-out joint log-likelihood per sentence (the SELECT line)."""
    cmd = [
        "uv",
        "run",
        "python",
        "scripts/diagnostics/joint_exact.py",
        pair,
        raw,
        config,
        matching,
        tables,
        *engine_opts,
        *extra,
        "select=1",
    ]
    say(f"run {tag}: {matching} {' '.join(extra)}")
    if opt.get("dry") == "1":
        return float("nan")
    t1 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    score = float("nan")
    for line in out.stdout.splitlines():
        if line.startswith("JOINT") and ("RESULT" in line or "SELECT" in line):
            logf.write(f"    {tag}: {line}\n")
        mm = re.search(
            r"SELECT matching .*: joint log-likelihood per sentence (-?[0-9.]+|nan)", line
        )
        if mm:
            score = float(mm.group(1))
    logf.flush()
    if out.returncode != 0:
        say(f"run {tag} FAILED (exit {out.returncode}): {out.stderr[-600:]}")
    say(f"run {tag}: held-out joint {score:.4f} ({time.time() - t1:.0f}s)")
    return score


D = GridDecipherer(Path(pair), DecipherConfig.from_yaml(Path(config)), "cpu")
ranked = sorted(D.matchings(), key=D.count_mismatch)
best = ranked[0]
pool = set(ranked[:top])
n_slots = len(best.things) + len(best.places)
say(
    f"{len(ranked)} matchings; current best by count mismatch {mstr(best)} "
    f"({D.count_mismatch(best):.4f})"
)
if "true" in opt:
    say(f"(diagnosis only) the true matching is {opt['true']}")

for p in range(passes):
    swaps = [
        (i, j) for i, j in itertools.combinations(range(n_slots), 2) if swap(best, i, j) in pool
    ]
    n_th = len(best.things)
    say(f"pass {p + 1}: swaps to resolve {swaps}")
    if not swaps:
        break
    tag = f"p{p + 1}"
    state = work / f"search-{tag}-full.pt"
    last_stage = max(int(a[1 : a.index(".")]) for a in FULL if re.match(r"s\d+\.", a))
    engine(mstr(best), "cold", FULL + [f"s{last_stage}.out={state}"], f"{tag} full fit")
    # Equal footing PER SWAP: the swap and its control (the current best) reset exactly the swap's
    # two
    # slots, so each comparison resets as little as possible (a shared union reset covered every
    # slot on
    # pair 1, making each refit a cold fit). Controls with the same reset set are shared.
    kept, ctls = [], {}
    for i, j in swaps:
        rt = ",".join(str(s) for s in (i, j) if s < n_th)
        rp = ",".join(str(s - n_th) for s in (i, j) if s >= n_th)
        reset = (
            ["reset=1", f"relabel_from={mstr(best)}"]
            + ([f"reset_things={rt}"] if rt else [])
            + ([f"reset_places={rp}"] if rp else [])
        )
        key_ = (rt, rp)
        if key_ not in ctls:
            ctls[key_] = engine(
                mstr(best), f"{state}@fit", REFIT + reset, f"{tag} control {i}<->{j}"
            )
        ctl = ctls[key_]
        sc = engine(mstr(swap(best, i, j)), f"{state}@fit", REFIT + reset, f"{tag} swap {i}<->{j}")
        if sc > ctl:
            kept.append((i, j))
        say(
            f"{tag} swap {i}<->{j}: {sc:.4f} vs control {ctl:.4f} -> "
            f"{'KEEP' if sc > ctl else 'reject'}"
        )
    # kept swaps must not overlap (a slot in two kept swaps): keep the larger margin's
    # (conservative)
    used, kept2 = set(), []
    for i, j in kept:
        if i in used or j in used:
            say(f"{tag} swap {i}<->{j} overlaps an earlier kept swap; left for the next pass")
            continue
        used |= {i, j}
        kept2.append((i, j))
    kept = kept2
    if not kept:
        say(f"pass {p + 1}: no swap beats the control; stopping")
        break
    for i, j in kept:
        best = swap(best, i, j)
    say(f"pass {p + 1}: new current best {mstr(best)}")
say(f"RESULT matching {mstr(best)}" + (f" (true {opt['true']})" if "true" in opt else ""))
