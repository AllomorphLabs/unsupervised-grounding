"""The results ledger: one line for every pair the pipeline finishes or fails, and for every event
worth keeping (a GPU fault, a rerun, a code change and its tag), in ``results/ledger.jsonl`` next to
the ``runs`` folder. It is append-only and committed with the repository, so the project's whole
record of runs is in one place: what ran, on which code, how long it took, its fingerprint and its
headline result. What was learned goes in the experiment log, and a ledger line can point to it.

- A pair's line is written by ``grounding.runs.pair`` when the pair ends, so nothing depends on
  anyone remembering to do it.
- ``python -m grounding.runs.ledger event "text" [--condition C --pair K --note "log entry N"]``
  records an event.
- ``python -m grounding.runs.ledger report`` rewrites ``results/README.md``: progress against the
  registered pairs, GPU-hours against the budget, and the expected time left. A condition's results
  are summarised only once all its registered pairs are done (pre-registration §3.4: no condition
  is judged on part of its pairs).

Each pair's full fingerprint is in the pair's own folder (``grounding.runs.fingerprint``); the
ledger keeps one hash per stage, enough to tell whether a rerun reproduced it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from grounding.runs.record import git_state

# registered pairs per condition (pre-registration §2.4), for progress; the controls run on these
# same pairs and are counted beside them
REGISTERED: dict[str, int] = {
    "exact-symmetries": 132,
    **{f"ladder-{i}": 15 for i in range(1, 5)},
    **{f"flow-{i}": 15 for i in range(1, 4)},
    **{f"objects-{i}": 15 for i in range(1, 4)},
    **{f"intervention-{i}": 10 for i in range(1, 4)},
    "noise-floor": 10,
    **{f"overlap-{i}": 10 for i in range(1, 5)},
    "richness-smaller": 10,
    "richness-richer": 10,
    "scrambled": 10,
    "grammar-only": 10,
    "cipher": 10,
}
BUDGET_GPU_HOURS = (2000, 3000)  # the proposal's compute budget


def ledger_path(runs: Path) -> Path:
    """The ledger beside ``runs`` (a test's temporary runs folder gets its own)."""
    return Path(runs).resolve().parent / "results" / "ledger.jsonl"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _tag(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "describe", "--tags", "--exact-match"],
            cwd=repo, capture_output=True, text=True, timeout=30,
        )  # fmt: skip
    except OSError, subprocess.SubprocessError:
        return None
    return out.stdout.strip() or None


def _gpu() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def append(entry: dict, path: Path) -> None:
    """Add one line to the ledger at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def _short(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def pair_entry(
    pair: Path,
    condition: str,
    k: int,
    control: str | None,
    times: dict,
    status: str = "ok",
    error: str | None = None,
    name: str | None = None,
) -> dict:
    """A pair's ledger line, from what its folder holds now."""
    from grounding.runs.fingerprint import fingerprint

    repo = Path(pair).resolve().parents[2]
    commit, dirty = git_state(repo)
    secs = sum(v for v in times.values() if isinstance(v, (int, float)))
    entry: dict = {
        "kind": "pair",
        "finished": _now(),
        "condition": condition,
        "pair": k,
        "control": control,
        "status": status,
        "commit": commit,
        "code_changed": dirty,
        "tag": _tag(repo),
        "gpu": _gpu(),
        "times": times,
        "gpu_hours": round(secs / 3600, 3),
    }
    if error is not None:
        entry["error"] = error[:500]
    try:
        fp = fingerprint(pair)
        entry["fingerprint"] = {stage: _short(v) for stage, v in fp.items()}
    except Exception as e:  # a failed pair may lack what the fingerprint reads
        entry["fingerprint"] = None
        entry.setdefault("error", f"fingerprint: {e!r}"[:500])
    name = name or ("exact" if control is None else f"exact-{control}")
    result: dict = {}
    pipe = Path(pair) / f"pipeline-{name}.json"
    if pipe.exists():
        p = json.loads(pipe.read_text(encoding="utf-8"))
        result.update({k_: p.get(k_) for k_ in ("modulo_symmetry", "exact")})
    meas = Path(pair) / "analysis" / f"measures-{name}.json"
    if meas.exists():
        m = json.loads(meas.read_text(encoding="utf-8"))
        result["selected_reading"] = m.get("selected_reading")
        result["selected_is_true"] = m.get("selected_is_true")
        diag = m.get("objective_diagnostic") or {}
        result["image_of_truth"] = diag.get("image_of_truth")
        result["search_failure"] = diag.get("search_failure")
    entry["result"] = result or None
    return entry


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def report(path: Path) -> str:
    """The readable view of the ledger (``results/README.md``)."""
    rows = read(path)
    pairs = [r for r in rows if r.get("kind") == "pair"]
    events = [r for r in rows if r.get("kind") == "event"]
    # the latest line of each (condition, pair, control) is its current state
    latest: dict = {}
    for r in pairs:
        latest[(r["condition"], r["pair"], r.get("control"))] = r
    hours = sum(r.get("gpu_hours") or 0 for r in pairs)
    by_cond: dict = defaultdict(
        lambda: {"ok": set(), "failed": set(), "controls": defaultdict(set), "hours": []}
    )
    for (c, k, ctl), r in latest.items():
        d = by_cond[c]
        if ctl is None:
            d["ok" if r["status"] == "ok" else "failed"].add(k)
            if r["status"] == "ok" and r.get("gpu_hours"):
                d["hours"].append(r["gpu_hours"])
        elif r["status"] == "ok":
            d["controls"][ctl].add(k)
    done = sum(min(len(by_cond[c]["ok"]), n) for c, n in REGISTERED.items())
    total = sum(REGISTERED.values())
    # only the registered conditions' own pairs (development pairs are smaller worlds)
    known = [h for c, d in by_cond.items() if c in REGISTERED for h in d["hours"]]
    mean = sum(known) / len(known) if known else None
    left = None
    if mean is not None:
        left = sum(
            max(0, n - len(by_cond[c]["ok"]))
            * (sum(by_cond[c]["hours"]) / len(by_cond[c]["hours"]) if by_cond[c]["hours"] else mean)
            for c, n in REGISTERED.items()
        )
    out = [
        "# Results ledger",
        "",
        "*Generated from `results/ledger.jsonl` by `python -m grounding.runs.ledger report`;"
        " don't edit by hand.*",
        f"*Updated {_now()}.*",
        "",
        "## Progress",
        "",
        f"- Registered pairs done: **{done} of {total}**.",
        f"- GPU-hours used, every run in the ledger: **{hours:.1f}** "
        f"(budget {BUDGET_GPU_HOURS[0]:,}-{BUDGET_GPU_HOURS[1]:,}).",
        "- Expected GPU-hours left for the registered pairs, at each condition's own mean so far "
        "(the controls not included): "
        + (f"**{left:.0f}**." if left is not None else "[TBD: no pair done yet]."),
        "",
        "| Condition | Registered | Done | Failed | Controls done | Mean GPU-h per pair |",
        "|---|---|---|---|---|---|",
    ]
    for c, n in REGISTERED.items():
        d = by_cond.get(c)
        if d is None:
            out.append(f"| {c} | {n} | 0 | 0 | | |")
            continue
        ctl = ", ".join(f"{k_}: {len(v)}" for k_, v in sorted(d["controls"].items()))
        mh = f"{sum(d['hours']) / len(d['hours']):.2f}" if d["hours"] else ""
        out.append(f"| {c} | {n} | {len(d['ok'])} | {len(d['failed'])} | {ctl} | {mh} |")
    others = sorted(c for c in by_cond if c not in REGISTERED)
    if others:
        out += [
            "",
            "Other runs in the ledger (not registered conditions): " + ", ".join(others) + ".",
        ]
    out += [
        "",
        "## Complete conditions",
        "",
        "Summarised only once every registered pair of a condition is done; the registered "
        "analyses themselves are run by `grounding.analysis.registered`.",
        "",
    ]
    complete = [c for c, n in REGISTERED.items() if c in by_cond and len(by_cond[c]["ok"]) >= n]
    if not complete:
        out.append("None yet.")
    for c in complete:
        res = [latest[(c, k, None)].get("result") or {} for k in sorted(by_cond[c]["ok"])]
        acc = [x["modulo_symmetry"] for x in res if x.get("modulo_symmetry") is not None]
        fails = sum(1 for x in res if x.get("search_failure"))
        line = f"- **{c}**: {len(res)} pairs"
        if acc:
            line += f"; accuracy up to symmetry mean {100 * sum(acc) / len(acc):.1f}%"
        out.append(line + f"; search failures {fails}.")
    out += ["", "## Events", ""]
    if not events:
        out.append("None yet.")
    for e in events:
        where = " ".join(str(e[k_]) for k_ in ("condition", "pair") if e.get(k_) is not None)
        note = f" ({e['note']})" if e.get("note") else ""
        out.append(f"- {e['time']}: {e['text']}" + (f" [{where}]" if where else "") + note)
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    sub = p.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("event", help="record an event")
    ev.add_argument("text")
    ev.add_argument("--condition")
    ev.add_argument("--pair", type=int)
    ev.add_argument("--note", help="e.g. an experiment-log entry")
    sub.add_parser("report", help="rewrite results/README.md")
    a = p.parse_args(argv)
    path = ledger_path(a.runs)
    if a.cmd == "event":
        repo = path.parent.parent
        commit, _ = git_state(repo)
        e = {"kind": "event", "time": _now(), "text": a.text, "commit": commit, "tag": _tag(repo)}
        for k_ in ("condition", "pair", "note"):
            if getattr(a, k_) is not None:
                e[k_] = getattr(a, k_)
        append(e, path)
    else:
        (path.parent / "README.md").write_text(report(path), encoding="utf-8")
        print(path.parent / "README.md")


if __name__ == "__main__":
    main()
