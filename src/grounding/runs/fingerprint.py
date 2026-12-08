"""Fingerprints of a pair's results, so that anyone can rerun a pair and check it bit for bit.

Every stage reproduces exactly from a pair's configuration, seeds and code commit on the same
kind of GPU and software (decisions 32 and 46): the corpora, the trained models (deterministic
training), the search (deterministic alignment) and the scores. A fingerprint hashes what each
stage produced:

- ``data``: the corpus files (``data/*.npz``, ``data/*.json``), not the hidden truth;
- ``models``: each trained model's weights, tensor by tensor;
- ``align``: each search's summary (finalists, scores, selection) and its finalists' decoded
  frames;
- ``scores``: each score file in ``analysis/``.

Two runs of the same pair agree on every hash, or something changed. The results' manifest
lists every pair's fingerprint; ``--check`` recomputes and compares.

    uv run python -m grounding.runs.fingerprint runs/<condition>/pair-* --out manifest.json
    uv run python -m grounding.runs.fingerprint runs/<condition>/pair-* --check manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def _file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _npz(path: Path) -> str:
    """By content, array by array in name order, so the zip's own metadata doesn't count."""
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(k.encode())
            h.update(str(a.dtype).encode() + str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def _model(path: Path) -> str:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    h = hashlib.sha256()
    for k in sorted(saved["state"]):
        t = saved["state"][k].contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
        h.update(
            t.numpy().tobytes()
            if t.dtype != torch.bfloat16
            else t.view(torch.int16).numpy().tobytes()
        )
    return h.hexdigest()


def _summary(path: Path) -> str:
    """A search summary without its timings, which vary from run to run."""
    s = json.loads(path.read_text(encoding="utf-8"))
    s.pop("minutes", None)
    s.pop("seconds", None)  # (the exact method's runner records its time in seconds)
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()


def fingerprint(pair: Path) -> dict:
    pair = Path(pair)
    out: dict = {"data": {}, "models": {}, "align": {}, "scores": {}}
    data = pair / "data"
    for f in sorted(data.glob("*.npz")):
        out["data"][f.name] = _npz(f)
    for f in sorted(data.glob("*.json")):
        if f.name != "run.json":  # the run record holds timestamps
            out["data"][f.name] = _file(f)
    for f in sorted((pair / "models").glob("*/model.pt")):
        out["models"][f.parent.name] = _model(f)
    for folder in sorted((pair / "align").glob("*")):
        if not (folder / "summary.json").exists():
            continue
        entry = {"summary": _summary(folder / "summary.json")}
        for f in sorted(folder.glob("finalist-*.npz")):
            entry[f.name] = _npz(f)
        out["align"][folder.name] = entry
    for f in sorted((pair / "analysis").glob("score-*.json")):
        out["scores"][f.name] = _file(f)
    for f in sorted((pair / "analysis").glob("measures-*.json")):  # the scoring stage
        out["scores"][f.name] = _file(f)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pairs", type=Path, nargs="+")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path, help="write the manifest here")
    g.add_argument("--check", type=Path, help="compare with this manifest")
    args = p.parse_args()
    got = {str(pair.as_posix()): fingerprint(pair) for pair in args.pairs}
    if args.out:
        args.out.write_text(json.dumps(got, indent=1, sort_keys=True), encoding="utf-8")
        print(f"{len(got)} pairs fingerprinted into {args.out}")
        return
    want = json.loads(args.check.read_text(encoding="utf-8"))
    bad = [k for k in got if got[k] != want.get(k)]
    for k in bad:
        print(f"DIFFERS: {k}")
    print(f"{len(got) - len(bad)} of {len(got)} pairs identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
