"""Check (decision 32): did two runs of the same search give the same results bit for bit?

Compares two search folders of one pair: the summary (finalists, their scores, the selection;
timings left out) and every finalist's decoded frames. Used to confirm that the speed options
change nothing over a whole search: the frozen search rerun with them against the same search run
before on the committed code.

    uv run python scripts/diagnostics/compare_searches.py <pair> <name a> <name b>
"""

import sys
from pathlib import Path

from grounding.runs.fingerprint import _npz, _summary

pair, a, b = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
fa, fb = pair / "align" / a, pair / "align" / b
same = _summary(fa / "summary.json") == _summary(fb / "summary.json")
print(f"summary (finalists, scores, selection): {'identical' if same else 'DIFFERENT'}")
bad = not same
for f in sorted(fa.glob("finalist-*.npz")):
    g = fb / f.name
    ok = g.exists() and _npz(f) == _npz(g)
    bad |= not ok
    print(f"{f.name}: {'identical' if ok else 'DIFFERENT'}")
sys.exit("the searches differ" if bad else 0)
