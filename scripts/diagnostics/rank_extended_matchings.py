"""Diagnostic (overlap sweep, option 1): if the search also offered matchings with one more or one
fewer thing-word than things in the frames, where would the true reading rank by the raw
word-count fit that picks the 24 matchings to screen? Tuning pairs only (uses the known true
matching to find it in the list). CPU; run with the GPU hidden.

    uv run python scripts/diagnostics/rank_extended_matchings.py \
        runs/pilot-grid-facts/pair-002 truth 0 configs/pilot-grid-facts-frozen.yaml
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from grounding.align.decipher import DecipherConfig, GridDecipherer
from grounding.align.words import role_options

pair, name, which, cfg_path = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
true = json.loads((pair / "align" / name / "summary.json").read_text())["finalists"][which][
    "matching"
]
D = GridDecipherer(pair, DecipherConfig.from_yaml(cfg_path), "cpu")
n_things, n_places = len(D.units.things), D.units.places
wc = D.word_counts


def share(x):
    x = np.asarray(x, float)
    return np.log(x / x.sum())


def mismatch(things, places):
    """The raw word-count fit, over the things that a word names (-1: no word)."""
    named = [k for k, w in enumerate(things) if w >= 0]
    return float(
        ((share([wc[things[k]] for k in named]) - share(D.thing_changes[named])) ** 2).sum()
        + ((share([wc[w] for w in places]) - share(D.arrivals)) ** 2).sum()
    )


rows = []
for extra in (-1, 0, 1):
    for r in role_options(D.classes, n_things + extra, n_places):
        k = len(r.things)
        if k >= n_things:
            thing_lists = itertools.permutations(r.things, n_things)
        else:  # one thing with no word: place a -1 in every position
            thing_lists = (
                p[:i] + (-1,) + p[i:]
                for p in itertools.permutations(r.things)
                for i in range(n_things)
            )
        for t in thing_lists:
            for p in itertools.permutations(r.places):
                rows.append((mismatch(t, p), extra, tuple(t), tuple(p)))
rows.sort()
twin = list(true["things"])
twin[0], twin[1] = twin[1], twin[0]
truths = {(tuple(true["things"]), tuple(true["places"])), (tuple(twin), tuple(true["places"]))}
ranks = [i for i, (_, _, t, p) in enumerate(rows) if (t, p) in truths]
by_extra = {e: sum(1 for x in rows if x[1] == e) for e in (-1, 0, 1)}
exact_rows = [x for x in rows if x[1] == 0]
exact_ranks = [i for i, (_, _, t, p) in enumerate(exact_rows) if (t, p) in truths]
print(
    json.dumps(
        {
            "pair": str(pair),
            "things in frames": n_things,
            "candidates by extra words": by_extra,
            "true reading's rank, all candidates": ranks,
            "true reading's rank, exact only (today)": exact_ranks,
            "top 24 by kind": {e: sum(1 for x in rows[:24] if x[1] == e) for e in (-1, 0, 1)},
        }
    )
)
