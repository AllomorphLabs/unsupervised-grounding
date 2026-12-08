"""Per-fact scores against the symmetry image the prediction matches best (scratch)."""

import sys

import numpy as np

import grounding.analysis.score as sc

orig = sc.score_predictions


def wrapped(world, group, predicted, truth, project=None, parts_of=None):
    out = orig(world, group, predicted, truth, project, parts_of)
    best = max(out["by_symmetry"], key=out["by_symmetry"].get)
    r = next(g for g in group if g.describe(world) == best)
    img = sc.relabel_states(world, r, truth)
    cols = parts_of or sc.components(world)
    out["best_image"] = best
    out["components_best"] = {
        k: round(float(np.all(predicted[:, c] == img[:, c], axis=1).mean()), 3)
        for k, c in cols.items()
    }
    return out


sc.score_predictions = wrapped
rep = sc.score_decipher(sys.argv[1], sys.argv[2])
res = rep["result"]
print(res["best_image"], round(res["modulo_symmetry"], 4), res["components_best"])
