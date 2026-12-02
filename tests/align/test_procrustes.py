"""The zero-pair geometric baseline (Wasserstein Procrustes after GeoWarP)."""

from itertools import permutations

import numpy as np
import torch

from grounding.align.procrustes import (
    LinearFitted,
    ProcrustesConfig,
    fit,
    hungarian,
    match_centres,
)

SMALL = ProcrustesConfig(dims=8, clusters=16, starts=4, rounds=20, batch=300, score_sample=300)


def test_hungarian_finds_the_cheapest_assignment():
    rng = np.random.default_rng(0)
    for _ in range(20):
        cost = rng.random((5, 5))
        best = min(permutations(range(5)), key=lambda p: cost[range(5), p].sum())
        assert cost[range(5), hungarian(cost)].sum() == cost[range(5), best].sum()


def test_matching_centres_undoes_a_shuffle():
    for seed in range(5):
        gen = torch.Generator().manual_seed(seed)
        scale = torch.linspace(3, 0.3, 16, dtype=torch.float64)
        a = torch.randn(30, 16, generator=gen, dtype=torch.float64) * scale
        shuffle = torch.randperm(30, generator=gen)
        b = a[shuffle]  # b[i] = a[shuffle[i]]
        perm = match_centres(a, b, 100)
        assert torch.equal(b[torch.from_numpy(perm)], a)


def _clouds(n=1500, d=8, seed=0):
    """Well-separated clusters, more than the dimensions so a rotation is fully determined, and
    the same distribution rotated and resampled (no shared points)."""
    gen = torch.Generator().manual_seed(seed)
    centres = 3 * torch.randn(16, d, generator=gen) * torch.linspace(2, 0.5, d)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))

    def draw(m):
        pick = torch.randint(16, (m,), generator=gen)
        return centres[pick] + 0.1 * torch.randn(m, d, generator=gen)

    return draw(n), draw(n) @ q, q


def test_recovers_a_hidden_rotation_with_no_pairs():
    x, y, q = _clouds()
    fitted = fit(x, y, SMALL, seed=1)
    probe = x[:200]
    # Each mapped point should land on its own rotated copy (the true map gives about 0.99).
    mapped, targets = fitted.to_obs(probe), fitted.norm_y(probe @ q)
    assert (mapped * targets).sum(1).mean() > 0.9
    assert fitted.history[-1]["score"] >= fitted.history[0]["score"] - 0.01


def test_state_round_trip():
    x, y, _ = _clouds(n=400)
    fitted = fit(x, y, SMALL, seed=2)
    again = LinearFitted.from_state(fitted.state())
    assert torch.allclose(again.to_obs(x[:10]), fitted.to_obs(x[:10]))
    assert again.score == fitted.score
