"""The zero-pair geometric baseline: Wasserstein Procrustes with no pairs, after GeoWarP
(Schnaus et al., 2026; pre-registration, exploratory analysis beside H2).

Two unpaired clouds of points, the language model's sentence summaries and the frame model's
embeddings of frames, are aligned by an orthogonal map found from their geometry alone:

1. **Normalise.** Each side is centred, reduced to its top ``dims`` principal directions (the
   same number on both sides, so an orthogonal map can join them) and scaled to unit length.
2. **Start from matched clusters** (GeoWarP's initialisation). Each side is clustered by
   k-means++ into ``clusters`` centres. The centres are matched so that their squared distances
   agree, maximising tr(D_a P D_b P^T) over permutations P, a quadratic assignment problem,
   solved approximately by Frank-Wolfe (the FAQ method of Vogelstein et al., 2015). Its starts:
   one from matching each centre's sorted distances to the others (which a rotation leaves
   unchanged), the flat start, and ``faq_starts - 2`` near the flat one; the best is kept.
   This is repeated ``starts`` times from different k-means seeds; each repeat's matched centres
   give a map by Procrustes, and the first map is the one under which the two clouds agree best
   (the selection score below).

3. **Alternate** (Wasserstein Procrustes) for ``rounds`` rounds: on a random batch from each
   side, match points under the current map by entropic optimal transport (Sinkhorn), then
   replace the map by the orthogonal map that best fits that matching (Procrustes).

No labels and no pairs are used. The selection score is the mean similarity of matched points
on a fixed sample, under the final map (higher is better; stored negated, so lower is better,
as for the other aligners).

Departures from GeoWarP, to be fixed on the pilot-world tuning pairs before any main condition
runs:

- The centres are matched by squared distances, not linear CKA. The two objectives differ only by
  a term linear in P and agree on exact copies, but CKA's gradient is zero at the flat start,
  where Frank-Wolfe then stays (on exact copies of 30 points it found the matching 0 times in
  10; squared distances, 10).
- The quadratic assignment is solved approximately (Frank-Wolfe, with the starts above), not
  exactly. On noisy copies of 16 centres, Frank-Wolfe from flat and random starts found the
  matching in about 1 repeat in 20; with the sorted-distance start, 16 in 20.
- The first map comes from the single best repeat, not from pooling every repeat's matching:
  with an approximate solver, one wrong matching in the pool spoils the start.
- The batch matching is entropic (Sinkhorn; no SciPy in the environment), not an exact linear
  assignment, and the batch is smaller (``batch``; GeoWarP's b is 10,000).
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ProcrustesConfig:
    dims: int = 64  # principal directions kept on each side
    clusters: int = 30  # GeoWarP's C
    starts: int = 30  # GeoWarP's S: k-means repeats whose centre matchings start the map
    kmeans_iters: int = 50
    faq_iters: int = 100
    faq_starts: int = 8
    rounds: int = 100  # GeoWarP's R
    batch: int = 2000  # points per side in each round's matching (GeoWarP's b is 10,000)
    epsilon: float = 0.05  # Sinkhorn's entropy, on cosine similarities
    sinkhorn_iters: int = 100
    restarts: int = 1
    score_sample: int = 2000


class Projector:
    """Centre, project onto the training points' top principal directions, unit length."""

    def __init__(self, mean: torch.Tensor, basis: torch.Tensor):
        self.mean, self.basis = mean, basis

    @classmethod
    def fit(cls, x: torch.Tensor, dims: int) -> Projector:
        mean = x.mean(0)
        _, _, v = torch.linalg.svd(x - mean, full_matrices=False)
        return cls(mean, v[:dims].T.contiguous())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.basis.device, self.basis.dtype)
        return F.normalize((x - self.mean) @ self.basis, dim=-1)

    def float(self) -> Projector:
        return Projector(self.mean.float(), self.basis.float())


@dataclass
class LinearFitted:
    """A fitted orthogonal map. ``to_obs`` and ``norm_y`` match the vec2vec ``Fitted``."""

    proj_x: Projector
    proj_y: Projector
    w: torch.Tensor  # dims x dims, orthogonal: language -> observation
    seed: int
    score: float
    history: list[dict]

    @torch.no_grad()
    def to_obs(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj_x(x) @ self.w.to(self.proj_x.basis.device), dim=-1)

    def norm_y(self, y: torch.Tensor) -> torch.Tensor:
        return self.proj_y(y)

    def state(self) -> dict:
        return {
            "method": "procrustes",
            "mean_x": self.proj_x.mean,
            "basis_x": self.proj_x.basis,
            "mean_y": self.proj_y.mean,
            "basis_y": self.proj_y.basis,
            "w": self.w,
            "seed": self.seed,
            "score": self.score,
        }

    @classmethod
    def from_state(cls, s: dict, device: str = "cpu") -> LinearFitted:
        px = Projector(s["mean_x"].to(device), s["basis_x"].to(device))
        py = Projector(s["mean_y"].to(device), s["basis_y"].to(device))
        return cls(px, py, s["w"].to(device), s["seed"], s["score"], [])


def hungarian(cost: np.ndarray) -> np.ndarray:
    """Exact linear assignment for a small square cost matrix (minimises): ``perm[i]`` is the
    column given to row ``i``. O(n^3); used only for cluster centres."""
    n = len(cost)
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    p, way = np.zeros(n + 1, dtype=int), np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(n + 1, np.inf), np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    perm = np.zeros(n, dtype=int)
    for j in range(1, n + 1):
        perm[p[j] - 1] = j - 1
    return perm


def kmeans(z: torch.Tensor, k: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    """Spherical k-means centres (unit length), started by k-means++ (each new start drawn with
    probability rising with its distance from the starts so far)."""
    first = int(torch.randint(len(z), (1,), generator=gen))
    c = z[first : first + 1].clone()
    for _ in range(1, k):
        d = (1 - (z @ c.T).max(1).values).clamp_min(0) + 1e-12
        c = torch.cat([c, z[torch.multinomial(d, 1, generator=gen)]])
    for _ in range(iters):
        label = (z @ c.T).argmax(1)
        new = torch.zeros_like(c).index_add_(0, label, z)
        empty = torch.bincount(label, minlength=k) == 0
        new[empty] = c[empty]
        c = F.normalize(new, dim=-1)
    return c


def _sq_dist(c: torch.Tensor) -> np.ndarray:
    return (torch.cdist(c.double(), c.double()) ** 2).cpu().numpy()


def match_centres(
    a: torch.Tensor, b: torch.Tensor, iters: int, starts: int = 8, seed: int = 0
) -> np.ndarray:
    """Match centres ``a`` to ``b`` so their squared distances agree, maximising
    tr(D_a P D_b P^T) over permutations P, with Frank-Wolfe (FAQ). Starts: halfway to the
    matching of sorted distance profiles, the flat start, then ``starts - 2`` near the flat one;
    the best is kept. ``perm[i]`` is the centre of ``b`` matched to centre ``i`` of ``a``."""
    ka, kb = _sq_dist(a), _sq_dist(b)
    n = len(ka)
    rng = np.random.default_rng(seed)

    def f(m: np.ndarray) -> float:
        return float(np.trace(ka @ m @ kb @ m.T))

    sa, sb = np.sort(ka, 1), np.sort(kb, 1)
    profile = hungarian(((sa[:, None, :] - sb[None, :, :]) ** 2).sum(-1))
    best, best_f = None, -np.inf
    for k in range(max(starts, 2)):
        start = np.zeros((n, n))
        start[np.arange(n), profile if k == 0 else rng.permutation(n)] = 1
        if k == 0:
            start = (start + 1 / n) / 2
        elif k == 1:
            start = np.full((n, n), 1 / n)
        else:
            start = 0.9 / n + 0.1 * start
        perm = _faq(ka, kb, start, iters, f)
        value = f(np.eye(n)[perm])
        if value > best_f:
            best, best_f = perm, value
    return best


def _faq(ka: np.ndarray, kb: np.ndarray, p: np.ndarray, iters: int, f) -> np.ndarray:
    n = len(ka)
    for _ in range(iters):
        grad = 2 * ka @ p @ kb
        q = np.zeros_like(p)
        q[np.arange(n), hungarian(-grad)] = 1
        d = q - p
        # f(p + t d) is quadratic in t: a t^2 + b t + f(p).
        qa = float(np.trace(ka @ d @ kb @ d.T))
        qb = float(np.trace(ka @ p @ kb @ d.T) + np.trace(ka @ d @ kb @ p.T))
        cands = [0.0, 1.0] + ([-qb / (2 * qa)] if qa < 0 else [])
        t = max((c for c in cands if 0 <= c <= 1), key=lambda c: qa * c * c + qb * c)
        if t <= 0:
            break
        p = p + t * d
    return hungarian(-p)


def procrustes(m: torch.Tensor) -> torch.Tensor:
    """The orthogonal W maximising tr(W^T m), for m = X^T Y (or a weighted version)."""
    u, _, vt = torch.linalg.svd(m)
    return u @ vt


def sinkhorn(sim: torch.Tensor, epsilon: float, iters: int) -> torch.Tensor:
    """An entropic transport plan with uniform marginals, favouring high similarity."""
    log_k = sim / epsilon
    log_u = torch.zeros(sim.shape[0], dtype=sim.dtype, device=sim.device)
    log_v = torch.zeros(sim.shape[1], dtype=sim.dtype, device=sim.device)
    a = -torch.log(torch.tensor(float(sim.shape[0])))
    b = -torch.log(torch.tensor(float(sim.shape[1])))
    for _ in range(iters):
        log_u = a - torch.logsumexp(log_k + log_v[None, :], 1)
        log_v = b - torch.logsumexp(log_k + log_u[:, None], 0)
    return torch.exp(log_k + log_u[:, None] + log_v[None, :])


def _score(zx: torch.Tensor, zy: torch.Tensor, w: torch.Tensor) -> float:
    """Mean similarity of each mapped point to its nearest target (higher is better)."""
    return float((F.normalize(zx @ w, dim=-1) @ zy.T).max(1).values.mean())


def fit(
    x: torch.Tensor, y: torch.Tensor, cfg: ProcrustesConfig, seed: int, device: str = "cpu"
) -> LinearFitted:
    """One restart: align language points ``x`` with observation points ``y``, no pairs."""
    gen = torch.Generator().manual_seed(seed)
    dims = min(cfg.dims, x.shape[1], y.shape[1], len(x), len(y))
    px, py = Projector.fit(x.double(), dims), Projector.fit(y.double(), dims)
    zx, zy = px(x.double()), py(y.double())

    sample_x = torch.randperm(len(zx), generator=gen)[: cfg.score_sample]
    sample_y = torch.randperm(len(zy), generator=gen)[: cfg.score_sample]
    w, best = None, -np.inf
    for _ in range(cfg.starts):
        ca = kmeans(zx, cfg.clusters, cfg.kmeans_iters, gen)
        cb = kmeans(zy, cfg.clusters, cfg.kmeans_iters, gen)
        perm = match_centres(
            ca, cb, cfg.faq_iters, cfg.faq_starts, int(torch.randint(2**31, (1,), generator=gen))
        )
        w_start = procrustes(ca.T @ cb[torch.from_numpy(perm)])
        s = _score(zx[sample_x], zy[sample_y], w_start)
        if s > best:
            w, best = w_start, s
    history = [{"round": 0, "score": best}]
    zx_d, zy_d, w = zx.to(device), zy.to(device), w.to(device)
    for r in range(1, cfg.rounds + 1):
        bx = torch.randperm(len(zx), generator=gen)[: cfg.batch].to(device)
        by = torch.randperm(len(zy), generator=gen)[: cfg.batch].to(device)
        a, b = zx_d[bx], zy_d[by]
        plan = sinkhorn(F.normalize(a @ w, dim=-1) @ b.T, cfg.epsilon, cfg.sinkhorn_iters)
        w = procrustes(a.T @ plan @ b)
        if r % 10 == 0 or r == cfg.rounds:
            history.append({"round": r, "score": _score(zx[sample_x], zy[sample_y], w.cpu())})
    w = w.cpu()
    score = -_score(zx[sample_x], zy[sample_y], w)
    return LinearFitted(px.float(), py.float(), w.float(), seed, score, history)


def config_dict(cfg: ProcrustesConfig) -> dict:
    return asdict(cfg)
