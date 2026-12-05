"""Learning the summary model from the two streams' own distributions, with no pairs.

Decipherment's summary model says how the language model's sentence summaries z depend on the
units u of the frame a sentence describes: z ~ N(W u + b, Sigma). It is normally fitted to the fit's
own guessed paths, and if those start wrong for some part of the state (hunger, entry 63), the
model never learns that part.

This fits it another way, using no paths at all:

- The frame stream says how often each combination of units occurs: ``prior``, the share of
  training frames showing each distinct unit view.
- Each summary is assumed to come from one such combination, weighted by that share, so the
  summaries as a whole are a mixture of Gaussians whose components are the frame stream's
  combinations, with means W u + b.
- Expectation-maximisation fits W, b and Sigma to the summaries alone.

Nothing pairs a sentence with a frame. The result is identified only up to relabellings that
leave the frame stream's combination frequencies unchanged (such as swapping the agents), which
the words and the dynamics then settle.
"""

import itertools
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch

from grounding.align.decipher import Gauss


@dataclass
class LatentFit:
    gauss: Gauss
    loglik: float  # mean log-likelihood per summary, up to a constant
    iterations: int


def unit_prior(units: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Distinct unit views among ``units`` (frames x units) and the share of each."""
    views, counts = torch.unique(units.round(), dim=0, return_counts=True)
    return views, counts.float() / counts.sum()


# Diagnostic switch while the speed-up is tested (decision 32): reuse the normaliser at
# temperature 1.
_REUSE = os.environ.get("LATENT_REUSE") == "1"
# For checking the fused GPU version against the plain one (scripts/diagnostics/loglik_exact.py).
_PLAIN = os.environ.get("LATENT_PLAIN") == "1"
# The split step's row reductions fused in PyTorch's own order (``latent_rows``; decision 32).
# On unless LATENT_ROWS=0: checked bit for bit (loglik_rows_exact.py; whole searches, entry 124).
_ROWS = os.environ.get("LATENT_ROWS", "1") == "1"
# The split step's pass computed without storing the summaries x views matrix (``latent_flash``):
# the same quantities up to rounding, a method option (``split_flash``; decision 49), set by the
# fit around its split step.
FLASH = False
# EM's stopping tolerance on the mean log-likelihood (the split step's ``split_tolerance``, set by
# the fit around it; decision 49).
TOL = 1e-5


_FUSED: dict = {}


def _kernels() -> dict:
    """Fused element-wise GPU kernels for ``_loglik_fused``, compiled on first use.

    Each does in one pass over the large chunk x views matrix what PyTorch does in several, with
    the same floating-point operations in the same order and no multiplications (so none can be
    fused into a multiply-add): every element comes out bit for bit the same. Sums and maxima
    stay PyTorch's own, so their order of addition is unchanged (decision 32)."""
    if not _FUSED:
        from torch.cuda.jiterator import _create_jit_fn, _create_multi_output_jit_fn

        _FUSED["t"] = _create_jit_fn(
            "template <typename T> T log_term(T X, T hsq, T m2h, T logp) {"
            " return logp - ((hsq - X) + m2h); }"
        )
        _FUSED["two_exp"] = _create_multi_output_jit_fn(
            "template <typename T> void two_exp(T t, T norm, T m_lp, T m_t, T& e_lp, T& e_t) {"
            " e_lp = exp((t + norm) - m_lp); e_t = exp(t - m_t); }",
            num_outputs=2,
        )
        _FUSED["sub_exp"] = _create_jit_fn(
            "template <typename T> T sub_exp(T x, T m) { return exp(x - m); }"
        )
    return _FUSED


def _finite_or_zero(m: torch.Tensor) -> torch.Tensor:
    """As torch.logsumexp treats its maxima: an infinite one counts as 0."""
    return m.masked_fill(m.abs() == math.inf, 0)


def _loglik_fused(z, views, logp, g: Gauss, chunk: int):
    """``_loglik`` at temperature 1 on the GPU, bit for bit, with about half the memory traffic.

    The plain version makes about 27 passes over each chunk x views matrix (190 MB at a real
    split step's size), almost all simple element-wise steps, and is limited by memory traffic.
    Here the element-wise chains are fused (``_kernels``) and both log-sum-exps are written out as
    torch.logsumexp computes them (maximum; infinite maxima set to 0; sum of the exponentials of
    the differences; log; plus the maxima), which lets them share work exactly:

    - the log-likelihood's terms are ``t + norm``, and adding a number rounds monotonically, so
      their maxima are ``max(t) + norm`` bit for bit: one pass for both maxima;
    - both sets of exponentials come from one read of ``t``."""
    K = _kernels()
    M = g.mean(views)  # K x D
    MA = M @ g.A  # K x D
    m2h = (0.5 * (MA * MA).sum(1))[None]
    logp_row = logp[None]
    total = torch.zeros((), dtype=torch.float64, device=z.device)
    R_sum = torch.zeros(len(views), device=z.device)
    RZ = torch.zeros(len(views), z.shape[1], device=z.device)
    for i in range(0, len(z), chunk):
        zc = z[i : i + chunk]
        ZA = zc @ g.A
        hsq = 0.5 * (ZA * ZA).sum(1, keepdim=True)
        t = K["t"](ZA @ MA.T, hsq, m2h, logp_row)  # logp - h, as in _loglik
        m_t = torch.amax(t, 1, keepdim=True)
        m_lp = _finite_or_zero(m_t + g.norm)  # the maxima of lp = t + norm
        m_t = _finite_or_zero(m_t)
        e_lp, e_t = K["two_exp"](t, g.norm, m_lp, m_t)
        ll = torch.sum(e_lp, 1).log_().add_(m_lp[:, 0])  # torch.logsumexp(lp, 1)
        lse_t = torch.sum(e_t, 1, keepdim=True).log_().add_(m_t)  # torch.logsumexp(t, 1, True)
        del e_lp, e_t
        total = total + ll.sum().double()
        r = K["sub_exp"](t, lse_t)
        R_sum += r.sum(0)
        RZ += r.T @ zc
    return float(total) / len(z), R_sum, RZ


def _loglik(
    z: torch.Tensor,
    views: torch.Tensor,
    logp: torch.Tensor,
    g: Gauss,
    chunk: int,
    temp: float = 1.0,
):
    """Per-summary log-likelihood under the mixture, and the responsibilities' sufficient
    statistics (summed per view)."""
    if z.is_cuda and temp == 1.0 and FLASH and z.shape[1] == 64:
        from grounding.align.latent_flash import loglik_flash

        return loglik_flash(z, views, logp, g)
    if z.is_cuda and temp == 1.0 and not _REUSE and not _PLAIN:
        if _ROWS:
            from grounding.align.latent_rows import applies, loglik_rows

            if applies(min(chunk, len(z)), len(views)) and applies(
                len(z) % chunk or chunk, len(views)
            ):
                return loglik_rows(z, views, logp, g, chunk)
        return _loglik_fused(z, views, logp, g, chunk)
    M = g.mean(views)  # K x D
    MA = M @ g.A  # K x D
    m2h = 0.5 * (MA * MA).sum(1)
    # Each chunk's float32 sum is widened to float64 and added in order, as adding Python floats
    # did, but on the device, so the total is read once instead of waiting for every chunk.
    total = torch.zeros((), dtype=torch.float64, device=z.device)
    R_sum = torch.zeros(len(views), device=z.device)  # sum_n r_nk
    RZ = torch.zeros(len(views), z.shape[1], device=z.device)  # sum_n r_nk z_n
    for i in range(0, len(z), chunk):
        zc = z[i : i + chunk]
        ZA = zc @ g.A
        # Half the squared distance, chunk x views. The halving is applied to the small terms
        # rather than to the large result: halving a float is exact, so this equals
        # 0.5 * (|za|^2 - 2 za.ma + |ma|^2) bit for bit, one pass over the large matrix cheaper.
        # (This step is limited by memory traffic, not arithmetic: decision 32.)
        h = 0.5 * (ZA * ZA).sum(1, keepdim=True) - ZA @ MA.T + m2h[None]
        t = logp[None] - h
        lp = t + g.norm
        ll = torch.logsumexp(lp, 1)
        total = total + ll.sum().double()
        if temp == 1.0 and _REUSE:
            # At temperature 1 the responsibilities are the normalised likelihood itself, so reuse
            # its normaliser rather than computing a second one (equal up to rounding).
            r = torch.exp(lp - ll[:, None])
        else:
            # Annealing: responsibilities from a flattened likelihood while temp > 1. At temp 1
            # that is ``t`` itself (dividing by 1 is exact), so it isn't computed again.
            lpt = t if temp == 1.0 else logp[None] - h / temp
            r = torch.exp(lpt - torch.logsumexp(lpt, 1, keepdim=True))
        R_sum += r.sum(0)
        RZ += r.T @ zc
    return float(total) / len(z), R_sum, RZ


def _check(failed: torch.Tensor | None) -> None:
    """Raise if an M-step's solve, Cholesky factor or inverse failed, as torch.linalg.solve,
    cholesky and inv would have. Those check at once, which makes the CPU wait for the GPU three
    times in every EM iteration; their ``_ex`` forms run the same kernels without the check, and
    it is made here instead, after ``_loglik`` has already waited for the GPU (decision 32)."""
    if failed is not None and bool(failed):
        raise torch.linalg.LinAlgError("the summary model's M-step failed (singular matrix)")


def fit_latent(
    z: torch.Tensor,
    views: torch.Tensor,
    prior: torch.Tensor,
    iterations: int = 60,
    restarts: int = 4,
    reg: float = 1e-2,
    seed: int = 0,
    chunk: int = 2048,
    pairs: torch.Tensor | None = None,
    temp0: float = 1.0,
    anneal: float = 0.9,
    init: Gauss | None = None,
    jitter: float = 0.05,
    trace: list | None = None,
) -> LatentFit:
    """Fit z ~ sum_k prior_k N(W phi(view_k) + b, Sigma) by EM; best of ``restarts`` starts.

    Deterministic annealing: the responsibilities start from a likelihood flattened by a
    temperature ``temp0``, which shrinks by ``anneal`` each iteration to 1, so the fit settles on
    the broad structure before the detail (plain EM stalls in poor local optima here)."""
    dev = z.device
    logp = torch.log(prior.clamp(min=1e-12))
    best = None
    gen = torch.Generator(device="cpu").manual_seed(seed)
    D = z.shape[1]
    # Fixed for the whole fit, so made once (each was remade every EM iteration).
    P = Gauss.features(views, pairs)
    zz = z.T @ z
    eye_p = torch.eye(P.shape[1], device=dev)
    eye_d = torch.eye(D, device=dev)
    for _ in range(restarts):
        if init is None:
            # Start: a random W, the data's mean and covariance.
            Wb = torch.randn(P.shape[1], D, generator=gen).to(dev) * 0.3
            Wb[-1] = z.mean(0)
            Sig = torch.cov(z.T) + 1e-3 * torch.eye(D, device=dev)
            g = Gauss(Wb, torch.linalg.inv(torch.linalg.cholesky(Sig)).T, pairs)
        else:
            # Start from a given model, nudged a little so no part of it sits exactly at "no
            # effect", from which EM can't move (experiment log, entry 63).
            Wb = init.Wb.clone() + jitter * torch.randn(init.Wb.shape, generator=gen).to(dev)
            g = Gauss(Wb, init.A.clone(), init.pairs)
        ll = -np.inf
        temp = temp0
        it = 0
        failed = None  # the last M-step's linear algebra failures, not yet checked
        for it in range(iterations):  # noqa: B007
            ll_new, R, RZ = _loglik(z, views, logp, g, chunk, temp)
            _check(failed)
            if trace is not None:
                trace.append((ll_new, temp))
            # M-step: weighted ridge regression of z on phi(view), with weights R per view.
            XtX = P.T @ (P * R[:, None])
            XtY = P.T @ RZ
            Wb, info_s = torch.linalg.solve_ex(XtX + reg * eye_p, XtY)
            # Residual covariance: sum_n sum_k r_nk (z_n - m_k)(z_n - m_k)^T / N
            M = P @ Wb
            cross = RZ.T @ M
            mm = M.T @ (M * R[:, None])
            Sig = (zz - cross - cross.T + mm) / len(z)
            Sig = (Sig + Sig.T) / 2 + 1e-3 * eye_d
            L, info_c = torch.linalg.cholesky_ex(Sig)
            Li, info_i = torch.linalg.inv_ex(L)
            failed = (info_s != 0) | (info_c != 0) | (info_i != 0)
            g = Gauss(Wb, Li.T, pairs)
            if temp <= 1.0 and abs(ll_new - ll) < TOL:
                ll = ll_new
                break
            ll = ll_new
            temp = max(1.0, temp * anneal)
        _check(failed)
        if best is None or ll > best.loglik:
            best = LatentFit(g, ll, it + 1)
    return best


def prune(views: torch.Tensor, prior: torch.Tensor, mass: float = 0.999):
    """The most common views covering ``mass`` of the frames, renormalised (for speed)."""
    order = torch.argsort(prior, descending=True)
    keep = order[: int((torch.cumsum(prior[order], 0) < mass).sum()) + 1]
    return views[keep], prior[keep] / prior[keep].sum()


def split_moves(
    z: torch.Tensor,
    views: torch.Tensor,
    prior: torch.Tensor,
    start: Gauss,
    dims: list[int] | None = None,
    weakest: int = 0,
    directions: int = 4,
    iterations: int = 60,
    weak: float = 0.25,
    rounds: int = 1,
    together: list[tuple[int, int]] | None = None,
    orders: int = 1,
    extra: list[int] | None = None,
    judge=None,
    log=print,
) -> LatentFit:
    """Escape "no effect" for facts whose effect on the summaries is near zero.

    EM can't move a fact's coefficients away from zero: the noise term absorbs that fact's
    variation, and every small step makes the fit worse first (tests/align/test_latent.py). So for
    each *weak* fact (coefficient norm below ``weak`` times the median), try restarting its
    coefficients along each of the main directions of the left-over noise (both signs), refit, and
    keep the restart if the likelihood improves. Facts are tried in turn, each from the best fit so
    far.

    ``together``: pairs of facts that may only be placed jointly, such as one thing's two
    appearances (entry 72): after the single moves, each pair whose facts are both still weak is
    restarted along two different noise directions at once.

    ``orders``: which facts get placed can depend on the order they are tried in (entry 74), so
    the whole procedure is repeated with the weak facts in that many orders (as found, reversed,
    then shuffled), keeping the fit of highest likelihood.

    ``extra``: facts tried as well as the weak ones, whatever their effect size. A fact can have an
    effect of the right size pointing the wrong way, and is then never weak (entry 92).

    ``judge``: a function scoring a summary model by another objective (higher is better). If
    given, every move is kept or rejected by it instead of by the summaries' likelihood, and
    the moves start from ``start`` itself (entry 102)."""
    best = fit_latent(z, views, prior, iterations=iterations, restarts=1, init=start, jitter=0.0)
    log(f"  split moves: start loglik {best.loglik:.4f}")
    if judge is not None:
        best = LatentFit(start, judge(start), 0)
        log(f"  judged start: {best.loglik:.4f}")
    norms = best.gauss.Wb[:-1].norm(dim=1)
    log("  effect sizes: " + " ".join(f"{float(x):.2f}" for x in norms))
    if dims is None and weakest:
        dims = [int(j) for j in torch.argsort(norms)[:weakest]]
    if dims is None:
        live = norms[norms > 0]
        cut = weak * float(live.median()) if len(live) else 0.0
        dims = [j for j in range(len(norms)) if float(norms[j]) < cut]
    if extra:
        dims = dims + [j for j in extra if j not in dims]
    log(f"  weak facts: {dims}")
    first = best
    # Trials already run, by starting fit and move (decision 32). The same trial often comes up
    # again (a third of one variant's trial rounds on grid pair 1, entry 116): a later order or
    # round reaches a fact from a fit it was already tried from. A trial's result depends only on
    # its start and its move, and the split step reproduces itself bit for bit (entry 115), so the
    # first result is reused. Not with a judge, which may look at more than the summaries.
    cache: dict | None = {} if judge is None else None
    gen = torch.Generator().manual_seed(0)
    for o in range(orders):
        if o == 0:
            order = list(dims)
        elif o == 1:
            order = list(reversed(dims))
        else:
            order = [dims[int(i)] for i in torch.randperm(len(dims), generator=gen)]
        if orders > 1:
            log(f"  order {o + 1}/{orders}: {order}")
        fit = _rounds(
            z,
            views,
            prior,
            first,
            norms,
            order,
            directions,
            iterations,
            rounds,
            together,
            log,
            judge,
            cache,
        )
        if o == 0 or fit.loglik > best.loglik:
            best = fit
    if orders > 1:
        log(f"  best over orders: {best.loglik:.4f}")
    return best


def _rounds(
    z,
    views,
    prior,
    best,
    norms,
    dims,
    directions,
    iterations,
    rounds,
    together,
    log,
    judge=None,
    cache=None,
):
    """Up to ``rounds`` passes of split moves over ``dims`` (then joint moves on ``together``),
    stopping when a pass gains nothing."""
    for r in range(rounds):
        before = best.loglik
        cut = max((float(norms[j]) for j in dims), default=0.0) + 1e-6
        best = _split_round(z, views, prior, best, dims, directions, iterations, log, judge, cache)
        if together:
            # Pairs whose facts both stayed as weak as the weak facts were before this round.
            now = best.gauss.Wb[:-1].norm(dim=1)
            pairs = [
                (a, b)
                for a, b in together
                if a in dims and b in dims and max(float(now[a]), float(now[b])) <= cut
            ]
            best = _joint_round(
                z, views, prior, best, pairs, min(directions, 3), iterations, log, judge, cache
            )
        norms = best.gauss.Wb[:-1].norm(dim=1)
        if best.loglik <= before + 1e-4:
            break
        if r + 1 < rounds:
            log(f"  round {r + 2}")
    return best


def _noise_directions(g: Gauss, n: int) -> torch.Tensor:
    """The ``n`` main directions of the left-over noise, largest first, scaled by their spread."""
    vals, vecs = torch.linalg.eigh(torch.linalg.inv(g.A @ g.A.T))
    return (vecs[:, -n:].T * vals[-n:, None].sqrt()).flip(0)


def _try(
    z, views, prior, best: LatentFit, moves, iterations, judge=None, cache=None
) -> LatentFit | None:
    """Restart the facts in ``moves`` ({fact: effect}) and refit; the result if better.

    ``cache``: results of trials already run, keyed by the starting fit and the move. The key
    holds the starting fit's identity, so the cache keeps a reference to that fit: its identity
    can't pass to another fit while the cache lives."""
    key = None
    if cache is not None:
        key = (id(best), tuple((int(j), w.cpu().numpy().tobytes()) for j, w in moves.items()))
        if key in cache:
            _, result, row = cache[key]
            path = os.environ.get("LATENT_TRACE")
            if path and row is not None:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({**row, "cached": True}) + "\n")
            return result
    Wb = best.gauss.Wb.clone()
    for j, w in moves.items():
        Wb[j] = w
        # While the fact had no effect, the bias absorbed its average contribution.
        Wb[-1] = Wb[-1] - (prior @ views[:, j]) * w
    path = os.environ.get("LATENT_TRACE")  # diagnostic only: record each trial's trajectory
    trace = [] if path else None
    trial = fit_latent(
        z,
        views,
        prior,
        iterations=iterations,
        restarts=1,
        init=Gauss(Wb, best.gauss.A, best.gauss.pairs),
        jitter=0.0,
        trace=trace,
    )
    ok = np.isfinite(trial.loglik) and bool(
        torch.isfinite(trial.gauss.Wb).all() and torch.isfinite(trial.gauss.A).all()
    )
    if ok and judge is not None:
        trial = LatentFit(trial.gauss, judge(trial.gauss), trial.iterations)
    accepted = ok and trial.loglik > best.loglik + 1e-4
    row = None
    if path:
        with open(path, "a", encoding="utf-8") as f:
            row = {
                "facts": [int(j) for j in moves],
                "best": best.loglik,
                "final": trial.loglik,
                "accepted": bool(accepted),
                "trajectory": trace,
            }
            f.write(json.dumps(row) + "\n")
    result = trial if accepted else None
    if cache is not None:
        cache[key] = (best, result, row)
    return result


def _split_round(
    z, views, prior, best: LatentFit, dims, directions, iterations, log, judge=None, cache=None
) -> LatentFit:
    """One pass of split moves over ``dims``, each from the best fit so far."""
    for j in dims:
        improved = False
        for v in _noise_directions(best.gauss, directions):
            for sign in (1.0, -1.0):
                trial = _try(z, views, prior, best, {j: sign * 2 * v}, iterations, judge, cache)
                if trial is not None:
                    best, improved = trial, True
        log(f"  fact {j}: {'improved to ' + format(best.loglik, '.4f') if improved else 'no gain'}")
    return best


def _joint_round(
    z, views, prior, best: LatentFit, pairs, directions, iterations, log, judge=None, cache=None
):
    """Joint split moves: each pair of facts restarted along two different noise directions,
    every order and sign, from the best fit so far."""
    for a, b in pairs:
        improved = False
        top = _noise_directions(best.gauss, directions)
        for i, k in itertools.permutations(range(len(top)), 2):
            for sa, sb in itertools.product((1.0, -1.0), repeat=2):
                moves = {a: sa * 2 * top[i], b: sb * 2 * top[k]}
                trial = _try(z, views, prior, best, moves, iterations, judge, cache)
                if trial is not None:
                    best, improved = trial, True
        log(
            f"  facts {a}+{b} together: "
            + ("improved to " + format(best.loglik, ".4f") if improved else "no gain")
        )
    return best
