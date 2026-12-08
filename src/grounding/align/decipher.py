"""Decipherment: aligning language to frames through the two trained models.

    uv run python -m grounding.align.decipher runs/pilot/pair-001

The language stream is treated as a code for a hidden sequence of frames (experiment log,
entries 21-40; technical decision 19). Nothing pairs a sentence with a frame. Instead:

- **The frame model proposes.** For each language episode, a particle filter keeps
  ``particles`` guesses at the hidden frame history. At each sentence a guess either stays on its
  frame or moves to one of ``candidates`` next frames sampled from the trained frame model's
  joint head (technical decision 18).
- **The language side weighs the guesses**, in two ways:
  - *Words*, through shared role tables. Each kind of frame feature (a value that is on, turned
    on, turned off, or "nothing changed") has one table over roles: this agent, another agent,
    this object, another object, this place, another place, or a specific non-entity word. A
    *matching* turns roles into words, and a further component points at the word for the
    acting agent's place. With ``emission: sentence`` (``SentenceFit``) each sentence is about
    one fact, and all its words come from that fact; with ``emission: word`` (``Fit``) each word
    comes from any fact on its own.
  - *The language model's summaries* at sentence ends (technical decision 17), as a Gaussian
    whose mean is linear in the frame's values (``summary_features: pairs`` adds the product of
    every two live values; experiment log, entries 42-47), softened by ``summary_power``.
- **EM** refits the tables (and the Gaussian, from ``summary_from``) to the particles' paths.
  Before a particle first moves, each episode keeps exact odds over every start frame.

**Search over matchings.** All matchings are ranked by how far apart the two streams' raw
frequency profiles are under each, the top ``shortlist`` are each fitted separately, and the one
whose fit best explains held-out *selection* episodes is kept. Nothing here reads ``hidden/``.

Writes to ``<pair>/align/<name>/``: ``summary.json`` (shortlist, finalists' scores, selection),
``finalist-<i>.pt`` (fitted tables) and ``finalist-<i>.npz`` (the decoded frame at every sentence
end of the score episodes, for ``grounding.analysis.score --kind decipher``), and ``run.json``.
"""

import argparse
import itertools
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import yaml

from grounding.align.run import ALIGN_PARTS
from grounding.align.structure import FrameLayout, WordTypes, _transitions, frame_layout, word_types
from grounding.align.units import UnitView, find_units, find_units_vector
from grounding.align.words import Roles, class_cuts, role_options
from grounding.data.load import LangStream, load_lang, load_obs
from grounding.data.tokens import EPISODE, STOP
from grounding.models.train import load_model
from grounding.runs.record import make_record, read_record, write_record
from grounding.runs.seeds import part_rngs


@dataclass(frozen=True)
class DecipherConfig:
    lang_model: str = "lang-ps"  # folders under <pair>/models/
    frame_model: str = "obs-joint"
    train_episodes: int = 512  # language episodes for fitting
    # Online EM (development): the fit episodes are cut into this many windows, each iteration
    # filters one window in turn, and the tables' counts blend with the previous iteration's
    # as memory * old + (1 - memory) * new. 1 and 0.0: the plain batch EM.
    episode_windows: int = 1
    # Annealed word evidence (development): the word emissions are raised to a power that rises
    # linearly from word_ramp_start to 1 over the first word_ramp iterations. 0: off.
    word_ramp: int = 0
    # The summary model is refitted only before this iteration (development); 0: always.
    summary_until: int = 0
    # The summary model's sums blended across refits, memory * old + (1 - memory) * new
    # (development); 0.0: each refit stands alone.
    summary_memory: float = 0.0
    # Keep the split step's result only if the method's own fit doesn't fall (development).
    split_guard: bool = False
    # (development) The summaries' leftover after the summary model carries over between
    # sentences: each sentence's summary is scored on z_t - rho z_{t-1} against
    # mean(view_t) - rho mean(view_{t-1}), and the model refitted on the same differences
    # (pre-whitening for first-order autocorrelated noise). 0.0: independent noise.
    summary_ar: float = 0.0
    # (development) In the update with recent_change, a sentence on which the path stepped to an
    # identical frame counts as moved, as the filter weighs it ("nothing changed"); off: it is
    # recounted as a stay, so E- and M-step differ for such sentences (found 4 Dec).
    update_wait_moves: bool = False
    # Particle Gibbs (development): each fit batch's filter keeps one reference path per episode
    # from the previous pass (conditional SMC), with ancestor sampling among the particles whose
    # frame equals the reference's (exact for a Markov frame model, approximate otherwise).
    particle_gibbs: bool = False
    word_ramp_start: float = 1.0
    count_memory: float = 0.0
    select_episodes: int = 128  # language episodes for choosing between finalists
    score_episodes: int = 300  # held-out language episodes decoded for scoring
    batch: int = 64  # episodes per particle-filter batch
    max_sentences: int = 100  # per episode
    # word positions per sentence; 0: the language stream's longest sentence (``positions``), so
    # no sentence is cut short (a fixed 6 cut the tense off the main worlds' 7-token sentences)
    sentence_tokens: int = 6
    particles: int = 32
    candidates: int = 4  # next frames sampled per particle per sentence
    # Also weigh, exactly, every frame one appearance change or one disappearance away from each
    # particle's frame, scored by the frame model: rare single changes such as an agent turning
    # hungry are then never missed for want of a sample (entry 94). Grid structure only.
    edit_proposals: bool = False
    # Which things get edit proposals: "all", or "movers" (only things that change place on their
    # own, the agents, found from the frame stream): edits of objects harm them (entry 109).
    edit_things: str = "all"
    # Fit each finalist several ways, each a dict of settings to change, and keep the fit with the
    # best selection score. Which way suits a pair depends on where a blank-start fit settles, and
    # the selection score picks the better fit (entry 109). Empty: one fit, as configured.
    fit_variants: list = field(default_factory=list)
    # A sentence may report any change of the most recent move, not only a change since the last
    # sentence: the language tells one world step as several sentences ("A goes to the river. A is
    # hungry."), and every change of the step shows in the frame at once (entry 95).
    recent_change: bool = False
    # Which paths the summary model is fitted to each iteration: the filter's own ("posterior"),
    # drawn with the summary model's help, or a second set drawn from the words alone ("words"),
    # so a wrong summary model can't steer the paths that confirm it (entry 102).
    summary_paths: str = "posterior"
    # Split moves are kept or rejected by the method's own fit (words and summaries together,
    # on the first fit batch, fixed draws) instead of by the summaries' likelihood alone: on
    # both grid pairs that fit prefers the true-frame summary model, and the summaries alone
    # don't (entry 102).
    split_judge: bool = False
    # Fit the summary model to each sentence's average view over all the filter's particles,
    # instead of to a few sampled paths. Where the filter is unsure (an object lying unseen
    # between being dropped and taken), a sampled path's view is a guess, and regressing the
    # summaries on guesses shrinks and bends the fitted effects; the average is the standard cure
    # (regression calibration). Entry 106.
    summary_soft: bool = False
    # Exact inference for each object, given the rest of each decoded frame
    # (grounding.align.objects, technical decision 30). ``exact_objects``: decode with it.
    # ``exact_objects_from`` > 0: every iteration after that one learns from the exactly inferred
    # paths instead of the particles' sampled ones (entry 106). Grid video only.
    exact_objects: bool = False
    exact_objects_from: int = 0
    # The summaries' weight inside exact object inference; below 0, the filter's summary_power.
    # The summary model can hold wrong rows for an object and outvote the world model (entry 108).
    exact_objects_kappa: float = -1.0
    iterations: int = 12
    own_prior: float = 20.0  # pseudo-counts on each value's own entity words, to start
    # Pseudo-counts tying each other word to the changes that happen about as often as it is said,
    # from each stream's own rates (0: off; entry 93). Grid structure only.
    rate_prior: float = 0.0
    smooth: float = 0.01
    summary_power: float = 0.2
    # Bring the summaries in gradually: their weight rises from summary_ramp_start to
    # summary_power over the first summary_ramp iterations, so the words shape the frames before
    # the summaries can lock early guesses in (0: off; entry 97).
    summary_ramp: int = 0
    # Before the first filter pass, fit the summary model to the summaries' own distribution (a
    # mixture over the frame stream's unit views, then split moves), so the filter starts with
    # it instead of none (entry 97). No pairing. Grid structure only.
    summary_first: bool = False
    summary_ramp_start: float = 0.1
    summary_features: str = "linear"  # "linear": the frame; "pairs": also products of live values
    emission: str = "sentence"  # "word": each word from any fact; "sentence": all from one fact
    summary_from: int = 5  # iteration from which the summaries count
    freeze_mixture: int = 8  # iteration from which the mixture weights stay fixed
    update_paths: int = 8  # particle paths per episode used in each update
    shortlist: int = 6
    # Split moves on the summary model after this iteration (0: off; units only, entry 69).
    split_at: int = 0
    # Keep the frame model's keys and values for each particle's history, so a step puts only the
    # new frame through the model instead of the whole history. Checked bit-identical to the full
    # recompute on the GPU at a real search's size, with and without the sampler graph (entry 91).
    context_cache: bool = True
    # Replay the frame model's sampler as a CUDA graph on the GPU: the same operations in the same
    # order, launched at once, so the same numbers (entry 83); no effect on the CPU.
    sampler_graph: bool = True
    # The frame model's sampler with its hidden units sorted by degree, multiplying only the units
    # known so far ("degree"), or as trained ("plain"). Decision 32: same network, other rounding.
    sampler_order: str = "plain"
    # Fit and selection episodes batched by length, so batches don't run on after most of their
    # episodes have ended (decision 32): each episode's filter draws other random numbers.
    sort_episodes: bool = False
    # Word counts added up in a fixed order on the GPU (decision 32). Its atomic additions finish
    # in any order, so without this a fit doesn't reproduce itself from the same seeds (entry 116).
    deterministic: bool = False
    # The exact method's interventional prior (grounding.align.exact.inverse; log entries 137-138):
    # the temperature of the softmax that picks the sentences ending each fact (0.05: nearly the
    # single best); and "graph": no ending is seeded for a fact the world graph never switches off
    # (a broken vase never mends, so no sentence can be its ending); and "compat": a sentence may
    # seed a fact's ending only if the tables read it as a change the world graph allows as that
    # fact switches off (log entry 139: one language model seeded "B took the vase" as ending
    # "B holds the vase"); and "support": a sentence may seed an ending only if the corpus shows it
    # directly after the onset sentence somewhere (log entry 139).
    inverse_tau: float = 0.05
    inverse_graph: bool = False
    inverse_compat: bool = False
    inverse_support: bool = False
    # How many of the leading finalists (by selection score) are fitted again from the next seed,
    # each keeping the fit its selection score prefers (decision 37).
    reseed_top: int = 0
    split_weakest: int = 0  # facts of smallest effect to try (0: those below a quarter of median)
    # Also try every appearance unit of every thing, whatever its effect size (entry 92).
    split_looks: bool = False
    split_rounds: int = 1
    split_orders: int = 1  # orders of the weak facts to try, keeping the likeliest (entry 74)
    # The split step's cost grows with the number of distinct unit views, about five times larger
    # on the main worlds than on the pilot (entry 124). Method options, not in any frozen config:
    # ``split_views`` > 0 keeps only that many of the commonest views (renormalised) for the
    # split step; ``split_summary_step`` > 1 uses every so-many-th summary.
    split_views: int = 0
    split_summary_step: int = 1
    # With ``split_views``: the views kept are drawn by their prior, without replacement, from a
    # fixed seed, rather than taking the commonest (so rare states keep some representatives).
    split_views_sample: bool = False
    # The split step's passes without storing the summaries x views matrix (``align.latent_flash``,
    # FlashAttention's tiling): about 1.7 times faster at the main grid's size and no large memory
    # at any view count, the same quantities up to rounding (decision 49).
    split_flash: bool = False
    # EM's stopping tolerance in the split step (frozen: 1e-5); a trial is kept only if it gains
    # more than 1e-4 (decision 49).
    split_tolerance: float = 1e-5
    # Particle filter resampling (development; frozen: multinomial at every step).
    # ``resampling: systematic``: one uniform draw per episode and evenly spaced positions through
    # the cumulative weights (lower variance). ``resample_ess`` > 0: particles carry weights across
    # steps, and an episode is resampled only when its effective sample size falls below
    # ``resample_ess`` x particles (keeps diversity between informative steps).
    resampling: str = "multinomial"
    resample_ess: float = 0.0
    # The frame sampler by speculative sampling from each particle's current frame (development;
    # FrameModel.sample_next_speculative): the same distribution of candidates, other draws.
    speculative_sampler: bool = False
    # Also restart one thing's appearances together while both stay weak (entry 72).
    split_together: bool = False
    # Screening (0: off): the ``screen`` matchings closest by raw counts each get a short fit
    # (``screen_episodes``, ``screen_iterations``), and the ``shortlist`` that best explain the
    # selection episodes go on to the full fit. Raw counts alone can't tell some matchings apart.
    screen: int = 0
    screen_episodes: int = 128
    screen_iterations: int = 4
    # How words are sorted into kinds (grid video only): "rules", the pilot's grammar rules
    # (structure.word_types), or "classes", found from the language stream alone (align.words).
    word_kinds: str = "rules"
    # State vectors: "fixed" keeps the agents in one order (the pilot, decision 19); "all" searches
    # every order (decision 22). Grid video always searches every order.
    agent_orders: str = "fixed"
    # State vectors: "rules" uses the pilot's hand-written parser (structure.frame_layout);
    # "statistics" finds the structure from the frame stream's statistics alone
    # (units.find_units_vector) and deciphers through units, as for grid video.
    structure: str = "rules"
    # Grid video only. grid_units: "split" keeps where a thing is apart from how it looks;
    # "joint" makes each place-and-appearance one unit (align.units). valid_only: candidate frames
    # that break the frame stream's own structure (a thing drawn twice) get no weight.
    grid_units: str = "split"
    valid_only: bool = False
    # Grid structure only (technical decision 35): also offer matchings with one more thing-word
    # than things in the frames (a word naming nothing the observer sees) or one fewer (a thing no
    # word names), so the overlap sweep's streams can name different things. The search chooses.
    spare_words: bool = False
    # (exact engine) names are assigned to things class by class: each language class (words that
    # stand in for each other) names a group of things of one structural kind (agents carry several
    # things, objects are carried), matched by size, with the names permuted only within a group
    class_kinds: bool = False
    # Technical decision 32: a fit variant that matches an earlier one except that it runs longer
    # and turns exact objects on only after the earlier one's last iteration starts from that
    # variant's fitted state instead of from scratch. Its first iterations would be identical, so
    # the result is the same; only the time differs.
    fork_variants: bool = False
    seed: int = 0  # restart seed for a fit's random draws; restarts measure variance

    @classmethod
    def from_yaml(cls, path: Path) -> DecipherConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data.pop("exact", None)  # the exact search's own settings (grounding.align.exact.run)
        return cls(**data)


@dataclass(frozen=True)
class Matching:
    """Which word names each frame entity: per agent, per object block, per place id."""

    agents: tuple[int, ...]
    objects: tuple[int, ...]
    places: tuple[int, ...]


# ---------------------------------------------------------------------------------------------
# Language batches
# ---------------------------------------------------------------------------------------------


@dataclass
class Batch:
    tok: torch.Tensor  # sentences x episodes x positions; V marks padding
    real: torch.Tensor  # sentences x episodes
    z: torch.Tensor | None  # sentences x episodes x summary size
    ends: list[np.ndarray]  # per episode, token positions of its sentence ends


def _index_add(t: torch.Tensor, dim: int, index, source, deterministic: bool) -> torch.Tensor:
    """``t.index_add_``, and with ``deterministic`` PyTorch's deterministic version of it: on the
    GPU the plain one adds with atomic operations, whose order (and so whose rounding) changes
    from run to run, which made fits drift apart (entry 116). Only this operation is switched:
    switching deterministic mode on for the whole fit cost about 40% of the filter's time."""
    if not (deterministic and t.is_cuda):
        return t.index_add_(dim, index, source)
    prev = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        return t.index_add_(dim, index, source)
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=warn)


def positions(cfg: DecipherConfig, lang: LangStream) -> int:
    """Word positions per sentence: ``cfg.sentence_tokens``, or with 0 the number of words in the
    longest sentence of the language stream's non-held-out episodes (episode markers left out).
    Read from the language stream alone; a fixed number shorter than the longest sentence cuts
    its last words (on the main worlds, the tense of "drops" sentences, so a past drop read as a
    new one)."""
    if cfg.sentence_tokens:
        return cfg.sentence_tokens
    stop, epi = lang.words.index(STOP), lang.words.index(EPISODE)
    starts = np.append(lang.episode_start, len(lang.tokens))
    keep = np.repeat(~lang.held_out, np.diff(starts))  # each token's episode is not held out
    toks = lang.tokens[keep]
    toks = toks[toks != epi]
    ends = np.flatnonzero(toks == stop)
    return int((np.diff(np.concatenate([[-1], ends])) - 1).max())


def make_batches(
    lang: LangStream, eps: np.ndarray, cfg: DecipherConfig, lm, dev, cache: dict | None = None
) -> list[Batch]:
    """Padded batches of whole episodes, with the language model's summaries at each sentence end.

    ``cache``: summaries already computed for this pair's language model, by episode, used as they
    are and added to (decision 32). The model runs on one episode at a time, so an episode's
    summaries don't depend on what else is computed; a cached copy is the same bit for bit."""
    starts = np.append(lang.episode_start, len(lang.tokens))
    stop, epi, V = lang.words.index(STOP), lang.words.index(EPISODE), len(lang.words)
    J = positions(cfg, lang)
    out = []
    for i in range(0, len(eps), cfg.batch):
        chunk = eps[i : i + cfg.batch]
        sents, ends, zs = [], [], []
        for e in chunk:
            toks = lang.tokens[starts[e] : starts[e + 1]]
            end = np.flatnonzero(toks == stop)[: cfg.max_sentences]
            b = 0
            s = []
            for x in end:
                s.append([t for t in toks[b:x] if t != epi][:J])
                b = x + 1
            sents.append(s)
            ends.append(starts[e] + end)
            if lm is not None:
                key = (int(e), len(end))
                if cache is not None and key in cache:
                    zs.append(cache[key].to(dev))
                    continue
                with torch.no_grad():
                    t_ = torch.tensor(toks.astype(np.int64), device=dev)[None]
                    zs.append(lm.summaries(t_)[0, torch.tensor(end, device=dev)].float())
                if cache is not None:
                    cache[key] = zs[-1].cpu()
        T = max(map(len, sents))
        tok = np.full((T, len(chunk), J), V, np.int64)
        real = np.zeros((T, len(chunk)), bool)
        for b, s in enumerate(sents):
            for t, w in enumerate(s):
                tok[t, b, : len(w)] = w
                real[t, b] = True
        z = None
        if lm is not None:
            z = torch.zeros(T, len(chunk), zs[0].shape[1], device=dev)
            for b, zz in enumerate(zs):
                z[: len(zz), b] = zz
        out.append(Batch(torch.tensor(tok, device=dev), torch.tensor(real, device=dev), z, ends))
    return out


def standardise(batches: list[Batch], mu=None, sd=None):
    if batches[0].z is None:
        return None, None
    if mu is None:
        allz = torch.cat([b.z[b.real] for b in batches])
        mu, sd = allz.mean(0), allz.std(0) + 1e-6
    for b in batches:
        b.z = (b.z - mu) / sd
    return mu, sd


# ---------------------------------------------------------------------------------------------
# The model: tables, tying, emissions
# ---------------------------------------------------------------------------------------------


class Gauss:
    """z ~ N(W phi(f) + b, Sigma): the summary as a noisy linear view of features of the frame.

    phi(f) is the frame's values and, if ``pairs`` is given, the product of each listed pair of
    values. A language model may store a fact (where an object is) only in combination with others
    (where the agents are), so that no straight-line read-out of single values reaches it; the
    products let the Gaussian use such facts (experiment log, entry 42).
    """

    def __init__(self, Wb: torch.Tensor, A: torch.Tensor, pairs: torch.Tensor | None = None):
        self.Wb, self.A, self.pairs = Wb, A, pairs
        # -0.5 log det(Sigma) = sum log diag(A): without this width penalty a worse fit (wider
        # Sigma) scores better whenever fits are compared (experiment log, entry 40).
        self.norm = torch.log(torch.diagonal(A).abs()).sum()

    @staticmethod
    def features(f: torch.Tensor, pairs: torch.Tensor | None) -> torch.Tensor:
        parts = [f]
        if pairs is not None:
            parts.append(f[:, pairs[0]] * f[:, pairs[1]])
        parts.append(torch.ones(len(f), 1, device=f.device))
        return torch.cat(parts, 1)

    @classmethod
    def fit(
        cls,
        X: torch.Tensor,
        Y: torch.Tensor,
        reg: float = 1e-2,
        pairs: torch.Tensor | None = None,
        chunk: int = 32768,
        prior: tuple | None = None,
        memory: float = 0.0,
    ) -> Gauss:
        """Ridge regression of Y on phi(X), accumulated in chunks to bound memory.

        ``prior`` and ``memory`` (development): the sums are blended with an earlier fit's
        (its ``stats``), as memory * earlier + (1 - memory) * these."""
        n = len(X)
        XtX = XtY = None
        YtY = Y.T @ Y
        for i in range(0, n, chunk):
            P = cls.features(X[i : i + chunk], pairs)
            a, b = P.T @ P, P.T @ Y[i : i + chunk]
            XtX, XtY = (a, b) if XtX is None else (XtX + a, XtY + b)
        if prior is not None and memory:
            pXX, pXY, pYY, pn = prior
            XtX, XtY = memory * pXX + (1 - memory) * XtX, memory * pXY + (1 - memory) * XtY
            YtY, n = memory * pYY + (1 - memory) * YtY, memory * pn + (1 - memory) * n
        stats = (XtX, XtY, YtY, n)
        eye = torch.eye(XtX.shape[0], device=X.device)
        Wb = torch.linalg.solve(XtX + reg * eye, XtY)
        # Residual covariance from the sums: (Y - P Wb)^T (Y - P Wb) / n.
        RtR = YtY - Wb.T @ XtY - XtY.T @ Wb + Wb.T @ XtX @ Wb
        Sig = (RtR + RtR.T) / (2 * n) + 1e-3 * torch.eye(Y.shape[1], device=X.device)
        L, bad = torch.linalg.cholesky_ex(Sig)
        if int(bad) and X.dtype == torch.float32:
            # With many sentences the sums' float32 rounding can leave the residual covariance
            # not positive-definite: only then, the same fit in float64 (where float32 succeeds,
            # the result is unchanged, bit for bit).
            g = cls.fit(X.double(), Y.double(), reg, pairs, chunk)
            return cls(g.Wb.float(), g.A.float(), pairs)
        g = cls(Wb, torch.linalg.inv(L).T, pairs)
        if memory:
            g.stats = stats
        return g

    @classmethod
    def fit_ar(cls, Xc, Xp, Y, Yp, rho: float, reg: float = 1e-2, pairs=None) -> Gauss:
        """Ridge regression of Y - rho Yp on phi(Xc) - rho phi(Xp): the summary model under
        first-order autocorrelated noise; A is the innovations' (development)."""
        P = cls.features(Xc, pairs) - rho * cls.features(Xp, pairs)
        W_ = Y - rho * Yp
        n = len(P)
        XtX, XtY, YtY = P.T @ P, P.T @ W_, W_.T @ W_
        eye = torch.eye(XtX.shape[0], device=P.device)
        Wb = torch.linalg.solve(XtX + reg * eye, XtY)
        RtR = YtY - Wb.T @ XtY - XtY.T @ Wb + Wb.T @ XtX @ Wb
        Sig = (RtR + RtR.T) / (2 * n) + 1e-3 * torch.eye(Y.shape[1], device=P.device)
        return cls(Wb, torch.linalg.inv(torch.linalg.cholesky(Sig)).T, pairs)

    def mean(self, f: torch.Tensor) -> torch.Tensor:
        return self.features(f, self.pairs) @ self.Wb

    def logp(self, f: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Log density of each z given frame f, up to the constant -0.5 D log(2 pi)."""
        r = (z - self.mean(f)) @ self.A
        return -0.5 * (r * r).sum(1) + self.norm


COUNTS = "counts"  # frame_model value: counted transitions instead of a trained frame model
NO_LM = "none"  # lang_model value: no language model, so no summaries


_PREFIX: dict = {}


def _gather_prefix(x: torch.Tensor, src: torch.Tensor, P: int, out: torch.Tensor) -> torch.Tensor:
    """``out[:, ..., :P, :] = x[src, ..., :P, :]`` for a tensor laid out (rows, heads, positions,
    values) or (rows, positions, values), in one pass; ``out``'s later positions are left as they
    are (decision 32). A copy, so exact."""
    shp = x.shape
    R, D = shp[0], shp[-1]
    T = shp[-2]
    H = shp[1] if x.dim() == 4 else 1
    vec = 4 if D % 4 == 0 else 2 if D % 2 == 0 else 1  # the widest piece that divides a row
    if vec not in _PREFIX:
        t = {4: "float4", 2: "float2", 1: "float"}[vec]
        _PREFIX[vec] = torch.cuda._compile_kernel(
            r"""
extern "C" __global__ void gather_prefix(const VT* __restrict__ x, VT* __restrict__ out,
                                         const long long* __restrict__ src, long long n,
                                         int H, int T, int P, int DV) {
    // One piece a thread: each (row, head) block's first P positions are contiguous.
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = i % (P * DV);
    const long long rh = i / (P * DV);
    const int h = rh % H;
    const long long r = rh / H;
    const long long s = src[r];
    out[(r * H + h) * T * DV + e] = x[(s * H + h) * T * DV + e];
}
""".replace("VT", t),
            "gather_prefix",
        )
    n = R * H * P * (D // vec)
    if n:
        _PREFIX[vec](
            grid=((n + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[x, out, src.contiguous(), n, H, T, P, D // vec],
        )
    return out


class _StepGraphs:
    """Whole filter steps recorded as CUDA graphs and replayed (decision 32; with
    GROUNDING_CALL_GRAPHS=1, on the paths whose steps never wait for the GPU).

    The particles' state lives in fixed buffers; a step reads them and writes its results back into
    them. Each kind of step (with or without start frames drawn) runs plainly the first time it
    appears, is recorded the second time, and is then replayed with the step number copied in: the
    same jobs, random draws included, on the same numbers, launched as one. One per filter call
    (each batch's shapes differ)."""

    def __init__(self, dev):
        self.dev, self.graphs, self.seen, self.state = dev, {}, set(), None
        self.t = torch.zeros(1, dtype=torch.long, device=dev)
        self.pool = torch.cuda.graph_pool_handle()

    def step(self, body, S, t: int, any_un: bool):
        if self.state is None:  # fixed buffers for the state, from now on
            self.state = {k: (v.clone() if v is not None else None) for k, v in S.items()}
        st = self.state
        key = bool(any_un)
        if key not in self.graphs:
            if key not in self.seen:
                self.seen.add(key)
                out = body(st, t, any_un)
                for k, v in out.items():
                    if v is not None and v is not st[k]:
                        st[k].copy_(v)
                return st
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = body(st, self.t, any_un)
                for k, v in out.items():
                    if v is not None and v is not st[k]:
                        st[k].copy_(v)
            self.graphs[key] = graph
        self.t.fill_(t)
        self.graphs[key].replay()
        return st


class _CallGraphs:
    """Repeated calls recorded as CUDA graphs and replayed (decision 32; GROUNDING_CALL_GRAPHS=1,
    off until checked bit for bit).

    A filter step makes the same calls (emissions, unit views, ...) at every step, each a few dozen
    small GPU jobs, and where the GPU's work is light (the co-occurrence control) the step is spent
    launching them. A call seen ``RECORD_AFTER`` times with the same function, input shapes,
    dtypes and other arguments is recorded once, then replayed: its inputs copied into fixed
    buffers, the same jobs run on the same numbers, launched as one, its outputs copied out at
    once. Calls wrapped must not wait for the GPU nor make shapes from its values. Made afresh for
    each filter pass, as the tables change between passes."""

    RECORD_AFTER = 2

    def __init__(self):
        self.seen: dict = {}
        self.graphs: dict = {}
        self.pool = torch.cuda.graph_pool_handle()

    @staticmethod
    def _spec(x, tens: list):
        if isinstance(x, torch.Tensor):
            tens.append(x)
            return ("T", tuple(x.shape), x.dtype, x.stride(), x.device)
        if isinstance(x, (list, tuple)):
            return (type(x).__name__, tuple(_CallGraphs._spec(y, tens) for y in x))
        return ("V", x)

    @staticmethod
    def _fill(x, it):
        if isinstance(x, torch.Tensor):
            return next(it)
        if isinstance(x, (list, tuple)):
            return type(x)(_CallGraphs._fill(y, it) for y in x)
        return x

    @staticmethod
    def _clone(x):
        if isinstance(x, torch.Tensor):
            return x.clone()
        if isinstance(x, (list, tuple)):
            return type(x)(_CallGraphs._clone(y) for y in x)
        return x

    def wrap(self, name: str, fn):
        def call(*args, **kw):
            tens: list = []
            key = (name, self._spec(args, tens), self._spec(sorted(kw.items()), tens))
            ent = self.graphs.get(key)
            if ent is None:
                self.seen[key] = self.seen.get(key, 0) + 1
                if self.seen[key] <= self.RECORD_AFTER:
                    return fn(*args, **kw)
                static = [x.clone() for x in tens]
                sargs = self._fill(args, iter(static[: self._count(args)]))
                skw = dict(self._fill(sorted(kw.items()), iter(static[self._count(args) :])))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool):
                    out = fn(*sargs, **skw)
                ent = self.graphs[key] = (graph, static, out)
            graph, static, out = ent
            for a, b in zip(static, tens, strict=True):
                a.copy_(b)
            graph.replay()
            return self._clone(out)

        return call

    @staticmethod
    def _count(x) -> int:
        if isinstance(x, torch.Tensor):
            return 1
        if isinstance(x, (list, tuple)):
            return sum(_CallGraphs._count(y) for y in x)
        return 0


def _unique_rows(x: torch.Tensor):
    """Distinct rows of ``x``, the index of one occurrence of each, and each row's distinct row."""
    u, inv = torch.unique(x, dim=0, return_inverse=True)
    first = torch.empty(len(u), dtype=torch.long, device=x.device)
    first.scatter_(0, inv, torch.arange(len(x), device=x.device))
    return u, first, inv


class CountedFrames:
    """A frame "model" with no neural network, for the no-neural-model baseline: next frames are
    drawn from the frame stream's own counted transitions out of the current frame. A frame never
    seen as a source borrows the change from the nearest one that was (fewest values different).
    It has the calls the particle filter makes of a trained frame model; its "context" is just
    the current frame, so it sees no further back than one frame.

    Frames are looked up by a code. Up to 62 values the code is the frame's bits, as first built
    for state vectors; longer frames, such as grid video's, get a random 64-bit hash instead (a
    collision would need two of the stream's frames to agree on it by chance)."""

    joint = True
    floor = 1e-6  # log_prob_next's probability for a change never counted from that frame
    # With ``fast_source`` set, ``_source`` assumes every frame is found among the counted sources
    # and counts the ones that aren't in ``misses`` (on the GPU, so nothing waits for it); a pass
    # that had any is redone without it (``Fit.run``), so the numbers are the same either way.
    fast_source = False
    misses: torch.Tensor | None = None
    FAST_MISSES = 64  # (a pass on pair 1 had at most 16 in a call)

    def __init__(self, obs, device: str, chunk: int = 4096, deterministic: bool = False):
        f0, f1, w = _transitions(obs, ~obs.held_out)
        d = f0.shape[1]
        self.dev, self.chunk = device, chunk
        gen = torch.Generator().manual_seed(0)
        mix = torch.randint(-(2**62), 2**62, (d,), generator=gen, dtype=torch.int64).to(device)
        self.bits = 2 ** torch.arange(d, device=device, dtype=torch.int64) if d <= 62 else mix
        self.mix = mix  # codes changes (values -1, 0, 1), which bits can't tell apart
        code0 = (torch.tensor(f0, device=device).long() * self.bits).sum(1)
        order = torch.argsort(code0)
        self.f0 = torch.tensor(f0, dtype=torch.float32, device=device)[order]
        self.f1 = torch.tensor(f1, dtype=torch.float32, device=device)[order]
        code0 = code0[order]
        self.codes, first = torch.unique_consecutive(code0, return_inverse=True)
        self.src = torch.zeros(len(self.codes), d, device=device)
        self.src[first] = self.f0
        self._binary = bool(((self.src == 0) | (self.src == 1)).all())
        self.cw = torch.cumsum(torch.tensor(w[order.cpu().numpy()], device=device), 0)
        ends = torch.searchsorted(first, torch.arange(len(self.codes), device=device), right=True)
        self.row_end = self.cw[ends - 1]
        self.row_start = torch.cat([torch.zeros(1, device=device), self.row_end[:-1]])
        starts = np.append(obs.episode_start, len(obs.frames))
        self.ctx = int(np.diff(starts).max())
        # For log_prob_next: each source frame's counted weight for each change it makes.
        key = self._key(first, self._change(self.f1 - self.f0))
        key, order2 = torch.sort(key)
        self.keys, inv = torch.unique_consecutive(key, return_inverse=True)
        wt = torch.tensor(w[order.cpu().numpy()], device=device, dtype=self.cw.dtype)[order2]
        self.key_w = _index_add(
            torch.zeros(len(self.keys), device=device, dtype=wt.dtype), 0, inv, wt, deterministic
        )

    def _change(self, delta: torch.Tensor) -> torch.Tensor:
        return (delta.long() * self.mix).sum(1)

    @staticmethod
    def _key(src: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
        return change * 1_000_003 + src

    def context(self, frames: torch.Tensor) -> torch.Tensor:
        return frames

    @torch.no_grad()
    def log_prob_next(self, h: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
        """Log probability that the next frame is ``nxt``: the counted share of the source
        frame's transitions that make the change from h to nxt (a frame never seen as a source
        borrows its nearest one's changes, as in sample_next). Changes never counted from that
        source get ``floor``, so no frame is impossible outright."""
        idx = self._source(h)
        k = self._key(idx, self._change(nxt - h))
        pos = torch.searchsorted(self.keys, k).clamp(max=len(self.keys) - 1)
        w = torch.where(self.keys[pos] == k, self.key_w[pos], torch.zeros_like(self.key_w[pos]))
        p = w / (self.row_end[idx] - self.row_start[idx])
        return torch.log(p.clamp(min=self.floor)).float()

    def _source(self, h: torch.Tensor) -> torch.Tensor:
        code = (h.long() * self.bits).sum(1)
        idx = torch.searchsorted(self.codes, code).clamp(max=len(self.codes) - 1)
        if self.fast_source:
            # Without waiting for the GPU: up to ``FAST_MISSES`` frames not found (sorted to the
            # front) are searched for as below, every call; more than that are counted in
            # ``misses``, and the pass is redone the plain way. Frames of 0s and 1s have
            # whole-number distances, exact whatever the order of the sums, and argmin takes the
            # first nearest, so each gets the same source.
            miss = self.codes[idx] != code
            sel = torch.argsort((~miss).to(torch.int8), stable=True)[: self.FAST_MISSES]
            x = h[sel]
            dist = x.sum(1, keepdim=True) + self.src.sum(1)[None] - 2 * x @ self.src.T
            idx[sel] = torch.where(miss[sel], dist.argmin(1), idx[sel])
            self.misses += (miss.sum() - len(sel)).clamp(min=0)
            return idx
        miss = torch.nonzero(self.codes[idx] != code).flatten()
        fast = os.environ.get("GROUNDING_SMOOTH_FAST", "1") == "1" and len(miss) and self._binary
        if fast and bool(((h[miss] == 0) | (h[miss] == 1)).all()):
            # Each distinct missing frame searched once (decision 32). Frames of 0s and 1s have
            # whole-number distances, exact whatever the order of the sums, and argmin takes the
            # first nearest, so each frame gets the same source as when searched on its own.
            # Found sources are remembered by each frame's bytes for the whole search (the counted
            # sources never change), so a frame is searched for once.
            # Distinct frames found on their bits packed into 64-bit words (one-to-one for 0s and
            # 1s, and a far cheaper sort than one over float rows).
            hm = h[miss]
            nb = (hm.shape[1] + 63) // 64 * 64
            bits = torch.nn.functional.pad(hm.to(torch.int64), (0, nb - hm.shape[1]))
            w64 = 2 ** torch.arange(63, -1, -1, device=hm.device, dtype=torch.int64)
            w64[0] = -(2**63)  # the top bit, as a signed 64-bit word
            words = (bits.reshape(len(hm), -1, 64) * w64).sum(-1)
            wu, first, inv = _unique_rows(words)
            xu = hm[first]
            keys = [r.tobytes() for r in wu.cpu().numpy()]
            memo = self.__dict__.setdefault("_nearest", {})
            found = [memo.get(k, -1) for k in keys]
            todo = [i for i, f in enumerate(found) if f < 0]
            if todo:
                xt = xu[torch.tensor(todo, device=xu.device)]
                near = torch.empty(len(xt), dtype=idx.dtype, device=idx.device)
                for i in range(0, len(xt), self.chunk):
                    x = xt[i : i + self.chunk]
                    dist = x.sum(1, keepdim=True) + self.src.sum(1)[None] - 2 * x @ self.src.T
                    near[i : i + self.chunk] = dist.argmin(1)
                for i, nv in zip(todo, near.tolist(), strict=True):
                    found[i] = nv
                    memo[keys[i]] = nv
            idx[miss] = torch.tensor(found, dtype=idx.dtype, device=idx.device)[inv]
            return idx
        for i in range(0, len(miss), self.chunk):
            m = miss[i : i + self.chunk]
            x = h[m]
            dist = x.sum(1, keepdim=True) + self.src.sum(1)[None] - 2 * x @ self.src.T
            idx[m] = dist.argmin(1)
        return idx

    @torch.no_grad()
    def sample_next(
        self, h: torch.Tensor, generator: torch.Generator | None = None, repeat: int = 1, live=None
    ):
        """As ``FrameModel.sample_next``: with ``repeat``, that many per context, in the order of
        ``h.repeat_interleave(repeat, 0)``."""
        if repeat > 1:
            h = h.repeat_interleave(repeat, 0)
        del live  # every frame is drawn: the counted sampler has no work to skip
        idx = self._source(h)
        lo, hi = self.row_start[idx], self.row_end[idx]
        r = torch.rand(len(h), device=self.dev, generator=generator, dtype=lo.dtype)
        u = lo + r * (hi - lo)
        pos = torch.searchsorted(self.cw, u, right=True).clamp(max=len(self.cw) - 1)
        return (h + self.f1[pos] - self.f0[pos]).clamp(0, 1)


class Decipherer:
    """Everything that depends on one pair's streams and models, but not on the matching."""

    def __init__(self, pair: Path, cfg: DecipherConfig, device: str):
        self.pair, self.cfg, self.dev = Path(pair), cfg, device
        self.lang, obs = load_lang(self.pair / "data"), load_obs(self.pair / "data")
        self.layout: FrameLayout = frame_layout(obs)
        self.types: WordTypes = word_types(self.lang)
        self.V, self.d, self.J = len(self.lang.words), self.layout.size, positions(cfg, self.lang)
        # Emissions read a frame through ``view``; for state vectors its units are the values.
        self.U, self.view, self.own_classes = self.d, (lambda f: f), (0, 2, 4)
        if cfg.frame_model == COUNTS:
            self.fm = CountedFrames(obs, device, deterministic=cfg.deterministic)
            self.ctx = self.fm.ctx
        else:
            self.fm = load_model(self.pair / "models" / cfg.frame_model, device)
            self.fm.use_graph = cfg.sampler_graph
            self.fm.sampler_order = cfg.sampler_order
            _speed_options(self.fm)
            if self.fm.joint is None:
                raise ValueError("decipherment needs a joint-head frame model (decision 18)")
            for p in self.fm.parameters():
                p.requires_grad_(False)
            self.ctx = self.fm.backbone.cfg.context
        stop = self.lang.words.index(STOP)
        # Share of sentences that advance the frame, from each stream's mean episode length.
        frames_per_ep = len(obs.frames) / len(obs.episode_start)
        sents_per_ep = (self.lang.tokens == stop).sum() / len(self.lang.episode_start)
        self.q = float(1 - (frames_per_ep - 1) / (sents_per_ep - 1))
        self._count_stats(obs)
        self._start_frames()
        self.pairs = None
        if cfg.summary_features == "pairs":
            live = torch.tensor(sorted(self.layout.values), device=device)
            iu = torch.triu_indices(len(live), len(live), 1, device=device)
            self.pairs = live[iu]
        elif cfg.summary_features != "linear":
            raise ValueError(f"unknown summary_features {cfg.summary_features!r}")
        self._actor_tensors()

    # -- raw statistics, for the shortlist ---------------------------------------------------
    def _count_stats(self, obs) -> None:
        f0, f1, w = _transitions(obs, ~obs.held_out)
        on = np.clip(f1 - f0, 0, 1)
        lay = self.layout
        self.obj_changes = np.array([(w[on[:, list(b)].sum(1) > 0]).sum() for b in lay.objects])
        self.arrivals = np.zeros(lay.places)
        for v, (kind, _, p) in lay.values.items():
            if kind == "place":
                self.arrivals[p] += (w * on[:, v]).sum()
        self.word_counts = np.bincount(self.lang.tokens, minlength=self.V).astype(float)

    def count_mismatch(self, m: Matching) -> float:
        """How far apart the streams' frequency profiles are under m (lower is closer)."""

        def share(x):
            x = np.asarray(x, float)
            return np.log(x / x.sum())

        wc = self.word_counts
        return float(
            ((share([wc[w] for w in m.objects]) - share(self.obj_changes)) ** 2).sum()
            + ((share([wc[w] for w in m.places]) - share(self.arrivals)) ** 2).sum()
        )

    def matchings(self) -> list[Matching]:
        """Every matching. With ``agent_orders: fixed`` (the pilot) the agents keep one order, so
        their swap is decided by numbering; with ``all`` every order is a candidate."""
        t = self.types
        if self.cfg.agent_orders == "all":
            agent_orders = [tuple(a) for a in itertools.permutations(t.agents)]
        elif self.cfg.agent_orders == "fixed":
            agent_orders = [tuple(t.agents)]
        else:
            raise ValueError(f"unknown agent_orders {self.cfg.agent_orders!r}")
        return [
            Matching(a, tuple(o), tuple(p))
            for a in agent_orders
            for o in itertools.permutations(t.objects)
            for p in itertools.permutations(t.places)
        ]

    # -- layout as tensors ---------------------------------------------------------------------
    def _start_frames(self) -> None:
        combos = list(itertools.product(*[list(b) for b in self.layout.blocks]))
        S = torch.zeros(len(combos), self.d, device=self.dev)
        for i, c in enumerate(combos):
            S[i, list(c)] = 1
        self.start, self.start_n = S, S / S.sum(1, keepdim=True)
        self.start_u = S

    def _actor_tensors(self) -> None:
        lay = self.layout
        self.acted_v = [a for _, a, _ in lay.agents]
        self.blk_v = [list(b) for b, _, _ in lay.agents]
        self.pid_v = [
            torch.tensor([lay.values[v][2] for v in b], device=self.dev) for b, _, _ in lay.agents
        ]

    def valid(self, c: torch.Tensor) -> torch.Tensor | None:
        """Which candidate frames may be used (None: all). State vectors: all."""
        return None

    def actor_place(self, c: torch.Tensor) -> torch.Tensor:
        """Place id of the acting agent in each frame, or -1 if none acted."""
        out = torch.full((c.shape[0],), -1, device=self.dev, dtype=torch.long)
        for k in range(len(self.acted_v)):
            on = c[:, self.acted_v[k]] > 0.5
            out = torch.where(on, self.pid_v[k][c[:, self.blk_v[k]].argmax(1)], out)
        return out

    def actor_word(self, c: torch.Tensor, places_t: torch.Tensor) -> torch.Tensor:
        p = self.actor_place(c)
        return torch.where(p >= 0, places_t[p.clamp(min=0)], torch.full_like(p, self.V))

    # -- tying ---------------------------------------------------------------------------------
    def tying(self, m: Matching):
        """For every feature: its kind (shared table) and the role class of every word."""
        d, V, lay, t = self.d, self.V, self.layout, self.types
        ent = set(t.agents) | set(t.objects) | set(t.places)
        other = [w for w in range(V) if w not in ent]
        n_cls = 6 + len(other)
        F = 3 * d + 1
        kinds: dict[tuple, int] = {}
        g = np.zeros(F, np.int64)
        K = np.zeros((F, V), np.int64)
        for f in range(F):
            if f == 3 * d:
                desc, typ = ("none", None, None), "none"
            else:
                v = f % d
                typ = ("state", "on", "off")[f // d]
                desc = lay.values.get(v, (f"dead{v}", None, None))
            kind, e, x = desc
            g[f] = kinds.setdefault((typ, kind), len(kinds))
            sa = (
                {m.agents[e]}
                if kind in ("acted", "hungry", "place")
                else ({m.agents[x]} if kind == "obj_held" else set())
            )
            so = {m.objects[e]} if kind.startswith("obj") else set()
            sp = {m.places[x]} if kind in ("place", "obj_at", "obj_broken") else set()
            for w in range(V):
                if w in t.agents:
                    K[f, w] = 0 if w in sa else 1
                elif w in t.objects:
                    K[f, w] = 2 if w in so else 3
                elif w in t.places:
                    K[f, w] = 4 if w in sp else 5
                else:
                    K[f, w] = 6 + other.index(w)
        size = np.stack([np.bincount(K[f], minlength=n_cls) for f in range(F)])
        dev = self.dev
        return (
            torch.tensor(g, device=dev),
            torch.tensor(K, device=dev),
            torch.tensor(size, dtype=torch.float32, device=dev),
            len(kinds),
            n_cls,
        )

    def tie(self, counts: torch.Tensor, f_idx: torch.Tensor, tying) -> torch.Tensor:
        """Pool word counts into role classes per kind, then expand back into words."""
        gs, Ks, ss, G, n_cls = tying
        g, K, size = gs[f_idx], Ks[f_idx], ss[f_idx]
        J = counts.shape[0]
        S = torch.zeros(J, G * n_cls, device=self.dev)
        _index_add(
            S,
            1,
            (g[:, None] * n_cls + K).reshape(-1),
            counts.reshape(J, -1),
            self.cfg.deterministic,
        )
        # Smooth only the role classes that have words for a kind (an object's features have no
        # "this agent" word, for example), so every table sums to exactly 1.
        present = torch.zeros(G * n_cls, device=self.dev)
        present[(g[:, None] * n_cls + K).reshape(-1)] = 1.0
        S = (S.reshape(J, G, n_cls) + self.cfg.smooth) * present.reshape(1, G, n_cls)
        S = S / S.sum(-1, keepdim=True).clamp(min=1e-30)
        rows = torch.arange(len(f_idx), device=self.dev)[:, None]
        return S[:, g[:, None], K] / size[rows, K].clamp(min=1)


@dataclass
class Tables:
    p0: torch.Tensor  # J x V: background word frequencies
    ps: torch.Tensor  # J x d x V: words from a value that is on
    pc: torch.Tensor  # J x (2d+1) x V: words from a change
    lam: torch.Tensor  # J x 4: background, state, change, actor's place
    cs: torch.Tensor | None = None  # last counts, for the tying projection
    cc: torch.Tensor | None = None


class Fit:
    """One matching's model: tables, summary Gaussian, and the particle filter."""

    def __init__(self, D: Decipherer, m: Matching):
        self.D, self.m = D, m
        self.places_t = torch.tensor(m.places, device=D.dev)
        self.tying_ = D.tying(m)
        self.gauss: Gauss | None = None
        self.frozen = False
        J, V, dev = D.J, D.V, D.dev
        wc = D.word_counts.copy()
        wc[[D.lang.words.index(STOP), D.lang.words.index(EPISODE)]] = 0  # never inside a sentence
        unigram = torch.tensor(wc / wc.sum(), dtype=torch.float32, device=dev)
        own = torch.isin(self.tying_[1], torch.tensor(D.own_classes, device=dev)).float()
        gen = torch.Generator(device=dev).manual_seed(D.cfg.seed)
        U = D.U
        noise = 1 + 0.1 * torch.rand(J, 3 * U + 1, V, device=dev, generator=gen)
        cnt = (1 + D.cfg.own_prior * own)[None] * noise
        if D.cfg.rate_prior and hasattr(D, "rate_matches"):
            # Words that are neither entity nor place words (role 4 on), tied by rate to changes,
            # in the sentence positions where each word is said, in proportion (entry 93).
            other = [w for w in range(V) if int(self.tying_[1][0, w]) >= 4]
            share = torch.tensor(D.position_share(), dtype=torch.float32, device=dev)  # J x V
            for f, w in D.rate_matches(other):
                cnt[:, f, w] += D.cfg.rate_prior * share[:, w]
        lam = torch.tensor([0.45, 0.25, 0.2, 0.1], device=dev)[None].repeat(J, 1)
        self.t = Tables(unigram[None].repeat(J, 1), None, None, lam, cnt[:, :U], cnt[:, U:])
        self.project()

    def project(self) -> None:
        D = self.D
        self.t.ps = D.tie(self.t.cs, torch.arange(D.U, device=D.dev), self.tying_)
        self.t.pc = D.tie(self.t.cc, torch.arange(D.U, 3 * D.U + 1, device=D.dev), self.tying_)

    # -- emissions -------------------------------------------------------------------------------
    def feats(self, prev: torch.Tensor, cur: torch.Tensor, views=None):
        """``views``: the unit views of (prev, cur), if already computed."""
        prev, cur = views if views is not None else (self.D.view(prev), self.D.view(cur))
        fs = cur / cur.sum(1, keepdim=True).clamp(min=1)
        on, off = (cur - prev).clamp(min=0), (prev - cur).clamp(min=0)
        dc = torch.cat([on, off, ((on.sum(1) + off.sum(1)) == 0).float()[:, None]], 1)
        return fs, dc / dc.sum(1, keepdim=True)

    def emit_words(
        self, tok, prev, cur, moved, actw, views=None, rows=None, focus=None
    ) -> torch.Tensor:
        """Probability of each sentence given (prev -> cur); ``moved`` says whether it stepped.

        ``views``: the unit views of (prev, cur), if already computed. ``rows``: ``tok`` holds
        each distinct sentence once, and item i reads sentence ``rows[i]``. ``focus``: unused
        here (``SentenceFit``)."""
        V, t = self.D.V, self.t
        if rows is not None:
            tok = tok[rows]
        fs, dc = self.feats(prev, cur, views)
        out = torch.ones(len(tok), device=self.D.dev)
        for j in range(tok.shape[1]):
            l0, ls, lc, la = t.lam[j].tolist()
            w = tok[:, j]
            ok, wc = w < V, w.clamp(max=V - 1)
            ps_w = (fs * t.ps[j][:, wc].T).sum(1)
            pc_w = (dc * t.pc[j][:, wc].T).sum(1)
            mv = l0 * t.p0[j][wc] + ls * ps_w + lc * pc_w + la * (actw == wc).float()
            st = (l0 * t.p0[j][wc] + ls * ps_w) / (l0 + ls)
            out = out * torch.where(ok, torch.where(moved, mv, st), torch.ones_like(mv))
        return out

    def start_tables(self):
        D, t = self.D, self.t
        out = []
        for j in range(D.J):
            l0, ls, _, _ = t.lam[j].tolist()
            s = (l0 * t.p0[j][None] + ls * (D.start_n @ t.ps[j])) / (l0 + ls)
            out.append(torch.cat([s, torch.ones(len(D.start), 1, device=D.dev)], 1))
        return out

    @staticmethod
    def start_emit(TS, tok_t):
        out = torch.ones(tok_t.shape[0], TS[0].shape[0], device=TS[0].device)
        for j in range(tok_t.shape[1]):
            out = out * TS[j][:, tok_t[:, j]].T
        return out

    # -- the particle filter -----------------------------------------------------------------------
    @torch.no_grad()
    def filter(self, b: Batch, gen: torch.Generator, use_summary: bool = True):
        """Per-episode log-likelihood, and each particle's frame and move flag per sentence.

        The speed options whose numbers depend on how many rows the library's calls have (the
        sampler kernel, shared context projections, the edit pass's kernel, deduplication) were
        checked bit for bit on full batches only, and the library picks its kernels, and so its
        orders of summation, by row count (``sampler_shape_exact.py``): a batch with fewer
        episodes than ``cfg.batch`` runs without them (decision 32)."""
        full = b.real.shape[1] == self.D.cfg.batch
        fm = self.D.fm
        saved = {k: getattr(fm, k) for k in ("sampler_kernel", "share_context") if hasattr(fm, k)}
        if not full:
            for k in saved:
                setattr(fm, k, False)
        try:
            return self._filter(b, gen, use_summary, full)
        finally:
            for k, v in saved.items():
                setattr(fm, k, v)

    @torch.no_grad()
    def _filter(self, b: Batch, gen: torch.Generator, use_summary: bool, full: bool):
        D, cfg, dev = self.D, self.D.cfg, self.D.dev
        tok, real = b.tok, b.real
        Tm, Be = real.shape
        N, M, d = cfg.particles, cfg.candidates, D.d
        R = Be * N
        ep = torch.arange(Be, device=dev).repeat_interleave(N)
        ar = torch.arange(R, device=dev)
        G = self.gauss if (use_summary and b.z is not None) else None
        kappa = getattr(self, "kappa_now", cfg.summary_power)
        # Repeated calls recorded and replayed as CUDA graphs (``_CallGraphs``), if switched on;
        # for counted frames, whole steps instead (``_StepGraphs``; the calls within them plain).
        cg = getattr(self, "_call_graphs", None)
        step_graphs = None
        if cg is not None and isinstance(D.fm, CountedFrames):
            step_graphs, cg = _StepGraphs(dev), None
        emit = cg.wrap("emit", self.emit_words) if cg else self.emit_words
        start_emit = cg.wrap("start_emit", self.start_emit) if cg else self.start_emit
        beta = getattr(self, "beta_now", 1.0)
        if beta != 1.0:
            emit = (lambda f: lambda *a, **k: f(*a, **k) ** beta)(emit)
            start_emit = (lambda f: lambda *a, **k: f(*a, **k) ** beta)(start_emit)
        view = cg.wrap("view", D.view) if cg else D.view
        valid = cg.wrap("valid", D.valid) if cg else D.valid
        actor_word = cg.wrap("actor_word", D.actor_word) if cg else D.actor_word
        multinomial = cg.wrap("multinomial", torch.multinomial) if cg else torch.multinomial
        counted = cg is not None and isinstance(D.fm, CountedFrames)
        sample_next = cg.wrap("sample_next", D.fm.sample_next) if counted else D.fm.sample_next
        log_prob_next = cg.wrap("log_prob_next", D.fm.log_prob_next) if counted else None
        TS = self.start_tables()
        e0 = start_emit(TS, tok[0])
        ll = torch.log(e0.mean(1))
        tiny = torch.finfo(e0.dtype).tiny
        e0 = torch.nan_to_num(e0, nan=0.0, posinf=0.0) + tiny
        alpha0 = e0 / e0.sum(1, keepdim=True)  # exact odds over start frames, until a first move
        pick = multinomial(alpha0, N, replacement=True, generator=gen).reshape(-1)
        # With counted frames and recorded steps, a history keeps two frames: its start frame and
        # its current one, the only two the counted frames' filter ever reads (position 0 and
        # position L - 1): the same values, a sixtieth of the copying when particles are resampled.
        two = step_graphs is not None
        hist = torch.zeros(R, 2 if two else D.ctx, d, device=dev)
        hist[:, 0] = D.start[pick]
        if two:
            hist[:, 1] = hist[:, 0]
        L = torch.ones(R, dtype=torch.long, device=dev)
        # With two-frame histories and frames of 0s and 1s in whole bytes, the paths are kept 8
        # values to a byte (``pack``), and unpacked at the end: the same bytes, an eighth of the
        # copying when particles are resampled.
        packed = two and d % 8 == 0 and bool(((D.start == 0) | (D.start == 1)).all())
        bitw = (2 ** torch.arange(7, -1, -1, device=dev)).float()

        def pack(x: torch.Tensor) -> torch.Tensor:
            return (x.reshape(len(x), d // 8, 8) * bitw).sum(-1).to(torch.uint8)

        if packed:
            traj = torch.zeros(R, Tm, d // 8, dtype=torch.uint8, device=dev)
            traj[:, 0] = pack(hist[:, 0])
        else:
            traj = torch.zeros(R, Tm, d, dtype=torch.uint8, device=dev)
            traj[:, 0] = hist[:, 0].to(torch.uint8)
        moved_t = torch.zeros(R, Tm, dtype=torch.bool, device=dev)
        inc = cfg.context_cache and hasattr(D.fm, "context_at")
        # Only the positions written so far are copied when resampling, into second buffers
        # swapped with the first, and attention reads only them (decision 32; on unless
        # GROUNDING_PREFIX=0; checked bit for bit, entry 124). ``pw``: every particle's written
        # positions are below it, known without waiting for the GPU.
        prefix_on = os.environ.get("GROUNDING_PREFIX", "1") == "1" and hist.is_cuda and inc

        pw = 1
        upto = None
        if inc:
            cache = D.fm.context_cache(R, D.ctx)
            h = D.fm.context_at(cache, hist[:, 0], torch.zeros_like(L), ar)
            if prefix_on:  # zeros, so positions never written are finite
                spare = [[torch.zeros_like(K), torch.zeros_like(V)] for K, V in cache]
        if prefix_on:
            hist2 = torch.zeros_like(hist)
        if not inc:
            h = D.fm.context(hist[:, :1])[:, 0]
        if G is not None:
            MS = G.mean(D.start_u)
            logp = cg.wrap("logp", G.logp) if cg else G.logp
        no = torch.zeros(R, dtype=torch.bool, device=dev)
        recent_on = cfg.recent_change
        last_prev = hist[:, 0].clone()  # each particle's frame before its most recent move
        u_last = view(last_prev) if recent_on else None  # and its unit view, kept with it
        # Fixed for the whole pass, so made once (each was a small host-to-GPU copy or a wait
        # for the GPU at every step). The numbers are the same.
        q_real, q_one = torch.tensor(D.q, device=dev), torch.tensor(1.0, device=dev)
        no_actor = torch.full((R,), D.V, device=dev)
        # Particles that are copies of one another (decision 32): after resampling, children of
        # one parent share everything until they move, so per-particle work that depends only on
        # their state is done once per distinct particle and copied (on unless
        # GROUNDING_DEDUPE=0; checked bit for bit, entry 124). ``pid``: equal labels mean
        # identical state; a particle that moves, or draws a start frame, gets a label of its own.
        ref = getattr(self, "_pg_ref", {}).get(id(b)) if cfg.particle_gibbs else None
        if ref is not None:
            ref_tr, ref_mv = ref[0].float(), ref[1]
            pg0 = torch.arange(Be, device=dev) * N  # each episode's reference slot
        dedupe = os.environ.get("GROUNDING_DEDUPE", "1") == "1" and full and ref is None
        pid = ar.clone()
        # The edit proposals' frame-model pass by our own kernel, whose sums don't depend on the
        # number of rows, so with ``dedupe`` it runs once per distinct particle
        # (models.lognext_kernel; on unless GROUNDING_LOGNEXT_KERNEL=0; checked bit for bit).
        lognext_on = (
            os.environ.get("GROUNDING_LOGNEXT_KERNEL", "1") == "1" and hist.is_cuda and full
        )
        if lognext_on:
            from grounding.models import lognext_kernel

            lognext_on = lognext_kernel.supported(D.fm, hist)
        all_moved = torch.ones(R * M, dtype=torch.bool, device=dev)
        ep_m = ep.repeat_interleave(M, 0)  # the episode of each candidate
        edits_on = cfg.edit_proposals and hasattr(D, "edits")
        focus = (self.sig / self.sig.sum()).tolist() if hasattr(self, "sig") else None
        # Which steps have any real sentence, read once rather than waiting for the GPU at every
        # step (decision 32).
        any_real = real.any(1).tolist()
        # The step as a function of the particles' state (``KEYS``), so that it can also be
        # recorded as a CUDA graph and replayed (``_StepGraphs``): ``t`` is then a GPU tensor,
        # and its reads and writes become indexed copies of the same values.
        KEYS = (
            "hist", "L", "traj", "moved_t", "h", "last_prev", "u_last", "alpha0", "ll", "pid",
            "wbar",
        )  # fmt: skip
        pre = None  # the next step's distinct particles, if already found

        def distinct(pid):
            _, inv = torch.unique(pid, return_inverse=True)
            rep = torch.full((int(inv.max()) + 1,), R, device=dev).scatter_reduce(
                0, inv, ar, "amin"
            )
            return inv, rep

        pos_t = torch.arange(Tm, device=dev)
        systematic = cfg.resampling == "systematic"
        if cfg.resampling not in ("multinomial", "systematic"):
            raise ValueError(f"unknown resampling {cfg.resampling!r}")
        adaptive = cfg.resample_ess > 0
        if adaptive and ref is not None:
            raise ValueError("particle_gibbs needs every step resampled (resample_ess 0)")
        keep_idx = torch.arange(N, device=dev).expand(Be, N)
        spread = torch.arange(N, device=dev)[None].float() / N

        def resample_idx(p):
            """N ancestors per episode from normalised weights ``p`` (episodes x N)."""
            if systematic:
                c = torch.cumsum(p, 1)
                c[:, -1] = 1.0  # (rounding)
                u = torch.rand(Be, 1, device=dev, generator=gen) / N + spread
                return torch.searchsorted(c, u).clamp(max=N - 1)
            return multinomial(p, N, replacement=True, generator=gen)

        def body(S, t, any_un):
            nonlocal cache, pw, upto, spare, hist2, pre
            hist, L, traj, moved_t, h, last_prev, u_last, alpha0, ll, pid, wbar = (
                S[k] for k in KEYS
            )
            if isinstance(t, int):
                tok_t, real_t = tok[t], real[t]
                z_t = b.z[t] if b.z is not None else None
            else:
                tok_t, real_t = tok.index_select(0, t)[0], real.index_select(0, t)[0]
                z_t = b.z.index_select(0, t)[0] if b.z is not None else None
            rt = real_t[ep]
            un = L == 1
            if any_un:
                E0 = start_emit(TS, tok_t)
                draw = multinomial(alpha0, N, replacement=True, generator=gen).reshape(-1)
                hist[:, 0] = torch.where(un[:, None], D.start[draw], hist[:, 0])
                if ref is not None:  # an unstarted reference keeps its own start frame
                    hist[pg0, 0] = torch.where(un[pg0, None], ref_tr[:, 0], hist[pg0, 0])
                if two:
                    hist[:, 1] = torch.where(un[:, None], hist[:, 0], hist[:, 1])
                if dedupe:
                    pid = torch.where(un, ar + 2 * t * R, pid)
                if recent_on:
                    last_prev = torch.where(un[:, None], hist[:, 0], last_prev)
                    u_last = torch.where(un[:, None], view(hist[:, 0]), u_last)
                if inc:
                    idx = torch.nonzero(un).flatten()
                    h = h.clone()
                    upto = pw if prefix_on else None
                    h[idx] = D.fm.context_at(
                        cache, hist[idx, 0], torch.zeros_like(idx), idx, upto=upto
                    )
                else:
                    h = torch.where(un[:, None], D.fm.context(hist[:, :1])[:, 0], h)
            # (a copy, as indexing by L makes: the slot is written again below)
            cur = hist[:, 1].clone() if two else hist[ar, L - 1]
            if ref is not None and isinstance(t, int):
                # Ancestor sampling: the reference takes the history of particle j (all equally
                # weighted after resampling) with probability proportional to the world model's
                # probability of its own next frame after j's history: staying, if j is in it, or
                # moving there. One step ahead only (the frame model reads whole histories).
                want = ref_tr[:, t][ep]
                lp_ref = D.fm.log_prob_next(h, want)
                qq = torch.where(rt, q_real, q_one)
                qq = torch.where(L >= D.ctx, torch.ones_like(qq), qq)
                same = (cur == want).all(1).float()
                pr = qq * same + (1 - qq) * torch.exp(lp_ref)
                pr = torch.where(un, torch.zeros_like(pr), pr).reshape(Be, N)
                pr[:, 0] = pr[:, 0] + tiny
                jj = multinomial(pr / pr.sum(1, keepdim=True), 1, generator=gen)[:, 0]
                jj = torch.where(un[pg0] | ~rt[pg0], torch.zeros_like(jj), jj)
                sel = pg0 + jj
                hist[pg0], L[pg0] = hist[sel], L[sel]
                traj[pg0], moved_t[pg0] = traj[sel], moved_t[sel]
                h, cur = h.clone(), cur.clone()
                h[pg0], cur[pg0] = h[sel], cur[sel]
                if recent_on:
                    last_prev, u_last = last_prev.clone(), u_last.clone()
                    last_prev[pg0], u_last[pg0] = last_prev[sel], u_last[sel]
                if inc:
                    for K_, V_ in cache:
                        K_[pg0], V_[pg0] = K_[sel], V_[sel]
                un = L == 1
            if dedupe:
                # One representative row per distinct particle (the lowest), and each row's.
                # Usually found at the end of the step before, where the CPU already waits for the
                # GPU, so that finding them (two waits) doesn't hold up the sampler (the same
                # values: no random draws, and ``pid`` unchanged since unless a particle started).
                if pre is None or any_un:
                    inv, rep = distinct(pid)
                else:
                    inv, rep = pre
                pre = None
            # The candidates first: the sampler is the step's longest GPU job, and the many small
            # ones below (which draw no random numbers) are queued while it runs (decision 32).
            if cfg.speculative_sampler and hasattr(D.fm, "sample_next_speculative"):
                cand = D.fm.sample_next_speculative(h, cur, gen, repeat=M, live=rt)
            else:
                cand = sample_next(h, gen, repeat=M, live=rt)
            q = torch.where(rt, q_real, q_one)
            q = torch.where(L >= D.ctx, torch.ones_like(q), q)
            # Each frame's unit view, computed once per step (it was computed up to four times).
            u_cur = view(cur)
            if recent_on and dedupe:
                recent = (last_prev != cur).any(1)
                e_stay = emit(
                    tok_t,
                    last_prev[rep],
                    cur[rep],
                    recent[rep],
                    no_actor[rep],
                    views=(u_last[rep], u_cur[rep]),
                    rows=ep[rep],
                    focus=focus,
                )[inv]
            elif recent_on:
                # Staying, a sentence may still report the changes of the most recent move.
                recent = (last_prev != cur).any(1)
                e_stay = emit(
                    tok_t,
                    last_prev,
                    cur,
                    recent,
                    no_actor,
                    views=(u_last, u_cur),
                    rows=ep,
                    focus=focus,
                )
            else:
                e_stay = emit(
                    tok_t, cur, cur, no, no_actor, views=(u_cur, u_cur), rows=ep, focus=focus
                )
            ok_c = valid(cand)
            aw = actor_word(cand, self.places_t)
            u_cand = view(cand)
            e_mv = emit(
                tok_t,
                cur.repeat_interleave(M, 0),
                cand,
                all_moved,
                aw,
                views=(u_cur.repeat_interleave(M, 0), u_cand),
                rows=ep_m,
                focus=focus,
            ).reshape(R, M)
            ne = 0
            if edits_on:
                # Stratified: the edited frames are weighed exactly (frame model probability times
                # emission), and the samples estimate the rest, so a sample equal to an edit is
                # dropped. Unbiased, and rare single changes always get their due weight.
                if dedupe:
                    # Everything here depends only on the particle's current frame and episode.
                    U = len(rep)
                    Eu, okEu = D.edits(cur[rep])
                    ne = Eu.shape[1]
                    Efu = Eu.reshape(U * ne, d)
                    vEu = valid(Efu)
                    if vEu is not None:
                        okEu = okEu & vEu.reshape(U, ne)
                    u_Eu = view(Efu)
                    e_E = emit(
                        tok_t,
                        cur[rep].repeat_interleave(ne, 0),
                        Efu,
                        torch.ones(U * ne, dtype=torch.bool, device=dev),
                        actor_word(Efu, self.places_t),
                        views=(u_cur[rep].repeat_interleave(ne, 0), u_Eu),
                        rows=ep[rep].repeat_interleave(ne, 0),
                        focus=focus,
                    ).reshape(U, ne)[inv]
                    E, okE = Eu[inv], okEu[inv]
                    Ef = E.reshape(R * ne, d)
                    u_E = u_Eu.reshape(U, ne, -1)[inv].reshape(R * ne, -1)
                    if lognext_on and lognext_kernel.verified(D.fm, R * ne):
                        lg = lognext_kernel.logits(D.fm, h[rep], Efu, R * ne)
                        lg = lg.reshape(U, ne, d)[inv].reshape(R * ne, d)
                        lpE = lognext_kernel.log_prob(lg, Ef).reshape(R, ne)
                    else:
                        lpE = (log_prob_next or D.fm.log_prob_next)(
                            h.repeat_interleave(ne, 0), Ef
                        ).reshape(R, ne)
                else:
                    E, okE = D.edits(cur)  # R x ne x d, R x ne
                    ne = E.shape[1]
                    Ef = E.reshape(R * ne, d)
                    if lognext_on and lognext_kernel.verified(D.fm, R * ne):
                        lg = lognext_kernel.logits(D.fm, h, Ef, R * ne)
                        lpE = lognext_kernel.log_prob(lg, Ef).reshape(R, ne)
                    else:
                        lpE = (log_prob_next or D.fm.log_prob_next)(
                            h.repeat_interleave(ne, 0), Ef
                        ).reshape(R, ne)
                    vE = valid(Ef)
                    if vE is not None:
                        okE = okE & vE.reshape(R, ne)
                    u_E = view(Ef)
                    e_E = emit(
                        tok_t,
                        cur.repeat_interleave(ne, 0),
                        Ef,
                        torch.ones(R * ne, dtype=torch.bool, device=dev),
                        actor_word(Ef, self.places_t),
                        views=(u_cur.repeat_interleave(ne, 0), u_E),
                        rows=ep.repeat_interleave(ne, 0),
                        focus=focus,
                    ).reshape(R, ne)
                dup = (cand.reshape(R, M, 1, d) == E[:, None]).all(-1) & okE[:, None]
                e_mv = e_mv * (~dup.any(-1)).float()
            E0z = E0 if any_un else None
            if G is not None:
                zt = z_t[ep]
                rho_ar = cfg.summary_ar if (isinstance(t, int) and t >= 1) else 0.0
                if rho_ar:
                    # whitened: what this sentence's summary adds to the last one's
                    wz = zt - rho_ar * b.z[t - 1][ep]
                    mc = G.mean(u_cur)

                    def lpa(u_new, rep_):
                        r_ = (
                            wz.repeat_interleave(rep_, 0)
                            - G.mean(u_new)
                            + rho_ar * mc.repeat_interleave(rep_, 0)
                        ) @ G.A
                        return -0.5 * (r_ * r_).sum(-1) + G.norm

                    ls_ = kappa * lpa(u_cur, 1)
                    lm_ = kappa * lpa(u_cand, M).reshape(R, M)
                else:
                    ls_ = kappa * logp(u_cur, zt)
                    lm_ = kappa * logp(u_cand, zt.repeat_interleave(M, 0)).reshape(R, M)
                mx = torch.maximum(
                    ls_.reshape(Be, N).max(1).values, lm_.reshape(Be, -1).max(1).values
                )
                if ne:
                    if rho_ar:
                        lE = kappa * lpa(u_E, ne).reshape(R, ne)
                    else:
                        lE = kappa * logp(u_E, zt.repeat_interleave(ne, 0)).reshape(R, ne)
                    mx = torch.maximum(mx, lE.reshape(Be, -1).max(1).values)
                if any_un:
                    r0 = (z_t[:, None, :] - MS[None]) @ G.A
                    lp0 = kappa * (-0.5 * (r0 * r0).sum(-1) + G.norm)
                    mx = torch.maximum(mx, lp0.max(1).values)
                    E0z = E0 * torch.exp(lp0 - mx[:, None])
                e_stay = e_stay * torch.exp(ls_ - mx[ep])
                e_mv = e_mv * torch.exp(lm_ - mx[ep][:, None])
                if ne:
                    e_E = e_E * torch.exp(lE - mx[ep][:, None])
                ll = ll + mx * real_t
            if any_un:
                e_stay = torch.where(un, (alpha0 * E0z).sum(1)[ep], e_stay)
            if ok_c is not None:
                e_mv = e_mv * ok_c.reshape(R, M).float()
            parts = [(q * e_stay)[:, None], (1 - q)[:, None] * e_mv / M]
            if ne:
                parts.append((1 - q)[:, None] * torch.exp(lpE) * e_E * okE.float())
            contrib = torch.cat(parts, 1)
            # The floor must be representable in float32 (1e-300 rounds to 0): without it a sharp
            # summary model can leave a particle with no option of nonzero weight (entry 69).
            contrib = torch.nan_to_num(contrib, nan=0.0, posinf=0.0).clamp(min=0)
            # The floor goes on "stay" only, which is always allowed: on every option it would let
            # a particle move past the frame model's context, or onto an excluded frame.
            contrib[:, 0] = contrib[:, 0] + tiny
            w = torch.where(rt, contrib.sum(1), torch.ones(R, device=dev))
            wb = w.reshape(Be, N)
            if adaptive:  # the step's likelihood against the carried weights
                ll = ll + torch.log((wbar * wb).sum(1).clamp(min=tiny)) * real_t
            else:
                ll = ll + torch.log(wb.mean(1).clamp(min=tiny)) * real_t
            choice = multinomial(contrib, 1, generator=gen)[:, 0]
            mv = (choice > 0) & rt
            pool = cand.reshape(R, M, d) if not ne else torch.cat([cand.reshape(R, M, d), E], 1)
            newf = torch.where(mv[:, None], pool[ar, (choice - 1).clamp(min=0)], cur)
            if ref is not None:  # the reference follows its path
                want = ref_tr[:, t]
                rm = (ref_mv[:, t] | (cur[pg0] != want).any(1)) & rt[pg0] & (L[pg0] < D.ctx)
                mv[pg0] = rm
                newf[pg0] = torch.where(rm[:, None], want, cur[pg0])
            at = L.clamp(max=D.ctx - 1)
            if two:
                hist[:, 1] = torch.where(mv[:, None], newf, hist[:, 1])
            else:
                hist[ar, at] = torch.where(mv[:, None], newf, hist[ar, at])
            first = mv & un
            # A particle's first move: its path so far is its start frame. Written with a mask
            # rather than after checking whether any particle moved first, which made the CPU
            # wait for the GPU at every step (decision 32). The values written are the same.
            if not any_un:
                pass  # no particle is unstarted, so none moves first: nothing to rewrite
            elif isinstance(t, int):
                start_f = pack(hist[:, 0]) if packed else hist[:, 0].to(torch.uint8)
                traj[:, :t] = torch.where(first[:, None, None], start_f[:, None], traj[:, :t])
            else:  # (recorded: every position before t, by a mask; the same values)
                start_f = pack(hist[:, 0]) if packed else hist[:, 0].to(torch.uint8)
                traj.copy_(
                    torch.where(
                        first[:, None, None] & (pos_t < t)[None, :, None], start_f[:, None], traj
                    )
                )
            L = L + mv.long()
            if isinstance(t, int):
                traj[:, t] = pack(newf) if packed else newf.to(torch.uint8)
                moved_t[:, t] = mv
            else:
                nf = pack(newf) if packed else newf.to(torch.uint8)
                traj.index_copy_(1, t, nf[:, None])
                moved_t.index_copy_(1, t, mv[:, None])
            if any_un:
                # Same float32 floor as below: if every start view's weight underflows, the odds
                # would become 0/0 (entry 69).
                alpha0 = torch.nan_to_num(alpha0 * E0z, nan=0.0, posinf=0.0) + tiny
                alpha0 = alpha0 / alpha0.sum(1, keepdim=True)
            wb = torch.nan_to_num(wb, nan=0.0, posinf=0.0) + tiny
            if adaptive:
                wn = wbar * wb
                wn = wn / wn.sum(1, keepdim=True)
                ess = 1.0 / (wn * wn).sum(1)
                again = ess < cfg.resample_ess * N  # episodes that resample this step
                idx = resample_idx(wn)
                idx = torch.where(again[:, None], idx, keep_idx)
                wbar = torch.where(again[:, None], torch.full_like(wn, 1.0 / N), wn)
            elif systematic:
                idx = resample_idx(wb / wb.sum(1, keepdim=True))
            else:
                idx = multinomial(wb / wb.sum(1, keepdim=True), N, replacement=True, generator=gen)
            if ref is not None:
                idx[:, 0] = 0  # the reference keeps its line; ancestor sampling is at the next step
            src = (idx + torch.arange(Be, device=dev)[:, None] * N).reshape(-1)
            if recent_on:
                last_prev = torch.where(mv[:, None], cur, last_prev)[src]
                u_last = torch.where(mv[:, None], u_cur, u_last)[src]
            if prefix_on:
                # Written positions: below ``pw``, and this step's moves at position L - 1.
                new = _gather_prefix(hist, src, min(pw + 1, D.ctx), hist2)
                hist, hist2 = new, hist
                L, traj, moved_t = L[src], traj[src], moved_t[src]
            else:
                hist, L, traj, moved_t = hist[src], L[src], traj[src], moved_t[src]
            if dedupe:
                pid = torch.where(mv, ar + (2 * t + 1) * R, pid)[src]
            if inc:
                if prefix_on:
                    new = [
                        [_gather_prefix(K, src, pw, K2), _gather_prefix(V, src, pw, V2)]
                        for (K, V), (K2, V2) in zip(cache, spare, strict=True)
                    ]
                    cache, spare = new, cache
                    lmax = L.max()
                else:
                    cache = [[K[src], V[src]] for K, V in cache]
                h = h[src]
                idx = torch.nonzero(mv[src]).flatten()
                if prefix_on:
                    pw = int(lmax)  # computed before the wait above, so no further wait
                    upto = pw
                if dedupe:  # for the next step (see above), now the GPU has caught up
                    pre = distinct(pid)
                if len(idx):
                    p_ = L[idx] - 1
                    h[idx] = D.fm.context_at(cache, hist[idx, p_], p_, idx, upto=upto)
            else:
                if isinstance(D.fm, CountedFrames):
                    # Its context is the current frame: read it off, without waiting for the GPU
                    # to say whether anything moved or how long the histories are (the same values).
                    h = hist[:, 1].clone() if two else hist[ar, L - 1]
                else:
                    h = D.fm.context(hist[:, : int(L.max())])[ar, L - 1] if mv.any() else h[src]
            return dict(
                zip(
                    KEYS,
                    (hist, L, traj, moved_t, h, last_prev, u_last, alpha0, ll, pid, wbar),
                    strict=True,
                )
            )

        if not inc:
            cache = spare = None
        if not prefix_on:
            spare = hist2 = None
        wbar = torch.full((Be, N), 1.0 / N, device=dev)  # carried weights (resample_ess)
        S = dict(
            zip(
                KEYS,
                (hist, L, traj, moved_t, h, last_prev, u_last, alpha0, ll, pid, wbar),
                strict=True,
            )
        )
        sg = step_graphs
        # Recorded steps only on the paths that never wait for the GPU within a step.
        sg = sg if (sg is not None and not inc and not dedupe and not lognext_on) else None
        any_un = True
        for t in range(1, Tm):
            if not any_real[t]:
                continue
            # One wait for the GPU per step, until every particle has started: a started
            # particle's L only grows, and resampling copies started particles, so from then on
            # none is unstarted (the same answer, without the wait).
            if any_un:
                any_un = bool((S["L"] == 1).any())
            S = sg.step(body, S, t, any_un) if sg is not None else body(S, t, any_un)
        ll, traj, moved_t = S["ll"], S["traj"], S["moved_t"]
        if packed:  # back to one byte per value
            shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
            traj = ((traj[..., None] >> shifts) & 1).reshape(R, Tm, d)
        return ll, traj, moved_t

    def run(self, batches: list[Batch], seed: int, use_summary: bool = True, _plain=False):
        gen = torch.Generator(device=self.D.dev).manual_seed(seed)
        on = os.environ.get("GROUNDING_CALL_GRAPHS") == "1" and str(self.D.dev).startswith("cuda")
        on = on and not _plain
        self._call_graphs = _CallGraphs() if on else None
        fm = self.D.fm
        fast = on and isinstance(fm, CountedFrames) and fm._binary
        if fast:
            fm.fast_source, fm.misses = True, torch.zeros((), dtype=torch.long, device=self.D.dev)
        try:
            paths, total, n = [], 0.0, 0
            for b in batches:
                ll, traj, mv = self.filter(b, gen, use_summary)
                if self.D.cfg.particle_gibbs:  # the next pass's reference: a random final path
                    N_ = self.D.cfg.particles
                    if not hasattr(self, "_pg_ref"):
                        self._pg_ref = {}
                    self._pg_ref[id(b)] = (traj[1::N_].clone(), mv[1::N_].clone())
                total += ll.sum().item()
                n += int(b.real.sum())
                paths.append((b, traj, mv))
        finally:
            if fast:
                fm.fast_source = False
            self._call_graphs = None  # (recordings live for one pass; a fit's state is saved)
        if fast and int(fm.misses):  # a frame needed its nearest source: the pass, the plain way
            return self.run(batches, seed, use_summary, _plain=True)
        return paths, total / n

    # -- EM update ---------------------------------------------------------------------------------
    def _items(self, paths):
        N = self.D.cfg.particles
        for b, traj, mv in paths:
            Be = b.real.shape[1]
            # The real sentences, as an index made once per batch: selecting with the mask itself
            # made the CPU wait for the GPU six times for every path (decision 32). An index
            # from the mask picks the same elements in the same order.
            keep = torch.nonzero(b.real.T, as_tuple=True)
            tok_k = b.tok.permute(1, 0, 2)[keep]
            z_k = b.z.permute(1, 0, 2)[keep] if b.z is not None else None
            for k in range(self.D.cfg.update_paths):
                one = torch.arange(Be, device=self.D.dev) * N + k
                tr, m_ = traj[one].float(), mv[one]
                prev = torch.cat([tr[:, :1], tr[:, :-1]], 1)
                if self.D.cfg.recent_change:
                    # Each sentence pairs with the frame before the most recent move (as the
                    # filter does), and counts as reporting a change if there was one.
                    T_ = tr.shape[1]
                    idx = torch.arange(T_, device=tr.device)[None].expand(len(tr), T_)
                    last = torch.cummax(torch.where(m_, idx, torch.zeros_like(idx)), 1).values
                    prev = tr.gather(1, (last - 1).clamp(min=0)[..., None].expand_as(tr))
                    prev = torch.where((last > 0)[..., None], prev, tr)
                    changed = (prev != tr).any(-1)
                    # (update_wait_moves, development) a step to an identical frame stays a
                    # move, as the filter weighs it (its change is "nothing changed")
                    m_ = changed | m_ if self.D.cfg.update_wait_moves else changed
                cur = tr[keep]
                yield (
                    tok_k,
                    prev[keep],
                    cur,
                    m_[keep],
                    self.D.actor_word(cur, self.places_t),
                    z_k,
                )

    def update(self, paths, it: int) -> None:
        D, t = self.D, self.t
        J, V, d, dev = D.J, D.V, D.U, D.dev
        c0 = torch.zeros(J, V, device=dev)
        cs = torch.zeros(J, d, V, device=dev)
        cc = torch.zeros(J, 2 * d + 1, V, device=dev)
        lamc = torch.zeros(J, 4, device=dev)
        X, Y = [], []
        for tok, prev, cur, m, actw, z in self._items(paths):
            fs, dc = self.feats(prev, cur)
            if z is not None:
                X.append(D.view(cur))
                Y.append(z)
            for j in range(J):
                l0, ls, lc, la = t.lam[j].tolist()
                w = tok[:, j]
                ok, wc = w < V, w.clamp(max=V - 1)
                l0_ = torch.where(m, l0, l0 / (l0 + ls))
                ls_ = torch.where(m, ls, ls / (l0 + ls))
                lc_ = torch.where(m, lc, 0.0)
                r0 = l0_ * t.p0[j][wc]
                rs = ls_[:, None] * fs * t.ps[j][:, wc].T
                rc = lc_[:, None] * dc * t.pc[j][:, wc].T
                ra = torch.where(m & (actw == wc), la, 0.0)
                tot = r0 + rs.sum(1) + rc.sum(1) + ra
                okf = ok.float() / tot
                det = D.cfg.deterministic
                _index_add(c0[j], 0, wc, r0 * okf, det)
                _index_add(cs[j], 1, wc, (rs * okf[:, None]).T, det)
                _index_add(cc[j], 1, wc, (rc * okf[:, None]).T, det)
                mm = (m & ok).float()
                lamc[j] += torch.stack(
                    [
                        (r0 * okf * mm).sum(),
                        (rs.sum(1) * okf * mm).sum(),
                        (rc.sum(1) * okf * mm).sum(),
                        (ra * okf * mm).sum(),
                    ]
                )
        sm = D.cfg.smooth
        t.cs, t.cc = cs, cc
        t.p0 = (c0 + sm) / (c0 + sm).sum(-1, keepdim=True)
        if it < D.cfg.freeze_mixture:
            t.lam = (lamc + 1.0) / (lamc + 1.0).sum(-1, keepdim=True)
        self.project()
        if (
            X
            and it + 1 >= D.cfg.summary_from
            and not (D.cfg.summary_until and it >= D.cfg.summary_until)
        ):
            self.gauss = self._refit_summary(torch.cat(X), torch.cat(Y), paths)

    def _refit_summary(self, X, Y, paths=None) -> Gauss:
        """The summary model refitted to the paths' views, its sums blended with the current
        model's if ``summary_memory`` (development); with ``summary_ar``, on the whitened
        differences between each sentence and the one before (its first sentence left out)."""
        rho = self.D.cfg.summary_ar
        if rho and paths is not None:
            D, N = self.D, self.D.cfg.particles
            Xc, Xp, Yc, Yp = [], [], [], []
            for b, traj, _ in paths:
                if b.z is None:
                    continue
                Be = b.real.shape[1]
                for k in range(D.cfg.update_paths):
                    one = torch.arange(Be, device=D.dev) * N + k
                    tr = traj[one].float()  # Be x Tm x d
                    V = D.view(tr.reshape(-1, tr.shape[-1])).reshape(Be, tr.shape[1], -1)
                    zz = b.z.permute(1, 0, 2)  # Be x Tm x Dz
                    keep = b.real.T[:, 1:] & b.real.T[:, :-1]
                    Xc.append(V[:, 1:][keep])
                    Xp.append(V[:, :-1][keep])
                    Yc.append(zz[:, 1:][keep])
                    Yp.append(zz[:, :-1][keep])
            return Gauss.fit_ar(
                torch.cat(Xc), torch.cat(Xp), torch.cat(Yc), torch.cat(Yp), rho, pairs=D.pairs
            )
        mem = self.D.cfg.summary_memory
        prior = getattr(self.gauss, "stats", None) if self.gauss is not None else None
        return Gauss.fit(X, Y, pairs=self.D.pairs, prior=prior, memory=mem)

    def learned(self) -> dict:
        """Everything the fit has learned (tables, summary model, mixture weights). The particle
        paths are redrawn every iteration, so this is all a later iteration depends on."""
        return {k: v for k, v in self.__dict__.items() if k != "D"}

    def fit(
        self,
        batches: list[Batch],
        log=print,
        checkpoints: Path | None = None,
        resume: Path | None = None,
    ) -> None:
        """``checkpoints``: a folder to save the fit's state into after every iteration.
        ``resume``: a saved state to continue from, after its iteration. The settings may differ
        from the saved run's (particles, batch, split moves): that is what resuming is for."""
        t0 = time.time()
        start = 0
        if resume is not None:
            saved = torch.load(resume, map_location=self.D.dev, weights_only=False)
            self.__dict__.update(saved["state"])
            start = saved["iteration"]
            changed = {
                k: (v, getattr(self.D.cfg, k))
                for k, v in saved["config"].items()
                if getattr(self.D.cfg, k, v) != v
            }
            log(f"    resumed after iteration {start} from {resume}; changed settings {changed}")
            if saved.get("before_split"):
                self.split(batches, log)
        if checkpoints is not None:
            Path(checkpoints).mkdir(parents=True, exist_ok=True)
        if (
            not start
            and self.D.cfg.summary_first
            and hasattr(self.D, "unit_prior")
            and self.gauss is None
        ):
            from grounding.align.latent import fit_latent, prune

            z = torch.cat([b.z[b.real] for b in batches])
            views, prior = prune(*self.D.unit_prior())
            first = fit_latent(z, views, prior, iterations=60, restarts=4, seed=self.D.cfg.seed)
            log(f"    summary model from the summaries alone: loglik {first.loglik:.4f}")
            self.gauss = first.gauss
            self.split(batches, log)
            log(f"    then split moves ({time.time() - t0:.0f}s)")
        for it in range(start, self.D.cfg.iterations):
            cfg_ = self.D.cfg
            if cfg_.summary_ramp:
                frac = min(1.0, (it + 1) / cfg_.summary_ramp)
                self.kappa_now = cfg_.summary_ramp_start + frac * (
                    cfg_.summary_power - cfg_.summary_ramp_start
                )
            if cfg_.word_ramp:
                frac = min(1.0, it / cfg_.word_ramp)
                self.beta_now = cfg_.word_ramp_start + frac * (1.0 - cfg_.word_ramp_start)
            W = cfg_.episode_windows
            now = batches[it % W :: W] if W > 1 else batches
            paths, ll = self.run(now, seed=it + 1000 * self.D.cfg.seed)
            if (
                cfg_.exact_objects_from
                and it + 1 > cfg_.exact_objects_from
                and isinstance(self, GridFitMixin)
            ):
                from grounding.align.objects import exact_paths

                paths = exact_paths(self, paths)
            self.update(paths, it)
            if cfg_.summary_paths == "words" and self.gauss is not None:
                words_only, _ = self.run(
                    batches, seed=it + 1000 * self.D.cfg.seed + 500_000, use_summary=False
                )
                X, Y = [], []
                for _tok, _prev, cur, _m, _actw, z in self._items(words_only):
                    if z is not None:
                        X.append(self.D.view(cur))
                        Y.append(z)
                del words_only
                self.gauss = Gauss.fit(torch.cat(X), torch.cat(Y), pairs=self.D.pairs)
            log(
                f"    iteration {it + 1}/{self.D.cfg.iterations}: "
                f"fit {ll:.4f} ({time.time() - t0:.0f}s)"
            )
            if self.D.cfg.split_at and it + 1 == self.D.cfg.split_at and self.gauss is not None:
                # The filter's particle paths are no longer needed. Release them and the
                # allocator's cache first: on state vectors the split step otherwise ran with
                # the GPU's memory full and spilling into shared memory (entry 82).
                del paths
                _free_gpu()
                if checkpoints is not None:
                    # Resuming from this one reruns the split step, with whatever split settings.
                    torch.save(
                        {
                            "iteration": it + 1,
                            "state": self.learned(),
                            "config": asdict(self.D.cfg),
                            "before_split": True,
                        },
                        Path(checkpoints) / f"iteration-{it + 1:02d}-before-split.pt",
                    )
                self.split(batches, log)
            if checkpoints is not None:
                torch.save(
                    {"iteration": it + 1, "state": self.learned(), "config": asdict(self.D.cfg)},
                    Path(checkpoints) / f"iteration-{it + 1:02d}.pt",
                )

    def split(self, batches: list[Batch], log=print) -> None:
        """Split moves on the summary Gaussian (align.latent.split_moves): facts it has learned
        no effect for get a chance to start, from the summaries' own distribution and the frame
        stream's prior over unit views. Uses no pairing (entry 69)."""
        from grounding.align.latent import prune

        D = self.D
        z = torch.cat([b.z[b.real] for b in batches])
        # The rarest unit views (0.1% of frames) are dropped for speed, as in entries 70-74.
        views, prior = prune(*D.unit_prior())
        cfg = D.cfg
        if cfg.split_views and len(views) > cfg.split_views:
            if cfg.split_views_sample:
                gen = torch.Generator(device=prior.device).manual_seed(cfg.seed)
                keep = torch.multinomial(prior, cfg.split_views, replacement=False, generator=gen)
                keep = torch.sort(keep).values  # (commonest first, as ``prune`` orders them)
            else:  # ``prune`` returns the views commonest first
                keep = torch.arange(cfg.split_views, device=prior.device)
            views, prior = views[keep], prior[keep]
            prior = prior / prior.sum()
        if cfg.split_summary_step > 1:
            z = z[:: cfg.split_summary_step]
        together = None
        if cfg.split_together:
            # One thing's appearances exclude each other, so their effects may only be placed
            # jointly (entry 72). Read from the frame structure alone.
            looks = [(j, u[1]) for j, u in enumerate(D.units.units) if u[0] == "looks"]
            together = [(a, b) for (a, ta), (b, tb) in itertools.combinations(looks, 2) if ta == tb]
        extra = None
        if cfg.split_looks:
            extra = [j for j, u in enumerate(D.units.units) if u[0] == "looks"]
        from grounding.align import latent

        latent.FLASH, latent.TOL = cfg.split_flash, cfg.split_tolerance
        try:
            out = self._split_moves(z, views, prior, together, extra, batches, log)
        finally:
            latent.FLASH, latent.TOL = False, 1e-5
        fine = torch.isfinite(out.Wb).all() and torch.isfinite(out.A).all()
        if fine and torch.isfinite(out.norm) and cfg.split_guard and self.gauss is not None:
            # (development) the split step's own objective is the summaries alone, which can
            # prefer a summary model the method's fit rejects: keep its result only if the
            # method's fit on the first fit batch doesn't fall.
            judge = self._judge(batches)
            before, after = judge(self.gauss), judge(out)
            log(f"    split guard: method's fit {before:.4f} before, {after:.4f} after")
            fine = after >= before
        if fine and torch.isfinite(out.norm):
            self.gauss = out

    def _split_moves(self, z, views, prior, together, extra, batches, log):
        from grounding.align.latent import split_moves

        cfg = self.D.cfg
        return split_moves(
            z,
            views,
            prior,
            self.gauss,
            weakest=cfg.split_weakest,
            extra=extra,
            rounds=cfg.split_rounds,
            together=together,
            orders=cfg.split_orders,
            judge=self._judge(batches) if cfg.split_judge else None,
            log=log,
        ).gauss

    def _judge(self, batches: list[Batch]):
        """The method's own fit of a summary model: the filter's mean log-likelihood on the
        first fit batch, with the same draws every time so models are compared fairly."""

        def judge(g) -> float:
            keep = self.gauss
            self.gauss = g
            try:
                return self.run(batches[:1], seed=424242)[1]
            finally:
                self.gauss = keep

        return judge

    @torch.no_grad()
    def decode(self, batches: list[Batch], seed: int | None = None):
        """The commonest particle frame at every sentence end, with its token position."""
        bits = 2 ** torch.arange(self.D.d, device=self.D.dev, dtype=torch.int64)
        N = self.D.cfg.particles
        frames, positions = [], []
        seed = 1000 * self.D.cfg.seed if seed is None else seed
        for b, traj, _ in self.run(batches, seed)[0]:
            Tm, Be = b.real.shape
            code = (traj.long() * bits).sum(-1).reshape(Be, N, Tm)
            best = torch.mode(code, 1).values
            fr = ((best[..., None] // bits) % 2).to(torch.uint8).cpu().numpy()
            keep = b.real.T.cpu().numpy()
            for e in range(Be):
                frames.append(fr[e][keep[e]])
                positions.append(b.ends[e])
        return np.concatenate(frames), np.concatenate(positions)

    def state(self) -> dict:
        t = self.t
        return {
            "matching": asdict(self.m),
            "p0": t.p0.cpu(),
            "ps": t.ps.cpu(),
            "pc": t.pc.cpu(),
            "lam": t.lam.cpu(),
            "gauss": None
            if self.gauss is None
            else (
                self.gauss.Wb.cpu(),
                self.gauss.A.cpu(),
                None if self.gauss.pairs is None else self.gauss.pairs.cpu(),
            ),
        }


_EMIT: list = []


def _emit_kernel():
    """``SentenceFit``'s word probabilities in one GPU pass: ``((a + b) + c) * scale``, or 1 where
    the position holds no word. Element-wise floating-point steps give the same result in any
    kernel when done in the same order, and this has no multiplication followed by an addition
    that could be fused into one rounding (decision 32). Compiled on first use."""
    if not _EMIT:
        from torch.cuda.jiterator import _create_jit_fn

        _EMIT.append(
            _create_jit_fn(
                "template <typename T> T emit_p(T a, T b, T c, T s, T ok) {"
                " return ok != T(0) ? ((a + b) + c) * s : T(1); }"
            )
        )
    return _EMIT[0]


class SentenceFit(Fit):
    """The word model with each sentence about one fact (experiment log, entry 43).

    ``Fit`` explains every word of a sentence separately, each from any fact in the frame, so
    nothing ties "stone" and "river" in "the stone is at the river" to the same fact: a frame with
    the stone elsewhere and an agent at the river explains the words almost as well. Here a
    sentence first picks one *focus* feature (a value that is on, or one change), and every word
    then comes from that feature's table, the background, or (after a step) the acting agent's
    place:

        P(sentence) = sum_f pi(f) prod_j [mu0 p0_j(w_j) + mu1 T_j(w_j | f) + mua [w_j = A]]

    where A is the word for the acting agent's place.

    pi spreads ``sig[0]`` over the values that are on and ``sig[1]`` over the changes (by their
    share), or puts everything on the values that are on if the sentence didn't step. ``t.lam`` is
    (mu0, mu1, mua) per position. The tables T are the same tied role tables as ``Fit``'s.
    """

    def __init__(self, D: Decipherer, m: Matching):
        super().__init__(D, m)
        self.t.lam = torch.tensor([0.45, 0.45, 0.1], device=D.dev)[None].repeat(D.J, 1)
        self.sig = torch.tensor([0.55, 0.45], device=D.dev)

    def _per_feature(self, tok, actw, moved, rows=None):
        """For each item, feature and position: the three parts of P_j(w_j | f), and pads.

        ``rows``: ``tok`` holds each distinct sentence once and item i reads ``rows[i]``; the
        word look-ups are then done once per sentence and copied, which gives the same numbers."""
        V, t = self.D.V, self.t
        ok = tok < V
        wc = tok.clamp(max=V - 1)
        mu = t.lam  # J x 3
        a = mu[:, 0][None] * torch.stack([t.p0[j][wc[:, j]] for j in range(tok.shape[1])], 1)
        T = torch.stack(
            [
                torch.cat([t.ps[j][:, wc[:, j]], t.pc[j][:, wc[:, j]]], 0).T
                for j in range(tok.shape[1])
            ],
            2,
        )  # n x F x J
        b = mu[:, 1][None, None] * T
        if rows is not None:
            ok, wc, a, b = ok[rows], wc[rows], a[rows], b[rows]
        c = mu[:, 2][None] * (wc == actw[:, None]).float() * moved[:, None].float()
        scale = torch.where(moved[:, None], 1.0, 1.0 / (mu[:, 0] + mu[:, 1])[None])  # n x J
        return a, b, c, scale, ok

    def _focus(self, prev, cur, moved, views=None, focus=None):
        """``focus``: the two shares of ``sig``, if already read (they are fixed during a pass)."""
        fs, dc = self.feats(prev, cur, views)
        s0, s1 = focus if focus is not None else (self.sig / self.sig.sum()).tolist()
        pi_mv = torch.cat([s0 * fs, s1 * dc], 1)
        pi_st = torch.cat([fs, torch.zeros_like(dc)], 1)
        return torch.where(moved[:, None], pi_mv, pi_st)

    def _weights(self, tok, prev, cur, moved, actw, views=None, rows=None, focus=None):
        a, b, c, scale, ok = self._per_feature(tok, actw, moved, rows)
        P = (a[:, None] + b + c[:, None]) * scale[:, None]  # n x F x J
        P = torch.where(ok[:, None], P, torch.ones_like(P))
        pi = self._focus(prev, cur, moved, views, focus)
        fm = getattr(
            self, "focus_mask", None
        )  # (development) which facts each sentence may be about
        if fm is not None:
            pi = pi * fm(tok if rows is None else tok[rows])
        return pi * P.prod(-1), (a, b, c, scale, ok, P)

    def emit_words(
        self, tok, prev, cur, moved, actw, views=None, rows=None, focus=None
    ) -> torch.Tensor:
        if not tok.is_cuda:
            return self._weights(tok, prev, cur, moved, actw, views, rows, focus)[0].sum(1)
        # As _weights, with the word probabilities (items x features x positions) made in one
        # pass instead of five: the same additions, multiplication and choice, in the same order,
        # so the same numbers (decision 32). The filter calls this three times a step.
        a, b, c, scale, ok = self._per_feature(tok, actw, moved, rows)
        P = _emit_kernel()(a[:, None], b, c[:, None], scale[:, None], ok[:, None].to(b.dtype))
        pi = self._focus(prev, cur, moved, views, focus)
        return (pi * P.prod(-1)).sum(1)

    def start_tables(self):
        """Per position: each value's stay probability of each word (d x V+1, pad column 1)."""
        D, t = self.D, self.t
        out = []
        for j in range(D.J):
            m0, m1, _ = t.lam[j].tolist()
            s = (m0 * t.p0[j][None] + m1 * t.ps[j]) / (m0 + m1)
            out.append(torch.cat([s, torch.ones(D.U, 1, device=D.dev)], 1))
        return out

    def start_emit(self, TS, tok_t):
        G = torch.ones(tok_t.shape[0], self.D.U, device=self.D.dev)
        for j in range(tok_t.shape[1]):
            G = G * TS[j][:, tok_t[:, j]].T
        return G @ self.D.start_n.T  # Be x K: the average over each start frame's values

    def update(self, paths, it: int) -> None:
        D, t = self.D, self.t
        J, V, d, dev = D.J, D.V, D.U, D.dev
        F = 3 * d + 1
        c0 = torch.zeros(J, V, device=dev)
        cT = torch.zeros(J, F, V, device=dev)
        lamc = torch.zeros(J, 3, device=dev)
        sigc = torch.zeros(2, device=dev)
        X, Y = [], []
        for tok, prev, cur, m, actw, z in self._items(paths):
            if z is not None:
                X.append(D.view(cur))
                Y.append(z)
            w, (a, b, c, scale, ok, P) = self._weights(tok, prev, cur, m, actw)
            r = w / w.sum(1, keepdim=True).clamp(min=1e-300)  # n x F: which feature is the focus
            r = torch.nan_to_num(r)
            sigc += torch.stack([r[m][:, :d].sum(), r[m][:, d:].sum()])
            Pn = torch.where(ok[:, None], (a[:, None] + b + c[:, None]), torch.ones_like(P))
            rb = r[..., None] * b / Pn  # n x F x J: word from the focus's table
            ra = (r[..., None] * a[:, None] / Pn).sum(1)  # n x J: background
            rc = (r[..., None] * c[:, None] / Pn).sum(1)
            okf = ok.float()
            wc = tok.clamp(max=V - 1)
            for j in range(J):
                det = D.cfg.deterministic
                _index_add(c0[j], 0, wc[:, j], ra[:, j] * okf[:, j], det)
                _index_add(cT[j], 1, wc[:, j], (rb[:, :, j] * okf[:, j, None]).T, det)
                mm = (m & ok[:, j]).float()
                lamc[j] += torch.stack(
                    [(ra[:, j] * mm).sum(), (rb[:, :, j].sum(1) * mm).sum(), (rc[:, j] * mm).sum()]
                )
        mem = D.cfg.count_memory
        if mem and getattr(self, "_counts", None) is not None:
            o0, oT, ol, osg = self._counts
            c0, cT = mem * o0 + (1 - mem) * c0, mem * oT + (1 - mem) * cT
            lamc, sigc = mem * ol + (1 - mem) * lamc, mem * osg + (1 - mem) * sigc
        if mem:
            self._counts = (c0, cT, lamc, sigc)
        sm = D.cfg.smooth
        t.cs, t.cc = cT[:, :d], cT[:, d:]
        t.p0 = (c0 + sm) / (c0 + sm).sum(-1, keepdim=True)
        if it < D.cfg.freeze_mixture:
            t.lam = (lamc + 1.0) / (lamc + 1.0).sum(-1, keepdim=True)
            self.sig = (sigc + 1.0) / (sigc + 1.0).sum()
        self.project()
        if D.cfg.summary_soft and X:
            X, Y = self._soft_views(paths)
        if (
            X
            and it + 1 >= D.cfg.summary_from
            and not (D.cfg.summary_until and it >= D.cfg.summary_until)
        ):
            self.gauss = self._refit_summary(torch.cat(X), torch.cat(Y), paths)

    @torch.no_grad()
    def _soft_views(self, paths):
        """Each real sentence's view averaged over all the filter's particles, with its summary
        (summary_soft)."""
        D, N = self.D, self.D.cfg.particles
        X, Y = [], []
        for b, traj, _ in paths:
            if b.z is None:
                continue
            Tm, Be = b.real.shape
            tr = traj.reshape(Be, N, Tm, -1)
            v = torch.zeros(Be, Tm, D.U, device=D.dev)
            for k in range(N):
                v += D.view(tr[:, k].reshape(Be * Tm, -1).float()).reshape(Be, Tm, D.U)
            keep = b.real.T
            X.append(v[keep] / N)
            Y.append(b.z.permute(1, 0, 2)[keep])
        return X, Y

    def state(self) -> dict:
        return {**super().state(), "sig": self.sig.cpu()}


# ---------------------------------------------------------------------------------------------
# Grid video: frames read through units found from the frame stream alone
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GridMatching:
    """Which word names each thing found in the frames, and each place."""

    things: tuple[int, ...]
    places: tuple[int, ...]


class GridDecipherer(Decipherer):
    """Decipherment through units found from the frame stream alone (``grounding.align.units``):
    grid video always, and state vectors with ``structure: statistics``.

    Emissions and the summary Gaussian read each frame as units: a thing at a place, a thing's
    appearance, two things in one cell, a thing gone. A matching names the things and the places,
    with no frame-side notion of agent or object: any entity word may name any thing, so the
    agents' order is free. Nothing marks who acted in grid video, so there is no actor component.
    """

    def __init__(self, pair: Path, cfg: DecipherConfig, device: str):
        self.pair, self.cfg, self.dev = Path(pair), cfg, device
        self.lang, obs = load_lang(self.pair / "data"), load_obs(self.pair / "data")
        if cfg.grid_units not in ("split", "joint"):
            raise ValueError(f"unknown grid_units {cfg.grid_units!r}")
        if obs.shape is None:
            self.units = find_units_vector(obs)
        else:
            self.units = find_units(obs, split=cfg.grid_units == "split")
        self.view = UnitView(self.units, device)
        n_things, n_places = len(self.units.things), self.units.places
        if cfg.word_kinds == "classes":
            # the cut at the largest jump, or the next-largest where no reading fits (entry 145)
            for wc in class_cuts(self.lang):
                self.classes = wc
                if cfg.spare_words:
                    self.roles = [
                        r
                        for extra in (0, 1, -1)
                        for r in role_options(wc, n_things + extra, n_places)
                    ]
                else:  # allowing one thing no word names, such as a mark of who acted (entry 66)
                    self.roles = role_options(wc, n_things, n_places) or role_options(
                        wc, n_things - 1, n_places
                    )
                if self.roles:
                    break
        elif cfg.word_kinds == "rules":
            self.types: WordTypes = word_types(self.lang)
            t = self.types
            self.roles = [Roles(tuple(t.agents) + tuple(t.objects), tuple(t.places))]
        else:
            raise ValueError(f"unknown word_kinds {cfg.word_kinds!r}")
        if not self.roles:
            raise ValueError(f"no word classes fit {n_things} things and {n_places} places")
        self.V, self.d, self.J = len(self.lang.words), self.units.size, positions(cfg, self.lang)
        self.U, self.own_classes = self.units.n, (0, 2)
        if cfg.frame_model == COUNTS:
            self.fm = CountedFrames(
                obs, device, deterministic=cfg.deterministic
            )  # the lookup-table control
            self.ctx = self.fm.ctx
        else:
            self.fm = load_model(self.pair / "models" / cfg.frame_model, device)
            self.fm.use_graph = cfg.sampler_graph
            self.fm.sampler_order = cfg.sampler_order
            _speed_options(self.fm)
            for p in self.fm.parameters():
                p.requires_grad_(False)
            self.ctx = self.fm.backbone.cfg.context
        stop = self.lang.words.index(STOP)
        frames_per_ep = len(obs.frames) / len(obs.episode_start)
        sents_per_ep = (self.lang.tokens == stop).sum() / len(self.lang.episode_start)
        self.q = float(1 - (frames_per_ep - 1) / (sents_per_ep - 1))
        self._grid_counts(obs)
        self._grid_starts(obs)
        self.pairs = None
        if cfg.summary_features == "pairs":
            self.pairs = torch.triu_indices(self.U, self.U, 1, device=device)
        elif cfg.summary_features != "linear":
            raise ValueError(f"unknown summary_features {cfg.summary_features!r}")

    def _grid_counts(self, obs) -> None:
        """Raw frequency profiles for the shortlist: how often each thing changes, and how often
        something arrives at each place."""
        f0, f1, w = _transitions(obs, ~obs.held_out)
        u0 = self.view(torch.tensor(f0, dtype=torch.float32, device=self.dev))
        u1 = self.view(torch.tensor(f1, dtype=torch.float32, device=self.dev))
        on = (u1 - u0).clamp(min=0)
        wt = torch.tensor(w, dtype=torch.float32, device=self.dev)
        units = self.units.units
        self.thing_changes = np.zeros(len(self.units.things))
        self.arrivals = np.zeros(self.units.places)
        for j, u in enumerate(units):
            if u[0] == "at":
                self.arrivals[u[2]] += float((wt * on[:, j]).sum())
        # A thing changes when its place changes or it disappears: the definition that ranks the
        # right reading of the word classes first on every pilot pair, in both formats (entry 67).
        changed = (u0 != u1).float()
        for k in range(len(self.units.things)):
            cols = [j for j, u in enumerate(units) if u[0] in ("at", "gone") and u[1] == k]
            self.thing_changes[k] = float((wt * (changed[:, cols].sum(1) > 0).float()).sum())
        # How often each thing changes place while sharing a cell with nothing in either frame,
        # that is, moves on its own: agents do, objects (moved only while carried) never do
        # (grounding.align.objects).
        with_cols = {
            k: [j for j, u in enumerate(units) if u[0] == "with" and k in u[1:]]
            for k in range(len(self.units.things))
        }
        self.moves_alone = np.zeros(len(self.units.things))
        self.place_changes = np.zeros(len(self.units.things))
        for k in range(len(self.units.things)):
            at = [j for j, u in enumerate(units) if u[0] == "at" and u[1] == k]
            moved = (u0[:, at] != u1[:, at]).any(1).float()
            wc = with_cols[k]
            alone = torch.ones_like(moved)
            if wc:
                alone = ((u0[:, wc].sum(1) == 0) & (u1[:, wc].sum(1) == 0)).float()
            self.place_changes[k] = float((wt * moved).sum())
            self.moves_alone[k] = float((wt * moved * alone).sum())
        self.word_counts = np.bincount(self.lang.tokens, minlength=self.V).astype(float)
        # How often each unit turns on and off per frame step (for the rate prior, entry 93).
        tot = float(wt.sum())
        off = (u0 - u1).clamp(min=0)
        self.change_rate = (
            (wt[:, None] * on).sum(0).cpu().numpy() / tot,
            (wt[:, None] * off).sum(0).cpu().numpy() / tot,
        )

    def position_share(self) -> np.ndarray:
        """For each word, the share of its occurrences at each sentence position (J x V), from
        the language stream alone, with sentences cut as ``make_batches`` cuts them."""
        if getattr(self, "_pos_share", None) is None:
            w = self.lang.words
            t = self.lang.tokens[self.lang.tokens != w.index(EPISODE)]
            stop = t == w.index(STOP)
            idx = np.arange(len(t))
            last = np.maximum.accumulate(np.where(stop, idx, -1))
            prev = np.concatenate([[-1], last[:-1]])
            pos = idx - prev - 1
            keep = ~stop & (pos < self.J)
            c = np.zeros((self.J, self.V))
            np.add.at(c, (pos[keep], t[keep]), 1.0)
            self._pos_share = c / np.maximum(c.sum(0, keepdims=True), 1.0)
        return self._pos_share

    def rate_matches(
        self, words, tol: float = 0.1, close: float = 0.05, kinds=("looks", "gone")
    ) -> list[tuple[int, int]]:
        """(feature, word) pairs for the rate prior, from each stream's own statistics.

        Every change is reported in the language, so a word that reports a kind of change is said
        about as often, per frame step, as that change happens, summed over the things it can
        happen to. Changes of one kind (a unit type turning on, or off) are grouped when their
        rates are within ``close`` of each other, and each word is tied to every group whose
        summed rate is within ``tol`` of its own (in log terms). Sentences are converted to frame
        steps with the episodes' lengths alone (1 - q). Only appearance changes and disappearances
        by default: rates alone also match places and carrying by coincidence (entry 93)."""
        U = self.U
        n_sent = float((self.lang.tokens == self.lang.words.index(STOP)).sum())
        per_step = self.word_counts / n_sent / max(1e-9, 1 - self.q)
        groups = []
        for typ, rates in ((1, self.change_rate[0]), (2, self.change_rate[1])):
            for kind in kinds:
                js = sorted(
                    (j for j, u in enumerate(self.units.units) if u[0] == kind and rates[j] > 0),
                    key=lambda j: rates[j],
                )
                cur: list[int] = []
                for j in js:
                    if cur and rates[j] > rates[cur[0]] * (1 + close):
                        groups.append(([typ * U + i for i in cur], float(rates[cur].sum())))
                        cur = []
                    cur.append(j)
                if cur:
                    groups.append(([typ * U + i for i in cur], float(rates[cur].sum())))
        out = []
        for w in words:
            if per_step[w] <= 0:
                continue
            for fs, r in groups:
                if abs(np.log(per_step[w] / r)) < np.log(1 + tol):
                    out.extend((f, w) for f in fs)
        return out

    def _grid_starts(self, obs) -> None:
        """Start frames seen in the frame stream's training episodes, one per distinct unit view."""
        starts = obs.frames[obs.episode_start[~obs.held_out]]
        S = torch.tensor(np.unique(starts, axis=0), dtype=torch.float32, device=self.dev)
        Su = self.view(S)
        _, first = np.unique(Su.cpu().numpy(), axis=0, return_index=True)
        first = torch.tensor(np.sort(first), device=self.dev)
        self.start, self.start_u = S[first], Su[first]
        self.start_n = self.start_u / self.start_u.sum(1, keepdim=True)

    def count_mismatch(self, m: GridMatching) -> float:
        def share(x):
            x = np.asarray(x, float)
            return np.log(x / x.sum())

        wc = self.word_counts
        named = [k for k, w in enumerate(m.things) if w >= 0]  # -1: a thing no word names
        return float(
            (
                (share([wc[m.things[k]] for k in named]) - share(self.thing_changes[named])) ** 2
            ).sum()
            + ((share([wc[w] for w in m.places]) - share(self.arrivals)) ** 2).sum()
        )

    def thing_groups(self) -> list[list[int]]:
        """The frame's things grouped by structural kind, from the units alone: the number of
        different things each can be carried with or carry (agents carry several; objects are
        carried)."""
        partners: dict[int, set] = {}
        things = sorted({u[1] for u in self.units.units if u[0] in ("at", "looks", "gone")})
        for u in self.units.units:
            if u[0] == "with":
                partners.setdefault(u[1], set()).add(u[2])
                partners.setdefault(u[2], set()).add(u[1])
        by: dict[int, list[int]] = {}
        for k, th in enumerate(things):
            by.setdefault(len(partners.get(th, ())), []).append(k)
        return [by[n] for n in sorted(by)]

    def _class_matchings(self, r) -> list[GridMatching] | None:
        """(class_kinds) Matchings for roles ``r`` that keep each language class within one group
        of same-kind things, the sizes matching; None if the classes and groups don't line up."""
        cls = [c for c in self.classes.classes if set(c) <= set(r.things)]
        groups = self.thing_groups()
        if sorted(map(len, cls)) != sorted(map(len, groups)):
            return None
        n = len(self.units.things)
        out = []
        # every way to give each class a group of its size (several when sizes repeat)
        for order in itertools.permutations(range(len(groups))):
            if any(len(cls[i]) != len(groups[order[i]]) for i in range(len(cls))):
                continue
            per = [list(itertools.permutations(c)) for c in cls]
            for choice in itertools.product(*per):
                t = [-1] * n
                for i, words in enumerate(choice):
                    for slot, w in zip(groups[order[i]], words, strict=True):
                        t[slot] = w
                out.extend(
                    GridMatching(tuple(t), tuple(p)) for p in itertools.permutations(r.places)
                )
        return out

    def _role_matchings(self, r) -> list[GridMatching]:
        """One role's matchings as ``matchings`` makes them (with or without spare words)."""
        if not self.cfg.spare_words:
            return [
                GridMatching(tuple(t), tuple(p))
                for t in itertools.permutations(r.things)
                for p in itertools.permutations(r.places)
            ]
        n = len(self.units.things)
        if len(r.things) >= n:
            things = itertools.permutations(r.things, n)
        else:
            things = (
                p[:i] + (-1,) + p[i:] for p in itertools.permutations(r.things) for i in range(n)
            )
        return [
            GridMatching(tuple(t), tuple(p))
            for t in things
            for p in itertools.permutations(r.places)
        ]

    def matchings(self) -> list[GridMatching]:
        """Every matching of words to things and places, for every way the word classes could name
        them, with the words in every order (so the agents' order is never fixed)."""
        if self.cfg.class_kinds and self.cfg.word_kinds == "classes":
            # class by kind where a role's classes line up with the frame's groups; every other
            # role (a spare word, a thing no word names, classes that don't line up) as before
            n = len(self.units.things)
            out, seen = [], set()
            for r in self.roles:
                ms = self._class_matchings(r) if len(r.things) == n else None
                for m in ms if ms is not None else self._role_matchings(r):
                    if m not in seen:
                        seen.add(m)
                        out.append(m)
            return out
        if not self.cfg.spare_words:
            return [
                GridMatching(tuple(t), tuple(p))
                for r in self.roles
                for t in itertools.permutations(r.things)
                for p in itertools.permutations(r.places)
            ]
        n = len(self.units.things)
        out = []
        for r in self.roles:
            if len(r.things) >= n:  # exact, or one spare word left out of the matching
                things = itertools.permutations(r.things, n)
            else:  # one thing that no word names (-1), in every position
                things = (
                    p[:i] + (-1,) + p[i:]
                    for p in itertools.permutations(r.things)
                    for i in range(n)
                )
            for t in things:
                out.extend(
                    GridMatching(tuple(t), tuple(p)) for p in itertools.permutations(r.places)
                )
        return out

    def valid(self, c: torch.Tensor) -> torch.Tensor | None:
        return self.view.valid(c) if self.cfg.valid_only else None

    def edits(self, cur: torch.Tensor):
        """For each frame, the frames one appearance change or one disappearance away, and
        which of them exist (entry 94). Read from the frame structure alone: a thing's appearance
        is the channel it is drawn in, and changing it keeps the cell."""
        if getattr(self, "_edit_plan", None) is None:
            n_ch = self.units.shape[2]
            plan = []
            skip: set[int] = set()
            relocate: list[int] = []
            if self.cfg.edit_things in ("movers", "movers+objects"):
                from grounding.align.objects import objects

                skip = set(objects(self))
                if self.cfg.edit_things == "movers+objects":
                    # (development, the Rao-Blackwellisation mock-up) every object relocated to
                    # each of its other states: each single-object change weighed exactly
                    relocate = sorted(skip)
            for k, vals in enumerate(self.units.things):
                if k in skip:
                    continue
                chans = sorted({v % n_ch for v in vals})
                member = torch.zeros(self.d, dtype=torch.bool, device=self.dev)
                member[list(vals)] = True
                vt = torch.tensor(sorted(vals), device=self.dev)
                for c2 in chans if len(chans) > 1 else []:
                    plan.append((vt, member, c2))
                if k in self.view.gone:
                    plan.append((vt, member, None))
            for k in relocate:
                vals = sorted(self.units.things[k])
                vt = torch.tensor(vals, device=self.dev)
                member = torch.zeros(self.d, dtype=torch.bool, device=self.dev)
                member[vals] = True
                for v in vals:
                    plan.append((vt, member, ("at", v)))
                if k in self.view.gone:
                    plan.append((vt, member, None))
            self._edit_plan = plan
        n_ch = self.units.shape[2]
        R = cur.shape[0]
        out, ok = [], []
        rows = torch.arange(R, device=self.dev)
        for vt, member, c2 in self._edit_plan:
            on = cur[:, vt] > 0.5  # R x |vals|
            present = on.any(1)
            v = vt[on.float().argmax(1)]  # the thing's drawn value (where present)
            f = cur.clone()
            if isinstance(c2, tuple):  # the thing moved to value c2[1] (its cell and channel)
                f[:, vt] = 0
                f[:, c2[1]] = 1
                good = cur[:, c2[1]] < 0.5
            elif c2 is None:  # the thing disappears
                f[:, vt] = 0
                good = present
            else:  # the thing takes appearance c2 in the same cell
                v2 = (v // n_ch) * n_ch + c2
                good = present & (v % n_ch != c2) & member[v2]
                f[rows, v] = 0
                f[rows, v2] = 1
            out.append(f)
            ok.append(good)
        return torch.stack(out, 1), torch.stack(ok, 1)

    def actor_word(self, c: torch.Tensor, places_t: torch.Tensor) -> torch.Tensor:
        return torch.full((c.shape[0],), self.V, device=self.dev, dtype=torch.long)

    def unit_prior(self):
        """Distinct unit views among the frame stream's training frames, and the share of each."""
        if getattr(self, "_prior", None) is None:
            from grounding.align.latent import unit_prior

            obs = load_obs(self.pair / "data")
            ep = np.searchsorted(obs.episode_start, np.arange(len(obs.frames)), side="right") - 1
            fr = obs.frames[~obs.held_out[ep]]
            U = [
                self.view(torch.tensor(fr[i : i + 65536], dtype=torch.float32, device=self.dev))
                for i in range(0, len(fr), 65536)
            ]
            self._prior = unit_prior(torch.cat(U))
        return self._prior

    def tying(self, m: GridMatching):
        """For every unit feature: its kind (shared table) and the role class of every word.
        Roles: 0 a word naming one of the unit's things, 1 another entity word, 2 the word for the
        unit's place, 3 another place word, then one class per other word."""
        U, V = self.U, self.V
        ents, places = set(m.things), set(m.places)
        other = [w for w in range(V) if w not in ents and w not in places]
        n_cls = 4 + len(other)
        F = 3 * U + 1
        kinds: dict[tuple, int] = {}
        g = np.zeros(F, np.int64)
        K = np.zeros((F, V), np.int64)
        for f in range(F):
            if f == 3 * U:
                typ, desc = "none", ("none",)
            else:
                typ, desc = ("state", "on", "off")[f // U], self.units.units[f % U]
            if desc[0] == "at":
                key, things, place = (typ, "at", desc[1], *desc[3:]), {desc[1]}, desc[2]
            elif desc[0] == "looks":
                key, things, place = (typ, "looks", desc[1], desc[2]), {desc[1]}, None
            elif desc[0] == "with":
                key, things, place = (typ, "with", desc[1], desc[2]), {desc[1], desc[2]}, None
            elif desc[0] == "gone":
                key, things, place = (typ, "gone", desc[1]), {desc[1]}, None
            else:
                key, things, place = (typ,), set(), None
            g[f] = kinds.setdefault(key, len(kinds))
            mine = {m.things[k] for k in things if m.things[k] >= 0}
            here = None if place is None else m.places[place]
            for w in range(V):
                if w in ents:
                    K[f, w] = 0 if w in mine else 1
                elif w in places:
                    K[f, w] = 2 if w == here else 3
                else:
                    K[f, w] = 4 + other.index(w)
        size = np.stack([np.bincount(K[f], minlength=n_cls) for f in range(F)])
        dev = self.dev
        return (
            torch.tensor(g, device=dev),
            torch.tensor(K, device=dev),
            torch.tensor(size, dtype=torch.float32, device=dev),
            len(kinds),
            n_cls,
        )


class GridFitMixin:
    """Decoding for grid video. Particles that show the same state can differ in which cell each
    thing sits in, so the commonest *unit view* is taken, returned as one particle frame with it."""

    @torch.no_grad()
    def decode(self, batches: list[Batch], seed: int | None = None):
        D = self.D
        bits = 2 ** torch.arange(D.U, device=D.dev, dtype=torch.int64)
        N = D.cfg.particles
        frames, positions = [], []
        seed = 1000 * D.cfg.seed if seed is None else seed
        paths = self.run(batches, seed)[0]
        if D.cfg.exact_objects:
            from grounding.align.objects import exact_frames

            for b, F in exact_frames(self, paths):
                fr = F.to(torch.uint8).cpu().numpy()
                keep = b.real.T.cpu().numpy()
                for e in range(fr.shape[0]):
                    frames.append(fr[e][keep[e]])
                    positions.append(b.ends[e])
            return np.concatenate(frames), np.concatenate(positions)
        for b, traj, _ in paths:
            Tm, Be = b.real.shape
            flat = traj.reshape(-1, D.d).float()
            units = D.view(flat).round().clamp(0, 1).long()
            code = (units * bits).sum(-1).reshape(Be, N, Tm)
            best = torch.mode(code, 1).values  # Be x Tm
            pick = (code == best[:, None]).float().argmax(1)  # first particle with that view
            tr = traj.reshape(Be, N, Tm, D.d)
            e_idx = torch.arange(Be, device=D.dev)[:, None]
            t_idx = torch.arange(Tm, device=D.dev)[None]
            fr = tr[e_idx, pick, t_idx].cpu().numpy()
            keep = b.real.T.cpu().numpy()
            for e in range(Be):
                frames.append(fr[e][keep[e]])
                positions.append(b.ends[e])
        return np.concatenate(frames), np.concatenate(positions)


class GridSentenceFit(GridFitMixin, SentenceFit):
    pass


class GridWordFit(GridFitMixin, Fit):
    pass


def make_fit(D: Decipherer, m) -> Fit:
    grid = isinstance(D, GridDecipherer)
    if D.cfg.emission == "sentence":
        return (GridSentenceFit if grid else SentenceFit)(D, m)
    if D.cfg.emission != "word":
        raise ValueError(f"unknown emission {D.cfg.emission!r}")
    return (GridWordFit if grid else Fit)(D, m)


# ---------------------------------------------------------------------------------------------
# The two-stage search
# ---------------------------------------------------------------------------------------------

DECIPHER_PART = "decipher"


def _free_gpu() -> None:
    """Release a finished fit's GPU memory. Without this, a grid search slowed about 3.5 times
    after its first full fit, as the GPU's memory filled (experiment log, entry 65)."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sample(lang: LangStream, root: int, cfg: DecipherConfig) -> dict[str, np.ndarray]:
    rng = part_rngs(root, "align", ALIGN_PARTS)[DECIPHER_PART]
    train = np.flatnonzero(~lang.held_out)
    fit = rng.choice(train, cfg.train_episodes, replace=False)
    sel = rng.choice(np.setdiff1d(train, fit), cfg.select_episodes, replace=False)
    held = np.flatnonzero(lang.held_out)
    score = np.sort(rng.choice(held, min(cfg.score_episodes, len(held)), replace=False))
    if cfg.sort_episodes:
        # Episodes of similar length batched together (decision 32). A batch runs for as many
        # sentences as its longest episode, so a random mix spends about a third of the filter's
        # work on episodes that have already ended. Each episode is filtered independently, so
        # only the random numbers it draws change. Screening reads the first batches of ``fit``,
        # so those episodes are sorted among themselves and stay the same ones; ``score`` keeps
        # its order, which decoding's output follows.
        starts = np.append(lang.episode_start, len(lang.tokens))
        stop = lang.words.index(STOP)

        def by_length(eps: np.ndarray) -> np.ndarray:
            n = [int((lang.tokens[starts[e] : starts[e + 1]] == stop).sum()) for e in eps]
            return eps[np.argsort(np.minimum(n, cfg.max_sentences), kind="stable")]

        k = (cfg.screen_episodes // cfg.batch) * cfg.batch if cfg.screen else 0
        fit = np.concatenate([by_length(fit[:k]), by_length(fit[k:])])
        sel = by_length(sel)
    return {"fit": fit, "select": sel, "score": score}


_FORK_FREE = ("iterations", "exact_objects_from")


def _speed_options(fm) -> None:
    """Exact speed options for the frame model (decision 32), on by default since the
    whole-search check (entry 124); an environment variable set to 0 turns one off:
    ``GROUNDING_SAMPLER_KERNEL`` (the sampler kernel, ``models.sampler_kernel``) and
    ``GROUNDING_SHARE_CONTEXT`` (the sampler's context projections shared across a particle's
    candidates). Each gives the same numbers bit for bit; none is a setting of the method, so
    none is in its configuration."""
    k = os.environ.get("GROUNDING_SAMPLER_KERNEL", "1")
    if k:
        fm.sampler_kernel = int(k)
    if os.environ.get("GROUNDING_SHARE_CONTEXT", "1") == "1":
        fm.share_context = True


def _fork_from(c: DecipherConfig, done: list[tuple[DecipherConfig, Path]]) -> Path | None:
    """An earlier variant's saved state that this variant can continue from (decision 32): every
    setting the same except the two below; the earlier one ended at or before this one turns exact
    objects on, and never turned them on itself; this one runs longer."""
    mine = {k: x for k, x in asdict(c).items() if k not in _FORK_FREE}
    for u, saved in reversed(done):
        theirs = {k: x for k, x in asdict(u).items() if k not in _FORK_FREE}
        if (
            mine == theirs
            and c.iterations > u.iterations
            and c.exact_objects_from >= u.iterations
            and (u.exact_objects_from == 0 or u.exact_objects_from >= u.iterations)
        ):
            return saved
    return None


def decipher_pair(
    pair: Path, cfg: DecipherConfig, device: str | None = None, name: str = "decipher", log=print
) -> dict:
    pair = Path(pair)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = pair / "align" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if cfg.structure not in ("rules", "statistics"):
        raise ValueError(f"unknown structure {cfg.structure!r}")
    grid = load_obs(pair / "data").shape is not None or cfg.structure == "statistics"
    D = (GridDecipherer if grid else Decipherer)(pair, cfg, dev)
    if grid:
        u = D.units
        log(
            f"structure: {len(u.things)} things, {u.places} places, {u.n} units "
            f"({D.d} frame values); word kinds by {cfg.word_kinds}: {len(D.roles)} ways to name "
            f"them; {len(D.start)} start views; stay probability {D.q:.3f}"
        )
    else:
        ty = D.types
        lay = D.layout
        log(
            f"structure: {len(lay.agents)} agents, {len(lay.objects)} objects, {lay.places} "
            f"places, {len(lay.values)} live frame values; words: {len(ty.agents)} agents, "
            f"{len(ty.objects)} objects, {len(ty.places)} places, {len(ty.verbs)} verbs; "
            f"stay probability {D.q:.3f}"
        )
    root = read_record(pair / "data").seed
    eps = sample(D.lang, root, cfg)
    # lang_model "none": no language model and so no summaries (the no-neural-model control).
    lm = None if cfg.lang_model == NO_LM else load_model(pair / "models" / cfg.lang_model, dev)
    # The summaries of episodes already summarised for this pair's language model (by any search
    # on the pair) are reused; see make_batches.
    cache_file = pair / "models" / cfg.lang_model / "summaries.pt"
    cache = None
    if lm is not None:
        cache = torch.load(cache_file, weights_only=True) if cache_file.exists() else {}
    before = len(cache) if cache is not None else 0
    batches = {k: make_batches(D.lang, v, cfg, lm, dev, cache) for k, v in eps.items()}
    if cache is not None and len(cache) > before:
        torch.save(cache, cache_file)
    mu, sd = standardise(batches["fit"])
    standardise(batches["select"], mu, sd)
    standardise(batches["score"], mu, sd)
    del lm
    log(f"language batches and summaries ready ({time.time() - t0:.0f}s)")

    ranked = sorted(D.matchings(), key=D.count_mismatch)
    screened = []
    if cfg.screen:
        pool = ranked[: cfg.screen]
        n_b = max(1, cfg.screen_episodes // cfg.batch)
        it = cfg.screen_iterations
        D.cfg = replace(
            cfg, iterations=it, summary_from=max(1, it // 2), freeze_mixture=max(1, it - 1)
        )
        log(f"screening {len(pool)} matchings: {it} iterations on {n_b} batches each")
        for j, m in enumerate(pool):
            f = make_fit(D, m)
            f.fit(batches["fit"][:n_b], log=lambda _s: None)
            sc = f.run(batches["select"], seed=11)[1]
            del f
            _free_gpu()
            screened.append(
                {"matching": asdict(m), "count_mismatch": D.count_mismatch(m), "score": sc}
            )
            log(f"  screen {j + 1}/{len(pool)}: {sc:.4f} ({time.time() - t0:.0f}s)")
        D.cfg = cfg
        order = np.argsort([-r["score"] for r in screened])
        finalists = [pool[int(i)] for i in order[: cfg.shortlist]]
    else:
        finalists = ranked[: cfg.shortlist]
    log(
        "finalists' raw-count mismatch: "
        + "; ".join(f"{D.count_mismatch(m):.4f}" for m in finalists)
    )

    def fit_variants(i: int, m, seed: int):
        """Fit each variant of finalist ``i`` from ``seed``; the one its selection score prefers."""
        best = None
        done: list[tuple[DecipherConfig, Path]] = []  # variants fitted so far, and their states
        again = f", seed {seed}" if seed != cfg.seed else ""
        for j, v in enumerate(cfg.fit_variants or [{}]):
            D.cfg = replace(cfg, seed=seed, **v)
            D._edit_plan = None  # edit proposals depend on the settings
            tag = (
                f" (variant {j + 1}/{len(cfg.fit_variants)}: {v}{again})"
                if cfg.fit_variants
                else ""
            )
            log(f"finalist {i + 1}/{len(finalists)}: fitting{tag}")
            f = make_fit(D, m)
            start = _fork_from(D.cfg, done) if cfg.fork_variants else None
            if start is not None:
                log(f"    starting from an earlier variant's state ({start.name})")
            f.fit(batches["fit"], log, resume=start)
            if cfg.fork_variants:
                saved = out / f"fork-{i}-{seed}-{j}.pt"
                torch.save(
                    {"iteration": D.cfg.iterations, "state": f.learned(), "config": asdict(D.cfg)},
                    saved,
                )
                done.append((D.cfg, saved))
            own = [f.run(batches["select"], seed=s)[1] for s in (11, 12)]
            if cfg.fit_variants:
                log(f"  variant {j + 1}: selection score {np.mean(own):.4f}")
            if best is None or np.mean(own) > np.mean(best[1]):
                best = (f, own, v)
            else:
                del f
                _free_gpu()
        for _, saved in done:
            saved.unlink(missing_ok=True)
        D.cfg = cfg
        D._edit_plan = None
        return best

    def keep(i: int, m, best, seed: int) -> dict:
        """Decode the score episodes with finalist ``i``'s chosen fit and save it."""
        f, own, variant = best
        D.cfg = replace(cfg, seed=seed, **variant)
        D._edit_plan = None
        frames, positions = f.decode(batches["score"])
        torch.save(f.state(), out / f"finalist-{i}.pt")
        np.savez_compressed(out / f"finalist-{i}.npz", frames=frames, positions=positions)
        D.cfg = cfg
        D._edit_plan = None
        return {
            "finalist": i,
            "matching": asdict(m),
            "count_mismatch": D.count_mismatch(m),
            "score": float(np.mean(own)),
            "score_seeds": own,
            "variant": variant,
            "seed": seed,
        }

    rows = []
    for i, m in enumerate(finalists):
        best = fit_variants(i, m, cfg.seed)
        rows.append(keep(i, m, best, cfg.seed))
        own = best[1]
        del best
        _free_gpu()
        log(
            f"finalist {i + 1}/{len(finalists)}: selection score {np.mean(own):.4f} "
            f"(seeds {own[0]:.4f}, {own[1]:.4f}) ({time.time() - t0:.0f}s)"
        )
    # A fit can lock onto a wrong reading of one fact from a bad start and never recover, so the
    # leading finalists are fitted again from another seed and keep whichever fit their selection
    # score prefers (decision 37): a true reading then loses only if both seeds fail.
    for i in np.argsort([-r["score"] for r in rows])[: cfg.reseed_top]:
        i = int(i)
        seed = cfg.seed + 1
        best = fit_variants(i, finalists[i], seed)
        score = float(np.mean(best[1]))
        if score > rows[i]["score"]:
            rows[i] = keep(i, finalists[i], best, seed)
            log(f"finalist {i + 1}: seed {seed} scores {score:.4f}, kept ({time.time() - t0:.0f}s)")
        else:
            log(
                f"finalist {i + 1}: seed {seed} scores {score:.4f}, against {rows[i]['score']:.4f};"
                f" the first fit kept ({time.time() - t0:.0f}s)"
            )
        del best
        _free_gpu()
    selected = int(np.argmax([r["score"] for r in rows]))
    summary = {
        "selected": selected,
        "finalists": rows,
        "screened": screened,
        "stay_probability": D.q,
        "words": list(D.lang.words),
        "minutes": (time.time() - t0) / 60,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_record(out, make_record({"decipher": asdict(cfg)}, root))
    log(f"selected finalist {selected + 1} ({summary['minutes']:.0f} minutes)")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pair", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/pilot-decipher.yaml"))
    p.add_argument("--device", default=None)
    p.add_argument("--name", default="decipher", help="results folder under align/")
    args = p.parse_args()
    decipher_pair(
        args.pair,
        DecipherConfig.from_yaml(args.config),
        args.device,
        args.name,
        log=lambda s: print(s, flush=True),
    )


if __name__ == "__main__":
    main()
