"""Prototype (development pairs only; hidden/ used only to score): exact joint inference on the
world-state graph, in place of the particle filter.

States: the unit views the frame stream shows (all of them). Between sentences the state stays
(the decipherer's stay probability q) or takes one of the state changes the frame stream shows,
with the counted probabilities (DEVELOPMENT DIAGNOSTIC ONLY: counted transitions are the
lookup-table control's ingredient; a method version scores the same changes with the learned frame
model). Each sentence's evidence: its words under a fit's word tables and matching (the sentence
model, ``SentenceFit``: a stay reads the state's values, a change reads the new state's values and
the change), times its summary under a summary model (linear or pairs), raised to ``kappa``.

On the grid no actor word is used, so a sentence's word evidence is one vector over the ~3U+1
features, reused for every state and change: exact forward-backward costs a few large matrix
products per sentence step.

Decodes the score episodes (each sentence's most probable state, by forward-backward marginals),
scored as everything else: accuracy up to symmetry and each fact's. Not modelled here (to add if
the engine is sound): ``recent_change`` (a stay that still reports the last change), the start
sentence's own table. GPU.

    uv run python scripts/diagnostics/joint_exact.py PAIR RAW_PAIR CONFIG "things;places" \
        TABLES[@KEY] [summary=fit|truthpairs|none] [kappa=X] [variant=I] [chunk=B]
"""

import itertools
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import (
    DecipherConfig,
    Gauss,
    GridDecipherer,
    GridMatching,
    make_batches,
    make_fit,
    sample,
    standardise,
)
from grounding.align.units import canonical_frames, find_units
from grounding.analysis.labels import load_key
from grounding.analysis.score import _world_spec, lang_truth, score_predictions
from grounding.data.load import load_obs
from grounding.models.train import load_model
from grounding.render.grid.frames import EpisodeRenderer, GridKey, decode
from grounding.runs.record import read_record
from grounding.sim.symmetry import automorphisms
from grounding.sim.world import state_from_array, state_to_array
from grounding.sim.worlds import make_world

pair, raw = Path(sys.argv[1]), Path(sys.argv[2])
cfg = DecipherConfig.from_yaml(Path(sys.argv[3]))
th, pl = sys.argv[4].split(";")
m = GridMatching(tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(",")))
tables_src = sys.argv[5]
_all_opt = dict(a.split("=", 1) for a in sys.argv[6:] if "=" in a)
# PERSISTENT DRIVER (stages): plain options apply to every stage; "sN.key=value" only to stage N.
# One process runs the stages in order, keeping the fit, the batches, the graph and the caches in
# memory, instead of one process per stage reloading everything from a saved state. At each stage
# boundary it repeats exactly what a fresh process does after loading the saved state (so results
# are those of the chained processes; checked against them), minus the redundant start decode
# (stage_decode=1 keeps it) and the per-stage selection score (the last stage's is kept).
# Only options read when used may differ between stages; options read once at startup may not.
STAGE_KEYS = {
    "em",
    "summary",
    "summary_init",
    "tables_from",
    "cavity",
    "cavity_tables",
    "inverse",
    "inv_beta",
    "inv_strength",
    "inv_tau",
    "out",
    "tables_mix",
    "kappa_dir",
    "kappa_auto",
    "dump",
    "init_split",
    "interv",
    "estep_kappa",
    "select_every",
    "latent_its",
    "latent_temp",
    "latent_split",
    "dir_beta",
    "init_select",
    "init_only",
    "kind",
    "kind_tol",
    "kind_fresh",
}
_common = {
    k: v
    for k, v in _all_opt.items()
    if not (k[:1] == "s" and "." in k and k[1 : k.index(".")].isdigit())
}
_per_stage: dict[int, dict] = {}
for _k, _v in _all_opt.items():
    if _k not in _common:
        _n, _, _kk = _k[1:].partition(".")
        if _kk not in STAGE_KEYS:
            sys.exit(
                f"stage option {_k}: '{_kk}' is read at startup and can't differ between stages"
            )
        _per_stage.setdefault(int(_n), {})[_kk] = _v
STAGES = [{**_common, **_per_stage.get(n_, {})} for n_ in sorted(_per_stage)] or [dict(_common)]
if _per_stage and sorted(_per_stage) != list(range(1, len(_per_stage) + 1)):
    sys.exit(f"stages must be numbered 1..N, got {sorted(_per_stage)}")
opt = dict(STAGES[0])
M_GIVEN = (
    m  # the matching on the command line (with latent_names=1: used only to REPORT the read-off)
)
if opt.get("latent_names") == "1":
    # LATENT NAMES (no matching search): every thing and place slot unassigned, so the role-class
    # tying
    # gives every word, names included, its own column; no name priming, no names barred from the
    # background. Which word names which thing is then learned like any other word, and read off at
    # the
    # end. Decoding and scoring never use the matching. Kind tying must be off (it ties name
    # columns).
    m = GridMatching(tuple(-1 for _ in m.things), tuple(-1 for _ in m.places))
summary_kind = opt.get("summary", "fit")
kappa = float(opt.get("kappa", cfg.summary_power))
chunk = int(opt.get("chunk", 8))
vi = int(opt.get("variant", 3))
if cfg.fit_variants:
    cfg = replace(cfg, **cfg.fit_variants[vi])
if opt.get("wait_fix") == "1":  # the update counts steps to identical frames as moves
    cfg = replace(cfg, update_wait_moves=True)
dev = opt.get("device", "cuda")  # (device=cpu: CPU-side checks while the GPU runs a search)
t0 = time.time()


def say(s):
    print(f"JOINT [{time.time() - t0:5.0f}s] {s}", flush=True)


D = GridDecipherer(pair, cfg, dev)
data = pair / "data"
CACHE = Path(opt["cache"]) if "cache" in opt else None
selb = None
_c = (
    torch.load(CACHE, map_location=dev, weights_only=False)
    if CACHE is not None and CACHE.exists()
    else None
)
if _c is not None and (opt.get("select") != "1" or "select" in _c):
    fitb, score, selb = _c["fitb"], _c["score"], _c.get("select")
    CMU, CSD = _c.get("mu"), _c.get("sd")
    say(f"batches from the cache {CACHE}")
else:
    eps = sample(D.lang, read_record(data).seed, cfg)
    lm = load_model(pair / "models" / cfg.lang_model, dev)
    fitb = make_batches(D.lang, eps["fit"], cfg, lm, dev)
    mu, sd = standardise(fitb)
    CMU, CSD = mu, sd
    score = make_batches(D.lang, eps["score"], cfg, lm, dev)
    standardise(score, mu, sd)
    # the selection episodes: held out from fitting and scoring, standardised as the fit's
    selb = make_batches(D.lang, eps["select"], cfg, lm, dev)
    standardise(selb, mu, sd)
    del lm
    if CACHE is not None:
        torch.save({"fitb": fitb, "score": score, "select": selb, "mu": mu, "sd": sd}, CACHE)
        say(f"batches saved to the cache {CACHE}")
del _c
if opt.get("zshift") == "1":
    # (DIAGNOSIS) each sentence's summary replaced by the NEXT sentence's (within the episode; the
    # last keeps
    # its own): tests whether the summary lags the world (e.g. "drops the glass" before "it breaks")
    for bt_ in fitb + score + (selb or []):
        nxt_ = torch.cat([bt_.real[1:], torch.zeros_like(bt_.real[:1])], 0)
        zs_ = torch.cat([bt_.z[1:], bt_.z[-1:]], 0)
        bt_.z = torch.where(nxt_[..., None], zs_, bt_.z)
key = GridKey.from_dict(load_key(data)["grid"])
world = make_world(**_world_spec(pair))
group = automorphisms(world)

# --- the state graph ---------------------------------------------------------------------------
obs = load_obs(data)
U = D.U
bits = 2 ** torch.arange(U, device=dev, dtype=torch.int64)
codes = []
for i in range(0, len(obs.frames), 65536):
    v = D.view(torch.tensor(obs.frames[i : i + 65536], dtype=torch.float32, device=dev))
    codes.append((v.round().long() * bits).sum(1))
codes = torch.cat(codes)
ep = torch.tensor(
    np.searchsorted(obs.episode_start, np.arange(len(obs.frames)), side="right") - 1, device=dev
)
train = ~torch.tensor(obs.held_out, device=dev)[ep]
tr_idx = torch.nonzero(train).flatten()
uniq, inv = torch.unique(codes[train], return_inverse=True)
K = len(uniq)
views = ((uniq[:, None] // bits) % 2).float()
# a representative frame per state (its first training frame), to decode states for scoring
first = torch.full((K,), len(codes), dtype=torch.long, device=dev)
first.scatter_reduce_(0, inv, tr_idx, "amin")
rep_frames = obs.frames[first.cpu().numpy()]
state = torch.full((len(codes),), -1, dtype=torch.long, device=dev)
state[train] = inv
same = ep[1:] == ep[:-1]
a, b = state[:-1], state[1:]
ok = same & (a >= 0) & (b >= 0)
E2 = torch.stack([a[ok], b[ok]])
Tc = torch.sparse_coo_tensor(E2, torch.ones(E2.shape[1], device=dev), (K, K)).coalesce()
src, dst = Tc.indices()
cnt = Tc.values()
row = torch.zeros(K, device=dev).index_add_(0, src, cnt)
Tval = cnt / row[src]
q = float(D.q)
est = torch.tensor(obs.episode_start, device=dev)
st = state[est][(state[est] >= 0) & train[est]]
pi0 = torch.zeros(K, device=dev).index_add_(0, st, torch.ones(len(st), device=dev))
pi0 = pi0 / pi0.sum()
lonely = row == 0  # states never left: they may only stay
say(f"states {K}, changes {len(src)}, q {q:.3f}")
if opt.get("graph") == "model":
    # Each change scored by the LEARNED world model (the trained frame model), not by counts:
    # P(next state | state) = the model's probability of the destination's frame given the
    # state's frame (canonical drawings: one frame per set of facts), normalised over the state's
    # changes. Counts stay the lookup-table control's ingredient. Cached.
    gcache = Path(opt.get("graph_cache", "")) if opt.get("graph_cache") else None
    if gcache is not None and gcache.exists():
        Tval = torch.load(gcache, map_location=dev, weights_only=False).to(dev)
        say(f"change probabilities from the world model, from the cache {gcache}")
    else:
        rep_f = torch.tensor(rep_frames, dtype=torch.float32, device=dev)
        with torch.no_grad():
            H = torch.cat(
                [D.fm.context(rep_f[i : i + 4096, None])[:, 0] for i in range(0, K, 4096)]
            )
            lp = torch.cat(
                [
                    D.fm.log_prob_next(H[src[i : i + 16384]], rep_f[dst[i : i + 16384]])
                    for i in range(0, len(src), 16384)
                ]
            )
        mx = torch.full((K,), -float("inf"), device=dev).scatter_reduce(0, src, lp, "amax")
        w = torch.exp(lp - mx[src])
        Tval = w / torch.zeros(K, device=dev).index_add_(0, src, w)[src]
        del H, rep_f
        if gcache is not None:
            torch.save(Tval.cpu(), gcache)
        say("change probabilities from the world model (learned frame model)")
    say(
        f"  agreement with the counted probabilities: mean |diff| "
        f"{float((Tval - cnt / row[src]).abs().mean()):.4f}"
    )


def _graph_codes():
    V_ = views.round().long()
    code_ = (V_ * bits).sum(1)
    order_ = torch.argsort(code_)
    return V_, code_, order_, code_[order_]


def _lookup(sc_, order_, c):
    pos = torch.searchsorted(sc_, c).clamp(max=len(sc_) - 1)
    hit = sc_[pos] == c
    return torch.where(hit, order_[pos], torch.full_like(pos, -1))


def _model_probs(src_, dst_):
    """The frame model's change probabilities for any set of changes, normalised per state."""
    rep_f = torch.tensor(rep_frames, dtype=torch.float32, device=dev)
    with torch.no_grad():
        H = torch.cat([D.fm.context(rep_f[i : i + 4096, None])[:, 0] for i in range(0, K, 4096)])
        lp = torch.cat(
            [
                D.fm.log_prob_next(H[src_[i : i + 16384]], rep_f[dst_[i : i + 16384]])
                for i in range(0, len(src_), 16384)
            ]
        )
    del H, rep_f
    mx = torch.full((K,), -float("inf"), device=dev).scatter_reduce(0, src_, lp, "amax")
    w = torch.exp(lp - mx[src_])
    return w / torch.zeros(K, device=dev).index_add_(0, src_, w)[src_]


def kind_perms():
    """(kind=1) Relabellings that swap two things of the same STRUCTURAL kind (the same set of
    unit kinds, the same number of carrying partners and of appearance channels), read from the
    frame stream's units alone, with NO test of the dynamics: symmetries in the proposal are broken
    through the dynamics, which leaves kinds unchanged, so the method is the same whether a
    symmetry holds or not. Returns {(a, b): [(appearance map, unit permutation), ...]}."""
    units_ = D.units.units
    index = {u: j for j, u in enumerate(units_)}
    partners, kinds_, looks = {}, {}, {}
    for j, u in enumerate(units_):
        if u[0] == "with":
            partners.setdefault(u[1], set()).add(u[2])
            partners.setdefault(u[2], set()).add(u[1])
        if u[0] in ("at", "looks", "gone"):
            kinds_.setdefault(u[1], set()).add(u[0])
        if u[0] == "looks":
            looks.setdefault(u[1], []).append(j)
    things_ = sorted(kinds_)
    sig = {
        k: (tuple(sorted(kinds_[k])), len(partners.get(k, ())), len(looks.get(k, ())))
        for k in things_
    }
    out = {}
    for a_, b_ in itertools.combinations(things_, 2):
        if sig[a_] != sig[b_]:
            continue
        la, lb = looks.get(a_, []), looks.get(b_, [])
        for lmap in itertools.permutations(range(len(lb))):
            sw = {a_: b_, b_: a_}
            perm = list(range(U))
            for j, u in enumerate(units_):
                if u[0] == "looks" and u[1] in sw:
                    i_ = (la if u[1] == a_ else lb).index(j)
                    tgt = lb if u[1] == a_ else la
                    inv = list(lmap) if u[1] == a_ else [lmap.index(x) for x in range(len(lmap))]
                    perm[j] = tgt[inv[i_]]
                elif u[0] in ("at", "gone"):
                    perm[j] = index.get((u[0], sw.get(u[1], u[1]), *u[2:]), j)
                elif u[0] == "with":
                    x, y = sw.get(u[1], u[1]), sw.get(u[2], u[2])
                    perm[j] = index.get(("with", x, y), index.get(("with", y, x), j))
            out.setdefault((a_, b_), []).append((lmap, torch.tensor(perm, device=dev)))
    return out


if opt.get("graph_support") == "types":
    # The graph's possible changes from the WORLD MODEL, not the sample: every type of change
    # seen anywhere (its signature: which facts switch on and off) is possible in every state where
    # it applies (all its "off" facts on, all its "on" facts off), plus staying put; each scored by
    # the frame model and normalised per state; changes below graph_tau of their state's best are
    # pruned. The observed support had left 31% of change mass without its mirror image (agents),
    # so the prior treated interchangeable entities differently. No truth, no symmetry group.
    scache = Path(opt["support_cache"]) if "support_cache" in opt else None
    if scache is not None and scache.exists():
        _g = torch.load(scache, map_location=dev, weights_only=False)
        src, dst, Tval = _g["src"].to(dev), _g["dst"].to(dev), _g["Tval"].to(dev)
        say(f"world-model support from the cache {scache}: {len(src)} changes")
    else:
        V_, code_, order_, sc_ = _graph_codes()
        sig_ = torch.unique(V_[dst] - V_[src], dim=0)
        if opt.get("graph_kind") == "1":
            # KIND-CLOSED SUPPORT: a type of change one thing makes is a CANDIDATE for every thing
            # of
            # the same structural kind (kind_perms: from the units alone, no dynamics), under every
            # pairing of their appearance channels; the frame model still scores every candidate and
            # pruning (graph_tau) still drops the ones it finds unlikely, so a symmetry broken
            # through
            # the dynamics stays broken. Closes the gap where one agent's change was never sampled
            # in
            # some combination (pair 2: one agent's hunger could end from 13% fewer states).
            perms_k = [pm for v_ in kind_perms().values() for _, pm in v_]
            n0_ = len(sig_)
            for _ in range(4):
                imgs = [sig_]
                for pm in perms_k:
                    d2 = torch.zeros_like(sig_)
                    d2[:, pm] = sig_
                    imgs.append(d2)
                s_new = torch.unique(torch.cat(imgs), dim=0)
                if len(s_new) == len(sig_):
                    break
                sig_ = s_new
            say(
                f"kind-closed support: change types {n0_} -> {len(sig_)} under {len(perms_k)} "
                f"same-kind swaps"
            )
        new_ = [torch.stack([torch.arange(K, device=dev), torch.arange(K, device=dev)])]  # staying
        for d_ in sig_:
            on_, off_ = d_ > 0, d_ < 0
            if not (on_.any() or off_.any()):
                continue
            ok_ = (V_[:, off_] == 1).all(1) & (V_[:, on_] == 0).all(1)
            s_i = torch.nonzero(ok_).flatten()
            t_i = _lookup(sc_, order_, code_[s_i] + (d_ * bits).sum())
            keep_ = t_i >= 0
            new_.append(torch.stack([s_i[keep_], t_i[keep_]]))
        E_ = torch.cat(new_, 1)
        key_ = torch.unique(E_[0] * K + E_[1])
        src_c, dst_c = key_ // K, key_ % K
        p_c = _model_probs(src_c, dst_c)
        tau = float(opt.get("graph_tau", 1e-3))
        best_ = torch.zeros(K, device=dev).scatter_reduce(0, src_c, p_c, "amax")
        keep_ = p_c >= tau * best_[src_c]
        lost = float((p_c * (~keep_)).sum() / K)
        src, dst = src_c[keep_], dst_c[keep_]
        Tval = p_c[keep_] / torch.zeros(K, device=dev).index_add_(0, src, p_c[keep_])[src]
        say(
            f"world-model support: {len(src_c)} candidate changes from {len(sig_)} change types; "
            f"kept "
            f"{len(src)} (graph_tau {tau:g}; mean probability pruned per state {lost:.5f}); "
            f"observed had {len(cnt)}"
        )
        if scache is not None:
            torch.save({"src": src.cpu(), "dst": dst.cpu(), "Tval": Tval.cpu()}, scache)
    lonely = torch.zeros(K, dtype=torch.bool, device=dev)  # every state may now stay or change

if opt.get("graph_mirror") == "1":
    # (DIAGNOSIS: uses the known swaps) every change's mirror image under the agent swap and the
    # coin/bell swap added, each change's probability averaged with its mirror's, renormalised
    V_, code_, order_, sc_ = _graph_codes()
    units_ = D.units.units
    index_ = {u: j for j, u in enumerate(units_)}
    looks_ = {}
    for j, u in enumerate(units_):
        if u[0] == "looks":
            looks_.setdefault(u[1], []).append(j)

    def _perm(a_, b_):
        sw = {a_: b_, b_: a_}
        la, lb = looks_.get(a_, []), looks_.get(b_, [])
        if (
            opt.get("mirror_flip") == "1"
        ):  # (diagnosis) appearances paired crossed, not in channel order
            lb = lb[::-1]
        pm = list(range(U))
        for j, u in enumerate(units_):
            if u[0] == "looks" and u[1] in sw:
                i_ = (la if u[1] == a_ else lb).index(j)
                pm[j] = (lb if u[1] == a_ else la)[i_]
            elif u[0] in ("at", "gone"):
                pm[j] = index_.get((u[0], sw.get(u[1], u[1]), *u[2:]), j)
            elif u[0] == "with":
                x, y = sw.get(u[1], u[1]), sw.get(u[2], u[2])
                pm[j] = index_.get(("with", x, y), index_.get(("with", y, x), j))
        return torch.tensor(pm, device=dev)

    pairs_ = [
        tuple(int(x) for x in q_.split("-"))
        for q_ in opt.get("mirror_things", "1-2,3-4").split(",")
    ]
    srcs, dsts, ps = [src], [dst], [Tval]
    for a_, b_ in pairs_:
        pm = _perm(a_, b_)
        v2 = torch.zeros_like(V_)
        v2[:, pm] = V_
        mir = _lookup(sc_, order_, (v2 * bits).sum(1))
        ok_ = (mir[src] >= 0) & (mir[dst] >= 0)
        srcs.append(mir[src][ok_])
        dsts.append(mir[dst][ok_])
        ps.append(Tval[ok_])
    key_ = torch.cat(srcs) * K + torch.cat(dsts)
    uk, inv_k = torch.unique(key_, return_inverse=True)
    psum = torch.zeros(len(uk), device=dev).index_add_(0, inv_k, torch.cat(ps))
    src, dst = uk // K, uk % K
    Tval = psum / torch.zeros(K, device=dev).index_add_(0, src, psum)[src]
    lonely = torch.zeros(K, dtype=torch.bool, device=dev).index_fill_(
        0,
        torch.nonzero(
            torch.zeros(K, device=dev).index_add_(0, src, torch.ones(len(src), device=dev)) == 0
        ).flatten(),
        True,
    )
    say(f"(diagnosis) graph mirrored under the swaps {pairs_}: {len(src)} changes")

# --- the fit: word tables, focus shares; the summary model -------------------------------------
if tables_src == "cold":
    # COLD START: a fresh fit for this matching, the method's own initialisation (near-uniform
    # tables; each fact's own name and place words primed by own_prior), no summary model. The
    # actor-word share is set to 0 (renormalised): this engine has no actor term, and fitted
    # tables had learned it to 0 anyway (code review, finding 4).
    s_ = {}
    f = make_fit(D, m)
    lam_ = f.t.lam.clone()
    lam_[:, -1] = 0.0
    f.t.lam = lam_ / lam_.sum(1, keepdim=True)
    f.gauss = None
    say(f"cold start: fresh tables for the matching; mixture per position {f.t.lam[0].tolist()}")
    if float(opt.get("jitter", 0)) > 0:
        # SYMMETRY BREAKING: the cold tables are a symmetric point of the likelihood (facts the
        # start
        # can't tell apart get exactly equal word tables, and exact EM keeps them equal for ever: a
        # saddle). Multiplicative log-normal noise on the change and state counts breaks every such
        # tie; the seed picks a branch, and branches are compared by the method's own likelihood.
        g_ = torch.Generator(device="cpu").manual_seed(int(opt.get("seed", 0)))
        sg_ = float(opt["jitter"])
        for k_t in ("cc", "cs"):
            x_ = getattr(f.t, k_t)
            nz_ = torch.randn(x_.shape, generator=g_).to(x_.device, x_.dtype)
            setattr(f.t, k_t, x_ * torch.exp(sg_ * nz_))
        say(
            f"symmetry breaking: log-normal jitter {sg_} on the cold counts, seed "
            f"{opt.get('seed', 0)}"
        )
else:
    path, _, k_ = tables_src.partition("@")
    s_ = torch.load(path, map_location=dev, weights_only=False)
    s_ = s_[k_] if k_ else s_.get("state", s_)
    f = make_fit(D, m)
if tables_src == "cold":
    pass
elif "pc" in s_ and "t" not in s_:
    # a search finalist's file (tables as probabilities, no counts): fill the fit's tables, and give
    # each table pseudo-counts proportional to its probabilities (1000 per position) so that tying
    # and priors, which work on counts, start from the same tables
    for k_t in ("p0", "ps", "pc", "lam"):
        setattr(f.t, k_t, s_[k_t].to(dev))
    f.t.cs = (s_["ps"].to(dev) * 1000.0)[..., : f.t.cs.shape[-1]]
    f.t.cc = (s_["pc"].to(dev) * 1000.0)[..., : f.t.cc.shape[-1]]
    gz_ = s_["gauss"]
    if isinstance(gz_, tuple):  # (Wb, A, pairs) as saved by the search
        gz_ = Gauss(*(x.to(dev) if torch.is_tensor(x) else x for x in gz_))
    f.gauss, f.sig = gz_, s_["sig"].to(dev) if torch.is_tensor(s_["sig"]) else s_["sig"]
    say("tables from a search finalist (pseudo-counts from its probabilities)")
else:
    VB_load = s_.pop("VB", None) if isinstance(s_, dict) else None
    f.__dict__.update(s_)
if "relabel_from" in opt:
    # RELABEL (fit once, test many matchings): the fit was made under the matching relabel_from; its
    # predicate words (verbs, suffixes) don't depend on the matching, only its name and place words
    # do.
    # So its word counts (and background) are permuted from that matching's name/place words to this
    # matching's, and the tying reset; the summary model (frame side) is unchanged.
    th0_, pl0_ = opt["relabel_from"].split(";")
    src_w = [int(x) for x in th0_.split(",")] + [int(x) for x in pl0_.split(",")]
    tgt_w = list(m.things) + list(m.places)
    perm_w = torch.arange(D.V, device=dev)
    for a_w, b_w in zip(src_w, tgt_w, strict=True):
        perm_w[b_w] = a_w  # new[..., b] = old[..., a]
    f.t.cs = f.t.cs[..., perm_w]
    f.t.cc = f.t.cc[..., perm_w]
    f.t.p0 = f.t.p0[..., perm_w]
    f.tying_ = D.tying(m)
    if opt.get("reset") == "1":
        # DIFFERENTIAL REFIT: a fit is wrong only where its matching is: the facts whose names
        # differ
        # between the two matchings (their things, and location facts at places whose names differ)
        # are
        # reset - word tables to this matching's fresh starting counts, summary effects removed -
        # and
        # everything shared is kept; the refit rounds then re-learn only what changed
        ch_things = {
            i
            for i, (a_w, b_w) in enumerate(
                zip([int(x) for x in th0_.split(",")], m.things, strict=True)
            )
            if a_w != b_w
        }
        ch_places = {
            i
            for i, (a_w, b_w) in enumerate(
                zip([int(x) for x in pl0_.split(",")], m.places, strict=True)
            )
            if a_w != b_w
        }
        ch_things |= {
            int(x) for x in opt.get("reset_things", "").split(",") if x
        }  # (forced, for fair controls)
        ch_places |= {int(x) for x in opt.get("reset_places", "").split(",") if x}
        units_r = D.units.units
        thing_ids = sorted({u[1] for u in units_r if u[0] in ("at", "looks", "gone")})
        ch_ids = {thing_ids[i] for i in ch_things if i < len(thing_ids)}
        reset_u = [
            j
            for j, u in enumerate(units_r)
            if (u[0] in ("at", "looks", "gone") and u[1] in ch_ids)
            or (u[0] == "with" and (u[1] in ch_ids or u[2] in ch_ids))
            or (u[0] == "at" and len(u) > 2 and u[2] in ch_places)
        ]
        f0_ = make_fit(D, m)
        ru = torch.tensor(reset_u, dtype=torch.long, device=dev)
        if len(ru):
            f.t.cs[:, ru] = f0_.t.cs[:, ru]
            f.t.cc[:, ru] = f0_.t.cc[:, ru]
            f.t.cc[:, U + ru] = f0_.t.cc[:, U + ru]
            if f.gauss is not None:
                # the reset facts' summary effects removed: their own rows AND every pairs row that
                # involves them (before, pairs rows kept stale cross-effects); the bias absorbs the
                # removed rows' mean contribution over the graph's states, as the cavity step does
                Wr = f.gauss.Wb.clone()
                rows_r = torch.zeros(Wr.shape[0], dtype=torch.bool, device=dev)
                rows_r[ru] = True
                if f.gauss.pairs is not None:
                    in_r = torch.zeros(U, dtype=torch.bool, device=dev)
                    in_r[ru] = True
                    pr_ = f.gauss.pairs
                    rows_r[U : U + pr_.shape[1]] = in_r[pr_[0]] | in_r[pr_[1]]
                mphi_r = Gauss.features(views, f.gauss.pairs).mean(0)
                Wr[-1] += mphi_r[rows_r] @ Wr[rows_r]
                Wr[rows_r] = 0.0
                f.gauss = Gauss(Wr, f.gauss.A, f.gauss.pairs)
            if globals().get("VB_load") is not None:
                # (event summary) the reset facts' event effects, switching on and off, start fresh
                # too: learned under the old names, kept they would favour them
                VB_load = VB_load.clone()
                VB_load[ru] = 0.0
                VB_load[U + ru] = 0.0
        del f0_
        say(
            f"differential refit: reset {len(reset_u)} facts (things {sorted(ch_things)}, places "
            f"{sorted(ch_places)})"
        )
    f.project()
    say(f"tables relabelled from matching {opt['relabel_from']} to {sys.argv[4]}")
if "flip" in opt:
    # (diagnosis) swap the word tables of two units (e.g. a thing's two appearances): their
    # state, on and off features' counts, then re-tie
    i_, j_ = (int(x) for x in opt["flip"].split(","))
    for _off in (0,):
        f.t.cs[:, [i_, j_]] = f.t.cs[:, [j_, i_]]
    for base in (0, U):  # the change counts: on (0..U-1) and off (U..2U-1) within cc
        f.t.cc[:, [base + i_, base + j_]] = f.t.cc[:, [base + j_, base + i_]]
    f.project()
    say(f"word tables of units {i_} and {j_} swapped")


def thing_symmetries(min_ratio: float = 0.95):
    """Relabellings of things (places fixed) that map the frame stream's graph of state changes
    onto itself: candidates swap two things of one kind (same set of unit kinds, same number of
    carrying partners), with each appearance channel of one matched to one of the other's;
    kept if the agreement of the change counts, one half of the episodes against the other half
    relabelled, is at least ``min_ratio`` of the two halves' agreement with no relabelling (the
    best an exact symmetry can show, given the sampling noise). From the frame stream alone.
    Returns unit permutations (LongTensor U)."""
    units_ = D.units.units
    index = {u: j for j, u in enumerate(units_)}
    partners: dict[int, set] = {}
    kinds_: dict[int, set] = {}
    looks: dict[int, list] = {}
    for j, u in enumerate(units_):
        if u[0] == "with":
            partners.setdefault(u[1], set()).add(u[2])
            partners.setdefault(u[2], set()).add(u[1])
        if u[0] in ("at", "looks", "gone"):
            kinds_.setdefault(u[1], set()).add(u[0])
        if u[0] == "looks":
            looks.setdefault(u[1], []).append(j)
    things_ = sorted(kinds_)
    sig = {
        k: (tuple(sorted(kinds_[k])), len(partners.get(k, ())), len(looks.get(k, ())))
        for k in things_
    }
    keys = (src * K + dst).sort()
    # each change's count in each half of the frame stream's episodes (split by episode parity)
    pair_key = a[ok] * K + b[ok]
    half = (ep[:-1][ok] % 2) == 0
    eid = keys.indices[torch.searchsorted(keys.values, pair_key)]
    c1 = torch.zeros(len(src), device=dev).index_add_(
        0, eid[half], torch.ones(int(half.sum()), device=dev)
    )
    c2 = torch.zeros(len(src), device=dev).index_add_(
        0, eid[~half], torch.ones(int((~half).sum()), device=dev)
    )

    def agreement(c2_mapped):
        return float(torch.minimum(c1, c2_mapped).sum() / (0.5 * (c1.sum() + c2.sum())))

    base = agreement(c2)
    say(f"symmetry test: the two halves agree {base:.3f} with no relabelling")
    out = []
    for a_, b_ in itertools.combinations(things_, 2):
        if sig[a_] != sig[b_]:
            continue
        la, lb = looks.get(a_, []), looks.get(b_, [])
        for lmap in itertools.permutations(range(len(lb))):
            sw = {a_: b_, b_: a_}
            perm = list(range(U))
            for j, u in enumerate(units_):
                if u[0] == "looks" and u[1] in sw:
                    i = (la if u[1] == a_ else lb).index(j)
                    tgt = lb if u[1] == a_ else la
                    inv = list(lmap) if u[1] == a_ else [lmap.index(x) for x in range(len(lmap))]
                    perm[j] = tgt[inv[i]]
                elif u[0] in ("at", "gone"):
                    perm[j] = index.get((u[0], sw.get(u[1], u[1]), *u[2:]), j)
                elif u[0] == "with":
                    x, y = sw.get(u[1], u[1]), sw.get(u[2], u[2])
                    perm[j] = index.get(("with", x, y), index.get(("with", y, x), j))
            perm_t = torch.tensor(perm, device=dev)
            v2 = torch.zeros_like(views)
            v2[:, perm_t] = views  # unit j's value moves to unit perm[j]
            code2 = (v2.round().long() * bits).sum(1)
            pos = torch.searchsorted(uniq, code2).clamp(max=K - 1)
            mapped = torch.where(uniq[pos] == code2, pos, torch.full_like(pos, -1))
            ms, md = mapped[src], mapped[dst]
            okm = (ms >= 0) & (md >= 0)
            kk = ms * K + md
            p2 = torch.searchsorted(keys.values, kk).clamp(max=len(kk) - 1)
            hit = okm & (keys.values[p2] == kk)
            c2m = torch.zeros_like(c2)
            c2m[hit] = c2[keys.indices[p2[hit]]]  # the second half's count of each change's image
            r_ = agreement(c2m) / base
            say(
                f"symmetry candidate: things {a_}<->{b_}, appearance map {lmap}: agreement "
                f"{r_:.3f} of the no-relabelling level"
            )
            if opt.get("sym_test") == "boot":
                ok_ = calibrated_symmetry(eid, hit, keys.indices[p2[hit]], a_, b_, lmap)
            else:
                ok_ = r_ >= min_ratio
            if ok_:
                out.append(perm_t)
    return out


def calibrated_symmetry(eid, hit, img, a_, b_, lmap, R: int = 32, z: float = 2.0):
    """(sym_test=boot) A relabelling is accepted as a symmetry only if it is indistinguishable
    from none at the frame stream's own sampling noise. Over R random splits of the episodes
    into halves, the agreement of one half with the other relabelled is compared with the
    halves' agreement unrelabelled; it is accepted if the mean paired shortfall is within z
    standard errors of zero, where the standard error comes from the spread of the unrelabelled
    agreement across splits (an exact symmetry leaves the two equal in distribution). Fixed
    before any alignment is seen, from the frame stream alone; the shortfall is reported for
    every candidate, so near-symmetries are graded too (a detectability report for H3).
    Returns True if accepted."""
    epi = ep[:-1][ok]
    n_ep = int(ep.max()) + 1
    g = torch.Generator(device="cpu").manual_seed(1234)
    base_r, short = [], []
    for _ in range(R):
        bit = torch.randint(0, 2, (n_ep,), generator=g).to(dev)
        half = bit[epi] == 0
        c1 = torch.zeros(len(src), device=dev).index_add_(
            0, eid[half], torch.ones(int(half.sum()), device=dev)
        )
        c2 = torch.zeros(len(src), device=dev).index_add_(
            0, eid[~half], torch.ones(int((~half).sum()), device=dev)
        )
        c2m = torch.zeros_like(c2)
        c2m[hit] = c2[img]
        norm = 0.5 * (c1.sum() + c2.sum())
        b0 = float(torch.minimum(c1, c2).sum() / norm)
        b1 = float(torch.minimum(c1, c2m).sum() / norm)
        base_r.append(b0)
        short.append((b0 - b1) / b0)
    base_t = torch.tensor(base_r, dtype=torch.float64)
    short_t = torch.tensor(short, dtype=torch.float64)
    noise = float(base_t.std() / base_t.mean())  # relative split-to-split noise of agreement
    mean_short = float(short_t.mean())
    accept = mean_short <= z * noise
    say(
        f"SYMMETRY-BOOT things {a_}<->{b_} map {lmap}: mean shortfall {mean_short:.4f}, "
        f"noise {noise:.4f}, shortfall/noise {mean_short / max(noise, 1e-12):.2f} -> "
        f"{'accept' if accept else 'reject'}"
    )
    return accept


def orbit_tie(perms):
    """Merge the word-table kinds of facts that are images of each other under the symmetries
    (state, on and off features of each unit; role classes, such as "this thing's name", keep
    each fact's own words), so their counts pool when the tables are projected."""
    g_, K_, size_, G_, n_cls_ = f.tying_
    Fn = 3 * U + 1
    before = len(torch.unique(g_[:Fn]))
    # union-find over kind ids: each feature's kind joins its image's, every entry sharing an id
    # follows, and each group keeps its smallest id (as the earlier loop meant to; that loop read
    # ids before relabelling and could skip a join when kinds were already grouped)
    ids = g_.tolist()
    parent = {x: x for x in set(ids)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for perm in perms:
        for typ in range(3):
            for a_, b_ in zip(range(U), perm.tolist(), strict=True):
                ra, rb = find(ids[a_ + typ * U]), find(ids[b_ + typ * U])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    g_ = torch.tensor([find(x) for x in ids], device=g_.device, dtype=g_.dtype)
    f.tying_ = (g_, K_, size_, G_, n_cls_)
    f.project()
    say(f"orbit tying: {len(torch.unique(g_[:Fn]))} table kinds (was {before})")


def shared_background():
    """(bg_shared=1) One background distribution for every sentence position (the counts
    pooled over positions): the background models words that carry no fact (suffixes, function
    words), not any one slot, so it can't specialise in the verb position and absorb the verbs
    (with names/places barred it had given "hungry" 0.52 of the verb slot's background)."""
    if opt.get("bg_shared") != "1":
        return
    p0 = f.t.p0.mean(0, keepdim=True).expand_as(f.t.p0).clone()
    f.t.p0 = p0 / p0.sum(-1, keepdim=True).clamp(min=1e-30)


def content_background():
    """(bg_content=0) Names and place words are never background: under a reading they name
    things and places, so a sentence that uses one is about something and the word must come
    from a fact's table (or the actor term). Their background probability is set to zero and the
    background renormalised, at every position."""
    if opt.get("bg_content") != "0":
        return
    named = [w for w in list(m.things) + list(m.places) if 0 <= w < D.V]
    p0 = f.t.p0.clone()
    p0[:, named] = 0.0
    f.t.p0 = p0 / p0.sum(-1, keepdim=True).clamp(min=1e-30)


def add_rate_prior():
    """(rate_prior=X) A Dirichlet prior on the word tables, added at every M-step: X
    pseudo-counts linking each word that is neither a name nor a place to the kinds of change
    (appearances, disappearances) that happen about as often in the frame stream as the word is
    said in the language (``GridDecipherer.rate_matches``, entry 93), spread over sentence
    positions as the word is (``position_share``). Matching-free; uses no truth."""
    x = float(opt.get("rate_prior", 0))
    rel = float(opt.get("rate_prior_rel", 0))  # relative: a fraction of the fact's own counts
    if not (x or rel):
        return
    other = [w for w in range(D.V) if int(f.tying_[1][0, w]) >= 4]
    share = torch.tensor(D.position_share(), dtype=torch.float32, device=dev)  # J x V
    for feat, w in D.rate_matches(other):
        tab = f.t.cs if feat < U else f.t.cc
        r_ = feat if feat < U else feat - U
        total = tab[:, r_, :].sum(-1).clamp(min=1.0)  # per position: everything this fact has
        tab[:, r_, w] += (x + rel * total) * share[:, w]
    f.project()


DIR = None


def direction_prior(log=False):
    """(direction=1) DIRECTION ANCHORING. From cold tables the words can't tell a reversible fact's
    switching ON from its switching OFF (the hunger verb sat equally on both, 0.40 / 0.395), so
    hunger read
    at base. Irreversible facts (whose changes all go one way, from the world graph alone: bread
    gone,
    vase broken) have no such ambiguity, and their tables learn their words cleanly. Each reversible
    fact's transition is seeded with the words of the irreversible facts it CHANGES WITH (the world
    model's co-change probability), only in that direction: hunger OFF gets the eating words,
    hunger ON
    doesn't. Pseudo-counts at every M-step, scaled to the fact's evidence (dir_beta). No truth, no
    symmetry."""
    global DIR
    if opt.get("direction") != "1":
        return
    if DIR is None:
        dl = views[dst] - views[src]
        on_m = (Tval[:, None] * (dl > 0).float()).sum(0)
        off_m = (Tval[:, None] * (dl < 0).float()).sum(0)
        irr_on = (on_m > 0) & (off_m < 1e-3 * on_m)  # units that only ever switch ON
        irr_off = (off_m > 0) & (on_m < 1e-3 * off_m)  # ... only ever switch OFF
        ind = torch.cat([(dl > 0).float(), (dl < 0).float()], 1)  # changes x 2U transitions
        wsum = (Tval[:, None] * ind).sum(0)
        co = (ind * Tval[:, None]).T @ ind / wsum[:, None].clamp(min=1e-30)  # [g, f]: P(f | g)
        anchors = torch.cat(
            [irr_on, irr_off]
        )  # transitions that are the only direction of their unit
        rev = ~torch.cat([irr_on | irr_off, irr_on | irr_off])  # transitions of reversible units
        DIR = {"co": co, "anchors": anchors, "rev": rev & (wsum > 1e-9)}
        if log:
            units_ = D.units.units
            say(
                f"direction anchoring: {int(irr_on.sum() + irr_off.sum())} irreversible facts: "
                + ", ".join(
                    "/".join(map(str, units_[u]))
                    for u in torch.nonzero(irr_on | irr_off).flatten().tolist()
                )
            )
    co, anchors, rev = DIR["co"], DIR["anchors"], DIR["rev"]
    beta = float(opt.get("dir_beta", 1.0))
    J_ = f.t.pc.shape[0]
    a_idx = torch.nonzero(anchors).flatten()
    if len(a_idx) == 0:
        return
    seeded = []
    for fi in torch.nonzero(rev).flatten().tolist():
        wts = co[a_idx, fi]  # P(this transition | each anchor)
        if float(wts.max()) < 0.05:
            continue
        mix = (wts[None, :, None] * f.t.pc[:, a_idx, :]).sum(
            1
        )  # J x V: the anchors' words, weighted
        mix = mix / mix.sum(-1, keepdim=True).clamp(min=1e-30)
        strength = float(wts.max())
        scale = beta * strength * float(f.t.cc[:, fi].sum()) / J_
        f.t.cc[:, fi] += scale * mix[:, : f.t.cc.shape[-1]]
        seeded.append((fi, strength))
    f.project()
    if log:
        units_ = D.units.units
        say(
            f"direction anchoring: {len(seeded)} reversible transitions seeded: "
            + ", ".join(
                f"{'+' if fi < U else '-'}{'/'.join(map(str, units_[fi % U]))} ({st:.2f})"
                for fi, st in seeded[:12]
            )
        )


INV = None


def inverse_prior(log=False):
    """(inverse=CANCEL.pt) Interventional inverse completion: for each fact transition switching
    a unit on whose sentence the tables give confidently (specificity P(fact | sentence) > 0.5),
    the sentences that undo that sentence's effect in the trained language model (the measured
    cancellation matrix, cancel_matrix.py; soft weights, the onset's own repeats left out) are the
    language's ways of ENDING the fact. Their words are added as pseudo-counts to the unit's
    switching-off transition and to the transitions the world model says always accompany it
    (co-change probability > 0.5), at every M-step, scaled to the fact's own evidence (inv_beta).
    Causal attribution by intervention instead of co-occurrence; no truth, no symmetry."""
    global INV
    if "inverse" not in opt:
        return
    if INV is None:
        c_ = torch.load(opt["inverse"], weights_only=False)
        INV = {"cands": c_["cands"], "words": c_["words"], "R": c_["R"].to(dev)}
        # the world model's co-change structure: P(transition g | transition f) over changes
        dl = views[dst] - views[src]
        ind = torch.cat([(dl > 0).float(), (dl < 0).float()], 1)  # changes x 2U (on u, off u)
        wsum = (Tval[:, None] * ind).sum(0)
        INV["co"] = (ind * Tval[:, None]).T @ ind / wsum[:, None].clamp(min=1e-30)  # [f, g]
        INV["occ"] = wsum > 1e-9
    cands, R = INV["cands"], INV["R"]
    N = len(cands)
    J_ = f.t.pc.shape[0]
    beta = float(opt.get("inv_beta", 1.0))
    tau = float(opt.get("inv_tau", 0.05))
    # specificity of each candidate sentence for each change transition
    lift = torch.zeros(N, 2 * U, device=dev)
    for i, sent in enumerate(cands):
        for j, w in enumerate(list(sent)[:J_]):
            l0, l1 = float(f.t.lam[j, 0]), float(f.t.lam[j, 1])
            lift[i] += torch.log(l0 * f.t.p0[j][w] + l1 * f.t.pc[j][: 2 * U, w] + 1e-12)
    lift = torch.where(INV["occ"][None], lift, torch.full_like(lift, -1e9))
    post = torch.softmax(lift, 1)  # P(transition | sentence), flat prior over occurring ones
    best_fact = post.argmax(1)
    added = []
    co = INV["co"]
    for u in range(U):
        # the onset's bundle: transitions that always change together with u switching on (both
        # ways, under the world model), e.g. hungry on with normal off: a sentence reporting the
        # change can't prefer one of them, so confidence is judged over the bundle
        bundle = torch.nonzero((co[u] > 0.5) & (co[:, u] > 0.5)).flatten()
        bundle = torch.unique(torch.cat([bundle, torch.tensor([u], device=dev)]))
        inb = torch.zeros(2 * U, dtype=torch.bool, device=dev)
        inb[bundle] = True
        col = post[:, bundle].sum(1)
        s_on = int(col.argmax())
        if float(col[s_on]) < 0.5 or not bool(inb[best_fact[s_on]]):
            continue
        r = R[s_on].clone()
        r[inb[best_fact]] = float("inf")  # the onset and its own repeats don't end it
        w = torch.softmax((1 - r).clamp(min=0, max=1) / tau, 0)
        # (inv_strength=1) a soft check that these are real inverses: weight by how completely the
        # best canceller undoes the onset (share left 0 -> 1, 0.5 or more -> 0); "waited", whose
        # best
        # canceller leaves 0.35-0.52, contributes little or nothing; eating after hunger (0.06-0.15)
        # a lot
        strength = 1.0
        if opt.get("inv_strength") == "1":
            strength = float((1 - 2 * r.min()).clamp(min=0, max=1))
        targets = [U + u] + [
            int(g_) for g_ in torch.nonzero(INV["co"][U + u] > 0.5).flatten() if int(g_) != U + u
        ]
        for tgt in targets:
            scale = beta * strength * float(f.t.cc[:, tgt].sum()) / J_
            for ci in torch.nonzero(w > 0.01).flatten().tolist():
                for j, wd in enumerate(list(cands[ci])[:J_]):
                    f.t.cc[j, tgt, wd] += scale * float(w[ci])
        if log:
            top = torch.argsort(-w)[:2].tolist()
            added.append(
                f"{'/'.join(map(str, D.units.units[u]))}: onset '{INV['words'][s_on]}' "
                f"(P {float(col[s_on]):.2f}) ends by "
                + ", ".join(f"'{INV['words'][k]}' {float(w[k]):.2f}" for k in top)
                + f" -> {len(targets)} transitions, strength {strength:.2f}"
            )
    f.project()
    if log:
        for a_ in added:
            say(f"inverse: {a_}")
        say(f"inverse completion: {len(added) if added else 'n/a'} facts")


if "swap_from" in opt:
    # (diagnosis) replace parts of the fit's word model with another state's (e.g. the
    # true-frame tables): lam (mixture weights), or the counts of the listed units' state, on
    # and off features (units=all for every unit), then re-tie
    p_, _, k2 = opt["swap_from"].partition("@")
    s2 = torch.load(p_, map_location=dev, weights_only=False)
    s2 = s2[k2] if k2 else s2.get("state", s2)
    what = opt.get("swap", "")
    if "lam" in what.split("+"):
        f.t.lam = s2["t"].lam.clone()
        say("swapped in: mixture weights")
    us = opt.get("swap_units", "")
    if us:
        ul = list(range(U)) if us == "all" else [int(x) for x in us.split(",")]
        for u_ in ul:
            f.t.cs[:, u_] = s2["t"].cs[:, u_]
            f.t.cc[:, u_] = s2["t"].cc[:, u_]
            f.t.cc[:, U + u_] = s2["t"].cc[:, U + u_]
        say(f"swapped in: word counts of units {us}")
    f.project()
shared_background()
content_background()
if "export_graph" in opt:  # the world side of interventional decipherment, for offline use
    torch.save(
        {
            "views": views.cpu(),
            "src": src.cpu(),
            "dst": dst.cpu(),
            "units": D.units.units,
            "Tval": Tval.cpu(),
        },  # change probabilities (graph=model: the frame model's)
        opt["export_graph"],
    )
    say(f"graph exported: {K} states, {len(src)} changes")
    raise SystemExit(0)
if opt.get("sym_only") == "1":
    thing_symmetries()
    raise SystemExit(0)
if opt.get("orbit") == "1":
    g_before = len(torch.unique(f.tying_[0]))
    perms_ = thing_symmetries()
    ORBIT_PERMS = perms_
    orbit_tie(perms_)
    say(
        f"orbit tying with {len(perms_)} symmetries; kinds {g_before} -> "
        f"{len(torch.unique(f.tying_[0]))}"
    )
if opt.get("rate_prior") or opt.get("rate_prior_rel"):
    pairs_ = D.rate_matches([w for w in range(D.V) if int(f.tying_[1][0, w]) >= 4])
    say(
        f"rate prior {opt.get('rate_prior', 0)} + relative {opt.get('rate_prior_rel', 0)}: "
        f"(feature, word) pairs {pairs_}"
    )
    add_rate_prior()
s0, s1 = (f.sig / f.sig.sum()).tolist()
g = f.gauss
if summary_kind == "truthpairs":
    # (diagnosis) a pairs summary model fitted by regression to the fit episodes' true views
    raw_units = find_units(load_obs(raw / "data"))
    rng = np.random.default_rng(0)
    Xs, Ys = [], []
    for bt in fitb:
        Tm, Be = bt.real.shape
        for e in range(Be):
            n = int(bt.real[:, e].sum())
            truth = lang_truth(data, bt.ends[e][:n])
            pen = EpisodeRenderer(world, key, rng)
            fr = [pen.start(state_from_array(world, truth[0]))]
            fr += [pen.step(state_from_array(world, truth[t])) for t in range(1, n)]
            fr = canonical_frames(np.stack(fr), raw_units)
            Xs.append(D.view(torch.tensor(fr, dtype=torch.float32, device=dev)))
            Ys.append(bt.z[:n, e])
    g = Gauss.fit(torch.cat(Xs), torch.cat(Ys), pairs=torch.triu_indices(U, U, 1, device=dev))
    say("summary model: pairs, fitted to the true views (diagnosis)")
elif summary_kind == "none":
    g = None


def apply_interv(g_, log=True):
    """(interv=path:unit_before:unit_after;...) Interventional summary effects: a fact change's
    effect on the summary measured by inserting its sentence into the trained language model
    (interventional_probe.py), imposed on the summary model in place of the regression's (at the
    start and, as an anchor, after every EM update of the summary model)."""
    if "interv" not in opt or g_ is None:
        return g_
    Wb = g_.Wb.clone()
    for item in opt["interv"].split(";"):
        p_, ua, ub = item.rsplit(":", 2)
        (eff_,) = torch.load(p_, weights_only=False).values()
        e_std = (eff_["raw"] / eff_["sd"]).to(dev, Wb.dtype)
        old = Wb[int(ub)] - Wb[int(ua)]
        Wb[int(ub)] = Wb[int(ua)] + e_std
        if log:
            say(
                f"interventional effect for units {ua}->{ub}: |regression's| "
                f"{float(old.norm()):.3f}, "
                f"|measured| {float(e_std.norm()):.3f}, cos "
                f"{float(torch.cosine_similarity(e_std, old, 0)):+.3f}"
            )
    return Gauss(Wb, g_.A, g_.pairs)


g = apply_interv(g)
MA = None
mq = None
if g is not None:
    MA = Gauss.features(views, g.pairs) @ g.Wb @ g.A
    mq = 0.5 * (MA * MA).sum(1)

# per-state and per-change focus over features (as SentenceFit._focus with these views)
fs = views / views.sum(1, keepdim=True).clamp(min=1)
pi_st = torch.cat([fs, torch.zeros(K, 2 * U + 1, device=dev)], 1)  # K x F
on = (views[dst] - views[src]).clamp(min=0)
off = (views[src] - views[dst]).clamp(min=0)
none = ((on.sum(1) + off.sum(1)) == 0).float()[:, None]
dc = torch.cat([on, off, none], 1)
dc = dc / dc.sum(1, keepdim=True)
# sparse focus: on with fast_focus=1, and by default with the world-model support (twice the
# changes:
# its dense focus matrices alone took ~1.2 GB and the run spilled into system memory, 7.7 GB + 2.9
# GB)
FAST = opt.get("fast_focus") == "1" or (
    opt.get("graph_support") == "types" and opt.get("fast_focus") != "0"
)
# the change part as one product with the dense change-fact matrix: 17% faster than the sparse loop
# on the
# world-model graph (16.4 s against 19.7 s a batch), equal to rounding (3e-7); default with
# graph_support=types
FOCUS2 = opt.get("fast_focus") == "2" or (
    opt.get("graph_support") == "types" and opt.get("fast_focus") not in ("0", "1")
)
FAST = FAST or FOCUS2
if FAST:
    # Sparse focus (same arithmetic, another order): a change's word evidence is its state part,
    # computed once per STATE and looked up by destination, plus a sparse sum over the few facts the
    # change flips, instead of a dense (changes x features) matrix read at every sentence step
    # (about
    # 370 MB on the main pair, three times that with the world-model support).
    _m = int((dc > 0).sum(1).max())
    DC_W, DC_IDX = torch.topk(dc, _m, dim=1)
    say(f"sparse focus: at most {_m} changed facts per change")
    pi_mv = torch.cat([s0 * fs[dst], s1 * dc], 1) if opt.get("fast_check") == "1" else None
    if not opt.get("event") == "1" and not FOCUS2:
        del dc
        dc = None
else:
    pi_mv = torch.cat([s0 * fs[dst], s1 * dc], 1)  # changes x F
# --- event-level decipherment (event=1): a sentence that reports a change is generated from its
# EVENT's word table (the whole bundle of facts the change flips), not from one chosen fact's, so
# co-changing facts can't take each other's words (explaining away: the bread taking "eats" from
# the end of hunger). Event types are the changes' fact signatures, from the frame stream alone.
# Scaling: an event's table starts from and is pulled towards the mixture of its facts' tables
# (backoff, ev_alpha pseudo-sentences), so a rare event borrows from its facts.
EVENT = opt.get("event") == "1"
EV_FULL = opt.get("ev_mode") == "full"  # default: events replace only the change part of the focus
if EVENT:
    _delta = (views[dst] - views[src]).round().to(torch.int8)
    _sig, ev_id = torch.unique(_delta, dim=0, return_inverse=True)
    M_EV = len(_sig)
    del _delta
    say(f"event-level decipherment: {M_EV} event types over {len(src)} changes")
# (event_summary=1) each change's facts switching on and off, for the summary's event effects
EVSUM = opt.get("event_summary") == "1"
DCF = None
# (event_summary) each change's switching facts as a short list (index 2U: none), not a dense matrix
EVF = None
if EVSUM:
    _dcf = torch.cat([on, off], 1) > 0
    _nf = max(int(_dcf.sum(1).max()), 1)
    _ord = torch.argsort((~_dcf).to(torch.int8), dim=1, stable=True)[:, :_nf]
    EVF = torch.where(_dcf.gather(1, _ord), _ord, torch.full_like(_ord, 2 * U))
    del _dcf, _ord
VB = globals().get(
    "VB_load"
)  # event effects (2U x summary size), from a loaded state or None until learned
EVACC = None  # (event_summary) sums for the event effects' M-step
del on, off, none


def rebuild_focus():
    """The changes' focus after the fit's focus shares (sig) changed."""
    global pi_mv, s0, s1
    s0, s1 = (f.sig / f.sig.sum()).tolist()
    if not FAST:
        pi_mv = torch.cat([s0 * fs[dst], s1 * dc], 1)


say(f"focus shares {s0:.3f} / {s1:.3f}; summary {summary_kind}, kappa {kappa}")


PART_MASK = None


def build_participant_mask():
    """(participants=1) NAMES CONSTRAIN MEANING: a sentence can be about a fact only if the fact
    involves at least one of the things or places the sentence names (under this matching);
    sentences
    naming nothing, and "nothing changed", are unconstrained. Returns a function: tokens (n x J) ->
    (n x F) weights, 1 where allowed and a small floor (participants_eps) where not."""
    units_ = D.units.units
    n_th, n_pl = len(m.things), len(m.places)
    Fn = 3 * U + 1
    A_t = torch.zeros(Fn, n_th, device=dev)
    A_p = torch.zeros(Fn, n_pl, device=dev)
    for j, u in enumerate(units_):
        th = []
        pl = []
        if u[0] in ("at", "looks", "gone"):
            th.append(u[1])
        if u[0] == "at" and len(u) > 2:
            pl.append(u[2])
        if u[0] == "with":
            th += [u[1], u[2]]
        for k in (j, U + j, 2 * U + j):
            for x in th:
                if 0 <= x < n_th:
                    A_t[k, x] = 1
            for x in pl:
                if 0 <= x < n_pl:
                    A_p[k, x] = 1
    word_th = torch.full((D.V + 1,), -1, dtype=torch.long, device=dev)
    word_pl = torch.full((D.V + 1,), -1, dtype=torch.long, device=dev)
    for i, w in enumerate(m.things):
        word_th[w] = i
    for i, w in enumerate(m.places):
        word_pl[w] = i
    eps = float(opt.get("participants_eps", 1e-3))

    def fn(tok):
        tc = tok.clamp(max=D.V)
        it, ip = word_th[tc], word_pl[tc]  # n x J
        S_t = torch.zeros(len(tok), n_th + 1, device=dev).scatter_(1, (it + 1).clamp(min=0), 1.0)[
            :, 1:
        ]
        S_p = torch.zeros(len(tok), n_pl + 1, device=dev).scatter_(1, (ip + 1).clamp(min=0), 1.0)[
            :, 1:
        ]
        named = (S_t.sum(1) + S_p.sum(1)) > 0
        ov = (S_t @ A_t.T + S_p @ A_p.T) > 0  # n x F
        w_ = torch.where(ov | ~named[:, None], 1.0, eps)
        w_[:, Fn - 1] = 1.0  # "nothing changed": the action itself, always allowed
        return w_

    return fn


@torch.no_grad()
def word_vectors(tok):
    """Per sentence: the word probability given each focus feature, staying and changing."""
    if PART_MASK is not None:
        mk = PART_MASK(tok)
        Pst_, Pmv_ = word_vectors_raw(tok)
        return Pst_ * mk, Pmv_ * mk
    return word_vectors_raw(tok)


@torch.no_grad()
def word_vectors_raw(tok):
    n = tok.shape[0]
    actw = torch.full((n,), D.V, dtype=torch.long, device=dev)
    out = []
    for moved in (False, True):
        mv = torch.full((n,), moved, dtype=torch.bool, device=dev)
        a_, b_, c_, scale, ok_ = f._per_feature(tok, actw, mv)
        P = (a_[:, None] + b_ + c_[:, None]) * scale[:, None]  # n x F x J
        P = torch.where(ok_[:, None], P, torch.ones_like(P))
        out.append(P.prod(-1))
    return out  # (stay n x F, change n x F)


@torch.no_grad()
def decode_batch(bt, stats=None):
    Tm, Be = bt.real.shape
    preds = [[] for _ in range(Be)]
    for e0 in range(0, Be, chunk):
        sl = slice(e0, min(Be, e0 + chunk))
        real = bt.real[:, sl]
        B = real.shape[1]
        alphas = []  # per step: the normalised alpha

        def emissions(t):
            Pst, Pmv = word_vectors(bt.tok[t, sl])  # B x F  # noqa: B023
            Est = pi_st @ Pst.T  # K x B
            Emv = pi_mv @ Pmv.T  # changes x B
            if MA is not None:
                ZA = bt.z[t, sl] @ g.A  # noqa: B023 (used within this iteration)
                lz = kappa * (
                    ZA @ MA.T - mq[None] - 0.5 * (ZA * ZA).sum(1, keepdim=True) + g.norm
                )  # fmt: skip  B x K
                S = lz.T  # K x B, log summary evidence (combined in log space below)
            else:
                S = torch.zeros(K, B, device=dev)  # noqa: B023 (used within this iteration)
            return Est, Emv, S

        alpha = None
        for t in range(Tm):
            Est, Emv, S = emissions(t)
            if alpha is None:
                pre = pi0[:, None] * Est
            else:
                stay = torch.where(lonely, 1.0, q)[:, None] * alpha * Est
                mv = torch.zeros_like(alpha).index_add_(
                    0, dst, ((1 - q) * Tval)[:, None] * alpha[src] * Emv
                )
                pre = stay + mv
            lg = torch.log(pre.clamp(min=1e-38)) + S
            new = torch.softmax(lg, 0)
            alpha = new if alpha is None else torch.where(real[t][None], new, alpha)
            alphas.append(alpha)
        beta = torch.ones(K, B, device=dev)
        post = [None] * Tm
        for t in range(Tm - 1, -1, -1):
            if t < Tm - 1:
                Est, Emv, S = emissions(t + 1)
                lx = torch.log(beta.clamp(min=1e-38)) + S  # the next state's evidence x beta
                x = torch.exp(lx - lx.max(0, keepdim=True).values)
                stay = torch.where(lonely, 1.0, q)[:, None] * Est * x
                mv = torch.zeros_like(beta).index_add_(
                    0, src, ((1 - q) * Tval)[:, None] * Emv * x[dst]
                )
                nb = stay + mv
                nb = nb / nb.sum(0, keepdim=True).clamp(min=1e-38)
                beta = torch.where(real[t + 1][None], nb, torch.ones_like(nb))
            gam = alphas[t] * beta
            post[t] = gam.argmax(0)  # B
            if stats is not None:  # exact posterior sums for the summary model's M-step
                w_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38) * real[t][None]
                stats[0].add_(w_.sum(1))
                stats[1].add_(w_ @ bt.z[t, sl])
        for j in range(B):
            n = int(real[:, j].sum())
            preds[e0 + j] = [int(post[t][j]) for t in range(n)]
    return preds


self_loop = src == dst
rep_t = torch.tensor(rep_frames, dtype=torch.uint8, device=dev)  # a frame for each state
qn = torch.where(lonely, 1.0, q)  # each state's stay probability (states never left only stay)


def event_prior():
    """Each event type's word distribution per position as the mixture of its facts' current
    tables: the change-weighted mean, over the type's changes, of the fact-level focus mixture."""
    J_ = f.t.pc.shape[0]
    den = torch.zeros(M_EV, device=dev).index_add_(0, ev_id, Tval)
    out = torch.zeros(J_, M_EV, D.V, device=dev)
    for j in range(J_):
        if EV_FULL:  # (ev_mode=full) the whole focus mixture, state part included
            mix = pi_mv @ torch.cat([f.t.ps[j], f.t.pc[j]], 0)[:, : D.V]
        else:  # the change part only: the state part stays exact, per change, in the emission
            mix = dc @ f.t.pc[j][:, : D.V]  # changes x V
        out[j] = torch.zeros(M_EV, D.V, device=dev).index_add_(0, ev_id, Tval[:, None] * mix)
        out[j] /= den[:, None].clamp(min=1e-30)
    return out / out.sum(-1, keepdim=True).clamp(min=1e-30)


def event_vectors(tok):
    """Per sentence, its probability as a report of each event type (n x types): per position,
    background or the event's table (the method's moved-sentence form, with no actor word)."""
    P = torch.ones(tok.shape[0], M_EV, device=dev)
    for j in range(tok.shape[1]):
        w = tok[:, j]
        ok, wc = w < D.V, w.clamp(max=D.V - 1)
        l0, l1 = float(f.t.lam[j, 0]), float(f.t.lam[j, 1])
        pj = l0 * f.t.p0[j][wc][:, None] + l1 * f.Tev[j][:, wc].T
        P = P * torch.where(ok[:, None], pj, torch.ones_like(pj))
    return P


def event_accumulate(bt, smp, acc):
    """Event word counts from exact posterior samples: every sentence a sampled history reads as a
    report of a change (arriving by it, or staying after a change to a different state) adds its
    words to that change's event type, each word weighted by its share against the background."""
    kind, idx, moved = smp["kind"], smp["idx"], smp["moved"]  # Be x n x Tm
    n_s = kind.shape[1]
    tok = bt.tok.permute(1, 0, 2)  # Be x Tm x J
    real = bt.real.T  # Be x Tm
    e = idx.clamp(max=len(src) - 1)
    reads = (kind == 1) & (moved | ~self_loop[e]) & real[:, None, :]
    b_, s_i, t_ = torch.nonzero(reads, as_tuple=True)
    if len(b_) == 0:
        return
    ev = ev_id[e[b_, s_i, t_]]
    words = tok[b_, t_]
    if EV_FULL:
        rs = torch.ones(len(ev), device=dev)
    else:  # the share of the sentence the event (change part) explains, against the state part
        pe_s = s1 * event_vectors(words)[torch.arange(len(ev), device=dev), ev]
        _, Pm_ = word_vectors(words)
        ps_s = s0 * (fs[dst[e[b_, s_i, t_]]] * Pm_[:, :U]).sum(1)
        rs = pe_s / (pe_s + ps_s).clamp(min=1e-30)
    for j in range(words.shape[1]):
        w = words[:, j]
        ok, wc = w < D.V, w.clamp(max=D.V - 1)
        l0, l1 = float(f.t.lam[j, 0]), float(f.t.lam[j, 1])
        pe = l1 * f.Tev[j][ev, wc]
        r = pe / (l0 * f.t.p0[j][wc] + pe).clamp(min=1e-30)
        acc[j].index_put_((ev[ok], wc[ok]), (rs * r)[ok] / n_s, accumulate=True)


WORDS_OFF = False
FAST_CHECK = [opt.get("fast_check") == "1"]
STATS_FROM_Y = False
VAR_ON = False
KAPPA_VEC = None
STORE_DT = {"half": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
    opt.get("store", "half")
]
FAST_CACHE = opt.get("fast_cache") == "1"


@torch.no_grad()
def decode_batch_recent(bt, stats=None, ll_out=None, samples=None):
    """With ``recent_change``: the state is the last change (from a to b), or a start state not
    yet left. A sentence that stays after a change still reads that change, as the decipherer's
    filter does, so a change's evidence is the same whether arriving by it or staying after it
    (a change to the same state reads as a stay)."""
    Tm, Be = bt.real.shape
    preds = [[] for _ in range(Be)]
    # per-pass constants, computed once instead of at every sentence step (the same operations, so
    # the same numbers): each change's move weight and its destination's stay probability
    TW_ = ((1 - q) * Tval)[:, None]
    QN_ = qn[:, None]
    QD_ = qn[dst][:, None]
    EA_, EVC_ = None, None
    if EVSUM and VB is not None and MA is not None:
        # each change's event effect is the sum of its facts' rows of C = VB A: kept as C and the
        # short fact lists (memory: the changes x dz matrices were ~0.4 GB each on the main worlds)
        Cp = torch.cat(
            [VB @ g.A, torch.zeros(1, g.A.shape[1], device=dev)]
        )  # (2U + 1) x dz, last row: none
        KVw = KAPPA_VEC if KAPPA_VEC is not None else torch.ones(g.A.shape[1], device=dev)
        MC = (MA * KVw) @ Cp.T  # K x (2U + 1)
        GG = (Cp * KVw) @ Cp.T
        EVC_ = torch.empty(len(src), device=dev)
        for c0 in range(0, len(src), 262144):
            f_ = EVF[c0 : c0 + 262144]
            EVC_[c0 : c0 + 262144] = MC[dst[c0 : c0 + 262144, None], f_].sum(1) + 0.5 * GG[
                f_[:, :, None], f_[:, None, :]
            ].sum((1, 2))
        EA_ = (Cp, KVw)
    for e0 in range(0, Be, chunk):
        sl = slice(e0, min(Be, e0 + chunk))
        real = bt.real[:, sl]
        B = real.shape[1]

        def emissions(t):
            Pst, Pmv = word_vectors(bt.tok[t, sl])  # noqa: B023 (used within this iteration)
            if FAST:
                Est = fs @ Pst[:, :U].T  # K x B (pi_st is the state features only)
                if (
                    FOCUS2
                ):  # (fast_focus=2) the change part as one product with the change-fact matrix
                    Emv = s0 * (fs @ Pmv[:, :U].T)[dst] + s1 * (dc @ Pmv[:, U:].T)
                else:
                    Pc_ = Pmv[:, U:].T  # (2U + 1) x B
                    Emv = s0 * (fs @ Pmv[:, :U].T)[dst]
                    for k_ in range(DC_IDX.shape[1]):
                        Emv = Emv + s1 * DC_W[:, k_, None] * Pc_[DC_IDX[:, k_]]
                if FAST_CHECK[0]:  # (fast_check=1) once: against the dense product
                    Ed, Emd = pi_st @ Pst.T, pi_mv @ Pmv.T
                    d_st = float(((Est - Ed).abs() / Ed.abs().clamp(min=1e-30)).max())
                    d_mv = float(((Emv - Emd).abs() / Emd.abs().clamp(min=1e-30)).max())
                    say(f"fast_check: max relative difference stay {d_st:.2e}, change {d_mv:.2e}")
                    FAST_CHECK[0] = False
            else:
                Est = pi_st @ Pst.T  # K x B
                Emv = pi_mv @ Pmv.T  # changes x B
            if EVENT:  # each change read through its event type's table
                Pev_ = event_vectors(bt.tok[t, sl])[:, ev_id].T  # changes x B  # noqa: B023
                if EV_FULL:
                    Emv = Pev_
                # the state part as before (exact, per change); the event replaces the change part
                else:
                    Emv = s0 * (fs[dst] @ Pmv[:, :U].T) + s1 * Pev_
            if WORDS_OFF:  # (cotrain) the summary view alone: no word evidence
                Est, Emv = torch.ones_like(Est), torch.ones_like(Emv)
            Esty = torch.where(self_loop[:, None], Est[src], Emv)  # staying after a change
            if MA is not None:
                ZA = bt.z[t, sl] @ g.A  # noqa: B023 (used within this iteration)
                if (
                    KAPPA_VEC is not None
                ):  # (kappa_dir=1) each whitened direction weighed by its own
                    lz = (ZA * KAPPA_VEC) @ MA.T - 0.5 * (MA * MA * KAPPA_VEC).sum(1)[None]  # ESS
                else:
                    lz = kappa * (
                        ZA @ MA.T - mq[None] - 0.5 * (ZA * ZA).sum(1, keepdim=True) + g.norm
                    )
                S = lz.T  # log summary evidence
                if EVSUM and VB is not None:
                    # EVENT-AWARE SUMMARY: a sentence ARRIVING by a change reads the state's summary
                    # plus the
                    # change's own event effect (what was just said); staying after it reads the
                    # state's
                    # alone (Esty was taken above). The factor is exp(log N(z; M + E) - log N(z;
                    # M)).
                    Y_ = (ZA * EA_[1]) @ EA_[0].T  # B x (2U + 1)
                    dl = Y_[:, EVF].sum(-1) - EVC_[None]
                    if KAPPA_VEC is None:
                        dl = kappa * dl
                    Emv = Emv * torch.exp(dl.clamp(min=-50.0, max=50.0)).T
            else:
                S = torch.zeros(K, B, device=dev)  # noqa: B023 (used within this iteration)
            return Est, Emv, Esty, S

        an, ae = None, None
        stored = []
        # (fast_cache=1) each step's emissions kept from the forward pass and reused by the backward
        # pass
        # and the sampler, which otherwise recompute them (the same function on the same inputs:
        # exact)
        ecache = {} if FAST_CACHE else None
        for t in range(Tm):
            Est, Emv, Esty, S = emissions(t)
            if ecache is not None and ll_out is None:
                ecache[t] = (Est, Emv, Esty, S)
            if an is None:
                pn, pe = pi0[:, None] * Est, torch.zeros(len(src), B, device=dev)
            else:
                mass = an + torch.zeros_like(an).index_add_(0, dst, ae)  # K x B at each state
                pn = QN_ * an * Est
                pe = QD_ * ae * Esty + TW_ * mass[src] * Emv
            ln = torch.log(pn.clamp(min=1e-38)) + S
            le = torch.log(pe.clamp(min=1e-38)) + S[dst]
            mx = torch.maximum(ln.max(0, keepdim=True).values, le.max(0, keepdim=True).values)
            nn_, ne_ = torch.exp(ln - mx), torch.exp(le - mx)
            z_ = nn_.sum(0, keepdim=True) + ne_.sum(0, keepdim=True)
            if ll_out is not None:  # log P(this sentence | the earlier ones), real steps only
                ll_out[0] += float(((torch.log(z_) + mx)[0] * real[t]).sum())
                ll_out[1] += int(real[t].sum())
            nn_, ne_ = nn_ / z_, ne_ / z_
            if an is not None:
                keep = real[t][None]
                nn_, ne_ = torch.where(keep, nn_, an), torch.where(keep, ne_, ae)
            an, ae = nn_, ne_
            if ll_out is None:
                stored.append((an, ae.to(STORE_DT)))  # (store=half|bf16|fp32)
        if ll_out is not None:
            continue  # (forward only)
        bn = torch.ones(K, B, device=dev)
        be = torch.ones(len(src), B, device=dev)
        post = [None] * Tm
        for t in range(Tm - 1, -1, -1):
            if t < Tm - 1:
                Est, Emv, Esty, S = ecache[t + 1] if ecache is not None else emissions(t + 1)
                lbn = torch.log(bn.clamp(min=1e-38)) + S
                lbe = torch.log(be.clamp(min=1e-38)) + S[dst]
                mx = torch.maximum(lbn.max(0, keepdim=True).values, lbe.max(0, keepdim=True).values)
                xn, xe = torch.exp(lbn - mx), torch.exp(lbe - mx)
                m_ = torch.zeros(K, B, device=dev).index_add_(0, src, TW_ * Emv * xe)
                nb_n = QN_ * Est * xn + m_
                nb_e = QD_ * Esty * xe + m_[dst]
                z_ = nb_n.sum(0, keepdim=True) + nb_e.sum(0, keepdim=True)
                nb_n, nb_e = nb_n / z_.clamp(min=1e-38), nb_e / z_.clamp(min=1e-38)
                keep = real[t + 1][None]
                bn = torch.where(keep, nb_n, torch.ones_like(nb_n))
                be = torch.where(keep, nb_e, torch.ones_like(nb_e))
            an_t, ae_t = stored[t]
            gam = an_t * bn + torch.zeros(K, B, device=dev).index_add_(0, dst, ae_t.float() * be)
            post[t] = gam.argmax(0)
            if DIAG is not None:  # posterior probability of each watched unit being on
                pn_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38)
                DIAG["p"][:, t, e0 : e0 + B] = views[:, DIAG["units"]].T @ pn_
            if stats is not None:
                w_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38) * real[t][None]
                stats[0].add_(w_.sum(1))
                zs_ = (
                    bt.y if STATS_FROM_Y else bt.z
                )  # (ar=) the switch-over refit: sums of innovations
                if (
                    VAR_ON and len(stats) > 2
                ):  # (var=1) raw summaries and the previous ones, per state
                    stats[1].add_(w_ @ bt.zraw[t, sl])
                    stats[2].add_(w_ @ bt.zprev[t, sl])
                else:
                    stats[1].add_(w_ @ zs_[t, sl])
            if RESID is not None and g is not None:  # posterior-expected summary at t
                pn_ = gam / gam.sum(0, keepdim=True).clamp(min=1e-38)
                RESID["pred"][t] = pn_.T @ RESID["mean"]  # B x Dz
        if RESID is not None and g is not None:
            r_ = bt.z[:, sl] - RESID["pred"][: real.shape[0], : real.shape[1]]  # Tm x B x Dz
            both = real[1:] & real[:-1]
            a1, b1 = r_[:-1][both], r_[1:][both]
            RESID["num"] += float((a1 * b1).sum())
            RESID["den"] += float(0.5 * ((a1 * a1).sum() + (b1 * b1).sum()))
            if "num_d" in RESID:  # per whitened direction of the summary model
                aw, bw = a1 @ g.A, b1 @ g.A
                RESID["num_d"] += (aw * bw).sum(0)
                RESID["den_d"] += 0.5 * ((aw * aw).sum(0) + (bw * bw).sum(0))
        if FAST_CACHE:  # one copy off the GPU instead of one per sentence (the same numbers)
            post_c = torch.stack(post).cpu().numpy()
            n_c = real.sum(0).cpu().numpy()
            for j in range(B):
                preds[e0 + j] = [int(x) for x in post_c[: int(n_c[j]), j]]
        else:
            for j in range(B):
                n = int(real[:, j].sum())
                preds[e0 + j] = [int(post[t][j]) for t in range(n)]
        if samples is not None:
            ffbs(
                samples,
                stored,
                (lambda t_: ecache[t_]) if ecache is not None else emissions,  # noqa: B023 (used within this iteration)
                real,
                e0,
                B,
            )
    return preds


@torch.no_grad()
def ffbs(samples, stored, emissions, real, e0, B):
    """Exact posterior samples of whole histories (forward filtering, backward sampling) on the
    last-change chain: ``samples`` holds n (paths per episode), node (n_ep x n x Tm, the state at
    each sentence) and moved (same shape). States: start states not yet left (kind 0) or the last
    change (kind 1, its destination is the current state)."""
    n_s = samples["n"]
    Tm = real.shape[0]
    P = B * n_s
    bidx = torch.arange(B, device=dev).repeat_interleave(n_s)  # each sample's episode in chunk
    last = (real.sum(0) - 1).long()[bidx]  # each sample's last real sentence
    kind = torch.zeros(P, dtype=torch.long, device=dev)
    idx = torch.zeros(P, dtype=torch.long, device=dev)
    node = torch.zeros(P, Tm, dtype=torch.long, device=dev)
    moved = torch.zeros(P, Tm, dtype=torch.bool, device=dev)
    kinds = torch.zeros(P, Tm, dtype=torch.long, device=dev)
    idxs = torch.zeros(P, Tm, dtype=torch.long, device=dev)
    gen = samples["gen"]
    for t in range(Tm - 1, -1, -1):
        an_t, ae_t = stored[t]
        ae_t = ae_t.float()
        start = last == t  # samples whose episode ends here: draw from the filtered state
        cont = last > t  # samples conditioned on their state at t + 1
        if start.any():
            sb = bidx[start]
            w = torch.cat([an_t[:, sb], ae_t[:, sb]], 0).T  # n x (K + E)
            pick = torch.multinomial(w.clamp(min=0) + 1e-30, 1, generator=gen)[:, 0]
            kind[start] = (pick >= K).long()
            idx[start] = torch.where(pick >= K, pick - K, pick)
        if cont.any():
            Est, Emv, Esty, S = emissions(t + 1)
            edge = cont & (kind == 1)
            if edge.any():
                ei = torch.nonzero(edge).flatten()
                eb, e_ = bidx[ei], idx[ei]
                a_, b_ = src[e_], dst[e_]
                mass = an_t + torch.zeros_like(an_t).index_add_(0, dst, ae_t)
                w_stay = ae_t[e_, eb] * qn[b_] * Esty[e_, eb]
                w_move = mass[a_, eb] * (1 - q) * Tval[e_] * Emv[e_, eb]
                u_ = torch.rand(len(ei), device=dev, generator=gen)
                mv_ = u_ * (w_stay + w_move) < w_move
                moved[ei[mv_], t + 1] = True
                mi = ei[mv_]
                if len(mi):
                    ma, mb = a_[mv_], eb[mv_]
                    # the predecessor: the start state a not yet left, or a change into a
                    into = (dst[:, None] == ma[None]).float() * ae_t[:, mb]  # E x m
                    w = torch.cat([an_t[ma, mb][None], into], 0).T  # m x (1 + E)
                    pick = torch.multinomial(w.clamp(min=0) + 1e-30, 1, generator=gen)[:, 0]
                    kind[mi] = (pick > 0).long()
                    idx[mi] = torch.where(pick > 0, pick - 1, ma)
                # (stays keep their state)
            # node states (start not yet left) stay what they are
        cur = torch.where(kind == 1, dst[idx], idx)
        node[:, t] = torch.where(t <= last, cur, node[:, t])
        kinds[:, t], idxs[:, t] = kind, idx
    samples["node"][e0 : e0 + B] = node.reshape(B, n_s, Tm)
    samples["moved"][e0 : e0 + B] = moved.reshape(B, n_s, Tm)
    if "kind" in samples:
        samples["kind"][e0 : e0 + B] = kinds.reshape(B, n_s, Tm)
        samples["idx"][e0 : e0 + B] = idxs.reshape(B, n_s, Tm)


DIAG = None
RESID = None  # (kappa_auto) residual autocorrelation accumulated during an E-step


def hunger_alignment(units, name_words, verb=22, now=9, bts=None):
    """(diagnosis, key words given by the caller) For every score sentence that reports an
    agent becoming hungry (its name, the hungry verb, the present suffix), the posterior
    probability that the agent is hungry at that sentence and at the one before: truth 1 and 0."""
    global DIAG
    out = {a: [] for a in range(len(units))}
    for bt in bts if bts is not None else score:
        Tm, Be = bt.real.shape
        DIAG = {
            "units": torch.tensor(units, device=dev),
            "p": torch.zeros(len(units), Tm, Be, device=dev),
        }
        decode_batch_recent(bt)
        for a, (_u, nw) in enumerate(zip(units, name_words, strict=True)):
            tok = bt.tok  # Tm x Be x J
            hit = (tok == nw).any(-1) & (tok == verb).any(-1) & (tok == now).any(-1) & bt.real
            tt, ee = torch.nonzero(hit, as_tuple=True)
            keep = tt > 0
            tt, ee = tt[keep], ee[keep]
            out[a].append(torch.stack([DIAG["p"][a, tt, ee], DIAG["p"][a, tt - 1, ee]], 1))
    DIAG = None
    for a in out:
        x = torch.cat(out[a])
        say(
            f"HUNGER-ALIGN unit {units[a]}: {len(x)} 'becomes hungry' sentences; P(hungry) there "
            f"{float(x[:, 0].mean()):.3f}, one sentence before {float(x[:, 1].mean()):.3f}, "
            f"flip {float((x[:, 0] - x[:, 1]).mean()):.3f}"
        )


def exact_ll_words(bts):
    global g, MA, mq
    keep_ = (g, MA, mq)
    g, MA, mq = None, None, None
    acc_ = [0.0, 0]
    try:
        for bt in bts:
            decode_batch_recent(bt, ll_out=acc_)
    finally:
        g, MA, mq = keep_
    return acc_[0] / acc_[1]


def kind_tie():
    """(kind=1) Kind tying: the word tables of same-kind things are tied (as orbit tying does),
    the pairing of their appearance channels chosen by the LANGUAGE's words-only exact likelihood
    on a judging batch (no world dynamics). Names keep their own words."""
    groups = kind_perms()
    # FRESH BASE (fix): each decision starts from the matching's own tying, not the fit's current
    # one; before, a later call tied ON TOP of an earlier call's ties, so a different later choice
    # merged all four appearance units of two agents into one class (pair 1 cold: hunger lost its
    # direction). kind_fresh=0 restores the old behaviour.
    base = D.tying(m) if opt.get("kind_fresh", "1") == "1" else f.tying_
    judge = fitb[: int(opt.get("kind_batches", 1))]
    tol = float(opt.get("kind_tol", 1e-4))
    chosen = []
    for (a_, b_), cands in groups.items():
        if len(cands) == 1:
            chosen.append(cands[0][1])
            say(f"kind tying: things {a_}<->{b_} (one pairing)")
            continue
        scores = []
        for lmap, perm in cands:
            f.tying_ = base
            orbit_tie(chosen + [perm])
            scores.append(exact_ll_words(judge))
            say(
                f"kind tying: things {a_}<->{b_}, appearance map {lmap}: words-only "
                f"log-likelihood {scores[-1]:.4f}"
            )
        order_s = np.argsort(scores)[::-1]
        if scores[order_s[0]] - scores[order_s[1]] < tol:
            # NO SILENT DEFAULT (fix): when the language can't tell the pairings apart (cold
            # tables),
            # argmax fell back on the first pairing, i.e. the renderer's arbitrary channel order
            # (pair 2 cold: one agent's hunger read backwards). Leave the pair untied instead.
            say(
                f"kind tying: things {a_}<->{b_}: pairings indistinguishable (gap "
                f"{scores[order_s[0]] - scores[order_s[1]]:.2e} < {tol:g}); left untied"
            )
            continue
        k = int(order_s[0])
        chosen.append(cands[k][1])
        say(f"kind tying: things {a_}<->{b_}: kept appearance map {cands[k][0]}")
    f.tying_ = base
    orbit_tie(chosen)
    shared_background()  # (the module's order: shared, then names barred)
    content_background()


@torch.no_grad()
def consistency_check(bt):
    """For sampled histories, each sentence's word probability two ways: the exact engine's
    (the state's or change's focus times the sentence's word vector) and the method's own
    emit_words for the same frames, as the table update computes them. Reports the log
    difference by case."""
    Tm, Be = bt.real.shape
    smp = {
        "n": 1,
        "node": torch.zeros(Be, 1, Tm, dtype=torch.long, device=dev),
        "moved": torch.zeros(Be, 1, Tm, dtype=torch.bool, device=dev),
        "kind": torch.zeros(Be, 1, Tm, dtype=torch.long, device=dev),
        "idx": torch.zeros(Be, 1, Tm, dtype=torch.long, device=dev),
        "gen": torch.Generator(device=dev).manual_seed(1234),
    }
    decode_batch_recent(bt, None, samples=smp)
    diffs = {"start": [], "arrive": [], "stay after change": [], "same-state change": []}
    for e in range(Be):
        n = int(bt.real[:, e].sum())
        nodes = smp["node"][e, 0, :n]
        mv = smp["moved"][e, 0, :n]
        kd = smp["kind"][e, 0, :n]
        ix = smp["idx"][e, 0, :n]
        tr = rep_t[nodes].float()  # n x d
        # the method's update: each sentence pairs with the frame before the most recent move
        tix = torch.arange(n, device=dev)
        lastm = torch.cummax(torch.where(mv, tix, torch.zeros_like(tix)), 0).values
        prev = tr[(lastm - 1).clamp(min=0)]
        prev = torch.where((lastm > 0)[:, None], prev, tr)
        m_ = (prev != tr).any(-1)
        if cfg.update_wait_moves:
            m_ = m_ | mv
        tok = bt.tok[:n, e]
        actw = torch.full((n,), D.V, dtype=torch.long, device=dev)
        meth = f.emit_words(tok, prev, tr, m_, actw)
        Pst, Pmv = word_vectors(tok)
        eng = torch.zeros(n, device=dev)
        for t in range(n):
            if kd[t] == 0:
                eng[t] = pi_st[ix[t]] @ Pst[t]
                case = "start"
            elif self_loop[ix[t]]:
                eng[t] = (pi_mv[ix[t]] @ Pmv[t]) if mv[t] else (pi_st[src[ix[t]]] @ Pst[t])
                case = "same-state change"
            elif mv[t]:
                eng[t] = pi_mv[ix[t]] @ Pmv[t]
                case = "arrive"
            else:
                eng[t] = pi_mv[ix[t]] @ Pmv[t]
                case = "stay after change"
            diffs[case].append(
                float(torch.log(eng[t].clamp(min=1e-30)) - torch.log(meth[t].clamp(min=1e-30)))
            )
    for case, v in diffs.items():
        if v:
            v = np.array(v)
            say(
                f"CHECK {case:18s}: {len(v)} sentences, log(engine) - log(method): mean "
                f"{v.mean():+.4f}, "
                f"max |.| {np.abs(v).max():.4f}, share |.| > 0.01: {(np.abs(v) > 0.01).mean():.3f}"
            )


def lab():
    """The hunger lab (diagnosis; key words given in the options): on a few fit batches, with
    no summary model,
    1. identification: the words-only exact log-likelihood of the TRUE word tables against the
       fit's (positive margin = the word model's likelihood prefers the truth);
    2. learning: ``lab_its`` words-only exact EM iterations from the fit's tables, reporting the
       hunger tables, B's and A's hunger-flip alignment and words-only accuracy each time."""
    global g, MA, mq
    g, MA, mq = None, None, None
    bts = fitb[: int(opt.get("lab_batches", 2))]
    s2 = torch.load(opt["lab_true"].partition("@")[0], map_location=dev, weights_only=False)
    s2 = s2[opt["lab_true"].partition("@")[2]]
    keep_t = f.t
    f.t = s2["t"]
    content_background()
    f.project()
    ll_true = exact_ll_words(bts)
    f.t = keep_t
    content_background()
    f.project()
    ll_fit = exact_ll_words(bts)
    say(
        f"LAB identification: words-only log-likelihood true {ll_true:.4f}, fit {ll_fit:.4f}, "
        f"margin {ll_true - ll_fit:+.4f} (positive = the words prefer the truth)"
    )

    def report(tag):
        t = f.t
        say(
            f"LAB {tag}: P(hungry|B becomes hungry) {float(t.pc[1, 27, 22]):.3f}, "
            f"P(hungry|A becomes hungry) {float(t.pc[1, 29, 22]):.3f}, "
            f"P(eat|B stops) {float(t.pc[3, 26, 14]):.3f}, P(eat|A stops) "
            f"{float(t.pc[3, 28, 14]):.3f}, "
            f"words-only ll {exact_ll_words(bts):.4f}"
        )
        hunger_alignment([27, 29], [11, 7], bts=bts)
        score_now(f"LAB {tag} words-only", bts=bts)

    if opt.get("lab_check") == "1":
        consistency_check(bts[0])
        if opt.get("lab_check_only") == "1":
            return
    report("start")
    for it in range(int(opt.get("lab_its", 3))):
        paths = []
        for bi, bt in enumerate(bts):
            Tm_, Be_ = bt.real.shape
            n_s = cfg.update_paths
            smp = {
                "n": n_s,
                "node": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                "moved": torch.zeros(Be_, n_s, Tm_, dtype=torch.bool, device=dev),
                "gen": torch.Generator(device=dev).manual_seed(9000 + 100 * it + bi),
            }
            decode_batch_recent(bt, None, samples=smp)
            Np = cfg.particles
            full = smp["node"][:, torch.arange(Np, device=dev) % n_s]
            mvf = smp["moved"][:, torch.arange(Np, device=dev) % n_s]
            paths.append((bt, rep_t[full.reshape(-1, Tm_)], mvf.reshape(-1, Tm_)))
        f.update(paths, 10_000)
        del paths
        shared_background()
        content_background()
        report(f"EM {it + 1}")


def score_now(label, bts=None):
    frames, positions = [], []
    for bt in bts if bts is not None else score:
        preds = decode_batch_recent(bt) if opt.get("recent") == "1" else decode_batch(bt)
        for e, pk in enumerate(preds):
            frames.append(rep_frames[np.array(pk)])
            positions.append(bt.ends[e][: len(pk)])
    frames, positions = np.concatenate(frames), np.concatenate(positions)
    pred = np.stack([state_to_array(decode(world, x, key)) for x in frames])
    truth_ = lang_truth(data, positions)
    r = score_predictions(world, group, pred, truth_)
    if "dump" in opt:  # diagnosis only: predictions and truth for an offline error breakdown
        torch.save(
            {"pred": pred, "truth": truth_, "positions": positions, "label": label},
            f"{opt['dump']}-{label.replace(' ', '_')}.pt",
        )
    comp = " ".join(f"{k}:{v:.2f}" for k, v in r["components"].items())
    say(
        f"RESULT {label}: tables {tables_src.rsplit('/', 1)[-1]}, summary {summary_kind}, "
        f"kappa {kappa}: accuracy up to symmetry {r['modulo_symmetry']:.3f}  {comp}"
    )


if opt.get("lab") == "1":
    lab()
    sys.exit(0)
if opt.get("participants") == "1":
    PART_MASK = build_participant_mask()
    f.focus_mask = PART_MASK
    say("participant constraint on: a sentence can only be about facts involving what it names")
inverse_prior(log=True)
direction_prior(log=True)
shared_background()
content_background()
if (
    opt.get("prof") == "2"
):  # one fit batch under the profiler: the operations taking the most GPU time
    from torch.profiler import ProfilerActivity, profile

    decode_batch_recent(fitb[0])  # warm-up
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as _pr:
        decode_batch_recent(fitb[0])
        torch.cuda.synchronize()
    print(_pr.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)
    raise SystemExit(0)
if opt.get("cache_check") == "1":
    # (performance check) one fit batch decoded with and without the emission cache: posterior sums,
    # predictions and sampled histories must be bit-identical
    def _run(flag):
        global FAST_CACHE
        FAST_CACHE = flag
        st_ = (torch.zeros(K, device=dev), torch.zeros(K, Zf_chk.shape[1], device=dev))
        bt_ = fitb[0]
        Tm_, Be_ = bt_.real.shape
        smp_ = {
            "n": cfg.update_paths,
            "node": torch.zeros(Be_, cfg.update_paths, Tm_, dtype=torch.long, device=dev),
            "moved": torch.zeros(Be_, cfg.update_paths, Tm_, dtype=torch.bool, device=dev),
            "gen": torch.Generator(device=dev).manual_seed(4242),
        }
        t_ = time.time()
        pr_ = decode_batch_recent(bt_, st_, samples=smp_)
        if dev == "cuda":
            torch.cuda.synchronize()
        return st_, pr_, smp_, time.time() - t_

    Zf_chk = torch.cat([b.z[b.real] for b in fitb[:1]])
    a_, b_ = _run(False), _run(True)
    same = (
        all(torch.equal(x, y) for x, y in zip(a_[0], b_[0], strict=False))
        and a_[1] == b_[1]
        and torch.equal(a_[2]["node"], b_[2]["node"])
        and torch.equal(a_[2]["moved"], b_[2]["moved"])
    )
    say(f"cache_check: identical {same}; without cache {a_[3]:.2f}s, with cache {b_[3]:.2f}s")
    raise SystemExit(0)
if opt.get("prof") == "1":  # one fit batch decoded, timed (for performance work)
    for _rep in range(2):
        torch.cuda.synchronize()
        _t = time.time()
        decode_batch_recent(fitb[0])
        torch.cuda.synchronize()
        say(
            f"prof: one fit batch decoded in {time.time() - _t:.2f}s (pass {_rep + 1}; {len(src)} "
            f"changes, fast_focus {FAST})"
        )
if EVENT and getattr(f, "Tev", None) is None:
    f.Tev = event_prior()
    say("event tables initialised from the facts' tables (backoff)")
score_now("decode")
if "hunger_diag" in opt:  # units,units;words,words (diagnosis only: the words come from the key)
    u_s, w_s = opt["hunger_diag"].split(";")
    hunger_alignment([int(x) for x in u_s.split(",")], [int(x) for x in w_s.split(",")])


# --- birth moves (birth=1): structural changes to the summary model for facts with no evidence,
# judged by the exact joint likelihood (split-and-merge EM's principle) -------------------------
def exact_ll(g_try, bts):
    global g, MA, mq
    keep_ = (g, MA, mq)
    g = g_try
    MA = Phi @ g.Wb @ g.A
    mq = 0.5 * (MA * MA).sum(1)
    acc_ = [0.0, 0]
    try:
        for bt in bts:
            decode_batch_recent(bt, ll_out=acc_)
    finally:
        g, MA, mq = keep_
    return acc_[0] / acc_[1]


def agents_and_looks():
    """Agents: things that can carry several different things (from the frame's carrying units
    alone); and each thing's appearance units in channel order."""
    units_ = D.units.units
    partners: dict[int, set] = {}
    for u in units_:
        if u[0] == "with":
            partners.setdefault(u[1], set()).add(u[2])
            partners.setdefault(u[2], set()).add(u[1])
    looks: dict[int, list] = {}
    for j, u in enumerate(units_):
        if u[0] == "looks":
            looks.setdefault(u[1], []).append((u[2], j))
    looks = {k: [j for _, j in sorted(v)] for k, v in looks.items()}
    agents_ = sorted(k for k, v in partners.items() if len(v) >= 3 and len(looks.get(k, [])) == 2)
    return agents_, looks


def swap_perm(a_, b_, looks, flip):
    """The relabelling exchanging things a and b in every unit (appearances matched in channel
    order, or crossed if ``flip``), as a permutation of unit indices."""
    units_ = D.units.units
    index = {u: j for j, u in enumerate(units_)}
    sw = {a_: b_, b_: a_}
    perm = list(range(U))
    for j, u in enumerate(units_):
        if u[0] == "looks" and u[1] in sw:
            la, lb = looks[u[1]], looks[sw[u[1]]]
            i = la.index(j)
            perm[j] = lb[(1 - i) if flip else i]
        elif u[0] in ("at", "gone"):
            v = (u[0], sw.get(u[1], u[1]), *u[2:])
            perm[j] = index.get(v, j)
        elif u[0] == "with":
            x, y = sw.get(u[1], u[1]), sw.get(u[2], u[2])
            perm[j] = index.get(("with", x, y), index.get(("with", y, x), j))
    return torch.tensor(perm, device=dev)


def permuted_rows(perm):
    """Row indices of the summary model read through the unit relabelling ``perm``."""
    rows = [perm]
    if PAIRS is not None:
        rows.append(U + PI_[perm[PAIRS[0]], perm[PAIRS[1]]])
    rows.append(torch.tensor([Phi.shape[1] - 1], device=dev))
    return torch.cat(rows)


last_weights = [None]  # the previous E-step's posterior weights (for removing effects)


# (causal=1) THE CAUSAL SUMMARY MODEL. The summary model's fact effects are pinned by interventions
# on
# the language model, not only regressed (a regression can't separate facts that occur together:
# pair 1's
# glass was credited with its agent's effect, opposite to the language model's own response).
# Uniform rule:
# every word the matching gives to a thing or place is swapped, in real fit sentences, with every
# other word
# of its group (things by structural kind from the frames; places), and the language model's
# standardised
# summary change dz measured once (the language model never changes). Each round, what the swap
# changes in
# the world is read by the method itself, words only: from the forward message before the sentence,
# the
# filtered state distributions with the real and the counterfactual sentence; c = E'[Phi] - E[Phi].
# Each
# intervention then counts as one more observation in the summary regression (c -> dz). No truth
# used.
# (sample_seed=N) every sampler generator offset by N x 1,000,000: the same fit with other random
# draws, to measure how much a fit varies with its random numbers alone (0: unchanged)
SAMPLE_SEED = 1_000_000 * int(opt.get("sample_seed", 0))
CAUSAL = opt.get("causal") == "1"
CAUSAL_EPS = int(
    opt.get("causal_eps", 32)
)  # fit episodes per batch whose sentences are intervened on
CAUSAL_LAM = float(opt.get("causal_lam", 1.0))  # weight of an intervention against an observation
_CAUSAL = None


def causal_measure():
    global _CAUSAL
    if _CAUSAL is not None:
        return _CAUSAL
    lm_ = load_model(pair / "models" / cfg.lang_model, dev).eval()
    lang_ = D.lang
    toks_all = lang_.tokens
    stop_, epi_ = lang_.words.index("<.>"), lang_.words.index("<ep>")
    groups = [[m.things[i] for i in gr] for gr in D.thing_groups()] + [list(m.places)]
    group_of = {w: gr for gr in groups for w in gr}
    out, n_all = [], 0
    for bi, bt in enumerate(fitb):
        Be_ = bt.real.shape[1]
        for b in range(min(CAUSAL_EPS, Be_)):
            ends = bt.ends[b]
            e_ = int(np.searchsorted(lang_.episode_start, ends[0], side="right") - 1)
            start = int(lang_.episode_start[e_])
            n = int(bt.real[:, b].sum())
            seqs, meta = [], []
            for t in range(n):
                row = bt.tok[t, b].tolist()
                s_beg = start if t == 0 else int(ends[t - 1]) + 1
                absp = [p for p in range(s_beg, int(ends[t])) if int(toks_all[p]) != epi_][
                    : len(row)
                ]
                for j, w in enumerate(row):
                    gr = group_of.get(w)
                    if gr is None or len(gr) < 2 or j >= len(absp):
                        continue
                    for w2 in gr:
                        if w2 == w:
                            continue
                        seq = toks_all[start : int(ends[t]) + 1].astype(np.int64).copy()
                        seq[absp[j] - start] = w2
                        seqs.append(seq)
                        meta.append((t, j, w2))
            if not seqs:
                continue
            zs_ = []
            for i0 in range(0, len(seqs), 64):
                part = seqs[i0 : i0 + 64]
                L_ = max(map(len, part))
                tt = torch.full((len(part), L_), stop_, dtype=torch.long, device=dev)
                for r, s_ in enumerate(part):
                    tt[r, : len(s_)] = torch.tensor(s_, device=dev)
                with torch.no_grad():
                    zz = lm_.summaries(tt).float()
                zs_.append(torch.stack([zz[r, len(s_) - 1] for r, s_ in enumerate(part)]))
            zc = (torch.cat(zs_) - CMU) / CSD
            tt_ = torch.tensor([x[0] for x in meta], device=dev)
            dz = zc - bt.z[tt_, b]
            out.append((bi, b, meta, dz))
            n_all += len(meta)
    del lm_
    say(
        f"causal: {n_all} interventions measured in {len(out)} episodes; mean |dz| "
        f"{float(torch.cat([x[3] for x in out]).norm(dim=1).mean()):.3f}"
    )
    _CAUSAL = out
    return out


@torch.no_grad()
def causal_rows():
    """Sums C'C and C'dZ of the interventions' contrasts under the current word tables (words
    only)."""
    meas = causal_measure()
    s0_, s1_ = (f.sig / f.sig.sum()).tolist()
    Fd = Phi.shape[1]
    CtC = torch.zeros(Fd, Fd, device=dev, dtype=torch.float64)
    CtZ = torch.zeros(Fd, meas[0][3].shape[1], device=dev, dtype=torch.float64)
    Phid = Phi.double()

    def emis(rows):
        Pst, Pmv = word_vectors(rows)
        Est = fs @ Pst[:, :U].T
        Emv = s0_ * (fs @ Pmv[:, :U].T)[dst] + s1_ * (dc @ Pmv[:, U:].T)
        return Est, Emv, torch.where(self_loop[:, None], Est[src], Emv)

    def step(prev, rows):
        Est, Emv, Esty = emis(rows)
        if prev is None:
            pn, pe = pi0[:, None] * Est, torch.zeros(len(src), rows.shape[0], device=dev)
        else:
            an, ae = prev
            mass = an + torch.zeros_like(an).index_add_(0, dst, ae)
            pn = qn[:, None] * an * Est
            pe = qn[dst][:, None] * ae * Esty + ((1 - q) * Tval)[:, None] * mass[src] * Emv
        z = (pn.sum(0) + pe.sum(0)).clamp(min=1e-38)
        return pn / z, pe / z

    def dist(msg):
        an, ae = msg
        return an + torch.zeros_like(an).index_add_(0, dst, ae)

    by = {}
    for bi, b, meta, dz in meas:
        by.setdefault(bi, []).append((b, meta, dz))
    for bi, items in by.items():
        bt = fitb[bi]
        for c0 in range(0, len(items), 8):
            part = items[c0 : c0 + 8]
            cols = torch.tensor([b for b, _, _ in part], device=dev)
            Tm_ = int(bt.real[:, cols].sum(0).max())
            prev = None
            for t in range(Tm_):
                rows = bt.tok[t, cols]
                real_t = bt.real[t, cols]
                cf_c, cf_rows, cf_dz = [], [], []
                for ci, (_b, meta, dz) in enumerate(part):
                    for k_, (tt, j, w2) in enumerate(meta):
                        if tt == t:
                            r2 = rows[ci].clone()
                            r2[j] = w2
                            cf_c.append(ci)
                            cf_rows.append(r2)
                            cf_dz.append(dz[k_])
                new = step(prev, rows)
                if cf_rows:
                    pr = dist(new)
                    for k0 in range(0, len(cf_rows), 16):
                        ci_ = torch.tensor(cf_c[k0 : k0 + 16], device=dev)
                        pv = None if prev is None else (prev[0][:, ci_], prev[1][:, ci_])
                        pc = dist(step(pv, torch.stack(cf_rows[k0 : k0 + 16])))
                        dphi = (pc - pr[:, ci_]).T.double() @ Phid
                        dzz = torch.stack(cf_dz[k0 : k0 + 16]).double()
                        CtC += dphi.T @ dphi
                        CtZ += dphi.T @ dzz
                if prev is None:
                    prev = new
                else:
                    keep = real_t[None]
                    prev = (torch.where(keep, new[0], prev[0]), torch.where(keep, new[1], prev[1]))
    return CtC, CtZ


def em_once(g0, it):
    """One EM iteration of the summary model from ``g0``: (new model, posterior weights)."""
    global g, MA, mq, kappa
    keep_ = (g, MA, mq)
    g = g0
    MA = Phi @ g.Wb @ g.A if g is not None else None
    mq = 0.5 * (MA * MA).sum(1) if g is not None else None
    stats = (torch.zeros(K, device=dev), torch.zeros(K, Zf.shape[1], device=dev))
    if VAR_ON:
        stats = stats + (torch.zeros(K, Zf.shape[1], device=dev),)
    kappa_keep = kappa
    kappa = float(opt.get("estep_kappa", kappa))
    learn_tables = opt.get("tables") == "1"
    global EV_ACC, EVACC
    EV_ACC = torch.zeros_like(f.Tev) if EVENT else None
    if EVSUM:
        EVACC = (torch.zeros(2 * U, 2 * U, device=dev), torch.zeros(2 * U, Zf.shape[1], device=dev))
    prior_w = last_weights[0] if last_weights[0] is not None else torch.ones(K, device=dev)
    paths = []
    global RESID
    if (opt.get("kappa_auto") == "1" or opt.get("kappa_dir") == "1") and g0 is not None:
        Tmax = max(bt.real.shape[0] for bt in fitb)
        RESID = {
            "mean": Phi @ g0.Wb,
            "pred": torch.zeros(Tmax, chunk, Zf.shape[1], device=dev),
            "num": 0.0,
            "den": 0.0,
        }
        if opt.get("kappa_dir") == "1":
            RESID["num_d"] = torch.zeros(Zf.shape[1], device=dev)
            RESID["den_d"] = torch.zeros(Zf.shape[1], device=dev)
    try:
        for bi, bt in enumerate(fitb):
            if opt.get("recent") == "1":
                smp = None
                if learn_tables:
                    Tm_, Be_ = bt.real.shape
                    n_s = cfg.update_paths
                    smp = {
                        "n": n_s,
                        "node": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                        "moved": torch.zeros(Be_, n_s, Tm_, dtype=torch.bool, device=dev),
                        "gen": torch.Generator(device=dev).manual_seed(
                            7000 + 100 * it + bi + SAMPLE_SEED
                        ),
                    }
                    if EVENT:
                        smp["kind"] = torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev)
                        smp["idx"] = torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev)
                if opt.get("cotrain") == "1":
                    # Cross-view learning (co-training): each view of the language stream learns
                    # only from the OTHER view's posterior, so neither can confirm its own mistake
                    # (a summary model with no effect for a fact keeps a posterior with no
                    # evidence for it, which it then regresses on). Summary model: from histories
                    # decoded with the words alone; word tables: from histories sampled with the
                    # summary alone (words off). No truth, no hand-picked fact.
                    g_full = (g, MA, mq)
                    g, MA, mq = None, None, None
                    try:
                        decode_batch_recent(bt, stats)  # words view -> summary statistics
                    finally:
                        g, MA, mq = g_full
                    if learn_tables:
                        global WORDS_OFF
                        WORDS_OFF = g is not None
                        try:
                            decode_batch_recent(bt, None, samples=smp)  # summary view -> tables
                        finally:
                            WORDS_OFF = False
                elif learn_tables and opt.get("tables_from") == "words":
                    # split learning: the summary model from the joint posteriors; the word
                    # tables from histories sampled with the summary model off, so the words'
                    # own evidence can't be overruled when they learn
                    if EVSUM and g0 is not None:
                        # (event_summary=1) the joint pass also samples histories (its own
                        # generator), so
                        # each sentence ARRIVING by a change gives the summary's residual from its
                        # state
                        smp_ev = {
                            "n": n_s,
                            "node": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                            "moved": torch.zeros(Be_, n_s, Tm_, dtype=torch.bool, device=dev),
                            "kind": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                            "idx": torch.zeros(Be_, n_s, Tm_, dtype=torch.long, device=dev),
                            "gen": torch.Generator(device=dev).manual_seed(
                                5000 + 100 * it + bi + SAMPLE_SEED
                            ),
                        }
                        decode_batch_recent(bt, stats, samples=smp_ev)
                        mv_ = smp_ev["moved"] & (smp_ev["kind"] == 1)  # Be x n x Tm
                        b_i, _, t_i = torch.nonzero(mv_, as_tuple=True)
                        e_i = smp_ev["idx"][mv_]
                        r_ = (
                            bt.z[t_i, b_i] - Phi[dst[e_i]] @ g0.Wb
                        )  # residual from the state's mean
                        X_ = torch.zeros(len(e_i), 2 * U + 1, device=dev).scatter_(
                            1, EVF[e_i], 1.0
                        )[:, : 2 * U]
                        EVACC[0].add_(X_.T @ X_ / n_s)
                        EVACC[1].add_(X_.T @ r_ / n_s)
                    else:
                        decode_batch_recent(bt, stats)
                    g_full = (g, MA, mq)
                    g, MA, mq = None, None, None
                    try:
                        decode_batch_recent(bt, None, samples=smp)
                    finally:
                        g, MA, mq = g_full
                elif learn_tables and opt.get("cavity_tables") == "1":
                    decode_batch_recent(bt, stats)  # (posterior sums under the full model)
                    g_full = (g, MA, mq)
                    if g_full[0] is not None:
                        g = without_appearances(g_full[0], prior_w)
                        MA = Phi @ g.Wb @ g.A
                        mq = 0.5 * (MA * MA).sum(1)
                    try:
                        decode_batch_recent(bt, None, samples=smp)  # histories for the tables
                    finally:
                        g, MA, mq = g_full
                else:
                    decode_batch_recent(bt, stats, samples=smp)
                if learn_tables:
                    # the method's own path layout: particle k of episode e at row e*N + k
                    Np = cfg.particles
                    nodes = smp["node"]  # Be x n_s x Tm
                    Be_, n_s, Tm_ = nodes.shape
                    full = nodes[:, torch.arange(Np, device=dev) % n_s]  # Be x Np x Tm
                    mvf = smp["moved"][:, torch.arange(Np, device=dev) % n_s]
                    traj = rep_t[full.reshape(-1, Tm_)]  # (Be*Np) x Tm x d
                    paths.append((bt, traj, mvf.reshape(-1, Tm_)))
                    if EVENT:
                        event_accumulate(bt, smp, EV_ACC)
            else:
                decode_batch(bt, stats)
    finally:
        kappa = kappa_keep
        g, MA, mq = keep_
    if learn_tables:
        # tables_mix=1: an iteration before freeze_mixture, so the mixture weights (lam) and
        # focus shares (sig) are re-learned too; otherwise tables only
        f.update(paths, 0 if opt.get("tables_mix") == "1" else 10_000)
        del paths
        if EVENT:
            alpha = float(opt.get("ev_alpha", 20))
            prior = event_prior()  # the backoff, from the facts' freshly updated tables
            tot = EV_ACC.sum(-1, keepdim=True)
            f.Tev = (EV_ACC + alpha * prior) / (tot + alpha)
            say(
                f"  event tables updated: {int((EV_ACC.sum((0, 2)) > 0).sum())} of {M_EV} types "
                f"seen; "
                f"median evidence {float(tot[1].median()):.1f} sentences (backoff {alpha:g})"
            )
        if opt.get("tables_mix") == "1":
            rebuild_focus()
            say(
                f"  mixture per position {[[round(x, 2) for x in r] for r in f.t.lam.tolist()]}, "
                f"focus shares {s0:.3f} / {s1:.3f}"
            )
        add_rate_prior()
        inverse_prior()
        direction_prior()
        shared_background()
        content_background()
    last_weights[0] = stats[0].clone()
    if RESID is not None and "num_d" in RESID:
        global KAPPA_VEC
        rho_d = RESID["num_d"] / RESID["den_d"].clamp(min=1e-12)
        KAPPA_VEC = ((1 - rho_d) / (1 + rho_d)).clamp(min=0.02, max=1.0)
        say(
            f"  kappa_dir: residual lag-1 correlation per direction median "
            f"{float(rho_d.median()):.3f} "
            f"(min {float(rho_d.min()):.3f}, max {float(rho_d.max()):.3f}) -> weights median "
            f"{float(KAPPA_VEC.median()):.3f}, min {float(KAPPA_VEC.min()):.3f}, max "
            f"{float(KAPPA_VEC.max()):.3f}"
        )
        if opt.get("kappa_auto") != "1":
            RESID = None
    if RESID is not None and opt.get("kappa_auto") == "1":
        rho = RESID["num"] / max(RESID["den"], 1e-12)
        kappa = float(min(1.0, max(0.05, (1 - rho) / (1 + rho))))
        say(f"  kappa_auto: residual lag-1 correlation {rho:.3f} -> summary weight {kappa:.3f}")
        RESID = None
    if g0 is None:
        return None, stats
    Pd = Phi.double()
    eye = torch.eye(Pd.shape[1], device=dev, dtype=torch.float64)

    CR = causal_rows() if CAUSAL else None

    def regress(st_):
        XtX_ = Pd.T @ (st_[0].double()[:, None] * Pd)
        XtY_ = Pd.T @ st_[1].double()
        if CR is not None:  # (causal=1) the interventions, one observation each
            return (
                torch.linalg.solve(
                    XtX_ + CAUSAL_LAM * CR[0] + 1e-2 * eye, XtY_ + CAUSAL_LAM * CR[1]
                ),
                XtX_,
                XtY_,
            )
        return torch.linalg.solve(XtX_ + 1e-2 * eye, XtY_), XtX_, XtY_

    Wb, XtX, XtY = regress(stats)
    if opt.get("cavity") in ("1", "all", "objects"):
        # Cavity EM: each agent's appearance effects (and every pair involving them) re-estimated
        # from posteriors computed WITHOUT them, so a fact's summary effect can't confirm itself;
        # the bias keeps the expected summary unchanged when they are removed. (cavity=all) the same
        # for EVERY thing and all its facts (place, appearance, carrying): pair 1's glass was
        # credited with a summary effect the language model doesn't have, which then kept its
        # posterior wrong; but it cost pair 2 (the agents' places, which the language restates
        # often). (cavity=objects) every OBJECT's facts (things that don't carry several others,
        # from the units alone) plus the agents' appearances (as cavity=1).
        agents_, looks = agents_and_looks()
        if opt.get("cavity") == "objects":
            things_ = sorted({u[1] for u in D.units.units if u[0] in ("at", "looks", "gone")})
            for t_ in things_:
                if t_ not in agents_:
                    looks[t_] = [
                        j for j, u in enumerate(D.units.units) if u[0] != "with" and u[1] == t_
                    ] + [j for j, u in enumerate(D.units.units) if u[0] == "with" and t_ in u[1:3]]
            agents_ = list(agents_) + [t_ for t_ in things_ if t_ not in agents_]
        if opt.get("cavity") == "all":
            things_ = sorted({u[1] for u in D.units.units if u[0] in ("at", "looks", "gone")})
            looks = {
                t_: [j for j, u in enumerate(D.units.units) if u[0] != "with" and u[1] == t_]
                + [j for j, u in enumerate(D.units.units) if u[0] == "with" and t_ in u[1:3]]
                for t_ in things_
            }
            agents_ = things_
        mphi = ((stats[0] / stats[0].sum()) @ Phi).double()
        for a_ in agents_:
            rows = torch.zeros(Pd.shape[1], dtype=torch.bool, device=dev)
            la = torch.tensor(looks[a_], device=dev)
            rows[la] = True
            if PAIRS is not None:
                ina = torch.zeros(U, dtype=torch.bool, device=dev)
                ina[la] = True
                rows[U : U + PAIRS.shape[1]] = ina[PAIRS[0]] | ina[PAIRS[1]]
            W_c = g0.Wb.double().clone()
            W_c[-1] += mphi[rows] @ W_c[rows]
            W_c[rows] = 0
            st_c = estep_stats(Gauss(W_c.float(), g0.A, PAIRS))
            Wb_c, _, _ = regress(st_c)
            if opt.get("cavity_judge") == "1":
                # keep the cavity re-estimate only if the exact joint likelihood prefers it
                W_try = Wb.clone()
                W_try[rows] = Wb_c[rows]
                jb = fitb[: int(opt.get("judge_batches", 1))]
                s_full = exact_ll(Gauss(Wb.float(), g0.A, PAIRS), jb)
                s_cav = exact_ll(Gauss(W_try.float(), g0.A, PAIRS), jb)
                if s_cav > s_full:
                    Wb = W_try
                say(
                    f"  cavity judge, thing {a_}: plain {s_full:.4f}, cavity {s_cav:.4f} -> "
                    f"{'cavity' if s_cav > s_full else 'plain'}"
                )
            else:
                Wb[rows] = Wb_c[rows]
                say(f"  cavity: thing {a_}'s appearance effects re-estimated without themselves")
        XtX = Pd.T @ (stats[0].double()[:, None] * Pd)
        XtY = Pd.T @ stats[1].double()
    if EVSUM and EVACC is not None and float(EVACC[0].trace()) > 0:
        global VB
        VB = torch.linalg.solve(EVACC[0] + 1e-2 * torch.eye(2 * U, device=dev), EVACC[1])
        say(
            f"  event effects: |E| median {float(VB.norm(dim=1).median()):.3f}, max "
            f"{float(VB.norm(dim=1).max()):.3f} "
            f"over {2 * U} on/off features ({float(EVACC[0].trace()):.0f} arrivals)"
        )
    RtR = YtY.double() - Wb.T @ XtY - XtY.T @ Wb + Wb.T @ XtX @ Wb
    Sig = (RtR + RtR.T) / (2 * N_) + 1e-3 * torch.eye(Zf.shape[1], device=dev, dtype=torch.float64)
    ev, evec = torch.linalg.eigh(Sig)
    Sig = evec @ torch.diag(ev.clamp(min=1e-3)) @ evec.T  # (stays positive-definite after the swap)
    return Gauss(Wb.float(), torch.linalg.inv(torch.linalg.cholesky(Sig)).T.float(), PAIRS), stats


def orbit_pick(gm):
    """Orbit Pick: for each discovered symmetry, the orbit's shared role tables come from ONE
    member (the other's own counts set aside), or from both pooled, whichever the exact joint
    likelihood on a judging batch prefers. Under the symmetry the language treats the members
    alike, so one member's well-learned tables serve both; pooling would average a good
    member's tables with an untrained one's."""
    units_ = D.units.units
    judge_b = fitb[: int(opt.get("pick_batches", 1))]
    for perm in ORBIT_PERMS:
        moved_units = [j for j in range(U) if int(perm[j]) != j]
        # the two members: units naming one thing and their images
        things_in = sorted(
            {units_[j][1] for j in moved_units if units_[j][0] in ("at", "looks", "gone")}
        )
        if len(things_in) != 2:
            continue
        a_, b_ = things_in
        mem = {
            k: [
                j
                for j in moved_units
                if units_[j][0] in ("at", "looks", "gone") and units_[j][1] == k
            ]
            for k in (a_, b_)
        }
        keep_cs, keep_cc = f.t.cs.clone(), f.t.cc.clone()
        scores = {}
        for choice in ("pooled", a_, b_):
            f.t.cs, f.t.cc = keep_cs.clone(), keep_cc.clone()
            if choice != "pooled":
                drop = mem[b_] if choice == a_ else mem[a_]
                for j in drop:
                    f.t.cs[:, j] = 0
                    f.t.cc[:, j] = 0
                    f.t.cc[:, U + j] = 0
            f.project()
            scores[choice] = exact_ll(gm, judge_b) if gm is not None else exact_ll_words(judge_b)
            say(
                f"orbit pick, things {a_}<->{b_}: tables from {choice}: exact log-likelihood "
                f"{scores[choice]:.4f}"
            )
        best = max(scores, key=scores.get)
        f.t.cs, f.t.cc = keep_cs.clone(), keep_cc.clone()
        if best != "pooled":
            drop = mem[b_] if best == a_ else mem[a_]
            for j in drop:
                f.t.cs[:, j] = 0
                f.t.cc[:, j] = 0
                f.t.cc[:, U + j] = 0
        f.project()
        say(f"orbit pick, things {a_}<->{b_}: kept tables from {best}")


def without_appearances(gm, weights):
    """``gm`` with every agent's appearance effects (and all pairs involving them) removed, the
    bias keeping the expected summary under ``weights`` unchanged."""
    agents_, looks = agents_and_looks()
    rows = torch.zeros(Phi.shape[1], dtype=torch.bool, device=dev)
    for a_ in agents_:
        la = torch.tensor(looks[a_], device=dev)
        rows[la] = True
        if PAIRS is not None:
            ina = torch.zeros(U, dtype=torch.bool, device=dev)
            ina[la] = True
            rows[U : U + PAIRS.shape[1]] |= ina[PAIRS[0]] | ina[PAIRS[1]]
    mphi = (weights / weights.sum()) @ Phi
    W_c = gm.Wb.clone()
    W_c[-1] += mphi[rows] @ W_c[rows]
    W_c[rows] = 0
    return Gauss(W_c, gm.A, PAIRS)


def estep_stats_var(gm):
    """Posterior sums with the extra one for the VAR M-step (previous raw summary per state)."""
    global g, MA, mq
    keep_ = (g, MA, mq)
    g = gm
    MA = Phi @ g.Wb @ g.A
    mq = 0.5 * (MA * MA).sum(1)
    st_ = (
        torch.zeros(K, device=dev),
        torch.zeros(K, Zf.shape[1], device=dev),
        torch.zeros(K, Zf.shape[1], device=dev),
    )
    try:
        for bt in fitb:
            decode_batch_recent(bt, st_)
    finally:
        g, MA, mq = keep_
    return st_


def estep_stats(gm):
    """Posterior sums (exact, recent-change engine) under summary model ``gm``."""
    global g, MA, mq
    keep_ = (g, MA, mq)
    g = gm
    MA = Phi @ g.Wb @ g.A
    mq = 0.5 * (MA * MA).sum(1)
    st_ = (torch.zeros(K, device=dev), torch.zeros(K, Zf.shape[1], device=dev))
    try:
        for bt in fitb:
            decode_batch_recent(bt, st_)
    finally:
        g, MA, mq = keep_
    return st_


def birth_moves(g_base, it):
    """Split-and-merge EM's principle for facts with no evidence: for each agent, its appearance
    effects (and every pair involving them) replaced by the other agent's read through the agent
    swap; each candidate and the unchanged model given one EM iteration, then compared by the
    exact joint likelihood on the judging batches. Returns the model to continue from."""
    agents_, looks = agents_and_looks()
    judge_b = fitb[: int(opt.get("birth_batches", 1))]
    base, _ = em_once(g_base, it)
    best = (exact_ll(base, judge_b), "unchanged", base)
    say(
        f"birth: agents {agents_}, appearances {[looks[k] for k in agents_]}; unchanged model "
        f"after one EM iteration: {best[0]:.4f}"
    )
    for a_ in agents_:
        for b_ in agents_:
            if a_ == b_:
                continue
            for flip in (False, True):
                perm = swap_perm(a_, b_, looks, flip)
                Wsw = g_base.Wb[permuted_rows(perm)]  # the agent-swapped model
                target = torch.zeros(Phi.shape[1], dtype=torch.bool, device=dev)
                bl = torch.tensor(looks[b_], device=dev)
                target[bl] = True
                if PAIRS is not None:
                    inb = torch.zeros(U, dtype=torch.bool, device=dev)
                    inb[bl] = True
                    target[U : U + PAIRS.shape[1]] = inb[PAIRS[0]] | inb[PAIRS[1]]
                W2 = torch.where(target[:, None], Wsw, g_base.Wb)
                cand, _ = em_once(Gauss(W2, g_base.A, PAIRS), it)
                v = exact_ll(cand, judge_b)
                say(
                    f"  birth candidate: thing {b_}'s appearances from thing {a_}'s through the "
                    f"swap (crossed {flip}), after one EM iteration: {v:.4f}"
                )
                if v > best[0] + float(opt.get("birth_margin", 0.01)):
                    best = (v, f"thing {b_} from {a_} (crossed {flip})", cand)
    say(f"birth: kept {best[1]} ({best[0]:.4f})")
    return best[2]


# --- EM on the summary model alone (em=N): exact joint posteriors on the fit episodes, then a
# weighted regression of the summaries on each state's features (pairs if features=pairs) ------
def var_mstep(st_):
    """(var=1) The predictive summary model z_t = P z_{t-1} + W phi(s_t) + noise: P (summary x
    summary) and W (features x summary) from the joint normal equations; the state enters only
    through phi, so its posterior sums suffice: sum_t z_{t-1} z_{t-1}^T and sum_t z_{t-1} z_t^T are
    observed, sum_t gamma_t(s) z_{t-1} is the extra posterior sum. Returns (P, Gauss in innovation
    space). Every batch's z is then set to the innovation z_t - P z_{t-1}."""
    Pd = Phi.double()
    A11 = VARC["PP"]
    A12 = st_[2].double().T @ Pd  # dz x F
    A22 = Pd.T @ (st_[0].double()[:, None] * Pd)
    B1 = VARC["PZ"]
    B2 = Pd.T @ st_[1].double()
    A = torch.cat([torch.cat([A11, A12], 1), torch.cat([A12.T, A22], 1)], 0)
    B = torch.cat([B1, B2], 0)
    reg = torch.eye(A.shape[0], device=dev, dtype=torch.float64) * 1e-2
    Th = torch.linalg.solve(A + reg, B)  # (dz + F) x dz
    Pm, Wb_ = Th[: A11.shape[0]].T, Th[A11.shape[0] :]
    RtR_ = VARC["ZZ"] - Th.T @ B - B.T @ Th + Th.T @ A @ Th
    Sig_ = (RtR_ + RtR_.T) / (2 * VARC["N"]) + 1e-3 * torch.eye(
        RtR_.shape[0], device=dev, dtype=torch.float64
    )
    ev_, evec_ = torch.linalg.eigh(Sig_)
    Sig_ = evec_ @ torch.diag(ev_.clamp(min=1e-3)) @ evec_.T
    gm = Gauss(Wb_.float(), torch.linalg.inv(torch.linalg.cholesky(Sig_)).T.float(), PAIRS)
    for bt in fitb + score:
        bt.z = bt.zraw - bt.zprev @ Pm.float().T
    ev_P = torch.linalg.eigvals(Pm).abs()
    say(
        f"  predictive summary model: persistence eigenvalues max {float(ev_P.max()):.3f}, median "
        f"{float(ev_P.median()):.3f}, mean |P| diagonal {float(Pm.diagonal().abs().mean()):.3f}"
    )
    return Pm, gm


for _si, _sopt in enumerate(STAGES):
    if _si > 0:
        # STAGE BOUNDARY: what a fresh process does after loading this point's saved state, in the
        # same order (the fit object carries on in memory; its saved form is all of f.__dict__)
        opt = dict(_sopt)
        summary_kind = opt.get("summary", "fit")
        tables_src = f"stage {_si}"
        last_weights[0] = None  # (module state a new process starts without)
        KAPPA_VEC, RESID = None, None
        shared_background()
        content_background()
        s0, s1 = (f.sig / f.sig.sum()).tolist()
        rebuild_focus()
        g = None if summary_kind == "none" else g
        g = apply_interv(g)
        MA, mq = None, None
        if g is not None:
            MA = Gauss.features(views, g.pairs) @ g.Wb @ g.A
            mq = 0.5 * (MA * MA).sum(1)
        say(
            f"=== stage {_si + 1} of {len(STAGES)}: "
            + " ".join(f"{k}={v}" for k, v in _sopt.items() if k in STAGE_KEYS)
        )
        inverse_prior(log=True)
        direction_prior(log=True)
        shared_background()
        content_background()
        if EVENT and getattr(f, "Tev", None) is None:
            f.Tev = event_prior()
        if opt.get("stage_decode") == "1":
            score_now("decode")
    elif len(STAGES) > 1:
        say(
            f"=== stage 1 of {len(STAGES)}: "
            + " ".join(f"{k}={v}" for k, v in _sopt.items() if k in STAGE_KEYS)
        )
    n_em = int(opt.get("em", 0))
    if n_em:
        PAIRS = torch.triu_indices(U, U, 1, device=dev) if opt.get("features") == "pairs" else None
        Phi = Gauss.features(views, PAIRS)
        Zf = torch.cat([bt.z[bt.real] for bt in fitb])
        YtY, N_ = Zf.T @ Zf, len(Zf)
        if PAIRS is not None:
            PI_ = torch.full((U, U), -1, dtype=torch.long, device=dev)
            PI_[PAIRS[0], PAIRS[1]] = torch.arange(PAIRS.shape[1], device=dev)
            PI_[PAIRS[1], PAIRS[0]] = torch.arange(PAIRS.shape[1], device=dev)
        if g is not None and g.pairs is None and PAIRS is not None:  # a linear start
            g = Gauss(
                torch.cat(
                    [g.Wb[:-1], torch.zeros(PAIRS.shape[1], g.Wb.shape[1], device=dev), g.Wb[-1:]]
                ),
                g.A,
                PAIRS,
            )
        if opt.get("orbit_pick") == "1" and opt.get("orbit") == "1":
            orbit_pick(g)
        if opt.get("kind") == "1":
            kind_tie()
        if opt.get("summary_init") == "anchored" and g is None:
            # ANCHORED LATENT START: the words know the LABELS but are weak (a summary model fitted
            # to the
            # words' posteriors decodes ~28% on pair 1); the summaries alone know the STRUCTURE but
            # not the
            # labels (a latent fit explains them well but decodes ~0%: a scrambled labelling). So:
            # fit the
            # summary model to the words' posteriors (linear), then run the summaries-only latent EM
            # FROM it
            # (one start, no flattening), keeping the words' labelling while the summaries sharpen
            # it.
            from grounding.align.latent import fit_latent, prune

            st_w = (torch.zeros(K, device=dev), torch.zeros(K, Zf.shape[1], device=dev))
            for bt in fitb:
                decode_batch_recent(bt, st_w)
            Pl_ = Gauss.features(views, None).double()
            XtX_ = Pl_.T @ (st_w[0].double()[:, None] * Pl_)
            XtY_ = Pl_.T @ st_w[1].double()
            Wl_ = torch.linalg.solve(
                XtX_ + 1e-2 * torch.eye(Pl_.shape[1], device=dev, dtype=torch.float64), XtY_
            )
            RtR_ = YtY.double() - Wl_.T @ XtY_ - XtY_.T @ Wl_ + Wl_.T @ XtX_ @ Wl_
            Sig_ = (RtR_ + RtR_.T) / (2 * N_) + 1e-3 * torch.eye(
                Zf.shape[1], device=dev, dtype=torch.float64
            )
            ev_, evec_ = torch.linalg.eigh(Sig_)
            Sig_ = evec_ @ torch.diag(ev_.clamp(min=1e-3)) @ evec_.T
            g_w = Gauss(Wl_.float(), torch.linalg.inv(torch.linalg.cholesky(Sig_)).T.float(), None)
            zl_ = torch.cat([b.z[b.real] for b in fitb])
            vl_, pl_ = prune(*D.unit_prior())
            lat_ = fit_latent(
                zl_,
                vl_,
                pl_,
                iterations=int(opt.get("latent_its", 60)),
                restarts=1,
                seed=cfg.seed,
                init=g_w,
                temp0=float(opt.get("latent_temp", 1.0)),
            )
            g = lat_.gauss
            say(
                f"anchored latent start: summary model from the words' posteriors, refined on the "
                f"summaries "
                f"alone (loglik {lat_.loglik:.4f})"
            )
            if opt.get("latent_split") == "1":
                f.gauss = g
                f.split(fitb, say)
                g = f.gauss
                say("  then split moves")
            if g.pairs is None and PAIRS is not None:
                g = Gauss(
                    torch.cat(
                        [
                            g.Wb[:-1],
                            torch.zeros(PAIRS.shape[1], g.Wb.shape[1], device=dev),
                            g.Wb[-1:],
                        ]
                    ),
                    g.A,
                    PAIRS,
                )
            MA = Phi @ g.Wb @ g.A
            mq = 0.5 * (MA * MA).sum(1)
            score_now("anchored start")
        if opt.get("summary_init") == "latent" and g is None:
            # (fallback for cold starts) the first summary model from the SUMMARIES ALONE: a latent
            # fit over
            # the frame stream's distribution of states (no words, no matching: one fit per pair,
            # shared by
            # every candidate matching), optionally followed by split moves (latent_split=1)
            from grounding.align.latent import fit_latent, prune

            zl_ = torch.cat([b.z[b.real] for b in fitb])
            vl_, pl_ = prune(*D.unit_prior())
            lat_ = fit_latent(
                zl_, vl_, pl_, iterations=int(opt.get("latent_its", 60)), restarts=4, seed=cfg.seed
            )
            g = lat_.gauss
            say(f"summary model from the summaries alone: loglik {lat_.loglik:.4f}")
            if opt.get("latent_split") == "1":
                f.gauss = g
                f.split(fitb, say)
                g = f.gauss
                say("  then split moves")
            if g.pairs is None and PAIRS is not None:
                g = Gauss(
                    torch.cat(
                        [
                            g.Wb[:-1],
                            torch.zeros(PAIRS.shape[1], g.Wb.shape[1], device=dev),
                            g.Wb[-1:],
                        ]
                    ),
                    g.A,
                    PAIRS,
                )
            MA = Phi @ g.Wb @ g.A
            mq = 0.5 * (MA * MA).sum(1)
            score_now("summary from summaries")
        if opt.get("summary_init") == "words" and g is None:
            # the first summary model, from the WORDS' posteriors (no summary yet): exact posterior
            # sums with the words alone, then the same weighted regression as the M-step
            st_w = (torch.zeros(K, device=dev), torch.zeros(K, Zf.shape[1], device=dev))
            for bt in fitb:
                decode_batch_recent(bt, st_w)
            Pd_ = Phi.double()
            XtX_ = Pd_.T @ (st_w[0].double()[:, None] * Pd_)
            XtY_ = Pd_.T @ st_w[1].double()
            if CAUSAL:  # (causal=1) the interventions, one observation each
                CR0 = causal_rows()
                Wb_ = torch.linalg.solve(
                    XtX_
                    + CAUSAL_LAM * CR0[0]
                    + 1e-2 * torch.eye(Pd_.shape[1], device=dev, dtype=torch.float64),
                    XtY_ + CAUSAL_LAM * CR0[1],
                )
            else:
                Wb_ = torch.linalg.solve(
                    XtX_ + 1e-2 * torch.eye(Pd_.shape[1], device=dev, dtype=torch.float64), XtY_
                )
            RtR_ = YtY.double() - Wb_.T @ XtY_ - XtY_.T @ Wb_ + Wb_.T @ XtX_ @ Wb_
            Sig_ = (RtR_ + RtR_.T) / (2 * N_) + 1e-3 * torch.eye(
                Zf.shape[1], device=dev, dtype=torch.float64
            )
            ev_, evec_ = torch.linalg.eigh(Sig_)
            Sig_ = evec_ @ torch.diag(ev_.clamp(min=1e-3)) @ evec_.T
            g = Gauss(Wb_.float(), torch.linalg.inv(torch.linalg.cholesky(Sig_)).T.float(), PAIRS)
            if opt.get("init_split") == "1":
                # the old fit's key ingredient: split moves on the summary model, here on one
                # already LABELLED
                # by the words (linear form), so facts with no effect yet (hunger) get a chance
                Pl_ = Gauss.features(views, None).double()
                XtXl = Pl_.T @ (st_w[0].double()[:, None] * Pl_)
                XtYl = Pl_.T @ st_w[1].double()
                Wl_ = torch.linalg.solve(
                    XtXl + 1e-2 * torch.eye(Pl_.shape[1], device=dev, dtype=torch.float64), XtYl
                )
                f.gauss = Gauss(Wl_.float(), g.A, None)
                f.split(fitb, say)
                gl_ = f.gauss
                g = Gauss(
                    torch.cat(
                        [
                            gl_.Wb[:-1],
                            torch.zeros(PAIRS.shape[1], gl_.Wb.shape[1], device=dev),
                            gl_.Wb[-1:],
                        ]
                    ),
                    gl_.A,
                    PAIRS,
                )
                say("  then split moves on the words-labelled summary model")
            MA = Phi @ g.Wb @ g.A
            mq = 0.5 * (MA * MA).sum(1)
            say("summary model initialised from the words' posteriors")
            score_now("summary from words")
            if opt.get("init_select") == "1" and selb is not None:
                # (cheap contest) the method's own held-out score straight after the summary model
                # is
                # fitted from the words, before any joint round; init_only=1 then skips the rounds
                keep_kv = KAPPA_VEC
                KAPPA_VEC = None
                try:
                    sj0, sw0 = exact_ll(g, selb), exact_ll_words(selb)
                finally:
                    KAPPA_VEC = keep_kv
                say(f"SELECTINIT: joint {sj0:.4f} words {sw0:.4f}")
                if opt.get("init_only") == "1":
                    n_em = 0
        if "ar" in opt and g is not None:
            # Predictive summaries: the language model's summary anticipates (hunger drifts back up
            # while
            # an agent is still normal), so its LEVEL mixes the present with expectations. Model
            # each
            # summary given the previous one, z_t = rho z_{t-1} + (1 - rho)(state effect) + noise:
            # the
            # slow drift is carried by z_{t-1}, the state is read from the innovation. Exact in this
            # engine: the summary model is refitted to y_t = z_t - rho z_{t-1} (y_0 = (1 - rho)
            # z_0).
            rho_ar_ = float(opt["ar"])
            for bt in fitb + score:
                zprev = torch.cat([bt.z[:1], bt.z[:-1]], 0)
                y_ = bt.z - rho_ar_ * zprev
                y_[0] = (1 - rho_ar_) * bt.z[0]
                bt.y = y_
            STATS_FROM_Y = True
            try:
                st0 = estep_stats(g)  # posteriors under the raw-summary model, sums of innovations
            finally:
                STATS_FROM_Y = False
            for bt in fitb + score:
                bt.z = bt.y
            Zf = torch.cat([bt.z[bt.real] for bt in fitb])
            YtY, N_ = Zf.T @ Zf, len(Zf)
            Pd_ = Phi.double()
            XtX_ = Pd_.T @ (st0[0].double()[:, None] * Pd_)
            XtY_ = Pd_.T @ st0[1].double()
            Wb_ = torch.linalg.solve(
                XtX_ + 1e-2 * torch.eye(Pd_.shape[1], device=dev, dtype=torch.float64), XtY_
            )
            RtR_ = YtY.double() - Wb_.T @ XtY_ - XtY_.T @ Wb_ + Wb_.T @ XtX_ @ Wb_
            Sig_ = (RtR_ + RtR_.T) / (2 * N_) + 1e-3 * torch.eye(
                Zf.shape[1], device=dev, dtype=torch.float64
            )
            ev_, evec_ = torch.linalg.eigh(Sig_)
            Sig_ = evec_ @ torch.diag(ev_.clamp(min=1e-3)) @ evec_.T
            g = Gauss(Wb_.float(), torch.linalg.inv(torch.linalg.cholesky(Sig_)).T.float(), PAIRS)
            MA = Phi @ g.Wb @ g.A
            mq = 0.5 * (MA * MA).sum(1)
            say(f"summary model refitted to innovations (rho {rho_ar_})")
            score_now("AR start")
        if opt.get("var") == "1" and g is not None:
            # raw summaries and the previous ones kept; observed second moments for the VAR M-step
            for bt in fitb + score:
                if not hasattr(bt, "zraw"):
                    zr_ = (
                        bt.z if not hasattr(bt, "y") else bt.z
                    )  # (with ar= the batches already hold y)
                    bt.zraw = zr_
                bt.zprev = torch.cat([torch.zeros_like(bt.zraw[:1]), bt.zraw[:-1]], 0)
            VARC = {"N": float(sum(int(bt.real.sum()) for bt in fitb))}
            Zr_ = torch.cat([bt.zraw[bt.real] for bt in fitb]).double()
            Zp_ = torch.cat([bt.zprev[bt.real] for bt in fitb]).double()
            VARC.update(PP=Zp_.T @ Zp_, PZ=Zp_.T @ Zr_, ZZ=Zr_.T @ Zr_)
            del Zr_, Zp_
            VAR_ON = True
            st_v = estep_stats_var(g)
            Pm_, g = var_mstep(st_v)
            MA = Phi @ g.Wb @ g.A
            mq = 0.5 * (MA * MA).sum(1)
            score_now("VAR start")
        birth_at = {int(x) for x in opt.get("birth_at", "").split(",") if x}
        for it in range(n_em):
            if it + 1 in birth_at:
                g = birth_moves(g, it)
            elif g is None:  # (summary=none) the word tables alone: no summary model learned
                em_once(None, it)
            else:
                g_em, st_em = em_once(g, it)
                if VAR_ON:  # the summary model from the predictive (VAR) M-step instead
                    Pm_, g = var_mstep(st_em)
                else:
                    g = g_em
                g = apply_interv(g)
            if g is not None:
                MA = Phi @ g.Wb @ g.A
                mq = 0.5 * (MA * MA).sum(1)
            score_now(f"EM iteration {it + 1}")
            if opt.get("select_every") == "1" and selb is not None:
                # (for stopping rules) the method's own truth-free signals after every round: exact
                # log-likelihood per sentence on the selection episodes, joint (plain summary
                # weight)
                # and words only; logged with the round's accuracy, so rules can be tuned offline
                keep_kv = KAPPA_VEC
                KAPPA_VEC = None
                try:
                    sj = exact_ll(g, selb) if g is not None else float("nan")
                    sw = exact_ll_words(selb)
                finally:
                    KAPPA_VEC = keep_kv
                say(f"SELECTROUND {it + 1}: joint {sj:.4f} words {sw:.4f}")
            if "out" in opt:  # the learned word model and summary model, for later decodes
                st_out = {k: v for k, v in f.__dict__.items() if k not in ("D", "focus_mask")}
                st_out["gauss"] = g
                if VB is not None:
                    st_out["VB"] = VB
                torch.save({"fit": st_out}, opt["out"])


# --- the matching search's selection score (select=1): the engine's own exact log-likelihood per
# sentence on the selection episodes (held out from fitting and scoring), with no labels. Joint
# with the plain summary weight (a proper likelihood, so candidate matchings compare), and words
# only.
if "decode_dump" in opt:
    # (package equivalence check) one fit batch decoded with the final state: posterior sums,
    # predictions and
    # sampled histories, saved for grounding.align.exact.decode to reproduce
    if "Phi" not in globals():
        Phi = Gauss.features(views, getattr(g, "pairs", None)) if g is not None else None
    st_d = (torch.zeros(K, device=dev), torch.zeros(K, fitb[0].z.shape[-1], device=dev))
    Tm_d, Be_d = fitb[0].real.shape
    smp_d = {
        "n": cfg.update_paths,
        "node": torch.zeros(Be_d, cfg.update_paths, Tm_d, dtype=torch.long, device=dev),
        "moved": torch.zeros(Be_d, cfg.update_paths, Tm_d, dtype=torch.bool, device=dev),
        "gen": torch.Generator(device=dev).manual_seed(4242),
    }
    pr_d = decode_batch_recent(fitb[0], st_d, samples=smp_d)
    torch.save(
        {
            "stats": st_d,
            "preds": pr_d,
            "node": smp_d["node"],
            "moved": smp_d["moved"],
            "fit": {k: v for k, v in f.__dict__.items() if k not in ("D", "focus_mask")},
            "gauss": g,
            "kappa": kappa,
            "chunk": chunk,
            "update_paths": cfg.update_paths,
        },
        opt["decode_dump"],
    )
    say(f"decode dump saved to {opt['decode_dump']}")


if opt.get("latent_names") == "1":
    # READ-OFF (latent names): for each thing and place, the word its facts' state tables favour
    # most
    # (counts summed over positions and over the facts that involve it), against the other names'.
    # The given matching is printed beside it for diagnosis only; nothing above used it.
    units_r = D.units.units
    cs_ = f.t.cs.float().sum(0)  # U x V: state-table word counts, summed over positions

    def _read(cols):
        v = cs_[cols].sum(0)
        top = torch.topk(v, 3)
        return [
            (D.lang.words[int(i)], round(float(x / v.sum()), 3))
            for x, i in zip(top.values, top.indices, strict=False)
        ]

    th_ids = sorted({u[1] for u in units_r if u[0] in ("at", "looks", "gone")})
    for k_, th_ in enumerate(th_ids):
        cols = [j for j, u in enumerate(units_r) if u[0] in ("at", "looks", "gone") and u[1] == th_]
        given = (
            D.lang.words[M_GIVEN.things[k_]]
            if k_ < len(M_GIVEN.things) and M_GIVEN.things[k_] >= 0
            else "?"
        )
        say(
            f"READOFF thing {th_} (slot {k_}): top words {_read(cols)}; given matching names it "
            f"{given}"
        )
    pl_ids = sorted({u[2] for u in units_r if u[0] == "at" and len(u) > 2})
    for k_, pl_ in enumerate(pl_ids):
        cols = [j for j, u in enumerate(units_r) if u[0] == "at" and len(u) > 2 and u[2] == pl_]
        given = (
            D.lang.words[M_GIVEN.places[k_]]
            if k_ < len(M_GIVEN.places) and M_GIVEN.places[k_] >= 0
            else "?"
        )
        say(
            f"READOFF place {pl_} (slot {k_}): top words {_read(cols)}; given matching names it "
            f"{given}"
        )


if opt.get("select") == "1":
    if "Phi" not in globals():
        PAIRS = getattr(g, "pairs", None) if g is not None else None
        Phi = Gauss.features(views, PAIRS)
    keep_kv = KAPPA_VEC
    KAPPA_VEC = None
    try:
        ll_joint = exact_ll(g, selb) if g is not None else float("nan")
        ll_words = exact_ll_words(selb)
    finally:
        KAPPA_VEC = keep_kv
    say(
        f"SELECT matching {sys.argv[4]}: joint log-likelihood per sentence {ll_joint:.4f} "
        f"(summary weight {kappa}), words only {ll_words:.4f}"
    )
