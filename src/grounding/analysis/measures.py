"""The scoring stage: every per-pair measure the registered tests read that needs the truth
(pre-registration §2.2, §4.2-4.3). It runs after a pair's reading is fixed and cannot change it,
and, like every scorer, only once the pre-registration firewall allows the condition.

    uv run python -m grounding.analysis.measures runs/<condition>/pair-000 [name] [--fits]

For a pair aligned by the exact method (``grounding.align.exact.run``, output ``align/<name>``):

- **The true reading** in the method's own terms: which word names each thing and each place the
  method found in the frames (from the hidden drawing key and the vocabulary), and the reading the
  search selected.
- **Swaps:** for every exchange of two same-kind entities, whether the selected reading is swapped
  (each has the other's word), unswapped (each its own) or not counted (§4.3); and for every
  ordered same-kind pair (i, j), whether the reading gives i the word of j, for (d).
- **Within-pair naming** (§4.3): per held-out sentence, whether it is decoded to the true state or
  to its image under the exchange (each up to the world's automorphisms that keep the exchange's
  two entities in place); per episode, which naming wins; the share of episodes taking the
  majority naming (exact symmetries) and the share of sentences decoded to the image (near-
  symmetries).
- **Screening record** (§4.2): the rank, by count mismatch, of the true reading and of its image
  under every automorphism and every exchange; whether each was within the search's reach (one
  swap from a reading the search fitted, replayed from its decisions) and whether it was tested.
- **Graph coverage** (§4.2): the share of the changes seen in held-out observation episodes that
  the world graph contains.
- **Fits from scratch** (``--fits``, the GPU): the objective diagnostic (§4.2: the true reading
  fitted by the search's own code and settings, against the selected reading; a search failure if
  the selected one trails by more than 3 standard errors of the paired difference, §5.3 (d)), and
  the resolution fits of §5.3 (a2) where registered (``RESOLUTION``).

Everything is written to ``analysis/measures-<name>.json``. The fits reuse the search's world graph
and cancellation matrix (saved beside its summary), so they reproduce the search's own fits.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from grounding.align.decipher import DecipherConfig, GridDecipherer, GridMatching
from grounding.analysis.labels import load_key, load_lang_labels
from grounding.analysis.score import (
    _compose,
    _obs_world_spec,
    _world_spec,
    lang_truth,
    relabel_states,
    symmetry_group,
)
from grounding.render.grid.frames import GridKey, place_cells
from grounding.render.grid.frames import decode as read_grid
from grounding.render.state.vector import decode as read_frame
from grounding.runs.conditions import check_can_analyse
from grounding.runs.record import read_record
from grounding.sim.symmetry import Relabel, automorphisms
from grounding.sim.world import World, state_to_array
from grounding.sim.worlds import make_world

# §5.3 (a2): which pairs get resolution fits, and the exchange each fits. Grid video: the agent
# swap on the first 2 pairs of each ladder, flow and object level and the first 10 of overlap level
# 1; state vectors: the first 10 exact-symmetry pairs; and every pair of the strongest levels, with
# the exchange its world breaks.
RESOLUTION: dict[str, tuple[range, tuple[str, str]]] = {
    **{f"ladder-{i}": (range(2), ("A", "B")) for i in (1, 2, 3)},
    **{f"flow-{i}": (range(2), ("A", "B")) for i in (1, 2)},
    **{f"objects-{i}": (range(2), ("A", "B")) for i in (1, 2)},
    "overlap-1": (range(10), ("A", "B")),
    "exact-symmetries": (range(10), ("A", "B")),
    "ladder-4": (range(15), ("meadow", "tower")),
    "flow-3": (range(15), ("meadow", "tower")),
    "objects-3": (range(15), ("bead", "pin")),
    "intervention-3": (range(10), ("A", "B")),
}
# ladder 4, flow 3 and objects 3 also take part in the agent-swap measurement (their first 2 pairs)
AGENT_TOO = {"ladder-4": range(2), "flow-3": range(2), "objects-3": range(2)}
BASELINE_PAIRS = 3  # §4.2: the objective diagnostic on the first 3 pairs of every condition
FAIL_Z = 3.0  # §5.3 (d): a search failure trails the true reading by more than 3 standard errors


# -- the true reading ------------------------------------------------------------------------------
def entity_slots(D, pair: Path) -> tuple[list[tuple[str, int]], list[int]]:
    """Which entity each thing the method found is, as (kind, index) in the observation world
    ("agents" or "objects"), and which place each of its places is. Read from the hidden key."""
    data = pair / "data"
    key = load_key(data)
    obs_world = _obs_world(pair)
    u = D.units
    ents = [("agents", i) for i in range(len(obs_world.agents))]
    ents += [("objects", j) for j in range(len(obs_world.objects))]
    if "grid" in key:
        gk = GridKey.from_dict(key["grid"])
        n_ch = u.shape[2]
        chans = [set(a) for a in gk.agent] + [{c for c in o if c >= 0} for o in gk.obj]
        things = [ents[chans.index({v % n_ch for v in t})] for t in u.things]
        places = []
        for p in range(u.places):
            cell = u.place_of_cell.index(p)
            places.append(
                next(
                    q for q in range(len(obs_world.places)) if cell in place_cells(obs_world, q, gk)
                )
            )
        return things, places
    meaning = _vector_meaning(obs_world, key["obs_slots"])
    things = []
    for t in u.things:
        votes = [meaning[v][0] for v in t if meaning[v][0] is not None]
        things.append(max(set(votes), key=votes.count))
    places = []
    for p in range(u.places):
        vals = [
            v
            for desc, mem in zip(u.units, u.members, strict=True)
            if desc[0] == "at" and desc[2] == p
            for v in mem
        ]
        votes = [meaning[v][1] for v in vals if meaning[v][1] is not None]
        places.append(max(set(votes), key=votes.count))
    return things, places


def _vector_meaning(world: World, slots: dict) -> list[tuple]:
    """For each state-vector value: ((kind, entity) or None, place or None), from the layout of
    ``grounding.render.state.vector`` and the pair's hidden shuffle."""
    inv = Relabel(tuple(slots["agents"]), tuple(slots["objects"]), tuple(slots["places"])).inverse()
    a, p = len(world.agents), len(world.places)
    out: list[tuple] = []
    for slot in range(a):
        e = ("agents", inv.agents[slot])
        out += [(e, inv.places[k]) for k in range(p)] + [(None, None), (None, None)]
    for slot in range(len(world.objects)):
        e = ("objects", inv.objects[slot])
        out += [(e, inv.places[k]) for k in range(p)]  # at a place
        out += [(e, None)] * a  # held
        out += [(e, inv.places[k]) for k in range(p)]  # broken at a place
        out += [(e, None)]  # gone
    return out


def word_ids(pair: Path, world: World) -> dict[str, int]:
    """Each named entity of the language world: its word's token number."""
    data = pair / "data"
    words = json.loads((data / "lang_tokens.json").read_text(encoding="utf-8"))
    stems = load_key(data)["lang"]["stems"]
    idx = {w: i for i, w in enumerate(words)}
    names = list(world.agents) + list(world.objects) + list(world.places)
    return {n: idx[stems[n]] for n in names if n in stems and stems[n] in idx}


def true_reading(D, pair: Path) -> tuple[GridMatching, list, list]:
    """The true reading in the method's terms: for each found thing and place, the word of the
    entity it is (-1 where the language world lacks it); with the slots' entities."""
    things, places = entity_slots(D, pair)
    obs_world, lang_world = _obs_world(pair), _lang_world(pair)
    w = word_ids(pair, lang_world)
    names = {"agents": obs_world.agents, "objects": obs_world.objects}
    t = tuple(w.get(names[k][i], -1) for k, i in things)
    pl = tuple(w.get(obs_world.places[q], -1) for q in places)
    return GridMatching(t, pl), things, places


# -- swaps and confusions --------------------------------------------------------------------------
def _slot_words(reading: GridMatching, things, places) -> dict[tuple[str, int], int]:
    out = {e: reading.things[k] for k, e in enumerate(things)}
    out |= {("places", q): reading.places[k] for k, q in enumerate(places)}
    return out


def swaps(reading, truth, things, places, world: World) -> dict:
    """For every exchange of two same-kind entities: "swapped", "unswapped" or "not counted"
    (§4.3); and for every ordered same-kind pair, whether the reading gives i the word of j."""
    got = _slot_words(reading, things, places)
    want = _slot_words(truth, things, places)
    kinds = {"agents": world.agents, "objects": world.objects, "places": world.places}
    exchanges, gives = {}, {}
    for kind, names in kinds.items():
        present = [i for i in range(len(names)) if (kind, i) in got]
        for i, j in itertools.combinations(present, 2):
            ei, ej = (kind, i), (kind, j)
            if want[ei] < 0 or want[ej] < 0:
                state = "not counted"  # the language has no word for one of the two
            elif got[ei] == want[ej] and got[ej] == want[ei]:
                state = "swapped"
            elif got[ei] == want[ei] and got[ej] == want[ej]:
                state = "unswapped"
            else:
                state = "not counted"
            exchanges[f"{names[i]}-{names[j]}"] = state
        for i, j in itertools.permutations(present, 2):
            ei, ej = (kind, i), (kind, j)
            gives[f"{names[i]}->{names[j]}"] = bool(want[ej] >= 0 and got[ei] == want[ej])
    return {"exchanges": exchanges, "gives_word_of": gives}


def transposition(world: World, a: str, b: str) -> Relabel:
    """The relabelling exchanging two same-kind entities, named."""
    ida = list(range(len(world.agents)))
    ido = list(range(len(world.objects)))
    idp = list(range(len(world.places)))
    for perm, names in ((ida, world.agents), (ido, world.objects), (idp, world.places)):
        if a in names and b in names:
            i, j = names.index(a), names.index(b)
            perm[i], perm[j] = j, i
            return Relabel(tuple(ida), tuple(ido), tuple(idp))
    raise ValueError(f"{a} and {b} are not two entities of one kind")


def _action(r: Relabel, world: World, a: str, b: str) -> str | None:
    """Whether ``r`` keeps the two named entities in place, swaps them, or neither."""
    for perm, names in ((r.agents, world.agents), (r.objects, world.objects),
                        (r.places, world.places)):  # fmt: skip
        if a in names:
            i, j = names.index(a), names.index(b)
            if perm[i] == i and perm[j] == j:
                return "keep"
            if perm[i] == j and perm[j] == i:
                return "swap"
            return None
    return None


def naming(world: World, group, a: str, b: str, predicted, truth, episodes, reading_swapped):
    """§4.3's within-pair measures for the exchange of ``a`` and ``b``: each sentence decoded to
    the true state or to its image under the exchange, each up to the automorphisms that keep the
    two in place (an image under one that swaps them counts as the image)."""
    tau = transposition(world, a, b)
    cands = list(group) + [_compose(g, tau) for g in group]
    keep, swap = np.zeros(len(truth), bool), np.zeros(len(truth), bool)
    for h in cands:
        act = _action(h, world, a, b)
        if act is None:
            continue
        hit = np.all(predicted == relabel_states(world, h, truth), axis=1)
        if act == "keep":
            keep |= hit
        else:
            swap |= hit
    informative = keep ^ swap  # decoded to exactly one of the two namings
    k_s, s_s = keep & informative, swap & informative
    per_ep = {}
    for e in np.unique(episodes):
        m = episodes == e
        nk, ns = int(k_s[m].sum()), int(s_s[m].sum())
        per_ep[int(e)] = "keep" if nk > ns else "swap" if ns > nk else None
    own = "swap" if reading_swapped else "keep"
    names = [v if v is not None else own for v in per_ep.values()]
    major = max(names.count("keep"), names.count("swap")) / len(names) if names else float("nan")
    n_inf = int(informative.sum())
    return {
        "sentences_informative": n_inf,
        "decoded_to_image": float(s_s.sum() / n_inf) if n_inf else float("nan"),
        "episodes": len(names),
        "majority_naming_share": major,
        "consistent": bool(major >= 0.95),
    }


# -- screening record ------------------------------------------------------------------------------
def _image(truth: GridMatching, things, places, r: Relabel) -> GridMatching | None:
    """The true reading relabelled by ``r``: each found entity gets the true word of its image."""
    want = _slot_words(truth, things, places)
    perm = {"agents": r.agents, "objects": r.objects, "places": r.places}
    try:
        t = tuple(want[(k, perm[k][i])] for k, i in things)
        p = tuple(want[("places", perm["places"][q])] for q in places)
    except KeyError, IndexError:
        return None
    return GridMatching(t, p)


def _swap(m: GridMatching, i: int, j: int) -> GridMatching:
    v = list(m.things) + list(m.places)
    v[i], v[j] = v[j], v[i]
    n = len(m.things)
    return GridMatching(tuple(v[:n]), tuple(v[n:]))


def replay(ranked: list, decisions: list, passes: int) -> list[tuple[GridMatching, list]]:
    """The search's current best at each pass, with the swaps it tested there, replayed from its
    logged decisions (``grounding.align.exact.search.search``)."""
    best, out = ranked[0], []
    for p in range(1, passes + 1):
        here = [d for d in decisions if d["pass"] == p]
        if not here:
            out.append((best, []))
            break
        checks = [d for d in here if d.get("verify")]
        here = [d for d in here if not d.get("verify")]
        tested = [tuple(d["swap"]) for d in here if d["verdict"] != "settled"]
        out.append((best, tested))
        if checks:  # (verified passes) the swaps the pass applied after its check
            kept = [tuple(s) for s in checks[0]["applied"]]
        else:
            kept = [
                tuple(d["swap"]) for d in here if d["verdict"] in ("keep", "undecided: swapped")
            ]
        used, new = set(), best
        for i, j in kept:
            if i in used or j in used:
                continue
            used |= {i, j}
            new = _swap(new, i, j)
        if new == best:
            break
        best = new
    else:  # every pass changed the reading: the search fits the last one after its passes
        out.append((best, []))
    return out


def screening(
    D, truth, things, places, world: World, group, summary: dict, passes: int, top: int
) -> dict:
    """§4.2's screening record. A reading is within the search's reach if the search fitted it, or
    if it is one swap from a reading the search fitted and among the ``top`` best-ranked readings
    (the search only tries swaps into that pool)."""
    ranked = sorted(D.matchings(), key=D.count_mismatch)
    pool = set(ranked[:top])
    rank = {m: k for k, m in enumerate(ranked)}
    steps = replay(ranked, summary["decisions"], passes)
    final = GridMatching(tuple(summary["matching"]["things"]), tuple(summary["matching"]["places"]))
    n_slots = len(truth.things) + len(truth.places)
    reach, tested = set(), set()
    for best, sw in steps:
        reach.add(best)
        reach |= {_swap(best, i, j) for i, j in itertools.combinations(range(n_slots), 2)} & pool
        tested |= {_swap(best, i, j) for i, j in sw}
    images = {"identity": truth}
    for g in group:
        if not g.is_identity:
            images[f"automorphism {g.describe(world)}"] = _image(truth, things, places, g)
    for names in (world.agents, world.objects, world.places):
        for a, b in itertools.combinations(names, 2):
            images[f"exchange {a}-{b}"] = _image(truth, things, places, transposition(world, a, b))
    rec = {}
    for label, m in images.items():
        if m is None:
            continue
        rec[label] = {"rank": rank.get(m), "within_reach": m in reach, "tested": m in tested,
                      "selected": m == final}  # fmt: skip
    # the replay must end where the search did, or the reach and tested flags mean nothing
    return {"replay_matches_search": steps[-1][0] == final, "candidates": len(ranked),
            "images": rec}  # fmt: skip


# -- graph coverage --------------------------------------------------------------------------------
@torch.no_grad()
def graph_coverage(D, G, obs) -> dict:
    """The share of changes between consecutive held-out observation frames (staying included)
    that the world graph contains, and the share of held-out frames whose state it has."""
    dev = D.dev
    codes = []
    for i in range(0, len(obs.frames), 65536):
        v = D.view(torch.tensor(obs.frames[i : i + 65536], dtype=torch.float32, device=dev))
        codes.append((v.round().long() * G.bits).sum(1))
    codes = torch.cat(codes)
    graph_codes = (G.views.round().long() * G.bits).sum(1)
    order = torch.argsort(graph_codes)
    sc = graph_codes[order]
    pos = torch.searchsorted(sc, codes).clamp(max=len(sc) - 1)
    state = torch.where(sc[pos] == codes, order[pos], torch.full_like(pos, -1))
    ep = torch.tensor(
        np.searchsorted(obs.episode_start, np.arange(len(obs.frames)), side="right") - 1, device=dev
    )
    held = torch.tensor(obs.held_out, device=dev)[ep]
    pairs = (ep[1:] == ep[:-1]) & held[:-1]
    a, b = state[:-1][pairs], state[1:][pairs]
    K = G.K
    edges = torch.unique(G.src.long() * K + G.dst.long())
    known = (a >= 0) & (b >= 0)
    code = a.clamp(min=0) * K + b.clamp(min=0)
    hit = known & (edges[torch.searchsorted(edges, code).clamp(max=len(edges) - 1)] == code)
    return {
        "held_out_changes": int(pairs.sum()),
        "changes_in_graph": float(hit.float().mean()),
        "frames_in_graph": float((state[held] >= 0).float().mean()),
    }


# -- fits from scratch -----------------------------------------------------------------------------
def _fit_kw(exact: dict) -> dict:
    return {k: exact[k] for k in ("kappa", "chunk", "cache", "sampler", "fused", "estep")}


def episode_scores(P, m, exact: dict):
    """Matching ``m`` fitted from scratch by the search's own code and settings; each held-aside
    episode's log-likelihood and sentence count."""
    from grounding.align.exact.search import fit_matching, held_out_episodes

    f, dec, g = fit_matching(P, m, log=lambda s: None, **_fit_kw(exact))
    return held_out_episodes(dec, g, P.select)


def compare(ll_a, ll_b, n) -> dict:
    """Reading a against reading b on the same held-aside episodes: the difference in nats per
    sentence and its standard error (a paired bootstrap over episodes, as the search's test)."""
    from grounding.align.exact.search import margin_test

    d, se, _ = margin_test(ll_a, ll_b, n, z=FAIL_Z)
    return {"difference": d, "se": se}


# -- the pair --------------------------------------------------------------------------------------
def _lang_world(pair: Path) -> World:
    """The language stream's own world (for the scrambled control, the scrambled world: its
    entities are the base world's, and accuracy is scored up to the base world's group)."""
    return make_world(**_world_spec(pair))


def _obs_world(pair: Path) -> World:
    if read_record(pair / "data").config.get("obs_world"):
        return make_world(**_obs_world_spec(pair))
    return _lang_world(pair)


def _decoded(pair: Path, folder: Path, world: World):
    """The selected reading's decoded state at every scored sentence, the true state, and each
    sentence's episode."""
    data = pair / "data"
    key = load_key(data)
    if "grid" in key:
        gkey = GridKey.from_dict(key["grid"])

        def read(f):
            return read_grid(world, f, gkey)
    else:
        s = key["obs_slots"]
        shuffle = Relabel(tuple(s["agents"]), tuple(s["objects"]), tuple(s["places"]))

        def read(f):
            return read_frame(world, f, shuffle)

    with np.load(folder / "finalist-0.npz") as z:
        frames, positions = z["frames"], z["positions"]
    truth = lang_truth(data, positions)
    predicted = np.stack([state_to_array(read(f)) for f in frames])
    labels = load_lang_labels(data)
    row = np.searchsorted(labels.sentences[:, 4], positions, side="right") - 1
    episodes = labels.sentences[row, 0]
    return predicted, truth, episodes


def _decipher_config(folder: Path) -> DecipherConfig:
    cfg = read_record(folder).config["decipher"]
    names = {f.name for f in fields(DecipherConfig)}
    return DecipherConfig(**{
        k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items() if k in names
    })  # fmt: skip


def measure_pair(
    pair: Path,
    name: str = "exact",
    fits: bool = False,
    exchanges: list[tuple[str, str]] | None = None,
    device: str = "cuda",
    k: int | None = None,
    log=print,
    prepared=None,
) -> dict:
    """Every scoring-stage measure of ``align/<name>``, written to
    ``analysis/measures-<name>.json``.
    ``exchanges``: the two-entity exchanges whose within-pair naming is measured (default: every
    same-kind exchange). ``fits``: run the fits from scratch (the objective diagnostic when the
    selected reading isn't the truth, or on the condition's first pairs; the resolution fits where
    ``RESOLUTION`` registers them). ``k``: the pair's number (default: from its folder's name)."""
    pair = Path(pair)
    condition = pair.parent.name
    check_can_analyse(condition)
    k = int(pair.name.split("-")[-1]) if k is None else k
    folder = pair / "align" / name
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    record = read_record(folder).config
    exact = record["exact"]
    if exact.get("torch_deterministic"):  # the same arithmetic as the search's own fits
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.utils.deterministic.fill_uninitialized_memory = False
    cfg = _decipher_config(folder)
    # ``prepared``: the search's own prepared pieces, from the same process (the same graph, batches
    # and prior as rebuilt below; log entry 143)
    D = prepared.D if prepared is not None else GridDecipherer(pair, cfg, device)
    lang_world, obs_world = _lang_world(pair), _obs_world(pair)
    truth, things, places = true_reading(D, pair)
    selected = GridMatching(
        tuple(summary["matching"]["things"]), tuple(summary["matching"]["places"])
    )
    group = symmetry_group(pair)
    out: dict = {
        "pair": pair.name,
        "condition": condition,
        "name": name,
        "true_reading": {"things": list(truth.things), "places": list(truth.places)},
        "selected_reading": {"things": list(selected.things), "places": list(selected.places)},
        "selected_is_true": selected == truth,
        "swaps": swaps(selected, truth, things, places, obs_world),
    }
    exch = out["swaps"]["exchanges"]

    # within-pair naming (one-world conditions; the overlap sweep is scored on shared facts)
    if not read_record(pair / "data").config.get("obs_world"):
        predicted, true_states, episodes = _decoded(pair, folder, lang_world)
        todo = exchanges or [tuple(e.split("-")) for e in exch]
        out["naming"] = {
            f"{a}-{b}": naming(
                lang_world,
                group,
                a,
                b,
                predicted,
                true_states,
                episodes,
                exch.get(f"{a}-{b}") == "swapped",
            )  # fmt: skip
            for a, b in todo
        }
    out["screening"] = screening(
        D,
        truth,
        things,
        places,
        obs_world,
        automorphisms(obs_world),
        summary,
        exact["passes"],
        exact["top"],
    )

    # the search's shared pieces, rebuilt from what it saved: the graph (for coverage) and, for the
    # fits, the batches and the cancellation matrix
    from grounding.align.exact.search import prepare
    from grounding.data.load import load_obs

    support, cancel = folder / "support.pt", folder / "cancel.pt"
    P = prepared or prepare(
        D,
        tau=exact["tau"],
        support_cache=support if support.exists() else None,
        cancel=torch.load(cancel, weights_only=False) if cancel.exists() else None,
        cancel_args={
            "n": exact["cancel_n"],
            "n_ctx": exact["cancel_ctx"],
            "ctx_sent": exact["cancel_sent"],
        },  # fmt: skip
        log=lambda s: None,
    )
    out["graph_coverage"] = graph_coverage(D, P.G, load_obs(pair / "data"))

    if fits:
        sel_file = folder / "select.npz"
        if sel_file.exists():
            with np.load(sel_file) as z:
                ll_sel, n = z["ll"], z["n"]
        else:
            ll_sel, n = episode_scores(P, selected, exact)
        cache = {selected: ll_sel}
        cold_file = folder / "cold.npz"
        if cold_file.exists():  # the search's own fits from scratch (the same fits; entry 143)
            with np.load(cold_file) as z:
                for key in z.files:
                    th, pl = key.split(";")
                    mk = GridMatching(
                        tuple(int(x) for x in th.split(",")), tuple(int(x) for x in pl.split(","))
                    )
                    cache.setdefault(mk, z[key])

        def scores(m):
            if m not in cache:
                log(f"[measures] fitting {m} from scratch")
                cache[m] = episode_scores(P, m, exact)[0]
            return cache[m]

        if selected != truth or k < BASELINE_PAIRS:
            c = compare(scores(selected), scores(truth), n)
            # a reading that is the truth's image under the world's symmetry group is correct, so
            # never a search failure, whatever its score (pre-registration §5.3 (d); log entry 145)
            images = {_image(truth, things, places, g) for g in group}
            c["image_of_truth"] = selected in images
            c["search_failure"] = bool(
                c["difference"] < -FAIL_Z * c["se"] and not c["image_of_truth"]
            )
            out["objective_diagnostic"] = c
        res = []
        if condition in RESOLUTION and k in RESOLUTION[condition][0]:
            res.append(RESOLUTION[condition][1])
        if condition in AGENT_TOO and k in AGENT_TOO[condition]:
            res.append(("A", "B"))
        out["resolution"] = {}
        for a, b in res:
            img = _image(truth, things, places, transposition(obs_world, a, b))
            c = compare(scores(img), scores(truth), n)  # D: the image minus the truth
            out["resolution"][f"{a}-{b}"] = c
    dest = pair / "analysis"
    dest.mkdir(exist_ok=True)
    (dest / f"measures-{name}.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8"
    )
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pair", type=Path)
    p.add_argument("name", nargs="?", default="exact")
    p.add_argument("--fits", action="store_true", help="the fits from scratch (GPU)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    out = measure_pair(a.pair, a.name, a.fits, device=a.device)
    print(json.dumps({k: v for k, v in out.items() if k != "screening"}, indent=1, default=str))


if __name__ == "__main__":
    main()
