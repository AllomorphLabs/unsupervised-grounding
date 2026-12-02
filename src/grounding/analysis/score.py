"""Scoring an alignment against the ground truth.

    uv run python -m grounding.analysis.score runs/pilot/pair-000 --kind model

For each held-out sentence end, the selected restart maps the language point
into the observation space, and its nearest held-out frame (by cosine) is
taken as the prediction. The prediction is right if that frame's true state
is the state the sentence describes: the start state for an opening sentence,
otherwise the state after the sentence's step.

Reported, for the selected restart and for every restart:

- ``exact``: share of predictions whose whole state is right.
- ``modulo_symmetry``: share right up to some symmetry of the world.
- ``by_symmetry``: for each symmetry, the share of predictions equal to the
  true state relabelled by it. For the agent swap, comparing this with the
  identity says whether the pair's mapping swapped the agents.
- ``components``: share right for each part of the state (each agent's place
  and hunger, each object's location), which is far from zero even when
  ``exact`` is.
- ``chance``: the same scores with predictions shuffled among sentences.

The condition must pass the pre-registration firewall first.

``--kind decipher`` scores ``grounding.align.decipher`` instead: each finalist's decoded frame at
every held-out sentence end is read back into a state (with the pair's hidden slot shuffle, or for
grid video its hidden drawing key) and
compared with the truth in the same way. The selected finalist is the result; the others are
reported alongside, so wrong matchings' accuracy is visible too.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from grounding.align.run import AlignConfig, load_fitted, points, sample_episodes
from grounding.analysis.labels import load_key, load_lang_labels, load_obs_labels
from grounding.render.grid.frames import GridKey
from grounding.render.grid.frames import decode as read_grid
from grounding.render.lang.grammar import KINDS
from grounding.render.state.vector import decode as read_frame
from grounding.runs.conditions import check_can_analyse
from grounding.runs.record import read_record
from grounding.sim.symmetry import Relabel, automorphisms
from grounding.sim.world import AT, BROKEN, HELD, World, state_from_array, state_to_array
from grounding.sim.worlds import make_world


def lang_truth(data_dir: Path, positions: np.ndarray) -> np.ndarray:
    """The true state each sentence end describes, as state arrays."""
    labels = load_lang_labels(data_dir)
    starts = labels.sentences[:, 4]
    row = np.searchsorted(starts, positions, side="right") - 1
    episode, step, kind = (labels.sentences[row, i] for i in (0, 1, 2))
    index = np.where(kind == KINDS.index("intro"), 0, step + 1)
    return labels.states[labels.state_start[episode] + index]


def obs_truth(data_dir: Path, positions: np.ndarray) -> np.ndarray:
    return load_obs_labels(data_dir).states[positions]


@torch.no_grad()
def nearest(queries: torch.Tensor, targets: torch.Tensor, chunk: int = 4096) -> np.ndarray:
    """Index of each query's nearest target by cosine similarity."""
    t = torch.nn.functional.normalize(targets, dim=-1)
    out = []
    for i in range(0, len(queries), chunk):
        q = torch.nn.functional.normalize(queries[i : i + chunk], dim=-1)
        out.append((q @ t.T).argmax(1).cpu())
    return torch.cat(out).numpy()


def relabel_states(world: World, r: Relabel, states: np.ndarray) -> np.ndarray:
    return np.stack([state_to_array(r.state(state_from_array(world, s))) for s in states])


def components(world: World) -> dict[str, list[int]]:
    """Columns of a state array belonging to each part of the state."""
    n = len(world.agents)
    out = {f"{a} place": [i] for i, a in enumerate(world.agents)}
    out |= {f"{a} hungry": [n + i] for i, a in enumerate(world.agents)}
    out |= {
        f"{o} location": [2 * n + 2 * i, 2 * n + 2 * i + 1] for i, o in enumerate(world.objects)
    }
    return out


def shared_facts(lang_world: World, obs_world: World):
    """For the overlap sweep (H4; decision 33): a projection of either world's state arrays onto the
    facts both worlds share, and the shared entities. Entities are matched by name. A place only
    one world has becomes -1, so a prediction that puts something there counts as wrong."""
    agents = [a for a in lang_world.agents if a in obs_world.agents]
    objects = [o for o in lang_world.objects if o in obs_world.objects]
    places = [p for p in lang_world.places if p in obs_world.places]
    if agents != list(lang_world.agents) or agents != list(obs_world.agents):
        raise ValueError("the overlap sweep keeps the agents the same in both worlds")

    def project(world: World, states: np.ndarray) -> np.ndarray:
        n = len(world.agents)
        place = np.array([places.index(p) if p in places else -1 for p in world.places])
        cols = [place[states[:, i]] for i in range(n)]  # agent places
        cols += [states[:, n + i] for i in range(n)]  # hunger
        for o in objects:
            i = world.objects.index(o)
            kind, idx = states[:, 2 * n + 2 * i], states[:, 2 * n + 2 * i + 1]
            on_place = (kind == AT) | (kind == BROKEN)
            where = np.where(kind == HELD, idx, -1)
            cols += [kind, np.where(on_place, place[np.clip(idx, 0, None)], where)]
        return np.stack(cols, axis=1)

    shared = {"agents": agents, "objects": objects, "places": places}
    return project, shared


def shared_components(shared: dict) -> dict[str, list[int]]:
    """Columns of a projected state array belonging to each shared part of the state."""
    n = len(shared["agents"])
    out = {f"{a} place": [i] for i, a in enumerate(shared["agents"])}
    out |= {f"{a} hungry": [n + i] for i, a in enumerate(shared["agents"])}
    out |= {
        f"{o} location": [2 * n + 2 * i, 2 * n + 2 * i + 1] for i, o in enumerate(shared["objects"])
    }
    return out


def score_predictions(
    world: World,
    group: list[Relabel],
    predicted: np.ndarray,
    truth: np.ndarray,
    project=None,
    parts_of: dict[str, list[int]] | None = None,
) -> dict:
    """``project`` (from ``shared_facts``) maps ``truth`` and its relabelled images onto the facts
    shared with the observation world, when the two streams come from different worlds;
    ``predicted`` must then already be projected, and ``parts_of`` gives the shared components."""
    images = {r.describe(world): relabel_states(world, r, truth) for r in group}
    if project is not None:
        truth = project(world, truth)
        images = {k: project(world, v) for k, v in images.items()}
    exact = np.all(predicted == truth, axis=1)
    by_symmetry = {k: float(np.all(predicted == v, axis=1).mean()) for k, v in images.items()}
    modulo = np.any([np.all(predicted == v, axis=1) for v in images.values()], axis=0)
    parts = {
        name: float(np.all(predicted[:, cols] == truth[:, cols], axis=1).mean())
        for name, cols in (parts_of or components(world)).items()
    }
    return {
        "exact": float(exact.mean()),
        "modulo_symmetry": float(modulo.mean()),
        "by_symmetry": by_symmetry,
        "components": parts,
    }


def score_pair(
    pair: Path, kind: str, cfg: AlignConfig, device: str | None = None, name: str | None = None
) -> dict:
    pair = Path(pair)
    condition = pair.parent.name
    check_can_analyse(condition)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = pair / "data"
    key = load_key(data)
    world = make_world(**_world_spec(pair))
    if list(world.agents) != key["world"]["agents"]:
        raise ValueError("world in the run record doesn't match the pair's key")
    if "obs_world" in key:
        raise NotImplementedError(
            "the streams come from different worlds (overlap sweep); scoring on the facts both "
            "worlds share isn't built yet (docs/world-design.md)"
        )
    group = symmetry_group(pair)

    lang, obs = points(pair, kind, cfg, dev, sample_episodes(pair, cfg)["score"])
    if not (lang.held_out.all() and obs.held_out.all()):
        raise ValueError("scoring must use held-out episodes only")
    truth = lang_truth(data, lang.position)
    frame_states = obs_truth(data, obs.position)

    summary = json.loads(
        (pair / "align" / (name or kind) / "summary.json").read_text(encoding="utf-8")
    )
    rng = np.random.default_rng(0)
    results = []
    for r in summary["restarts"]:
        fitted = load_fitted(
            pair / "align" / (name or kind) / f"restart-{r['restart']:02d}.pt", dev
        )
        mapped = fitted.to_obs(lang.x)
        frames = fitted.norm_y(obs.x.to(dev))
        predicted = frame_states[nearest(mapped, frames)]
        row = {"restart": r["restart"], "score": r["score"]}
        row |= score_predictions(world, group, predicted, truth)
        row["chance"] = score_predictions(
            world, group, predicted[rng.permutation(len(predicted))], truth
        )
        results.append(row)

    out = {
        "condition": condition,
        "kind": kind,
        "selected": summary["selected"],
        "symmetries": [r.describe(world) for r in group],
        "sentences": len(truth),
        "frames": len(frame_states),
        "result": results[summary["selected"]],
        "restarts": results,
    }
    dest = pair / "analysis"
    dest.mkdir(exist_ok=True)
    (dest / f"score-{name or kind}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def score_decipher(pair: Path, name: str = "decipher") -> dict:
    pair = Path(pair)
    condition = pair.parent.name
    check_can_analyse(condition)
    data = pair / "data"
    key = load_key(data)
    world = make_world(**_world_spec(pair))
    if list(world.agents) != key["world"]["agents"]:
        raise ValueError("world in the run record doesn't match the pair's key")
    obs_world, project, shared = world, None, None
    if "obs_world" in key:
        # Overlap sweep: frames are read in the observation world, and scored on shared facts.
        obs_world = make_world(**_obs_world_spec(pair))
        project, shared = shared_facts(world, obs_world)
    if "grid" in key:
        gkey = GridKey.from_dict(key["grid"])

        def read(f):
            return read_grid(obs_world, f, gkey)
    else:
        slots = key["obs_slots"]
        shuffle = Relabel(tuple(slots["agents"]), tuple(slots["objects"]), tuple(slots["places"]))

        def read(f):
            return read_frame(obs_world, f, shuffle)

    group = symmetry_group(pair)
    folder = pair / "align" / name
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    results = []
    for row in summary["finalists"]:
        with np.load(folder / f"finalist-{row['finalist']}.npz") as z:
            frames, positions = z["frames"], z["positions"]
        truth = lang_truth(data, positions)
        predicted = np.stack([state_to_array(read(f)) for f in frames])
        parts = None
        if project is not None:
            predicted, parts = project(obs_world, predicted), shared_components(shared)
        out = {"finalist": row["finalist"], "score": row["score"]}
        out |= score_predictions(world, group, predicted, truth, project, parts)
        out["chance"] = score_predictions(
            world, group, predicted[rng.permutation(len(predicted))], truth, project, parts
        )
        results.append(out)
    report = {
        "condition": condition,
        "kind": "decipher",
        "selected": summary["selected"],
        "symmetries": [r.describe(world) for r in group],
        "sentences": len(truth),
        "shared_facts": shared,
        "result": results[summary["selected"]],
        "finalists": results,
    }
    dest = pair / "analysis"
    dest.mkdir(exist_ok=True)
    (dest / f"score-{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def symmetry_group(pair: Path) -> list[Relabel]:
    """The symmetries accuracy is scored up to: the pair's world's automorphisms, except for

    - the scrambled-world control, scored up to its base world's (technical decision 38). In a
      scrambled world every relabelling is a symmetry, so its own group would count every reading
      as correct; the base world's keeps "accuracy up to symmetry" the same measure as in the
      condition it is compared with (H2);
    - the overlap sweep, whose two streams come from different worlds: scored up to every
      relabelling generated by either world's automorphisms (``two_world_group``), since neither
      stream can tell apart the entities its own world treats alike."""
    spec = _world_spec(pair)
    if spec["name"] == "scrambled":
        spec["name"] = spec.pop("base", "ring")
    lang_world = make_world(**spec)
    if read_record(pair / "data").config.get("obs_world"):
        return two_world_group(lang_world, make_world(**_obs_world_spec(pair)))
    return automorphisms(lang_world)


def _compose(a: Relabel, b: Relabel) -> Relabel:
    """``a`` after ``b``."""
    return Relabel(
        tuple(a.agents[i] for i in b.agents),
        tuple(a.objects[i] for i in b.objects),
        tuple(a.places[i] for i in b.places),
    )


def _translate(r: Relabel, src: World, dst: World) -> Relabel | None:
    """A relabelling of ``src``'s entities as one of ``dst``'s, matching entities by name and
    fixing those ``dst`` alone has; None if it moves a shared entity onto one ``dst`` lacks."""
    perms = []
    for kind, perm in (("agents", r.agents), ("objects", r.objects), ("places", r.places)):
        names_s, names_d = getattr(src, kind), getattr(dst, kind)
        out = []
        for i, name in enumerate(names_d):
            if name not in names_s:
                out.append(i)
                continue
            image = names_s[perm[names_s.index(name)]]
            if image not in names_d:
                return None
            out.append(names_d.index(image))
        perms.append(tuple(out))
    return Relabel(*perms)


def two_world_group(lang_world: World, obs_world: World) -> list[Relabel]:
    """For a pair whose streams come from different worlds (the overlap sweep): every relabelling
    of the language world's entities generated by the language world's automorphisms and the
    observation world's (matched by name), the identity first."""
    gens = list(automorphisms(lang_world))
    for r in automorphisms(obs_world):
        t = _translate(r, obs_world, lang_world)
        if t is not None:
            gens.append(t)
    identity = Relabel(
        tuple(range(len(lang_world.agents))),
        tuple(range(len(lang_world.objects))),
        tuple(range(len(lang_world.places))),
    )
    group, frontier = [identity], [identity]
    seen = {identity}
    while frontier:
        nxt = []
        for g in frontier:
            for s in gens:
                c = _compose(s, g)
                if c not in seen:
                    seen.add(c)
                    group.append(c)
                    nxt.append(c)
        frontier = nxt
    return group


def _world_spec(pair: Path) -> dict:
    config = read_record(pair / "data").config
    return {"name": config["world"], **config.get("world_args", {})}


def _obs_world_spec(pair: Path) -> dict:
    """The observation stream's world, when it differs (overlap sweep)."""
    config = read_record(pair / "data").config
    name = config.get("obs_world") or config["world"]
    args = config.get("obs_world_args")
    return {"name": name, **(config.get("world_args", {}) if args is None else args)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pair", type=Path)
    p.add_argument("--kind", choices=("model", "raw", "decipher"), required=True)
    p.add_argument("--config", type=Path, default=Path("configs/pilot-align.yaml"))
    p.add_argument("--device", default=None)
    p.add_argument("--name", default=None, help="results folder under align/ (default: kind)")
    args = p.parse_args()
    if args.kind == "decipher":
        out = score_decipher(args.pair, args.name or "decipher")
        print(json.dumps(out["result"], indent=2))
        return
    cfg = AlignConfig.from_yaml(args.config)
    out = score_pair(args.pair, args.kind, cfg, args.device, args.name)
    print(json.dumps(out["result"], indent=2))


if __name__ == "__main__":
    main()
