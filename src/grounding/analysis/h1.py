"""H1, that the language model encodes world state: the measures of technical decision 40.

    uv run python -m grounding.analysis.h1 runs/pilot-lured/pair-000 --lang-model lang-ps

For one pair's language model, three measures, each read from held-out episodes only:

- **State probes.** At every sentence end, the model's hidden state at each layer, and the true
  world state after the sentence's step. One probe per fact (each agent's place and hunger, each
  object's location), fitted on sentence ends from training episodes and scored by accuracy on
  held-out ones: linear (multinomial logistic regression with a small fixed L2 penalty), at every
  layer, and two-layer, at the last. Only the last layer's linear probe is tested.
- **The continuation test** (after Vafa et al., 2024, scored as rates). Prefixes of held-out
  episodes that end where a step ends, so that the next sentence reports the next event. Pairs
  of them in two kinds: *same-state* (two histories, one true state) and *different-state* (one
  fact differs, and the base world's next-event distributions differ by a total variation of at
  least ``told_apart``, so that a perfect model of the base world would tell them apart). For
  each prefix, the model's probability of every sentence that could come next from either
  state, renormalised over that set; a pair is told apart if the two distributions' total
  variation is at least ``told_apart``. Compression is the share of same-state pairs not told
  apart, distinction the share of different-state pairs told apart, and the rate is their mean.
  The pairs are chosen by the base world's dynamics in every condition (for the scrambled world,
  its base).
- **Causal consequences,** by the model's own predictions rather than a fitted probe: after each
  held-out sentence reporting a drop, the model's probability that the next sentence says the
  dropped object breaks. The prediction is right if that probability is above one half exactly
  when the object did break.

Nothing here is used by the alignment. It reads the pair's hidden labels and key, so it runs
only where results may be looked at (``grounding.runs.conditions``).

Writes ``<pair>/analysis/h1-<lang model>.json``.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from grounding.align.run import ALIGN_PARTS
from grounding.analysis.labels import load_key, load_lang_labels
from grounding.analysis.score import _world_spec, components, lang_truth
from grounding.data.load import load_lang
from grounding.data.tokens import STOP
from grounding.models.train import load_model
from grounding.render.lang.grammar import KINDS, Language
from grounding.render.lang.vocab import Vocab
from grounding.runs.conditions import check_can_analyse
from grounding.runs.record import make_record, read_record
from grounding.runs.seeds import part_rngs
from grounding.sim.world import AT, BROKEN, HELD, World, actions, state_from_array, transitions
from grounding.sim.worlds import make_world


@dataclass(frozen=True)
class H1Config:
    train_points: int = 20000  # sentence ends from training episodes, for fitting probes
    test_points: int = 10000  # sentence ends from held-out episodes, for scoring them
    l2: float = 1e-4  # linear probes' penalty, on standardised inputs
    linear_iters: int = 200
    mlp_hidden: int = 256
    mlp_epochs: int = 30
    pairs: int = 1000  # continuation-test pairs of each kind
    told_apart: float = 0.1  # total variation at which a pair counts as told apart
    drops: int = 2000  # held-out drop sentences for the consequence measure, at most
    batch: int = 64


# --- the model's states at sentence ends ---


@torch.no_grad()
def sentence_states(
    data_dir: Path, model: nn.Module, episodes: np.ndarray, batch: int = 32
) -> tuple[torch.Tensor, np.ndarray]:
    """Every layer's hidden state at every sentence end of ``episodes``: shape (layers + 1,
    points, width), and each point's token position in the stream."""
    s = load_lang(data_dir)
    starts = np.append(s.episode_start, len(s.tokens))
    stop = s.words.index(STOP)
    device = next(model.parameters()).device
    xs, pos = [], []
    for i in range(0, len(episodes), batch):
        eps = episodes[i : i + batch]
        spans = [(starts[e], starts[e + 1]) for e in eps]
        t = max(b - a for a, b in spans)
        x = torch.full((len(eps), t), model.pad, dtype=torch.int64)
        for j, (a, b) in enumerate(spans):
            x[j, : b - a] = torch.from_numpy(s.tokens[a:b].astype(np.int64))
        h = model.hidden(x.to(device)).float().cpu()
        for j, (a, b) in enumerate(spans):
            rows = np.flatnonzero(s.tokens[a:b] == stop)
            xs.append(h[:, j, rows])
            pos.append(a + rows)
    return torch.cat(xs, 1), np.concatenate(pos)


def fact_values(world: World, states: np.ndarray) -> dict[str, np.ndarray]:
    """Each fact's value per state, as one integer (an object's location: kind and index)."""
    out = {}
    for name, cols in components(world).items():
        v = states[:, cols].astype(np.int64)
        out[name] = v[:, 0] if len(cols) == 1 else v[:, 0] * 64 + (v[:, 1] + 1)
    return out


# --- probes ---


def _classes(y_train: np.ndarray, y_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    values = np.unique(np.concatenate([y_train, y_test]))
    return np.searchsorted(values, y_train), np.searchsorted(values, y_test), len(values)


def linear_probe(x_tr, y_tr, x_te, y_te, cfg: H1Config, seed: int) -> float:
    """Held-out accuracy of multinomial logistic regression on standardised inputs."""
    torch.manual_seed(seed)
    a, b, k = _classes(y_tr, y_te)
    mean, std = x_tr.mean(0), x_tr.std(0).clamp_min(1e-6)
    xa, xb = (x_tr - mean) / std, (x_te - mean) / std
    ya = torch.from_numpy(a)
    w = torch.zeros(xa.shape[1], k, requires_grad=True)
    bias = torch.zeros(k, requires_grad=True)
    opt = torch.optim.LBFGS([w, bias], max_iter=cfg.linear_iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xa @ w + bias, ya) + cfg.l2 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return float(((xb @ w + bias).argmax(1).numpy() == b).mean())


def mlp_probe(x_tr, y_tr, x_te, y_te, cfg: H1Config, seed: int) -> float:
    """Held-out accuracy of a two-layer probe."""
    torch.manual_seed(seed)
    a, b, k = _classes(y_tr, y_te)
    mean, std = x_tr.mean(0), x_tr.std(0).clamp_min(1e-6)
    xa, xb = (x_tr - mean) / std, (x_te - mean) / std
    ya = torch.from_numpy(a)
    net = nn.Sequential(
        nn.Linear(xa.shape[1], cfg.mlp_hidden), nn.ReLU(), nn.Linear(cfg.mlp_hidden, k)
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=cfg.l2)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(cfg.mlp_epochs):
        for idx in torch.randperm(len(xa), generator=gen).split(512):
            opt.zero_grad()
            F.cross_entropy(net(xa[idx]), ya[idx]).backward()
            opt.step()
    with torch.no_grad():
        return float((net(xb).argmax(1).numpy() == b).mean())


def state_probes(
    world: World,
    h_tr: torch.Tensor,
    s_tr: np.ndarray,
    h_te: torch.Tensor,
    s_te: np.ndarray,
    cfg: H1Config,
    seed: int,
) -> dict:
    """Linear probes at every layer, two-layer probes at the last, and the commonest-value
    baseline, per fact."""
    ftr, fte = fact_values(world, s_tr), fact_values(world, s_te)
    out = {"linear": {}, "two_layer": {}, "commonest": {}}
    for name in ftr:
        out["linear"][name] = [
            linear_probe(h_tr[layer], ftr[name], h_te[layer], fte[name], cfg, seed)
            for layer in range(h_tr.shape[0])
        ]
        out["two_layer"][name] = mlp_probe(h_tr[-1], ftr[name], h_te[-1], fte[name], cfg, seed)
        values, counts = np.unique(ftr[name], return_counts=True)
        out["commonest"][name] = float((fte[name] == values[counts.argmax()]).mean())
    out["tested"] = {name: v[-1] for name, v in out["linear"].items()}
    return out


# --- scoring candidate next sentences with the model ---


@torch.no_grad()
def next_sentence_logprobs(
    model: nn.Module, prefix: np.ndarray, candidates: list[np.ndarray]
) -> np.ndarray:
    """log P(candidate | prefix) for each candidate token sequence, by teacher forcing."""
    device = next(model.parameters()).device
    seqs = [np.concatenate([prefix, c]) for c in candidates]
    t = max(len(s) for s in seqs)
    x = torch.full((len(seqs), t), model.pad, dtype=torch.int64)
    for j, s in enumerate(seqs):
        x[j, : len(s)] = torch.from_numpy(s.astype(np.int64))
    logp = F.log_softmax(model(x.to(device)).float(), -1).cpu()
    out = np.empty(len(candidates))
    n = len(prefix)
    for j, c in enumerate(candidates):
        idx = torch.arange(n - 1, n - 1 + len(c))
        out[j] = float(logp[j, idx, torch.from_numpy(c.astype(np.int64))].sum())
    return out


class Renderer:
    """Turns events and facts into the pair's own token numbers (reads its hidden key)."""

    def __init__(self, world: World, data_dir: Path):
        key = load_key(data_dir)["lang"]
        vocab = Vocab(
            key["stems"], key["suffixes"], {k: tuple(v) for k, v in key["inflections"].items()}
        )
        self.lang = Language(world, vocab)
        words = load_lang(data_dir).words
        self.index = {w: i for i, w in enumerate(words)}
        self.stop = self.index[STOP]

    def tokens(self, sentence) -> np.ndarray:
        return np.array([self.index[m] for m in sentence] + [self.stop], dtype=np.int64)

    def event(self, e) -> np.ndarray:
        return self.tokens(self.lang.event(e))

    def breaks(self, obj: int) -> np.ndarray:
        return self.tokens(tuple(self.lang._object(obj) + self.lang._word("break", "now")))


# --- step boundaries in held-out episodes ---


def boundaries(data_dir: Path, episodes: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """(episode, end position, state) for every point in ``episodes`` where a step's sentences
    end and the next step's event sentence follows: the prefix is the episode up to and
    including the end position."""
    labels = load_lang_labels(data_dir)
    s = load_lang(data_dir)
    sent = labels.sentences
    ends = np.append(sent[1:, 4], len(s.tokens)) - 1  # each sentence's last token (its stop)
    ep_start = set(s.episode_start.tolist())
    event = KINDS.index("event")
    out = []
    keep = set(int(e) for e in episodes)
    for i in range(len(sent) - 1):
        ep, step = int(sent[i, 0]), int(sent[i, 1])
        if ep not in keep or int(sent[i + 1, 0]) != ep:
            continue
        nxt_step, nxt_kind = int(sent[i + 1, 1]), int(sent[i + 1, 2])
        if nxt_kind == event and nxt_step == step + 1 and int(ends[i]) + 1 not in ep_start:
            state = labels.states[labels.state_start[ep] + step + 1]
            out.append((ep, int(ends[i]), state))
    return out


def next_events(world: World, state) -> dict:
    """The world's distribution over the next event (hunger changes marginalised out)."""
    out: dict = {}
    for (e, _), p in transitions(world, state).items():
        out[e] = out.get(e, Fraction(0)) + p
    return out


def _tv(p: dict, q: dict) -> float:
    """Total variation between two next-event distributions."""
    return float(sum(abs(p.get(e, 0) - q.get(e, 0)) for e in p.keys() | q.keys()) / 2)


def _possible(world: World, state) -> list:
    return [e for a in range(len(world.agents)) for e, _ in actions(world, state, a)]


def continuation_test(
    model, world: World, base: World, data_dir: Path, episodes, cfg: H1Config, rng
) -> dict:
    s = load_lang(data_dir)
    starts = dict(zip(range(len(s.episode_start)), s.episode_start.tolist(), strict=True))
    points = boundaries(data_dir, episodes)
    render = Renderer(world, data_dir)
    facts = components(base)

    by_state: dict[bytes, list[int]] = {}
    for i, (_, _, st) in enumerate(points):
        by_state.setdefault(st.tobytes(), []).append(i)
    same = [
        (a, b)
        for group in by_state.values()
        for a, b in zip(group, group[1:], strict=False)
        if points[a][0] != points[b][0]
    ]
    # Different-state candidates: states equal in every fact but one.
    buckets: dict[tuple, list[int]] = {}
    for i, (_, _, st) in enumerate(points):
        for f, cols in facts.items():
            buckets.setdefault((f, np.delete(st, cols).tobytes()), []).append(i)
    candidates = [
        (a, b)
        for group in buckets.values()
        for a, b in zip(group, group[1:], strict=False)
        if not np.array_equal(points[a][2], points[b][2])
    ]
    different = []
    for k in rng.permutation(len(candidates)):
        a, b = candidates[k]
        da = next_events(base, state_from_array(base, points[a][2]))
        db = next_events(base, state_from_array(base, points[b][2]))
        if _tv(da, db) >= cfg.told_apart:  # a perfect model of the base world tells them apart
            different.append((a, b))
            if len(different) == cfg.pairs:
                break
    same = [same[i] for i in rng.permutation(len(same))[: cfg.pairs]]

    def tv(a: int, b: int) -> float:
        sa, sb = (state_from_array(world, points[i][2]) for i in (a, b))
        events = list(dict.fromkeys(_possible(world, sa) + _possible(world, sb)))
        cands = [render.event(e) for e in events]
        dists = []
        for i in (a, b):
            ep, end, _ = points[i]
            prefix = s.tokens[starts[ep] : end + 1]
            lp = next_sentence_logprobs(model, prefix, cands)
            p = np.exp(lp - lp.max())
            dists.append(p / p.sum())
        return float(0.5 * np.abs(dists[0] - dists[1]).sum())

    same_tv = np.array([tv(a, b) for a, b in same])
    diff_tv = np.array([tv(a, b) for a, b in different])
    compression = float((same_tv < cfg.told_apart).mean()) if len(same_tv) else float("nan")
    distinction = float((diff_tv >= cfg.told_apart).mean()) if len(diff_tv) else float("nan")
    return {
        "same_state_pairs": len(same),
        "different_state_pairs": len(different),
        "compression": compression,
        "distinction": distinction,
        "rate": (compression + distinction) / 2,
        "same_state_tv_mean": float(same_tv.mean()) if len(same_tv) else None,
        "different_state_tv_mean": float(diff_tv.mean()) if len(diff_tv) else None,
    }


def consequences(model, world: World, data_dir: Path, episodes, cfg: H1Config, rng) -> dict:
    """After each held-out drop sentence: is the model's probability that the next sentence says
    the object breaks above one half exactly when it did break?"""
    labels = load_lang_labels(data_dir)
    s = load_lang(data_dir)
    render = Renderer(world, data_dir)
    sent = labels.sentences
    ends = np.append(sent[1:, 4], len(s.tokens)) - 1
    event = KINDS.index("event")
    keep = set(int(e) for e in episodes)
    right, broke = [], []
    for i in rng.permutation(len(sent)):
        if len(right) == cfg.drops:
            break
        ep, step, kind = (int(x) for x in sent[i, :3])
        if ep not in keep or kind != event:
            continue
        before = labels.states[labels.state_start[ep] + step]
        after = labels.states[labels.state_start[ep] + step + 1]
        sb, sa = state_from_array(world, before), state_from_array(world, after)
        dropped = [
            o
            for o, (b, a) in enumerate(zip(sb.loc, sa.loc, strict=True))
            if b[0] == HELD and a[0] in (AT, BROKEN)
        ]
        if not dropped:
            continue
        o = dropped[0]
        did = sa.loc[o][0] == BROKEN
        prefix = s.tokens[s.episode_start[ep] : ends[i] + 1]
        p = float(np.exp(next_sentence_logprobs(model, prefix, [render.breaks(o)])[0]))
        right.append((p > 0.5) == did)
        broke.append(did)
    n = len(right)
    acc = float(np.mean(right)) if n else float("nan")
    share = float(np.mean(broke)) if n else float("nan")
    return {
        "drops": n,
        "accuracy": acc,
        "share_broken": share,
        # the registered measure (pre-registration §4.3, §5.1): accuracy less that of always
        # predicting the more common outcome on the same drops (about 82% no-break in the base
        # world, where a broken jar can't be taken again; 75% in the scrambled world)
        "gain": acc - max(share, 1 - share) if n else float("nan"),
    }


# --- one pair ---


def base_world(pair: Path) -> tuple[World, World]:
    """The pair's world, and the world whose dynamics choose the continuation pairs: its base,
    for the scrambled world; itself otherwise."""
    spec = _world_spec(pair)
    world = make_world(**spec)
    if spec["name"] == "scrambled":
        base = {**spec}
        base["name"] = base.pop("base", "ring")
        return world, make_world(**base)
    return world, world


def run_h1(pair: Path, lang_model: str, cfg: H1Config, device: str = "cpu") -> dict:
    pair = Path(pair)
    data = pair / "data"
    world, base = base_world(pair)
    root = read_record(data).seed
    rng = part_rngs(root, "align", ALIGN_PARTS)["h1"]
    model = load_model(pair / "models" / lang_model, device)
    held = load_lang(data).held_out
    n_ep = len(held)
    train_eps = np.flatnonzero(~held)
    test_eps = np.flatnonzero(held)
    # Enough episodes for the points wanted (about 50 sentences an episode), then subsampled.
    pick_tr = np.sort(rng.permutation(train_eps)[: max(1, cfg.train_points // 40)])
    pick_te = np.sort(rng.permutation(test_eps)[: max(1, cfg.test_points // 40)])
    h_tr, p_tr = sentence_states(data, model, pick_tr)
    h_te, p_te = sentence_states(data, model, pick_te)
    i_tr = np.sort(rng.permutation(len(p_tr))[: cfg.train_points])
    i_te = np.sort(rng.permutation(len(p_te))[: cfg.test_points])
    h_tr, p_tr, h_te, p_te = h_tr[:, i_tr], p_tr[i_tr], h_te[:, i_te], p_te[i_te]
    probes = state_probes(
        world,
        h_tr,
        lang_truth(data, p_tr),
        h_te,
        lang_truth(data, p_te),
        cfg,
        int(rng.integers(2**31)),
    )
    cont = continuation_test(model, world, base, data, test_eps, cfg, rng)
    cons = consequences(model, world, data, test_eps, cfg, rng)
    record = make_record({"h1": asdict(cfg), "lang_model": lang_model, "pair": str(pair)}, root)
    return {
        "record": asdict(record),
        "pair": str(pair),
        "lang_model": lang_model,
        "episodes": n_ep,
        "points": {"train": len(p_tr), "test": len(p_te)},
        "state_probes": probes,
        "continuation": cont,
        "consequences": cons,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pair", type=Path)
    p.add_argument(
        "--lang-model", default="lang", help="the pair's language model (the pipeline's name)"
    )
    p.add_argument("--device", default=None)
    args = p.parse_args()
    check_can_analyse(args.pair.parent.name)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = run_h1(args.pair, args.lang_model, H1Config(), dev)
    dest = args.pair / "analysis"
    dest.mkdir(exist_ok=True)
    (dest / f"h1-{args.lang_model}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("continuation", "consequences")}, indent=2))
    print(json.dumps(out["state_probes"]["tested"], indent=2))


if __name__ == "__main__":
    main()
