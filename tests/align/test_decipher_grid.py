"""Grid-video decipherment on a tiny pair, end to end: structure and word kinds found from each
stream alone, every order searched, and scoring through the hidden drawing key. CPU, seconds."""

import json
from dataclasses import replace

import numpy as np
import pytest

from grounding.align.decipher import (
    DecipherConfig,
    GridDecipherer,
    GridSentenceFit,
    decipher_pair,
    make_fit,
)
from grounding.analysis.score import score_decipher
from grounding.data.config import CorpusConfig
from grounding.data.corpus import generate_pair
from grounding.models.train import ModelsConfig, TrainConfig, train
from grounding.models.transformer import ModelConfig

CORPUS = CorpusConfig(world="tiny", episodes=400, min_len=8, max_len=14, observation="grid")
QUICK = TrainConfig(steps=30, batch_size=16, lr=3e-3, warmup=5, eval_every=30, max_minutes=1)
LANG = ModelsConfig(ModelConfig(layers=1, width=16, heads=2, future=6, summary=8), QUICK)
FRAMES = ModelsConfig(ModelConfig(layers=1, width=16, heads=2, joint=True, joint_hidden=64), QUICK)
TINY = DecipherConfig(
    train_episodes=16,
    select_episodes=8,
    score_episodes=8,
    batch=8,
    particles=4,
    candidates=2,
    iterations=2,
    summary_from=1,
    freeze_mixture=1,
    update_paths=2,
    shortlist=2,
    word_kinds="classes",
    screen=3,
    screen_episodes=8,
    screen_iterations=1,
)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs") / "pilot-grid" / "pair-000"
    generate_pair(CORPUS, 0, root / "data")
    train(root, "lang", LANG, device="cpu", out=root / "models" / "lang-ps")
    train(root, "obs", FRAMES, device="cpu", out=root / "models" / "obs-joint")
    return root


def test_structure_and_word_kinds_found(pair):
    D = GridDecipherer(pair, TINY, "cpu")
    assert len(D.units.things) == 4 and D.units.places == 3  # tiny: 2 agents, 2 objects
    assert D.roles  # at least one way for word classes to name what the frames show


def test_search_covers_both_agent_orders(pair):
    D = GridDecipherer(pair, TINY, "cpu")
    ms = D.matchings()
    seen = {(m.things, m.places) for m in ms}
    for m in ms:
        for i in range(len(m.things)):
            for j in range(i + 1, len(m.things)):
                t = list(m.things)
                t[i], t[j] = t[j], t[i]
                assert (tuple(t), m.places) in seen  # every reordering is a candidate too


def test_end_to_end(pair):
    summary = decipher_pair(pair, TINY, "cpu", name="t", log=lambda s: None)
    assert len(summary["screened"]) == 3 and len(summary["finalists"]) == 2
    report = score_decipher(pair, "t")
    assert 0 <= report["result"]["modulo_symmetry"] <= 1
    assert json.dumps(report)


def test_grid_fit_is_grid_kind(pair):
    D = GridDecipherer(pair, replace(TINY, screen=0), "cpu")
    assert isinstance(make_fit(D, D.matchings()[0]), GridSentenceFit)


def test_split_moves_run_inside_a_fit(pair):
    cfg = replace(TINY, screen=0, shortlist=1, iterations=3, summary_from=1, split_at=2)
    summary = decipher_pair(pair, cfg, "cpu", name="split", log=lambda s: None)
    assert len(summary["finalists"]) == 1


def test_context_cache_gives_the_same_filter(pair):
    """The cached context changes only the order of floating-point sums (entry 79)."""
    import torch

    from grounding.align.decipher import make_batches, sample, standardise
    from grounding.models.train import load_model
    from grounding.runs.record import read_record

    out = []
    for cached in (False, True):
        cfg = replace(TINY, screen=0, context_cache=cached)
        D = GridDecipherer(pair, cfg, "cpu")
        eps = sample(D.lang, read_record(pair / "data").seed, cfg)
        b = make_batches(
            D.lang, eps["fit"], cfg, load_model(pair / "models" / cfg.lang_model, "cpu"), "cpu"
        )
        standardise(b)
        f = make_fit(D, D.matchings()[0])
        paths, ll = f.run(b, seed=3)
        out.append((ll, torch.cat([p[1].flatten() for p in paths])))
    assert abs(out[0][0] - out[1][0]) < 1e-4 * max(1.0, abs(out[0][0]))
    assert (out[0][1] == out[1][1]).float().mean() > 0.99


def _fit_and_batches(pair, cfg):
    from grounding.align.decipher import make_batches, sample, standardise
    from grounding.models.train import load_model
    from grounding.runs.record import read_record

    D = GridDecipherer(pair, cfg, "cpu")
    eps = sample(D.lang, read_record(pair / "data").seed, cfg)
    b = make_batches(
        D.lang, eps["fit"], cfg, load_model(pair / "models" / cfg.lang_model, "cpu"), "cpu"
    )
    standardise(b)
    return D, make_fit(D, D.matchings()[0]), b


def test_exact_objects_are_the_things_that_never_move_alone(pair):
    from grounding.align.objects import objects

    D = GridDecipherer(pair, replace(TINY, screen=0), "cpu")
    obj = objects(D)
    assert len(obj) == 2  # tiny: 2 agents carry 2 objects
    agents = [k for k in range(len(D.units.things)) if k not in obj]
    assert all(D.moves_alone[k] > 0 for k in agents)


def test_exact_objects_decode_gives_valid_frames(pair):
    """Decoding with exact object inference gives one valid frame per sentence, and changes only
    the objects' values (technical decision 30)."""
    import numpy as np

    from grounding.align.objects import objects

    D, f, b = _fit_and_batches(pair, replace(TINY, screen=0))
    f.fit(b, log=lambda s: None)
    plain, pos0 = f.decode(b)
    D.cfg = replace(D.cfg, exact_objects=True)
    exact, pos1 = f.decode(b)
    assert exact.shape == plain.shape and (pos0 == pos1).all()
    ok = D.valid(__import__("torch").tensor(exact, dtype=__import__("torch").float32))
    assert ok is None or bool(ok.all())
    obj_vals = [v for k in objects(D) for v in D.units.things[k]]
    rest = np.setdiff1d(np.arange(exact.shape[1]), obj_vals)
    assert (exact[:, rest] == plain[:, rest]).all()


def test_exact_objects_inside_the_fit_runs(pair):
    cfg = replace(TINY, screen=0, iterations=3, exact_objects_from=1, exact_objects=True)
    _, f, b = _fit_and_batches(pair, cfg)
    f.fit(b, log=lambda s: None)
    frames, _ = f.decode(b)
    assert len(frames) == int(sum(x.real.sum() for x in b))


def test_fit_variants_keep_the_best_selection_score(pair):
    """With fit_variants, each finalist is fitted once per variant and the fit with the best
    selection score is kept, with the variant recorded (entry 109)."""
    variants = [{}, {"edit_proposals": True, "edit_things": "movers"}]
    cfg = replace(TINY, screen=0, shortlist=1, fit_variants=variants)
    summary = decipher_pair(pair, cfg, "cpu", name="variants", log=lambda s: None)
    row = summary["finalists"][0]
    assert row["variant"] in variants


def test_counted_frames_on_grid_video(pair):
    """The lookup-table control on grid frames (longer than 62 values, so hashed): samples are
    counted transitions, and log_prob_next gives each counted change its share."""
    import numpy as np
    import torch

    from grounding.align.decipher import CountedFrames
    from grounding.align.structure import _transitions
    from grounding.data.load import load_obs

    obs = load_obs(pair / "data")
    cf = CountedFrames(obs, "cpu")
    f0, f1, w = _transitions(obs, ~obs.held_out)
    assert f0.shape[1] > 62
    h = torch.tensor(f0[:40], dtype=torch.float32)
    nxt = torch.tensor(f1[:40], dtype=torch.float32)
    lp = cf.log_prob_next(h, nxt)
    assert (lp > np.log(cf.floor)).all()
    # The shares out of one source frame sum to one over its counted next frames.
    src = f0[0]
    rows = np.flatnonzero((f0 == src).all(1))
    outs = np.unique(f1[rows], axis=0)
    hs = torch.tensor(np.repeat(src[None], len(outs), 0), dtype=torch.float32)
    total = cf.log_prob_next(hs, torch.tensor(outs, dtype=torch.float32)).exp().sum()
    assert abs(float(total) - 1.0) < 1e-5
    # Sampled next frames are counted transitions out of the same frame.
    seen = {(a.tobytes(), b.tobytes()) for a, b in zip(f0, f1, strict=True)}
    s = cf.sample_next(h.repeat(3, 1), torch.Generator().manual_seed(0))
    for a, b in zip(
        h.repeat(3, 1).numpy().astype(f0.dtype), s.numpy().astype(f0.dtype), strict=True
    ):
        assert (a.tobytes(), b.tobytes()) in seen
    # A change never counted gets the floor.
    odd = h.clone()
    odd[:, 0] = 1 - odd[:, 0]
    odd[:, -1] = 1 - odd[:, -1]
    assert torch.allclose(cf.log_prob_next(h, odd), torch.full((40,), float(np.log(cf.floor))))


def test_grid_controls_run_end_to_end(pair):
    """Both controls run through the frozen method's settings: counted transitions for the frame
    model (lookup table), and with no language model as well (no neural model at all)."""
    variants = [{}, {"edit_proposals": True, "edit_things": "movers", "exact_objects_from": 1}]
    base = replace(
        TINY, frame_model="counts", shortlist=1, exact_objects=True, fit_variants=variants
    )
    for name, cfg in (("lookup", base), ("nonn", replace(base, lang_model="none"))):
        summary = decipher_pair(pair, cfg, "cpu", name=name, log=lambda s: None)
        assert summary["finalists"][0]["variant"] in variants


def test_spare_words_widen_the_matchings_and_default_is_unchanged(pair):
    """Decision 35: with spare_words, matchings also leave one thing-word out, or leave one thing
    unnamed (-1); every matching names the frames' things exactly once. Off, nothing changes."""
    base = GridDecipherer(pair, TINY, "cpu")
    wide = GridDecipherer(pair, replace(TINY, spare_words=True), "cpu")
    old, new = base.matchings(), wide.matchings()
    n = len(wide.units.things)
    assert all(len(m.things) == n for m in new)
    assert set(old) <= set(new) and len(new) > len(old)
    assert any(-1 in m.things for m in new)
    assert np.isfinite([wide.count_mismatch(m) for m in new]).all()


def test_overlap_pair_runs_end_to_end(tmp_path):
    """An overlap pair (the observer lacks one object) runs through search and shared-fact
    scoring."""
    root = tmp_path / "runs" / "pilot-grid" / "pair-000"
    cfg = CorpusConfig(
        world="ring",
        episodes=400,
        min_len=8,
        max_len=14,
        observation="grid",
        obs_world_args={"drop": ["pin"]},
    )
    generate_pair(cfg, 0, root / "data")
    train(root, "lang", LANG, device="cpu", out=root / "models" / "lang-ps")
    train(root, "obs", FRAMES, device="cpu", out=root / "models" / "obs-joint")
    run = replace(TINY, screen=2, shortlist=1, spare_words=True)
    decipher_pair(root, run, "cpu", name="overlap", log=lambda s: None)
    report = score_decipher(root, "overlap")
    assert report["shared_facts"]["objects"] == ["jar", "pear", "bead"]
    assert 0.0 <= report["result"]["exact"] <= 1.0


def test_fork_variants_gives_exactly_the_same_search(pair):
    """Decision 32: a variant that only adds exact objects after an earlier variant's last iteration
    continues from that variant's state; the search's scores are exactly the same (CPU)."""
    variants = [
        {},
        {"edit_proposals": True, "edit_things": "movers"},
        {"exact_objects_from": 2, "iterations": 3},
        {"edit_proposals": True, "edit_things": "movers", "exact_objects_from": 2, "iterations": 3},
    ]
    base = replace(TINY, screen=0, shortlist=1, exact_objects=True, fit_variants=variants)
    logs, logs0 = [], []
    plain = decipher_pair(pair, base, "cpu", name="nofork", log=logs0.append)
    forked = decipher_pair(
        pair, replace(base, fork_variants=True), "cpu", name="fork", log=logs.append
    )
    assert sum("starting from an earlier variant" in s for s in logs) == 2
    # Every variant's selection score is exactly the same, not only the selected one's.
    scores0 = [s for s in logs0 if s.startswith("  variant")]
    scores = [s for s in logs if s.startswith("  variant")]
    assert len(scores) == 4 and scores == scores0
    a, b = plain["finalists"][0], forked["finalists"][0]
    assert a["score_seeds"] == b["score_seeds"] and a["variant"] == b["variant"]


def test_reseed_top_refits_the_leading_finalists_and_keeps_the_better_fit(pair):
    """Decision 37: the leading finalists are fitted again from the next seed; each keeps the fit
    its selection score prefers, and the others are untouched (CPU)."""
    base = replace(TINY, screen=0, shortlist=2)
    logs, logs0 = [], []
    plain = decipher_pair(pair, base, "cpu", name="once", log=logs0.append)
    again = decipher_pair(pair, replace(base, reseed_top=1), "cpu", name="twice", log=logs.append)
    lead = max(range(2), key=lambda i: plain["finalists"][i]["score"])
    other = 1 - lead
    assert sum(f"finalist {lead + 1}: seed {base.seed + 1} scores" in s for s in logs) == 1
    assert again["finalists"][other] == plain["finalists"][other]
    second = again["finalists"][lead]
    assert second["score"] >= plain["finalists"][lead]["score"]
    assert second["seed"] in (base.seed, base.seed + 1)
