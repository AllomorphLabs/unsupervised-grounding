import pytest
import torch

from grounding.models.transformer import FrameModel, LanguageModel, ModelConfig, count_parameters

TINY = ModelConfig(layers=2, width=16, heads=2, context=32)


def test_pilot_size_is_about_one_million_parameters():
    n = count_parameters(LanguageModel(24, ModelConfig(context=1024)))
    assert 0.8e6 < n < 1.2e6


def test_language_model_is_causal():
    torch.manual_seed(0)
    model = LanguageModel(10, TINY).eval()
    a = torch.randint(0, 10, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % 10  # change only the future
    assert torch.allclose(model(a)[0, :8], model(b)[0, :8], atol=1e-6)
    assert not torch.allclose(model(a)[0, 8:], model(b)[0, 8:])


def test_padding_does_not_change_real_positions():
    torch.manual_seed(0)
    model = LanguageModel(10, TINY).eval()
    x = torch.randint(0, 10, (1, 7))
    padded = torch.cat([x, torch.full((1, 5), model.pad)], dim=1)
    assert torch.allclose(model(x)[0], model(padded)[0, :7], atol=1e-6)


def test_frame_model_is_causal_and_masks_padding():
    torch.manual_seed(0)
    model = FrameModel(9, TINY).eval()
    frames = torch.randint(0, 2, (2, 10, 9)).float()
    changed = frames.clone()
    changed[:, 6:] = 1 - changed[:, 6:]
    assert torch.allclose(model(frames)[:, :6], model(changed)[:, :6], atol=1e-6)
    # Garbage in padded frames must not move the loss.
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[1, 5:] = False
    noisy = frames.clone()
    noisy[1, 5:] = torch.rand(5, 9)
    assert torch.isclose(model.loss(frames, mask), model.loss(noisy, mask))


def test_hidden_states_cover_every_layer():
    model = LanguageModel(10, TINY)
    h = model.hidden(torch.randint(0, 10, (3, 5)))
    assert h.shape == (TINY.layers + 1, 3, 5, TINY.width)


def test_predictive_state_head_needs_the_sentence_end_token():
    import pytest

    with pytest.raises(ValueError):
        LanguageModel(10, ModelConfig(layers=1, width=16, heads=2, context=32, future=4))


def test_predictive_state_head_trains_the_summary():
    torch.manual_seed(0)
    cfg = ModelConfig(layers=1, width=16, heads=2, context=32, future=4, summary=8)
    model = LanguageModel(10, cfg, anchor=9)
    x = torch.randint(0, 9, (2, 20))
    x[:, ::5] = 9  # sentence ends
    plain = LanguageModel(10, ModelConfig(layers=1, width=16, heads=2, context=32))
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if k in plain.state_dict()})
    model.eval()
    # The head adds the future loss on top of the next-token loss.
    assert model.loss(x).item() > plain.eval().loss(x).item()
    assert model.summaries(x).shape == (2, 20, 8)
    model.train()
    model.loss(x).backward()
    assert model.down.weight.grad.abs().sum() > 0


def test_predictive_state_validation_loss_is_deterministic():
    torch.manual_seed(0)
    cfg = ModelConfig(layers=1, width=16, heads=2, context=64, future=4, summary=8)
    model = LanguageModel(10, cfg, anchor=9).eval()
    x = torch.randint(0, 9, (1, 60))
    x[:, ::3] = 9  # more sentence ends than are sampled per episode
    assert model.loss(x).item() == model.loss(x).item()


JOINT = ModelConfig(layers=2, width=16, heads=2, context=32, joint=True, joint_hidden=32)


def test_joint_head_sees_only_earlier_values_of_the_next_frame():
    torch.manual_seed(0)
    model = FrameModel(6, JOINT).eval()
    h = torch.randn(3, JOINT.width)
    x = torch.randint(0, 2, (3, 6)).float()
    y = x.clone()
    y[:, 3:] = 1 - y[:, 3:]  # change values 3 onwards
    a, b = model.next_logits(h, x), model.next_logits(h, y)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-6)  # value 3's logit can't see value 3
    assert not torch.allclose(a[:, 4:], b[:, 4:])


def test_joint_head_gives_a_distribution_over_whole_frames():
    torch.manual_seed(0)
    model = FrameModel(4, JOINT).eval()
    h = torch.randn(1, JOINT.width).expand(16, -1)
    every = torch.tensor([[(i >> k) & 1 for k in range(4)] for i in range(16)]).float()
    with torch.no_grad():
        total = model.log_prob_next(h, every).exp().sum()
    assert torch.isclose(total, torch.tensor(1.0), atol=1e-5)


def test_joint_frame_model_is_causal_and_samples_frames():
    torch.manual_seed(0)
    model = FrameModel(9, JOINT).eval()
    frames = torch.randint(0, 2, (2, 10, 9)).float()
    changed = frames.clone()
    changed[:, 6:] = 1 - changed[:, 6:]
    assert torch.allclose(model.context(frames)[:, :6], model.context(changed)[:, :6], atol=1e-6)
    mask = torch.ones(2, 10, dtype=torch.bool)
    assert model.loss(frames, mask).item() > 0
    s = model.sample_next(model.context(frames)[:, -1])
    assert s.shape == (2, 9) and set(s.unique().tolist()) <= {0.0, 1.0}


def test_incremental_context_matches_the_full_recompute():
    """One frame at a time, earlier keys and values kept: the same states as re-running the whole
    history, up to the order of floating-point sums (experiment log, entry 79)."""
    torch.manual_seed(0)
    model = FrameModel(9, TINY).eval()
    hist = (torch.rand(5, 12, 9) < 0.3).float()
    full = model.context(hist)
    cache = model.context_cache(5, TINY.context)
    rows = torch.arange(5)
    for t in range(12):
        h = model.context_at(cache, hist[:, t], torch.full((5,), t), rows)
        assert torch.allclose(h, full[:, t], atol=1e-5)
    # Histories at different lengths, and only some of them advanced.
    sub = torch.tensor([0, 3])
    pos = torch.tensor([4, 9])
    h = model.context_at(cache, hist[sub, pos], pos, sub)
    assert torch.allclose(h, full[sub, pos], atol=1e-5)


def test_sampler_plan_is_rebuilt_when_the_weights_change():
    joint = ModelConfig(layers=1, width=8, heads=2, context=8, joint=True, joint_hidden=16)
    model = FrameModel(4, joint).eval()
    h = torch.randn(6, 8)
    a = model.sample_next(h, torch.Generator().manual_seed(1))
    with torch.no_grad():
        model.joint.out.bias.add_(-100.0)  # every value now (almost) surely off
        model.joint.l1.weight.mul_(1.0)
    b = model.sample_next(h, torch.Generator().manual_seed(1))
    assert a.sum() > 0 and b.sum() == 0


def _anchors_one_by_one(model, tokens, per_episode=16):
    """The sentence-end picker as it was before decision 32: episode by episode."""
    rows, cols = [], []
    for b in range(tokens.shape[0]):
        ends = torch.nonzero(tokens[b] == model.anchor).flatten()
        if len(ends) == 0:
            continue
        if len(ends) > per_episode:
            if model.training:
                pick = torch.randperm(len(ends), device=ends.device)[:per_episode]
            else:
                pick = torch.linspace(0, len(ends) - 1, per_episode, device=ends.device).long()
            ends = ends[pick]
        rows.append(torch.full_like(ends, b))
        cols.append(ends)
    return torch.cat(rows), torch.cat(cols)


def test_sentence_ends_found_at_once_match_one_by_one():
    """Decision 32: the same anchors and the same random draws, training and evaluating."""
    cfg = ModelConfig(layers=1, width=16, heads=2, context=200, future=4, summary=8)
    model = LanguageModel(9, cfg, anchor=8)
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 9, (6, 200), generator=g)
    tokens[2] = 3  # an episode with no sentence end
    tokens[4, :] = 3
    tokens[4, 50] = 8  # one with a single end
    for training in (True, False):
        model.train(training)
        torch.manual_seed(5)
        a = _anchors_one_by_one(model, tokens)
        after_a = torch.get_rng_state()
        torch.manual_seed(5)
        b = model._anchors(tokens)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        assert torch.equal(after_a, torch.get_rng_state())  # the same random draws


def test_sampler_sorted_by_degree_is_the_same_network():
    """Decision 32: sorted by degree, the sampler's logits are the joint head's own (to rounding),
    and with the same draws it samples the same frames as the plain sampler."""
    torch.manual_seed(0)
    cfg = ModelConfig(layers=1, width=16, heads=2, context=8, joint=True, joint_hidden=64)
    model = FrameModel(12, cfg).eval()
    h = torch.randn(400, 16)
    logits = []
    x = model._sample_sorted(h, torch.Generator().manual_seed(3), record=logits)
    with torch.no_grad():
        full = model.joint(h, x)  # every value's logit, given the frame's earlier values
    assert torch.allclose(torch.stack(logits, 1), full, atol=1e-5)
    plain = model._sample_eager(h, torch.Generator().manual_seed(3))
    model.sampler_order = "degree"
    assert torch.equal(model._sample_eager(h, torch.Generator().manual_seed(3)), x)
    assert (plain == x).float().mean() > 0.999


def test_frame_loss_packed_matches_padded():
    torch.manual_seed(0)
    cfg = ModelConfig(layers=2, width=16, heads=2, context=32, joint=True, joint_hidden=32)
    model = FrameModel(6, cfg).eval()
    frames = (torch.rand(3, 9, 6) < 0.3).float()
    mask = torch.ones(3, 9, dtype=torch.bool)
    mask[1, 5:] = False
    mask[2, 3:] = False
    frames[~mask] = 0.0
    a, b = model.loss(frames, mask), model.loss(frames, mask, packed=True)
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_recorded_sampler_draws_from_each_new_generator():
    # A recording draws from the generator it was recorded with; a new generator, even one given a
    # freed generator's id, must be recorded again (eager sampling is the reference).
    torch.manual_seed(0)
    cfg = ModelConfig(layers=2, width=16, heads=2, context=32, joint=True, joint_hidden=32)
    model = FrameModel(6, cfg).cuda().eval()
    h = torch.randn(64, 16, device="cuda")
    want = model.sample_next(h, torch.Generator(device="cuda").manual_seed(3))
    model.use_graph = True
    for _ in range(4):
        g = torch.Generator(device="cuda").manual_seed(3)
        assert torch.equal(model.sample_next(h, g), want)
        del g


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_packed_language_loss_matches_padded():
    torch.manual_seed(0)
    cfg = ModelConfig(layers=2, width=32, heads=2, context=40, future=4, summary=8)
    model = LanguageModel(10, cfg, anchor=9).cuda()
    host = torch.randint(0, 10, (3, 30))
    host[1, 20:] = model.pad
    host[2, 11:] = model.pad
    tok = host.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(1)
        a = model.loss(tok, host=host)
        torch.manual_seed(1)
        b = model.loss_packed(tok, host)
    assert torch.allclose(a.float(), b.float(), atol=1e-2)
