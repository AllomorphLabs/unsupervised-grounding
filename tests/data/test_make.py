from grounding.data.make import parse_pairs


def test_parse_pairs():
    assert parse_pairs("3") == [3]
    assert parse_pairs("0-4") == [0, 1, 2, 3, 4]


def test_without_a_namespace_pair_k_keeps_root_seed_k():
    from grounding.data.config import CorpusConfig

    cfg = CorpusConfig(world="tiny", episodes=1)
    assert [cfg.pair_root(k) for k in range(5)] == [0, 1, 2, 3, 4]


def test_namespaced_seeds_differ_between_conditions_and_reproduce():
    from grounding.data.config import CorpusConfig

    a = CorpusConfig(world="tiny", episodes=1, seed_namespace="ladder-1")
    b = CorpusConfig(world="tiny", episodes=1, seed_namespace="ladder-2")
    roots_a = [a.pair_root(k) for k in range(20)]
    roots_b = [b.pair_root(k) for k in range(20)]
    assert roots_a == [a.pair_root(k) for k in range(20)]  # deterministic
    assert not set(roots_a) & set(roots_b)  # no seed shared between conditions
    assert len(set(roots_a)) == 20


def test_a_main_condition_must_set_its_namespace(tmp_path, monkeypatch):
    import sys

    import pytest

    from grounding.data import make
    from grounding.runs import conditions

    config = tmp_path / "main-test.yaml"
    config.write_text("world: tiny\nepisodes: 2\nmin_len: 2\nmax_len: 3\n", encoding="utf-8")
    monkeypatch.setitem(conditions.CONDITIONS, "main-test", True)
    monkeypatch.setattr(make, "CONDITIONS", conditions.CONDITIONS)
    monkeypatch.setattr(sys, "argv", ["make", str(config), "--runs", str(tmp_path / "runs")])
    with pytest.raises(ValueError, match="seed_namespace"):
        make.main()
    config.write_text(
        "world: tiny\nepisodes: 2\nmin_len: 2\nmax_len: 3\nseed_namespace: main-test\n",
        encoding="utf-8",
    )
    make.main()
    assert (tmp_path / "runs" / "main-test" / "pair-000" / "data" / "lang.npz").exists()
