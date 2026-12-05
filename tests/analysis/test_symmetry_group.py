"""The group accuracy is scored up to (technical decision 38)."""

from grounding.analysis.score import symmetry_group
from grounding.data.config import CorpusConfig
from grounding.data.corpus import generate_pair
from grounding.sim.symmetry import automorphisms
from grounding.sim.worlds import make_world, tiny

CFG = dict(episodes=20, min_len=5, max_len=10)


def test_an_ordinary_pair_is_scored_up_to_its_own_world(tmp_path):
    generate_pair(CorpusConfig(world="tiny", **CFG), 0, tmp_path / "data")
    assert symmetry_group(tmp_path) == automorphisms(tiny())


def test_the_scrambled_world_is_scored_up_to_its_base_world(tmp_path):
    generate_pair(
        CorpusConfig(world="scrambled", world_args={"base": "tiny"}, **CFG), 0, tmp_path / "data"
    )
    assert len(automorphisms(make_world("scrambled", base="tiny"))) == 24
    assert symmetry_group(tmp_path) == automorphisms(tiny())


def test_an_overlap_pair_is_scored_up_to_both_worlds_symmetries():
    # Overlap level 4 in small: the language world has no feeding (so every place is alike on the
    # ring), the observation world nothing that breaks (so the jar, bead and pin are alike).
    from grounding.analysis.score import _compose, two_world_group

    lang = make_world("ring", drop=("pear",), feeding=False)
    obs = make_world("ring", drop=("pear",), breaking=False)
    a_lang, a_obs = automorphisms(lang), automorphisms(obs)
    assert (len(a_lang), len(a_obs)) == (32, 24)
    group = two_world_group(lang, obs)
    assert len(group) == 2 * 8 * 6  # agents x the ring's 8 symmetries x every order of 3 objects
    assert set(a_lang) <= set(group)
    assert all(_compose(a, b) in set(group) for a in group for b in group)
    assert group[0].is_identity
