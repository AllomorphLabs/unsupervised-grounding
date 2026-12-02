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
