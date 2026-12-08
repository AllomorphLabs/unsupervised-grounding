"""The scoring stage's pure parts (``grounding.analysis.measures``), on small known cases: how a
reading's swaps are classified, the within-pair naming, the search's replay, and the state-vector
layout behind the true reading. The whole stage runs end to end in
``tests/runs/test_fingerprint_pipeline.py``."""

import numpy as np

from grounding.align.decipher import GridMatching
from grounding.analysis import measures as M
from grounding.render.state.vector import encode
from grounding.sim.symmetry import Relabel, automorphisms
from grounding.sim.world import AT, HELD, State, state_to_array
from grounding.sim.worlds import ring, tiny

# tiny world: agents A, B; objects glass, stone; places river, bush, cave
THINGS = [("agents", 0), ("agents", 1), ("objects", 0), ("objects", 1)]
PLACES = [0, 1, 2]
TRUTH = GridMatching((10, 11, 12, 13), (20, 21, 22))


def test_swaps_classified_from_the_two_words_alone():
    w = tiny()
    # agents swapped; the stone's word given to the glass (an error elsewhere)
    reading = GridMatching((11, 10, 13, 13), (20, 21, 22))
    out = M.swaps(reading, TRUTH, THINGS, PLACES, w)
    assert out["exchanges"]["A-B"] == "swapped"
    assert out["exchanges"]["glass-stone"] == "not counted"
    assert out["exchanges"]["river-bush"] == "unswapped"
    assert out["gives_word_of"]["A->B"] and out["gives_word_of"]["glass->stone"]
    assert not out["gives_word_of"]["stone->glass"]


def test_an_unworded_thing_is_never_a_confusion():
    w = tiny()
    truth = GridMatching((10, 11, 12, -1), (20, 21, 22))  # the language lacks the stone
    reading = GridMatching((10, 11, -1, 12), (20, 21, 22))
    out = M.swaps(reading, truth, THINGS, PLACES, w)
    assert out["exchanges"]["glass-stone"] == "not counted"
    assert out["gives_word_of"]["stone->glass"] and not out["gives_word_of"]["glass->stone"]


def test_naming_counts_episodes_up_to_the_group():
    w = tiny()
    group = automorphisms(w)  # identity and the agent swap
    s = State(pos=(0, 2), hungry=(False, True), loc=((AT, 1), (HELD, 0)))
    truth = np.stack([state_to_array(s)] * 4)
    swapped = M.relabel_states(w, M.transposition(w, "A", "B"), truth)
    # episode 0: three sentences decoded to the agents' image, one to the truth; episode 1: truth
    predicted = np.concatenate([swapped[:3], truth[:1], truth[:2]])
    truth6 = np.concatenate([truth, truth[:2]])
    episodes = np.array([0, 0, 0, 0, 1, 1])
    out = M.naming(w, group, "A", "B", predicted, truth6, episodes, reading_swapped=True)
    assert out["episodes"] == 2 and out["majority_naming_share"] == 0.5
    assert not out["consistent"]
    assert out["decoded_to_image"] == 3 / 6


def test_naming_ignores_sentences_both_namings_decode():
    w = tiny()
    s = State(pos=(1, 1), hungry=(False, False), loc=((AT, 0), (AT, 2)))  # A and B alike
    truth = np.stack([state_to_array(s)] * 3)
    out = M.naming(w, automorphisms(w), "A", "B", truth, truth, np.zeros(3, int), False)
    assert out["sentences_informative"] == 0


def test_replay_follows_the_logged_decisions():
    ranked = [TRUTH, GridMatching((11, 10, 12, 13), (20, 21, 22))]
    decisions = [
        {"pass": 1, "swap": [0, 1], "verdict": "undecided: swapped"},
        {"pass": 1, "swap": [2, 3], "verdict": "reject"},
        {"pass": 2, "swap": [0, 1], "verdict": "reject"},
        {"pass": 2, "swap": [2, 3], "verdict": "settled"},
    ]
    steps = M.replay(ranked, decisions, passes=2)
    assert steps[0] == (TRUTH, [(0, 1), (2, 3)])
    assert steps[1][0] == GridMatching((11, 10, 12, 13), (20, 21, 22))
    assert steps[1][1] == [(0, 1)]  # a settled swap was not tested


def test_replay_ends_on_a_reading_changed_by_the_last_pass():
    a = GridMatching((10, 11, 12, 13), (20, 21, 22))
    ranked = [a]
    decisions = [
        {"pass": 1, "swap": [1, 2], "verdict": "keep"},
        {"pass": 2, "swap": [4, 5], "verdict": "undecided: swapped"},
    ]
    steps = M.replay(ranked, decisions, passes=2)
    assert len(steps) == 3 and steps[-1] == (GridMatching((10, 12, 11, 13), (21, 20, 22)), [])


def test_vector_meaning_matches_the_renderer():
    w = ring()
    slots = {"agents": [1, 0], "objects": [2, 0, 3, 1], "places": [3, 1, 0, 2]}
    shuffle = Relabel(tuple(slots["agents"]), tuple(slots["objects"]), tuple(slots["places"]))
    meaning = M._vector_meaning(w, slots)
    s = State(pos=(2, 0), hungry=(True, False), loc=((AT, 3), (HELD, 1), (AT, 0), (AT, 1)))
    v = encode(w, s, None, shuffle)
    on = [meaning[i] for i in np.flatnonzero(v)]
    assert (("agents", 0), 2) in on and (("agents", 1), 0) in on
    assert (("objects", 0), 3) in on and (("objects", 1), None) in on
    assert (("objects", 2), 0) in on and (("objects", 3), 1) in on


def test_transposition_and_image():
    w = tiny()
    tau = M.transposition(w, "glass", "stone")
    img = M._image(TRUTH, THINGS, PLACES, tau)
    assert img == GridMatching((10, 11, 13, 12), (20, 21, 22))
