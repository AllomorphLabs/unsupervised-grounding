"""Scoring on the facts two worlds share (overlap sweep, H4; decision 33)."""

import numpy as np

from grounding.analysis.score import score_predictions, shared_components, shared_facts
from grounding.sim.world import State, sample_initial, state_to_array, step
from grounding.sim.worlds import ring


def _states(world, n=200, seed=0):
    rng = np.random.default_rng(seed)
    s, out = sample_initial(world, rng), []
    for _ in range(n):
        s = step(world, s, rng)[1]
        out.append(s)
    return out


def _without(state: State, drop: int) -> State:
    return state._replace(loc=state.loc[:drop] + state.loc[drop + 1 :])


def test_a_correct_prediction_scores_perfectly_on_the_shared_facts():
    lang_w, obs_w = ring(), ring(drop=("pin",))
    project, shared = shared_facts(lang_w, obs_w)
    assert shared["objects"] == ["jar", "pear", "bead"]
    truth_states = _states(lang_w)
    truth = np.stack([state_to_array(s) for s in truth_states])
    predicted = project(obs_w, np.stack([state_to_array(_without(s, 3)) for s in truth_states]))
    out = score_predictions(lang_w, [], predicted, truth, project, shared_components(shared))
    assert out["exact"] == 1.0
    assert set(out["components"]) == {
        "A place",
        "B place",
        "A hungry",
        "B hungry",
        "jar location",
        "pear location",
        "bead location",
    }


def test_a_place_the_language_world_lacks_counts_as_wrong():
    lang_w, obs_w = ring(), ring(extra_place=True)
    project, shared = shared_facts(lang_w, obs_w)
    assert "cairn" not in shared["places"]
    s = _states(lang_w, n=1)[0]
    truth = np.stack([state_to_array(s)])
    at_cairn = s._replace(pos=(4,) + s.pos[1:])
    predicted = project(obs_w, np.stack([state_to_array(at_cairn)]))
    out = score_predictions(lang_w, [], predicted, truth, project, shared_components(shared))
    assert out["exact"] == 0.0 and out["components"]["A place"] == 0.0
