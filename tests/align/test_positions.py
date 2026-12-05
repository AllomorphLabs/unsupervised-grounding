from dataclasses import replace

import numpy as np

from grounding.align.decipher import DecipherConfig, positions
from grounding.data.load import LangStream
from grounding.data.tokens import EPISODE, STOP


def _lang(episodes, held_out):
    words = ("a", "b", "c", STOP, EPISODE)
    stop, epi = words.index(STOP), words.index(EPISODE)
    toks, starts = [], []
    for ep in episodes:
        starts.append(len(toks))
        toks.append(epi)
        for sent in ep:
            toks += list(sent) + [stop]
    return LangStream(np.array(toks), np.array(starts), np.array(held_out), words)


def test_positions_is_the_longest_sentence_outside_held_out_episodes():
    lang = _lang([[(0, 1), (0, 1, 2, 0)], [(0,) * 9]], [False, True])
    auto = replace(DecipherConfig(), sentence_tokens=0)
    assert positions(auto, lang) == 4  # the held-out episode's 9-word sentence doesn't count


def test_a_fixed_number_of_positions_is_kept():
    lang = _lang([[(0, 1, 2, 0, 1, 2, 0)]], [False])
    assert positions(replace(DecipherConfig(), sentence_tokens=6), lang) == 6
    assert positions(replace(DecipherConfig(), sentence_tokens=0), lang) == 7
