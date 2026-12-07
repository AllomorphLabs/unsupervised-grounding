"""The prior's support check (log entry 139): the corpus count of which candidate sentence comes
directly after which, and that the check changes nothing where every ending is supported (tiny
pair, CPU)."""

import copy

import numpy as np
import torch

from grounding.align.decipher import GridDecipherer, make_fit
from grounding.align.exact.cancel import cancellation_matrix, follows
from grounding.align.exact.graph import build_graph
from grounding.align.exact.inverse import InversePrior
from grounding.align.exact.schedule import cold_start
from grounding.data.load import load_lang, load_obs
from grounding.data.tokens import EPISODE, STOP
from grounding.models.train import load_model
from tests.align.test_decipher_grid import TINY, pair  # noqa: F401


def test_follows_counts_adjacent_sentences(pair):  # noqa: F811
    lang = load_lang(pair / "data")
    lm = load_model(pair / "models" / "lang-ps", "cpu").eval()
    cands = cancellation_matrix(lang, lm, n=12, n_ctx=6, ctx_sent=3, batch=64, dev="cpu")["cands"]
    F = follows(lang, cands)
    stop, epi = lang.words.index(STOP), lang.words.index(EPISODE)
    want = np.zeros((len(cands), len(cands)))
    for e in np.flatnonzero(~lang.held_out)[:20000]:
        toks = [int(v) for v in lang.episode(e) if v != epi]
        sents, cur = [], []
        for v in toks:
            if v == stop:
                sents.append(tuple(cur))
                cur = []
            else:
                cur.append(v)
        for a, b in zip(sents, sents[1:], strict=False):
            if a in cands and b in cands:
                want[cands.index(a), cands.index(b)] += 1
    assert np.array_equal(F.numpy(), want) and want.sum() > 0


def test_support_everywhere_changes_nothing(pair):  # noqa: F811
    D = GridDecipherer(pair, TINY, "cpu")
    m = D.matchings()[0]
    lm = load_model(pair / "models" / "lang-ps", "cpu").eval()
    cancel = cancellation_matrix(D.lang, lm, n=12, n_ctx=6, ctx_sent=3, batch=64, dev="cpu")
    cancel["follows"] = torch.ones(len(cancel["cands"]), len(cancel["cands"]))
    G = build_graph(D, load_obs(pair / "data"), tau=1e-3, log=lambda _s: None)
    f = make_fit(D, m)
    cold_start(f)
    a, b = copy.deepcopy(f), copy.deepcopy(f)
    inv = InversePrior(cancel, G, "cpu")
    inv.apply(a, D.U)
    inv.apply(b, D.U, support=True)
    assert torch.equal(a.t.cc, b.t.cc)
