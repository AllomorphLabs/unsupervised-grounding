"""The search's settled swaps (``search(settled_z=...)``): a later pass skips a swap an earlier pass
rejected by a wide margin, but only while both its slots hold the same names. Fits are replaced by
scripted margins, so this checks the bookkeeping alone."""

import types

import grounding.align.exact.search as S
from grounding.align.decipher import GridMatching


def _run(monkeypatch, settled_z):
    start = GridMatching((10, 11, 12), (20, 21))  # slots 0-2 things, 3-4 places
    nxt = S.swap(start, 0, 1)  # what pass 1 will keep
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    ms = list(dict.fromkeys([start] + [S.swap(m, i, j) for m in (start, nxt) for i, j in pairs]))
    D = types.SimpleNamespace(matchings=lambda: ms, count_mismatch=lambda m: 0 if m == start else 1)
    P = types.SimpleNamespace(D=D)
    margins = {(0, 1): 0.5, (1, 2): -0.1, (0, 2): -0.2}  # in SE units of 0.01; others -0.5

    def fake_fit(P_, m, log=print, **kw):
        return object(), object(), object()

    class LL(tuple):  # the two matchings, with the sums the decision record reads
        def sum(self):
            return 0.0

    class N(int):
        def sum(self):
            return 1.0

    def fake_refit(P_, f, m0, m1, rt=(), rp=(), log=print, **kw):
        return LL((m0, m1)), N(1)

    def fake_margin(a, c, n, z=3.0):
        m0, m1 = a
        if m0 == m1:
            return 0.0, 0.01, False
        diff = [
            k
            for k in range(5)
            if (list(m0.things) + list(m0.places))[k] != (list(m1.things) + list(m1.places))[k]
        ]
        d = margins.get(tuple(diff), -0.5) if m0 == start else -0.5
        return d, 0.01, d > z * 0.01

    monkeypatch.setattr(S, "fit_matching", fake_fit)
    monkeypatch.setattr(S, "refit", fake_refit)
    monkeypatch.setattr(S, "margin_test", fake_margin)
    _, _, _, _, dec = S.search(P, top=32, passes=2, settled_z=settled_z, log=lambda s: None)
    return dec


def test_settled_swaps_are_skipped_only_while_their_slots_are_unchanged(monkeypatch):
    dec = _run(monkeypatch, settled_z=10.0)
    p2 = {tuple(d["swap"]): d["verdict"] for d in dec if d["pass"] == 2}
    # pass 1 kept 0<->1; swaps touching slot 0 or 1 hold other names now: tested again
    assert all(v != "settled" for (i, j), v in p2.items() if {i, j} & {0, 1})
    # swaps among slots 2-4 were rejected by 50 SE with their names unchanged: settled
    assert all(v == "settled" for (i, j), v in p2.items() if not {i, j} & {0, 1})
    assert any(v == "settled" for v in p2.values())


def test_without_settled_z_every_swap_is_tested_again(monkeypatch):
    dec = _run(monkeypatch, settled_z=None)
    assert all(d["verdict"] != "settled" for d in dec)
    assert sum(d["pass"] == 2 for d in dec) == sum(d["pass"] == 1 for d in dec)


def test_an_undecided_swap_is_settled_by_equal_footing_fits(monkeypatch):
    """A near-tie is settled by the evidence: both namings fitted from cold, the higher held-out
    score kept (proposal §4.3); a later pass asks the same question and gets the same answer (its
    score cached), and the winner, fitted again, starts the next pass."""
    start = GridMatching((10, 11, 12), (20, 21))
    nxt = S.swap(start, 0, 1)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    ms = list(dict.fromkeys([start] + [S.swap(m, i, j) for m in (start, nxt) for i, j in pairs]))
    D = types.SimpleNamespace(matchings=lambda: ms, count_mismatch=lambda m: 0 if m == start else 1)
    P = types.SimpleNamespace(D=D, select=None)

    class LL(tuple):
        def sum(self):
            return 0.0

    class N(int):
        def sum(self):
            return 1.0

    fitted = []

    def fake_fit(P_, m, log=print, **kw):
        fitted.append(m)
        return object(), object(), m  # (fit, decoder, summary model): the matching rides along

    def margin(a, c, n, z=3.0):
        m0, m1 = a
        if m0 == m1:
            return 0.0, 0.01, False
        v0, v1 = list(m0.things) + list(m0.places), list(m1.things) + list(m1.places)
        diff = [k for k in range(5) if v0[k] != v1[k]]
        return (0.0, 0.01, False) if diff == [0, 1] else (-0.5, 0.01, False)  # 0<->1 a tie

    for better in (start, nxt):
        fitted.clear()
        monkeypatch.setattr(S, "fit_matching", fake_fit)
        monkeypatch.setattr(
            S, "refit", lambda P_, f, m0, m1, rt=(), rp=(), log=print, **kw: (LL((m0, m1)), N(1))
        )
        monkeypatch.setattr(S, "margin_test", margin)
        monkeypatch.setattr(S, "held_out", lambda dec, g, b, _b=better: 1.0 if g == _b else 0.0)
        best, _, _, _, dec = S.search(P, top=64, passes=3, log=lambda s: None)
        assert best == better
        v = [d for d in dec if tuple(d["swap"]) == (0, 1)]
        assert v[0]["cold_tie"] == (1.0 if better == nxt else -1.0)
        assert all(x["verdict"] == "undecided: kept" for x in v[1:])  # later passes agree
        # the candidate fitted once for the tie; its fit is not kept (GPU memory, log entry 143), so
        # if it wins it is fitted again, identically, to start the next pass
        assert fitted.count(nxt) == (2 if better == nxt else 1)


def test_a_near_tie_is_tested_at_most_tie_tests_times(monkeypatch):
    """With ``tie_tests=2`` a near-tie is fitted from scratch in two passes, then settled (log entry
    143); with 0 it is tested in every pass."""
    start = GridMatching((10, 11, 12), (20, 21))
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    ms = list(dict.fromkeys([start] + [S.swap(start, i, j) for i, j in pairs]))
    ms += [S.swap(m, i, j) for m in list(ms) for i, j in pairs if S.swap(m, i, j) not in ms]
    D = types.SimpleNamespace(matchings=lambda: ms, count_mismatch=lambda m: 0 if m == start else 1)
    P = types.SimpleNamespace(D=D, select=None)

    class LL(tuple):
        def sum(self):
            return 0.0

    class N(int):
        def sum(self):
            return 1.0

    def margin(a, c, n, z=3.0):
        m0, m1 = a
        v0, v1 = list(m0.things) + list(m0.places), list(m1.things) + list(m1.places)
        diff = [k for k in range(5) if v0[k] != v1[k]]
        if m0 == m1 or diff == [0, 1]:
            return 0.0, 0.01, False  # 0<->1 a near-tie
        if diff == [3, 4]:  # 3<->4 wins in every pass, so every pass moves
            return 1.0, 0.01, True
        return -0.5, 0.01, False

    def held(dec, g, b):
        return 0.0  # the tie always keeps the current naming

    for limit, want in ((2, 2), (0, 4)):
        monkeypatch.setattr(
            S, "fit_matching", lambda P_, m, log=print, **kw: (object(), object(), m)
        )
        monkeypatch.setattr(
            S, "refit", lambda P_, f, m0, m1, rt=(), rp=(), log=print, **kw: (LL((m0, m1)), N(1))
        )
        monkeypatch.setattr(S, "margin_test", margin)
        monkeypatch.setattr(S, "held_out", held)
        _, _, _, _, dec = S.search(P, top=10_000, passes=4, tie_tests=limit, log=lambda s: None)
        tested = [
            d for d in dec if tuple(d.get("swap", ())) == (0, 1) and d["verdict"] != "settled"
        ]
        assert len(tested) == min(want, max(d["pass"] for d in dec)), (limit, dec)
