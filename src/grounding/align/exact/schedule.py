"""A whole fit as a schedule of stages, run in one process, in the prototype driver's order
(``sN.key=value`` stages of ``scripts/diagnostics/joint_exact.py``):

- start-up (cold): fresh tables for the matching with the actor share 0 (renormalised), the
background
  rules, the stage's priors (which apply them again);
- each later stage starts with what a fresh process does after loading the saved state: the
background
  rules, the summary model dropped if the stage has none, the stage's priors, per-direction
  weights reset;
- in each stage: kind tying (if on), the first summary model from the words (if the stage has one
and
  none exists yet), then the EM rounds.

The method's default schedule: 8 untied words-only rounds; then tying decided on informed tables,
the
summary model from the words, and 3 joint rounds with split learning, the cavity step and the
inverse prior.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from grounding.align.exact.fit import ExactFit
from grounding.align.exact.tying import kind_tie


@dataclass(frozen=True)
class Stage:
    em: int
    summary: bool  # a summary model in this stage (False: the words alone)
    kind: bool = False  # kind tying at the start of the stage
    inverse: bool = False  # the interventional inverse prior in this stage
    cavity: bool | str = True  # True: each agent's appearances; "all": every thing's facts
    kappa_dir: bool = False
    event: bool = False  # the event-aware summary (a sentence arriving by a change)


# The joint stage reads the event-aware summary (technical decision 58): it passed its pre-set rule
# on all three worlds (pair 1 +4.2, pair 2 +1.8, main +4.4 points).
DEFAULT = (
    Stage(em=8, summary=False),
    Stage(em=3, summary=True, kind=True, inverse=True, event=True),
)


def cold_start(fit):
    """A fresh fit's mixture with the actor share 0 (this engine has no actor term),
    renormalised."""
    lam = fit.t.lam.clone()
    lam[:, -1] = 0.0
    fit.t.lam = lam / lam.sum(1, keepdim=True)
    fit.gauss = None


def run(
    D,
    m,
    fit,
    decoder,
    summary,
    fitb,
    stages=DEFAULT,
    inverse=None,
    judge_batches: int = 1,
    kind_tol: float = 1e-4,
    log=print,
    after_round=None,
    sample_seed: int = 0,
):
    """Run ``stages`` on ``fit`` (already cold-started or loaded); returns the final summary model.
    ``after_round(stage, it, g)``: called after every round (scoring, saving)."""
    g = getattr(fit, "gauss", None)
    if fitb and fitb[0].z is None:
        # (the co-occurrence control) no language model: no summaries, so every stage reads the
        # words alone, and with no language model there is no interventional prior
        stages = tuple(
            replace(st, summary=False, event=False, inverse=False, kappa_dir=False) for st in stages
        )
    for si, st in enumerate(stages):
        ef = ExactFit(
            D,
            m,
            fit,
            decoder,
            summary,
            fitb,
            inverse=inverse if st.inverse else None,
            kappa_dir=st.kappa_dir,
            cavity=st.cavity,
            event=st.event and st.summary,
            sample_seed=sample_seed,
            log=log,
        )
        if si > 0:  # what a fresh process does after loading this point's state
            decoder.kappa_vec = None
            ef.backgrounds()
            if not st.summary:
                g = None
        else:
            ef.backgrounds()
        ef.priors()
        if not st.summary:
            g = None
        if st.kind:
            kind_tie(
                D,
                m,
                fit,
                decoder,
                fitb[:judge_batches],
                tol=kind_tol,
                log=log,
                backgrounds=ef.backgrounds,
            )
        if st.summary and g is None:
            g = summary.from_words(decoder)
        for it in range(st.em):
            g = ef.round(g, it)
            if after_round is not None:
                after_round(si, it, g)
    fit.gauss = g
    decoder.set_summary(g, summary.Phi if g is not None else None)
    return g
