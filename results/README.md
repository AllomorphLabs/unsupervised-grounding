# Results ledger

*Generated from `results/ledger.jsonl` by `python -m grounding.runs.ledger report`; don't edit by hand.*
*Updated 2026-12-08T21:22:15+00:00.*

## Progress

- Registered pairs done: **0 of 412**.
- GPU-hours used, every run in the ledger: **11.6** (budget 2,000-3,000).
- Expected GPU-hours left for the registered pairs, at each condition's own mean so far (the controls not included): [TBD: no pair done yet].

| Condition | Registered | Done | Failed | Controls done | Mean GPU-h per pair |
|---|---|---|---|---|---|
| exact-symmetries | 132 | 0 | 0 |  |  |
| ladder-1 | 15 | 0 | 0 |  |  |
| ladder-2 | 15 | 0 | 0 |  |  |
| ladder-3 | 15 | 0 | 0 |  |  |
| ladder-4 | 15 | 0 | 0 |  |  |
| flow-1 | 15 | 0 | 0 |  |  |
| flow-2 | 15 | 0 | 0 |  |  |
| flow-3 | 15 | 0 | 0 |  |  |
| objects-1 | 15 | 0 | 0 |  |  |
| objects-2 | 15 | 0 | 0 |  |  |
| objects-3 | 15 | 0 | 0 |  |  |
| intervention-1 | 10 | 0 | 0 |  |  |
| intervention-2 | 10 | 0 | 0 |  |  |
| intervention-3 | 10 | 0 | 0 |  |  |
| noise-floor | 10 | 0 | 0 |  |  |
| overlap-1 | 10 | 0 | 0 |  |  |
| overlap-2 | 10 | 0 | 0 |  |  |
| overlap-3 | 10 | 0 | 0 |  |  |
| overlap-4 | 10 | 0 | 0 |  |  |
| richness-smaller | 10 | 0 | 0 |  |  |
| richness-richer | 10 | 0 | 0 |  |  |
| scrambled | 10 | 0 | 0 |  |  |
| grammar-only | 10 | 0 | 0 |  |  |
| cipher | 10 | 0 | 0 |  |  |

Other runs in the ledger (not registered conditions): calibration-b-grid, pilot-grid-facts, rehearsal-b-grid, rehearsal-b-state.

## Complete conditions

Summarised only once every registered pair of a condition is done; the registered analyses themselves are run by `grounding.analysis.registered`.

None yet.

## Events

- 2026-12-08T03:51:00+00:00: GPU fault (FECS exception): two jobs had been started at once; both hung 52 min; rerun one at a time (log entry 145)
- 2026-12-08T07:35:00+00:00: method frozen at signed b17ef4a (noise-floor word-class fallback); checks of pre-registration §6.4 started from a clean worktree (log entry 145)
- 2026-12-08T13:20:00+00:00: confirmation check passed (lured pairs 5-6) and calibration check passed (3 of 3) (log entry 146)
- 2026-12-08T16:23:00+00:00: state-vector rehearsal stopped: GPU memory spilled 3.5 GB; memory fix with identical results (grid fit+refit and state-vector decode hashes match b17ef4a) (log entry 147)
- 2026-12-08T20:15:07+00:00: state-vector rehearsal finished with the memory fix: the true reading up to symmetry, 71.9%; search 2 h 32 min, no spill [rehearsal-b-state 0] (log entry 147)
- 2026-12-08T21:03:54+00:00: pre-registration published on OSF: https://osf.io/39xfh/ (DOI 10.17605/OSF.IO/39XFH); registered documents at 12231db, frozen code prereg-v1 (1f60fc4); prereg/LOCK written (log entry 148)
- 2026-12-08T21:22:15+00:00: speed-ups verified bit-identical (kernel traffic, kept near-tie fits): grid fit/refit and state-vector decode hashes, and a full main-size grid search (20 decisions, reading, finalists and decoded frames identical); 59.3 min against 63.1 under processor load; tagged prereg-v1.1 [rehearsal-b-grid 0] (log entry 149)
