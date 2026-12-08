# unsupervised-grounding

**When an AI decodes a language with no dictionary, some mistakes are unavoidable. This project predicts, before the experiment runs, which mistakes those should be, and then checks.**

This repository holds the code for *Predicting the Limits of Unsupervised Grounding*, the first project from [Allomorph](https://allomorphlabs.com), an independent research organisation working on hard, open problems in computer science. It has been public since its first commit, so every step of the work can be checked.

## The idea

We build a small simulated world and describe it in two ways that never meet: sentences in an invented language, and silent grid "videos". One model learns only from the sentences, and another only from the videos. We then decode the sentences using what the second model has learned, with no dictionary and no paired examples. Because we built the world, every answer can be checked against the truth.

The central prediction is that the remaining mistakes can be worked out in advance from the world's symmetries. Where two things play exactly the same role, like twin characters who follow the same rules, nothing in the data can tell them apart, so they should be swapped in half of all runs and never otherwise confused. Where two things are only *almost* alike, they should be mixed up some of the time, more often the closer they are. Give one of them a distinctive habit, and its confusion should disappear while nothing else changes. Recent work has proven the exact-symmetry limit for two models of the same kind of data; here the two models see different kinds of data that share only a world, and the near-symmetry prediction is new.

There's an interactive explanation on the website: <https://allomorphlabs.com/research/unsupervised-grounding/>.

## Status

**Phase 4 of 5: the study is pre-registered, and the main experiments are next.**

- **Registered on 8 December 2026** on the Open Science Framework: [osf.io/39xfh](https://osf.io/39xfh/) (DOI [10.17605/OSF.IO/39XFH](https://doi.org/10.17605/OSF.IO/39XFH)). The [pre-registration](docs/preregistration.md) fixes every world, condition, sample size and test; the method is frozen at the tag `prereg-v1`.
- **The frozen method passed its checks on newly generated data,** with pass rules fixed before any of it existed: two fresh pairs of the world it was developed on (87.0% and 80.3% of held-out sentences decoded to the right world state, up to the world's symmetries) and all three pairs of a separately built calibration world (88.6%, 85.2%, 81.7%). On a world of the main experiments' size it reads 68.2% (grid video) and 71.9% (state vectors).
- **Every control is built:** co-occurrence and lookup-table baselines, a scrambled world, grammar only, a world with no symmetries, a cipher of a language stream, and a zero-pair geometric baseline.

Next: the 392 registered pairs of the main conditions, about 1,400 GPU-hours on one GPU. Every attempt, including the ones that failed, is recorded in the [experiment log](docs/alignment-attempts.md), and every run in the [results ledger](results/README.md).

## Documents

- **[Pre-registration](docs/preregistration.md)**: the hypotheses, worlds, conditions, sample sizes, the frozen method and every test, fixed before the main experiments run.
- **[Research proposal](docs/proposal.md)**: the question, background, design and preliminary results. Also as a PDF: [predicting-the-limits-of-unsupervised-grounding.pdf](https://allomorphlabs.com/proposals/predicting-the-limits-of-unsupervised-grounding.pdf).
- **[Experiment log](docs/alignment-attempts.md)**: every alignment attempt, in plain language: why it was tried, what was done, what happened and what it means.
- **[Technical decisions](docs/technical-decisions.md)**: the engineering choices behind the code, and the reasons for each.
- **[Literature review](docs/literature-review.md)**: the novelty check, with every source, how much of it was read and what it means for the design.

## Running the code

You need [uv](https://docs.astral.sh/uv/), which installs the right Python version (3.15) and every dependency:

```
uv sync
uv run pytest
```

**One grid-video pair with the frozen method**, in a world derived from the pilot (the main worlds are not run until the pre-registration is published). Times are for one consumer laptop GPU.

```
# Generate the two independent streams (written to runs/), then redraw the frames from their facts.
uv run python -m grounding.data.make configs/pilot-grid-lured.yaml --pairs 5
uv run python -m grounding.data.facts runs/pilot-grid-lured/pair-005 runs/pilot-grid-facts/pair-005

# Train each model from scratch on its own stream: about an hour, and a few minutes.
uv run python -m grounding.models.train runs/pilot-grid-facts/pair-005 --stream lang --config configs/lang-50k-steps.yaml --out runs/pilot-grid-facts/pair-005/models/lang-ps
uv run python -m grounding.models.train runs/pilot-grid-facts/pair-005 --stream obs --config configs/grid-frame-model.yaml --out runs/pilot-grid-facts/pair-005/models/obs-joint

# Align the two with no paired data (about 4-6 hours), then score against the hidden truth.
uv run python -m grounding.align.decipher runs/pilot-grid-facts/pair-005 --config configs/grid-frozen-v2.yaml --name frozen-v2
uv run python -m grounding.analysis.score runs/pilot-grid-facts/pair-005 --kind decipher --name frozen-v2
```

Every run records its configuration, seeds and code commit, and reproduces exactly from them.

**The controls and measures**, each from its own command:

```
# The cipher control (minutes, CPU only).
uv run python -m grounding.align.cipher configs/pilot-lured.yaml --pair 0

# The zero-pair geometric baseline, and its score.
uv run python -m grounding.align.run runs/pilot-grid-facts/pair-005 --kind model --config configs/zero-pair-frozen.yaml --name zero-pair
uv run python -m grounding.analysis.score runs/pilot-grid-facts/pair-005 --kind model --config configs/zero-pair-frozen.yaml --name zero-pair

# H1: does the language model encode the world? (state probes, the continuation test, consequences)
uv run python -m grounding.analysis.h1 runs/pilot-grid-facts/pair-005 --lang-model lang-ps
```

Scoring reads each pair's hidden ground truth, which the training and alignment code never touch. It refuses to analyse a main condition until the pre-registration is published.

## Principles

- **Pre-registered.** Predictions, thresholds and tests are published before the main experiments run.
- **Open.** The code has been public since the first commit. The simulator, renderers, datasets, trained models and results, null results included, will be published here.
- **From scratch.** No pretrained weights or tokenisers are used, so nothing outside the experiment can leak into it, and no word of the invented language resembles English.

## Licence

- **Code:** [MIT](LICENSE).
- **Documents** in [`docs/`](docs/), including the proposal and the pre-registration: [CC BY 4.0](LICENSE-docs). Share and adapt them freely, with credit to AllomorphLabs. Quotations from other authors' works remain theirs.
- **Data and trained models**, when released: CC BY 4.0.

## Credits

- The invented language is checked against English using word-frequency data from [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer, licensed under [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- English glosses are drafted from [Princeton WordNet 3.0](https://wordnet.princeton.edu/) (Princeton University, "About WordNet", 2010), used under the [WordNet licence](https://wordnet.princeton.edu/license-and-commercial-use).

## Links

- Website: <https://allomorphlabs.com>
- Allomorph on GitHub: <https://github.com/allomorphlabs>
