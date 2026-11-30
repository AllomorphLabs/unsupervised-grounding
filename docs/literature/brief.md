# Reading brief for one source

You are reading **one** research paper for a novelty check, and writing a structured report on it.
You know nothing about the project except what is below; you don't need more.

## The project, in brief

A small simulated world produces two independent data streams: descriptions in an invented
language, and silent grid "videos" of the world. One model is trained from scratch on each stream.
The two are then aligned with **no paired data** (no example says which sentence goes with which
frame), and the alignment is scored against the world's known ground truth.

The project claims that no earlier work combines all three of:

1. **a controlled world with ground-truth scoring;**
2. **alignment of a language model trained only on text with a separately trained model of what is
   seen, with no paired data;**
3. **predictions, registered in advance, of which errors must remain,** derived from the world's
   symmetries. Entities that are interchangeable under the world's rules (its automorphisms) should
   be swapped, nothing else should be, and breaking a symmetry should remove its confusion and
   change nothing else. **Near-symmetries** (relabellings that almost preserve the rules) should be
   confused in proportion to how nearly they hold, measured by a violation rate.

Two further tests are claimed as new: that graded prediction for near-symmetries (hypothesis H3),
and how alignment degrades when each stream describes things the other lacks, i.e. partial overlap
between the two worlds (hypothesis H4).

Already known, and not a threat by itself: for two models of the **same** data, unpaired alignment is
fixed only up to the data's symmetries (Syrota et al., 2026; Xu & Kanan, 2026). The project's
streams share a world but no data, so that proof doesn't cover them.

## Your source

{SOURCE}: {TITLE}, {LINK}

Read the full text. Prefer the arXiv HTML version (arxiv.org/html/<id>) or the PDF. Include the
appendices if they contain the method or the main results. If you can't get the full text, say
exactly what you could read, and stop there rather than guessing.

## Rules

- **Report only what the text says.** Nothing from memory or from other papers. If the text doesn't
  answer a question, write "not stated".
- **Quote** the key passages (one or two sentences each), with a section, page or figure number.
- Don't judge how much the paper threatens the project; that's done later. Describe; don't rate.
- Keep the report under about 900 words, quotes included.

## Write the report to

`docs/literature/reports/{FILE}.md`, in exactly this form:

```markdown
# {SOURCE}: <short title>

- **Read:** <what you read: full text, appendices A-C, figures, or what you couldn't access>
- **Version:** <arXiv version and date, or venue>

## What it does
<3-5 sentences: the question, the setup, the method.>

## Data and pairing
- Modalities or data sources aligned: <...>
- Are the models trained on the same data, on different data from the same source, or on different
  modalities? <...>
- **Is any paired data used**, for training, for fitting the alignment, for choosing
  hyperparameters, or for anchoring/seeding the match? <yes/no, and exactly where; quote>
- Is there a known ground truth for the alignment, and how is it scored? <...>

## Symmetries and errors
- Does it discuss symmetries, isometries, automorphisms, or ambiguities that alignment can't resolve?
  <quote>
- **Does it predict, in advance, which items will be confused?** <yes/no; quote>
- Does it measure which items get confused, and relate that to any property of the data? <quote>
- Anything resembling near-symmetries, graded confusion, or breaking a symmetry? <quote or "not stated">

## Partial overlap
- Does it study the two sides containing different sets of things (partial overlap)? <quote or "not stated">

## Main results
<The headline numbers or theorems, with where they appear.>

## Points that bear on the project
<Up to 5 bullets, each a fact from the paper with a quote, that relates to claims 1-3, H3 or H4
above. Facts only, no rating.>

## Could not determine
<Anything you couldn't settle from the text.>
```

Then reply with one line: the report's path, and whether paired data is used (yes/no/unclear).
