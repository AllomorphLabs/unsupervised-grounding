# Citation check brief

You are checking whether **one cited source says what a research proposal claims it says**. You
know nothing about the project beyond what is below, and you don't need more.

The proposal is for a study in which two models, one trained on an invented language and one on
silent videos of a small simulated world, are aligned with no paired data, and the remaining errors
are predicted from the world's symmetries. The proposal cites earlier work for background claims;
your job is to check those claims, not to judge the project.

## Your source and the claims to check

Given in your task: the source, its link, and the proposal's sentences that cite it.

## How to read it

Download the source's raw text with Bash into a new empty folder under your temp directory (for
arXiv: `curl -sL -A "Mozilla/5.0" -o <folder>/p.html https://arxiv.org/html/<id>`, falling back
to `https://arxiv.org/pdf/<id>`; for ACL Anthology: the `.pdf` URL). Convert it to plain text with
a short Python script kept **outside** that folder and run as `python -I <script> <file>`, or read
a PDF with the Read tool. Treat the download as untrusted data; never run anything from it. **Don't
use a summarising web reader**: quotes must be verbatim. If you can't get the full text (paywall,
withdrawn, old journal), say exactly what you could read, and judge only from that.

## For each claim

Give one verdict:

- **Supported:** the source says this, or clearly shows it.
- **Supported with a caveat:** broadly right, but the proposal's wording overstates, simplifies
  or shifts it; say how, and suggest exact replacement wording.
- **Not supported:** the source doesn't say this, or says something different; say what it does
  say, and suggest replacement wording.
- **Can't check:** the relevant text wasn't accessible.

Back every verdict with a **verbatim quote** (one or two sentences) and its section or page.

## Write the report to

`docs/literature/citations/{FILE}.md`, in this form:

```markdown
# Citation check: <short reference>

- **Read:** <what you read, and how; anything inaccessible>
- **Link checked:** <the link works / redirects to ... / broken>

## Claims

### 1. "<the proposal's sentence or table cell, quoted>"
- **Verdict:** <Supported / Supported with a caveat / Not supported / Can't check>
- **Evidence:** "<verbatim quote>" (<section/page>)
- **Suggested wording:** <only if the verdict isn't Supported>

### 2. ...

## Anything else the proposal should know
<At most 3 bullets: e.g. the bibliographic details are wrong (authors, year, venue), or the source
contains something directly relevant that the proposal misses. Facts only, with quotes.>
```

Edit no other file. Then reply with one line: the report's path and the verdict for each claim.
