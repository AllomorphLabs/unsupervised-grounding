"""Does the language model's summary forget a lasting fact? (diagnosis only: hidden labels and
the key's words.) Over real sentences where an agent is truly hungry, the summary's projection on
that agent's hunger direction (mean summary hungry minus normal), binned by sentences since the
agent's hunger was last mentioned ("<name> ... pufod"). A summary that tracks the state gives a
flat profile; one that remembers the mention gives a decaying one.

    uv run python scripts/diagnostics/hunger_fade.py PAIR [n_ep=400] [names=7,11] [hungry=22]
"""

import sys
from pathlib import Path

import numpy as np
import torch

from grounding.analysis.labels import load_lang_labels
from grounding.data.load import load_lang
from grounding.data.tokens import STOP
from grounding.models.train import load_model

pair = Path(sys.argv[1])
opt = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
lang = load_lang(pair / "data")
L = load_lang_labels(pair / "data")
lm = load_model(pair / "models" / "lang-ps", "cpu").eval()
stop = lang.words.index(STOP)
names = [int(x) for x in opt.get("names", "7,11").split(",")]
w_h = int(opt.get("hungry", 22))
rng = np.random.default_rng(1)
S = L.sentences
ep_s, step_s, kind_s, start_s = S[:, 0], S[:, 1], S[:, 2], S[:, 4]
idx = np.where(kind_s == 0, 0, step_s + 1)
hung = L.states[L.state_start[ep_s] + idx][:, 2:4]
eps = rng.choice(np.flatnonzero(~lang.held_out), int(opt.get("n_ep", 400)), replace=False)
rows_by_ep = {}
order = np.argsort(ep_s, kind="stable")
bounds = np.searchsorted(ep_s[order], [eps, eps + 1])
Z, H, SINCE, STARTS = [], [], [], []
with torch.no_grad():
    for e, (lo, hi) in zip(eps, bounds.T, strict=True):
        rows = order[lo:hi]
        toks = lang.episode(e)
        if len(toks) > 1024:
            continue
        a = lang.episode_start[e]
        ends, since = [], []
        last = [-1, -1]
        for k, r in enumerate(rows):
            b = start_s[r] - a
            c = b
            while toks[c] != stop:
                c += 1
            sent = set(toks[b:c].tolist())
            for i in range(2):
                if names[i] in sent and w_h in sent:
                    last[i] = k
            ends.append(c)
            since.append([k - last[i] if last[i] >= 0 else -1 for i in range(2)])
        z = lm.summaries(torch.tensor(toks.astype(np.int64))[None])[0].float()
        Z.append(z[torch.tensor(ends)])
        H.append(hung[rows])
        SINCE.append(np.array(since))
        st_ = np.zeros(len(rows), bool)
        st_[0] = True
        STARTS.append(st_)
Z = torch.cat(Z)
H = np.concatenate(H)
SINCE = np.concatenate(SINCE)
EPS_START = np.concatenate(STARTS)
sd = Z.std(0) + 1e-6
Zs = (Z - Z.mean(0)) / sd
for i, nm in ((0, "A"), (1, "B")):
    d = Zs[H[:, i] == 1].mean(0) - Zs[H[:, i] == 0].mean(0)
    proj = (Zs @ d / (d @ d)).numpy()  # 1 ~ the mean hungry level, 0 ~ the mean normal level
    base0 = proj[H[:, i] == 0].mean()
    out = []
    for lo_, hi_ in ((0, 1), (1, 3), (3, 6), (6, 10), (10, 20), (20, 10**9)):
        m = (H[:, i] == 1) & (SINCE[:, i] >= lo_) & (SINCE[:, i] < hi_)
        if m.sum() > 20:
            out.append(
                f"[{lo_},{hi_ if hi_ < 10**9 else 'inf'}): {proj[m].mean() - base0:+.2f} (n "
                f"{int(m.sum())})"
            )
    print(
        f"agent {nm}: hunger projection above the normal level, while truly hungry, by sentences "
        f"since hunger was last mentioned: " + "; ".join(out)
    )
    if "save" in opt:  # the truth direction, in the probe's file format (diagnosis only)
        torch.save({f"truth {nm}": {"raw": d * sd, "sd": sd}}, f"{opt['save']}-{nm}.pt")

# --- while truly NORMAL: the projection by sentences since the agent's hunger last ENDED (in the
# truth); a predictive summary that anticipates hunger returning would rise with time since eating
if opt.get("normal") == "1":
    # sentences since the last true hungry -> normal change, per agent, within each episode
    since_n = np.full((len(H), 2), -1)
    k = 0
    for _Hs in [H]:
        pass
    ep_rows = np.concatenate([[0], np.cumsum([len(z) for z in [None]])]) if False else None
    for i, nm in ((0, "A"), (1, "B")):
        d = Zs[H[:, i] == 1].mean(0) - Zs[H[:, i] == 0].mean(0)
        proj = (Zs @ d / (d @ d)).numpy()
        base0 = proj[H[:, i] == 0].mean()
        # walk the concatenated sentences; an episode starts where SINCE resets to -1 for both
        # agents is
        # not reliable, so recompute from the truth sequence with episode breaks from the stored
        # lengths
        out, last = [], -1
        cnt = -1
        series = []
        for r in range(len(H)):
            if EPS_START[r]:
                cnt = -1
            if r > 0 and not EPS_START[r] and H[r - 1, i] == 1 and H[r, i] == 0:
                cnt = 0
            elif cnt >= 0:
                cnt += 1
            if H[r, i] == 1:
                cnt = -1
            series.append(cnt)
        series = np.array(series)
        for lo_, hi_ in ((0, 1), (1, 3), (3, 6), (6, 10), (10, 20), (20, 10**9)):
            m = (H[:, i] == 0) & (series >= lo_) & (series < hi_)
            if m.sum() > 20:
                out.append(
                    f"[{lo_},{hi_ if hi_ < 10**9 else 'inf'}): {proj[m].mean() - base0:+.2f} (n "
                    f"{int(m.sum())})"
                )
        print(
            f"agent {nm}: hunger projection (0 = mean normal, 1 = mean hungry) while truly "
            f"NORMAL, by "
            f"sentences since hunger ended: " + "; ".join(out)
        )
