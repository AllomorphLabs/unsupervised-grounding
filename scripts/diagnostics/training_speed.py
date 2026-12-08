"""Training speed variants at real size (scratch): ms per step between evaluations, per variant.

python devmod.py bench_train.py PAIR LANG_YAML FRAME_YAML OUTDIR [variants]
"""

import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path

from grounding.models import train as T

pair, lang_yaml, frame_yaml, outdir = sys.argv[1:5]
want = sys.argv[5].split(",") if len(sys.argv) > 5 else None
STEPS, EVAL = 1500, 500
L = T.ModelsConfig.from_yaml(Path(lang_yaml))
F = T.ModelsConfig.from_yaml(Path(frame_yaml))
base = dict(steps=STEPS, eval_every=EVAL, schedule_steps=150000, max_minutes=60)
variants = {
    "lang base (packed, fused)": ("lang", L, dict(packed=True, fused=True)),
    "lang graphed": ("lang", L, dict(packed=True, fused=True, graphed=True)),
    "lang graphed+compile": ("lang", L, dict(packed=True, fused=True, graphed=True, compile=True)),
    "lang compile": ("lang", L, dict(packed=True, fused=True, compile=True)),
    "lang base, not deterministic": ("lang", L, dict(packed=True, fused=True, deterministic=False)),
    "lang v5 (graphed, compile incl. loss, packed summary decoder)": (
        "lang",
        L,
        dict(packed=True, fused=True, graphed=True, compile=True, fast_eval=True, pack_future=True),
    ),
    "frame v2 (amp, packed, fused, compile)": (
        "obs",
        F,
        dict(amp=True, packed=True, fused=True, compile=True, fast_eval=True),
    ),
    "frame base": ("obs", F, dict()),
    "frame amp+packed+fused": ("obs", F, dict(amp=True, packed=True, fused=True)),
}
for name, (stream, cfg, extra) in variants.items():
    if want and not any(w in name for w in want):
        continue
    kw = dict(base)
    if stream == "obs":
        kw.pop("schedule_steps")
    tc = dataclasses.replace(cfg.train, **kw, **extra)
    out = Path(outdir) / name.replace(" ", "_").replace(",", "").replace("(", "").replace(")", "")
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.time()
    try:
        T.train(Path(pair), stream, T.ModelsConfig(cfg.model, tc), "cuda", out=out)
    except Exception as e:  # noqa: BLE001
        print(f"TRAINBENCH {name}: FAILED {type(e).__name__}: {e}", flush=True)
        continue
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    iv = [
        (b["minutes"] - a["minutes"]) * 60000 / (b["step"] - a["step"])
        for a, b in zip(rows[1:], rows[2:], strict=False)
    ]
    print(
        f"TRAINBENCH {name}: ms/step {[round(x, 1) for x in iv]} (later intervals); "
        f"val loss at {rows[-1]['step']}: {rows[-1]['validation_loss']:.4f}; "
        f"wall {time.time() - t0:.0f}s",
        flush=True,
    )
