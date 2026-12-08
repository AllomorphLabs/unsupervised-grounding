"""One pair, end to end, with the exact method: the corpora, (for grid video) the frames redrawn
from their facts, both models trained, the alignment searched and scored. Each step is skipped if
its output already exists, so an interrupted pair resumes where it stopped; each step's time is
written to the pair's ``pipeline.json``.

    uv run python -m grounding.runs.pair configs/rehearsal-b-grid.yaml --pairs 0
    uv run python -m grounding.runs.pair configs/<condition>.yaml --pairs 0-9 --control lookup

Pair ``k`` of a config named ``<condition>`` is written to ``runs/<condition>/pair-<k>/`` (seed as
``grounding.data.make``). For grid video the drawn corpus goes to ``runs/<condition>-drawn/`` and
the pair itself holds the frames redrawn from their facts (technical decision 29), which the frame
model is trained on and the method reads. The method's settings, every one of them:
``configs/exact-method.yaml`` (``-state.yaml`` for state vectors), its search settings in the file's
``exact:`` section (technical decisions 56-63); nothing is taken from code defaults or flags. A
control changes only the models (decision 61): ``lookup``
puts counted transitions in place of the frame model, ``cooccurrence`` also drops the language
model. After scoring, the scoring stage (``grounding.analysis.measures``) records every measure the
registered tests need from the truth, with its fits from scratch for the method's own run.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from grounding.align.decipher import COUNTS, NO_LM, DecipherConfig
from grounding.align.exact.run import ExactSettings, run_exact
from grounding.analysis.measures import measure_pair
from grounding.analysis.score import score_decipher
from grounding.data.config import CorpusConfig
from grounding.data.corpus import generate_pair
from grounding.data.facts import make_facts_pair
from grounding.data.make import parse_pairs
from grounding.models.train import ModelsConfig, train

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
METHOD = {"grid": CONFIGS / "exact-method.yaml", "state": CONFIGS / "exact-method-state.yaml"}
# the language model's registered recipe: v4, not v5 (log entry 141: on the main-size rehearsal pair
# v5's models read about 9 points worse under the true reading, with two seeds each)
LANG = CONFIGS / "lang-v4.yaml"
FRAMES = {"grid": CONFIGS / "grid-frame-model-v2.yaml", "state": CONFIGS / "state-frame-model.yaml"}
LANG_NAME, FRAME_NAME = "lang", "obs"


def _step(log: dict, name: str, path: Path, fn) -> None:
    """Run ``fn`` unless ``path`` already exists; record its time."""
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        log.setdefault("skipped", []).append(name)
        return
    t0 = time.time()
    fn()
    log[name] = round(time.time() - t0, 1)


def _load(x, cls):
    """A config given as a file or already built."""
    return cls.from_yaml(Path(x)) if isinstance(x, (str, Path)) else x


def run_pair(
    corpus_config,
    k: int,
    runs: Path = Path("runs"),
    control: str | None = None,
    device: str = "cuda",
    method=None,
    lang=LANG,
    frames=None,
    settings: ExactSettings | None = None,
    condition: str | None = None,
    say=print,
) -> dict:
    """Pair ``k`` of ``corpus_config`` (a file, or a ``CorpusConfig`` with ``condition`` named)
    end to end; returns the step times and the score. ``method``, ``lang`` and ``frames``: files
    or built configs (the defaults are the method's). The pair's line in the results ledger
    (``grounding.runs.ledger``) is written when it ends, finished or failed."""
    from grounding.runs.ledger import append, ledger_path, pair_entry

    condition = condition or Path(corpus_config).stem
    pair = Path(runs) / condition / f"pair-{k:03d}"
    times: dict = {}
    try:
        out = _run_pair(corpus_config, k, runs, control, device, method, lang, frames, settings,
                        condition, say, pair, times)  # fmt: skip
    except BaseException as e:
        append(pair_entry(pair, condition, k, control, times, "failed", repr(e)), ledger_path(runs))
        raise
    append(pair_entry(pair, condition, k, control, times), ledger_path(runs))
    return out


def _run_pair(corpus_config, k, runs, control, device, method, lang, frames, settings, condition,
              say, pair, times) -> dict:  # fmt: skip
    cfg = _load(corpus_config, CorpusConfig)
    fmt = "grid" if cfg.observation == "grid" else "state"

    def data():
        if fmt == "grid":
            drawn = Path(runs) / f"{condition}-drawn" / f"pair-{k:03d}"
            if not (drawn / "data" / "obs.npz").exists():
                generate_pair(cfg, cfg.pair_root(k), drawn / "data")
            make_facts_pair(drawn, pair)
        else:
            generate_pair(cfg, cfg.pair_root(k), pair / "data")

    _step(times, "data", pair / "data" / "obs.npz", data)
    if control != "cooccurrence":
        _step(times, "train language model", pair / "models" / LANG_NAME / "model.pt",
              lambda: train(pair, "lang", _load(lang, ModelsConfig), device,
                            out=pair / "models" / LANG_NAME))  # fmt: skip
    if control is None:
        _step(times, "train frame model", pair / "models" / FRAME_NAME / "model.pt",
              lambda: train(pair, "obs", _load(frames or FRAMES[fmt], ModelsConfig), device,
                            out=pair / "models" / FRAME_NAME))  # fmt: skip
    method = method or METHOD[fmt]
    dcfg = _load(method, DecipherConfig)
    if settings is None:  # the method's search settings, from its config file (decision 63)
        if not isinstance(method, (str, Path)):
            raise ValueError("a method config given as an object needs its settings given too")
        settings = ExactSettings.from_yaml(Path(method))
    dcfg = replace(
        dcfg,
        lang_model=NO_LM if control == "cooccurrence" else LANG_NAME,
        frame_model=COUNTS if control in ("lookup", "cooccurrence") else FRAME_NAME,
    )
    name = "exact" if control is None else f"exact-{control}"
    kept: dict = {}  # the search's prepared pieces, handed to the scoring stage (log entry 143)
    _step(times, "align", pair / "align" / name / "summary.json",
          lambda: run_exact(pair, dcfg, name, settings, device, keep=kept,
                            log=lambda s: say(f"[{pair.name}] {s}")))  # fmt: skip
    report = score_decipher(pair, name)
    result = report["result"]
    # the scoring stage (pre-registration §2.2): every measure that needs the truth, after the
    # reading is fixed; the fits from scratch for the method's own run, not for the controls
    _step(times, "measures", pair / "analysis" / f"measures-{name}.json",
          lambda: measure_pair(pair, name, fits=control is None, device=device, k=k,
                               prepared=kept.get("P"),
                               log=lambda s: say(f"[{pair.name}] {s}")))  # fmt: skip
    out = {"pair": str(pair), "control": control, "times": times,
           "modulo_symmetry": result["modulo_symmetry"], "exact": result["exact"]}  # fmt: skip
    (pair / f"pipeline-{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    say(f"PAIR {pair}: {result['modulo_symmetry']:.4f} up to symmetry; times {times}")
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config", type=Path, help="the condition's corpus config")
    p.add_argument("--pairs", default="0", help="a pair number or an inclusive range, e.g. 0-9")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--control", choices=("lookup", "cooccurrence"), default=None)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    for k in parse_pairs(a.pairs):
        run_pair(a.config, k, a.runs, a.control, a.device)


if __name__ == "__main__":
    main()
