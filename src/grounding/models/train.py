"""Training one model of a pair on its own stream.

    uv run python -m grounding.models.train runs/pilot/pair-000 --stream lang

Reads the pair's public data only, trains for ``steps`` steps or until the time
budget runs out, and writes to ``<pair>/models/<stream>/``:

    model.pt        weights of the best model, and the configs needed to rebuild it
    metrics.jsonl   training and validation loss over time
    summary.json    the best step, its validation loss, and the final held-out loss
    run.json        configs, training seed, git commit, package versions

A share of the training episodes is set aside for validation, and the model
kept is the one with the lowest validation loss. The held-out episodes are
reserved for scoring: they play no part in training or in choosing the model,
and their loss is reported once, at the end, for information only.

The training seed comes from the pair's root seed, from a part of the stream's
seed reserved for training, so every pair has an independent training seed.
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from grounding.data.corpus import PARTS
from grounding.data.load import load_lang, load_obs
from grounding.data.tokens import STOP
from grounding.models.transformer import FrameModel, LanguageModel, ModelConfig, count_parameters
from grounding.runs.record import make_record, read_record, write_record
from grounding.runs.seeds import part_rngs


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 20_000
    batch_size: int = 32
    lr: float = 3e-4
    warmup: int = 200
    weight_decay: float = 0.1
    eval_every: int = 500
    max_minutes: float = 10.0
    validation: float = 0.1  # share of training episodes used to choose the best step
    amp: bool = False  # bfloat16 mixed precision on the GPU: faster, slightly less exact
    # The learning-rate schedule's length, if not ``steps``: training can stop partway through a
    # longer schedule, as the time limit used to stop the language model (decision 36).
    schedule_steps: int | None = None
    # PyTorch's deterministic algorithms, so that training reproduces itself bit for bit on the GPU
    # (without them, additions done in whatever order the GPU finishes, as in an embedding's
    # gradient, make two runs differ in the last bits).
    deterministic: bool = False
    # The training step recorded as a CUDA graph and replayed (language models on the GPU): batches
    # padded to a multiple of 64 tokens, the summary's sentence ends chosen on the computer's side
    # by their own seeded generator, the optimiser capturable with its learning rate on the GPU.
    # The same loss and updates up to the rounding of the padded shapes and a different random
    # choice of sentence ends, with far fewer kernel launches and no waits for the GPU
    # (decision 47).
    graphed: bool = False
    # Each batch's episodes packed end to end for the language model's backbone instead of padded
    # to the longest (LanguageModel.loss_packed), and the frame model's head run on real frames
    # only (FrameModel.loss): the same loss up to rounding, about a third less work.
    # Training-variation check: scripts/diagnostics/train_variants_check.py.
    packed: bool = False
    # AdamW as one fused GPU kernel instead of a few hundred small ones a step (the same update up
    # to rounding; about a quarter less time a step on the main worlds, launch-bound; decision 57).
    fused: bool = False
    # Another independent training run of the same pair (0: the pair's own training seed). Used to
    # measure how much what the method reads from a model varies between training runs.
    seed_offset: int = 0
    # The transformers' forward passes compiled (torch.compile: layer norms, activations, biases and
    # residual additions fused into fewer kernels). The same model up to rounding.
    compile: bool = False
    # Validation losses in training's precision and packing, read off the GPU once per evaluation
    # (the same losses up to rounding; the held-out loss at the end is computed as before).
    fast_eval: bool = False
    # (graphed + packed) the summary's decoder run on each sentence end's real next tokens, packed
    # end to end, not on padding past the episode's end (about a tenth of its work): the same loss
    # up to rounding (plan_future).
    pack_future: bool = False


@dataclass(frozen=True)
class ModelsConfig:
    """Model and training settings for both streams, read from ``configs/*-models.yaml``."""

    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> ModelsConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(ModelConfig(**raw.get("model", {})), TrainConfig(**raw.get("train", {})))


def training_seed(root: int, stream: str) -> int:
    return int(part_rngs(root, stream, PARTS[stream])["train"].integers(2**31))


def _episodes(starts: np.ndarray, total: int) -> list[tuple[int, int]]:
    ends = np.append(starts[1:], total)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


# See Batches: checked bit for bit under deterministic training (decision 46).
HOST_ANCHORS = True
# See train(): deterministic mode's NaN fill of new memory (bit for bit the same without it).
FILL_UNINITIALISED = os.environ.get("GROUNDING_TRAIN_FILL") == "1"


class Batches:
    """Padded batches of whole episodes from one stream."""

    def __init__(
        self, stream: str, data_dir: Path, device: torch.device, validation: float, seed: int
    ):
        self.stream, self.device = stream, device
        # Language batches also hand back their own copy in the computer's memory, so the
        # summary's sentence ends are found without waiting for the GPU (decision 32). Checked bit
        # for bit under deterministic training (scripts/diagnostics/train_exact.py; decision 46).
        self.host_anchors = HOST_ANCHORS
        if stream == "lang":
            s = load_lang(data_dir)
            self.data = torch.from_numpy(s.tokens.astype(np.int64))
            self.vocab = len(s.words)
            self.anchor = s.words.index(STOP)  # sentence ends: public structure
        elif stream == "obs":
            s = load_obs(data_dir)
            self.data = torch.from_numpy(s.frames.astype(np.float32))
            self.frame_size = s.frames.shape[1]
        else:
            raise ValueError(f"unknown stream {stream!r}")
        spans = _episodes(s.episode_start, len(self.data))
        train = [sp for sp, h in zip(spans, s.held_out, strict=True) if not h]
        self.held_out = [sp for sp, h in zip(spans, s.held_out, strict=True) if h]
        # The validation split has its own random stream, separate from batch sampling.
        order = np.random.default_rng([seed, 1]).permutation(len(train))
        n_val = round(validation * len(train))
        self.validation = [train[i] for i in sorted(order[:n_val])]
        self.train = [train[i] for i in sorted(order[n_val:])]
        self.longest = max(b - a for a, b in spans)

    def make_model(self, cfg: ModelConfig) -> torch.nn.Module:
        if self.stream == "lang":
            return LanguageModel(self.vocab, cfg, anchor=self.anchor if cfg.future else None)
        return FrameModel(self.frame_size, cfg)

    def _to_device(self, x: torch.Tensor) -> torch.Tensor:
        """Copied from page-locked memory without waiting: a copy from ordinary memory makes the
        CPU wait for all the GPU's queued work first, so each training step waited for the last
        to finish before building its batch (decision 32). The data copied is the same."""
        if self.device.type != "cuda":
            return x.to(self.device)
        return x.pin_memory().to(self.device, non_blocking=True)

    def batch(self, spans: list[tuple[int, int]]):
        t = max(b - a for a, b in spans)
        if self.stream == "lang":
            out = torch.full((len(spans), t), self.vocab, dtype=torch.int64)
            for i, (a, b) in enumerate(spans):
                out[i, : b - a] = self.data[a:b]
            if self.host_anchors:  # the batch's own copy, so finding sentence ends needn't wait
                return self._to_device(out), out
            return (self._to_device(out),)
        out = torch.zeros((len(spans), t, self.frame_size))
        mask = torch.zeros((len(spans), t), dtype=torch.bool)
        for i, (a, b) in enumerate(spans):
            out[i, : b - a] = self.data[a:b]
            mask[i, : b - a] = True
        return self._to_device(out), self._to_device(mask)


GRAPH_PAD = 64  # graphed steps pad each batch to a multiple of this many tokens


def graphed_anchors(
    host: torch.Tensor, anchor: int, pad_len: int, rng: np.random.Generator, per_episode: int = 16
):
    """The graphed step's sentence ends: up to ``per_episode`` per episode, chosen uniformly at
    random without replacement (in the order drawn), as rows and columns padded to a fixed count
    with a dummy anchor at the batch's last position, whose next tokens are all padding."""
    rows, cols = [], []
    for b in range(host.shape[0]):
        ends = np.flatnonzero(host[b].numpy() == anchor)
        if len(ends) > per_episode:
            ends = ends[rng.permutation(len(ends))[:per_episode]]
        rows += [b] * len(ends)
        cols += ends.tolist()
    total = host.shape[0] * per_episode
    rows += [0] * (total - len(rows))
    cols += [pad_len - 1] * (total - len(cols))
    return torch.tensor(rows), torch.tensor(cols)


class GraphedStep:
    """One training step recorded as a CUDA graph per padded batch length and replayed."""

    def __init__(self, model, opt, amp: bool, batch: int, pad: int, per_episode: int = 16):
        self.model, self.opt, self.amp, self.batch, self.pad = model, opt, amp, batch, pad
        self.n_anchors = batch * per_episode
        self.graphs: dict = {}
        self.pool = None

    def _record(self, T: int, dev):
        tok = torch.full((self.batch, T), self.pad, dtype=torch.int64, device=dev)
        rows = torch.zeros(self.n_anchors, dtype=torch.int64, device=dev)
        cols = torch.zeros(self.n_anchors, dtype=torch.int64, device=dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self.opt.zero_grad(set_to_none=False)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.amp, cache_enabled=False
            ):
                loss = self.model.loss(tok, anchors=(rows, cols))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
        self.pool = g.pool()
        self.graphs[T] = (g, tok, rows, cols, loss)

    def __call__(self, tok: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor):
        T = tok.shape[1]
        if T not in self.graphs:
            self._record(T, tok.device)
        g, s_tok, s_rows, s_cols, loss = self.graphs[T]
        s_tok.copy_(tok, non_blocking=True)
        s_rows.copy_(rows, non_blocking=True)
        s_cols.copy_(cols, non_blocking=True)
        g.replay()
        return loss


PACK_BUCKET = 256  # graphed packed steps pad each batch's token count to a multiple of this


def plan_future(lens, rows, cols, fixed, pad: int, future: int):
    """(packed summary decoder) Each sentence end's next ``future`` tokens, cut to those inside its
    episode and packed end to end, then padding up to the next multiple of ``PACK_BUCKET`` in a
    fixed number of runs (each at least one token, none longer than ``future``: 6 for 48), so the
    shapes are fixed per bucket. A sentence end with no tokens after it keeps one position, whose
    target is padding. Causal attention and ignored padding targets make this the padded decoder's
    loss up to rounding. Returns (total, (anchor of each position, its position in the run, input
    token, target token, whether it is the run's summary position, run bounds))."""
    A = len(rows)
    padded = F.pad(fixed, (0, future), value=pad)
    fut = padded[rows[:, None], cols[:, None] + 1 + torch.arange(future)]  # A x future
    n_i = (lens[rows] - cols - 1).clamp(min=0, max=future).clamp(min=1)
    tot = int(n_i.sum())
    # padding of nseg to nseg + PACK_BUCKET - 1 tokens, in nseg runs of 1 to ``future`` tokens
    nseg = -(-(PACK_BUCKET - 1) // max(future - 1, 1))
    n_pad = -(-(tot + nseg) // PACK_BUCKET) * PACK_BUCKET
    extra = n_pad - tot
    seg = torch.full((nseg,), extra // nseg, dtype=torch.int64)
    seg[: extra % nseg] += 1
    fa = torch.zeros(n_pad, dtype=torch.int64)
    fa[:tot] = torch.repeat_interleave(torch.arange(A), n_i)
    starts = torch.cumsum(n_i, 0) - n_i
    fj = torch.cat(
        [torch.arange(tot) - torch.repeat_interleave(starts, n_i)]
        + [torch.arange(int(k)) for k in seg]
    )
    real = torch.arange(n_pad) < tot
    ftok = torch.full((n_pad,), pad, dtype=torch.int64)
    ftgt = torch.full((n_pad,), pad, dtype=torch.int64)
    a_r, j_r = fa[:tot], fj[:tot]
    ftgt[:tot] = fut[a_r, j_r]
    later = j_r > 0
    ftok[:tot][later] = fut[a_r[later], j_r[later] - 1]
    is_sum = real & (fj == 0)
    fcu = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(torch.cat([n_i, seg]), 0)]).to(
        torch.int32
    )
    return n_pad, (fa, fj, ftok, ftgt, is_sum, fcu)


def plan_packed(
    host: torch.Tensor,
    pad: int,
    anchor: int,
    longest: int,
    rng,
    per_episode: int = 16,
    future: int = 0,
):
    """A packed batch planned on the computer's side, in shapes fixed per bucket of total length
    (``LanguageModel.loss_planned``): the episodes' tokens end to end, then a padding episode up
    to the next multiple of ``PACK_BUCKET`` (at least one token, its targets ignored); and the
    summary's sentence ends chosen by ``graphed_anchors`` on the batch padded to ``longest``."""
    b, t = host.shape
    lens = (host != pad).sum(1)
    n = int(lens.sum())
    n_pad = -(-(n + 1) // PACK_BUCKET) * PACK_BUCKET
    lens_l = lens.tolist()
    starts = torch.cumsum(lens, 0) - lens
    idx = torch.cat([i * t + torch.arange(k) for i, k in enumerate(lens_l)])
    ext = F.pad(host, (0, 1), value=pad).reshape(-1)
    flat = torch.full((n_pad,), pad, dtype=torch.int64)
    tgt = torch.full((n_pad,), pad, dtype=torch.int64)
    pos = torch.zeros(n_pad, dtype=torch.int64)
    flat[:n] = host.reshape(-1)[idx]
    tgt[:n] = ext[idx + idx // t + 1]
    pos[:n] = torch.cat([torch.arange(k) for k in lens_l])
    pos[n:] = torch.arange(n_pad - n)
    cu = torch.cat([starts, torch.tensor([n, n_pad])]).to(torch.int32)
    fixed = torch.full((b, longest), pad, dtype=torch.int64)
    fixed[:, :t] = host
    rows, cols = graphed_anchors(fixed, anchor, longest, rng, per_episode)
    if future:  # (packed summary decoder) its runs too; the key gains their bucket
        f_pad, fplan = plan_future(lens, rows, cols, fixed, pad, future)
        return (n_pad, f_pad), (flat, tgt, pos, cu, starts, fixed, rows, cols, *fplan)
    return n_pad, (flat, tgt, pos, cu, starts, fixed, rows, cols)


class GraphedPackedStep:
    """``GraphedStep`` for packed batches: one CUDA graph per bucket of total length, recorded on
    first use and replayed."""

    def __init__(self, model, opt, amp: bool, longest: int):
        self.model, self.opt, self.amp, self.longest = model, opt, amp, longest
        self.graphs: dict = {}
        self.pool = None

    def _loss(self, ins):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp, cache_enabled=False):
            return self.model.loss_planned(*ins, longest=self.longest)

    def _record(self, key, ins):
        static = [x.clone() for x in ins]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self.opt.zero_grad(set_to_none=False)
            loss = self._loss(static)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
        self.pool = g.pool()
        self.graphs[key] = (g, static, loss)

    def eager(self, ins):
        """A real training step run eagerly on a side stream (before recording, as CUDA graphs
        require)."""
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            loss = self._loss(ins)
            self.opt.zero_grad(set_to_none=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
        torch.cuda.current_stream().wait_stream(side)
        return loss

    def __call__(self, key, ins):
        if key not in self.graphs:
            self._record(key, ins)
        g, static, loss = self.graphs[key]
        for d, x in zip(static, ins, strict=True):
            d.copy_(x, non_blocking=True)
        g.replay()
        return loss


def compile_model(model) -> None:
    """Compile each transformer's forward passes in place (training's hot path); the weights and
    the saved state are untouched."""
    for name in ("backbone", "future_decoder"):
        bb = getattr(model, name, None)
        if bb is not None:
            # (dynamic: the token count changes with every batch; one compiled version serves all)
            bb.forward = torch.compile(bb.forward, dynamic=True)
            bb.forward_packed = torch.compile(bb.forward_packed, dynamic=True)
    joint = getattr(model, "joint", None)
    if joint is not None:  # the frame model's joint head: most of its step's work
        joint.forward = torch.compile(joint.forward, dynamic=True)


def _lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    total = cfg.schedule_steps or cfg.steps
    progress = (step - cfg.warmup) / max(1, total - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def mean_loss(
    model, data: Batches, spans_all: list[tuple[int, int]], batch_size: int, tc=None
) -> float:
    """Mean loss over ``spans_all``, batch by batch, weighted by batch size. With ``tc`` (training's
    config) and ``tc.fast_eval``: in training's precision and packing (the same losses up to
    rounding), each batch's loss kept on the GPU and read once at the end."""
    model.eval()
    fast = tc is not None and tc.fast_eval and data.device.type == "cuda"
    total, n = (torch.zeros((), device=data.device, dtype=torch.float64) if fast else 0.0), 0
    for i in range(0, len(spans_all), batch_size):
        spans = spans_all[i : i + batch_size]
        batch = data.batch(spans)
        if fast:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc.amp):
                if tc.packed and data.stream == "lang":
                    loss = model.loss_packed(*batch)
                elif tc.packed:
                    loss = model.loss(*batch, packed=True)
                else:
                    loss = model.loss(*batch)
            total += loss.double() * len(spans)
        else:
            total += model.loss(*batch).item() * len(spans)
        n += len(spans)
    model.train()
    total = float(total)
    return total / n if n else float("nan")


def train(
    pair: Path, stream: str, cfg: ModelsConfig, device: str | None = None, out: Path | None = None
) -> dict[str, Any]:
    """Train one model and write it under ``<pair>/models/<stream>/``. Returns a summary."""
    pair = Path(pair)
    out = Path(out) if out else pair / "models" / stream
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; refusing to overwrite a trained model")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if cfg.train.deterministic and dev.type == "cuda":
        # cuBLAS needs a fixed workspace to be deterministic; set before its first use here.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        # Deterministic mode also fills every new tensor's memory with NaN before use, a guard
        # against reading memory never written; nothing here reads such memory, so the results are
        # the same bit for bit without it (train_variants_check.py), and a step is about a sixth
        # faster.
        torch.utils.deterministic.fill_uninitialized_memory = FILL_UNINITIALISED
    root = read_record(pair / "data").seed
    seed = training_seed(root, stream)
    if cfg.train.seed_offset:
        seed = int(np.random.default_rng([seed, cfg.train.seed_offset]).integers(2**31))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    data = Batches(stream, pair / "data", dev, cfg.train.validation, seed)
    model_cfg = ModelConfig(**{**asdict(cfg.model), "context": data.longest})
    model = data.make_model(model_cfg).to(dev)
    tc = cfg.train
    if tc.compile and dev.type == "cuda":
        compile_model(model)
        if tc.graphed and tc.packed and stream == "lang":
            # the whole planned loss too: the glue around the transformers (gathers, embeddings,
            # joins, cross-entropy) fused with them
            model.loss_planned = torch.compile(model.loss_planned, dynamic=True)
    graphed = tc.graphed and dev.type == "cuda" and stream == "lang"
    gpacked = graphed and tc.packed
    if gpacked:  # (graphed + packed) a CUDA graph per bucket of packed length (decision 57)
        lr_t = torch.tensor(tc.lr, device=dev)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr_t,
            weight_decay=tc.weight_decay,
            capturable=True,
            fused=tc.fused,
        )
        arng = np.random.default_rng([seed, 2])
        pstep = GraphedPackedStep(model, opt, tc.amp, data.longest)
        warm = 3
    elif graphed:
        lr_t = torch.tensor(tc.lr, device=dev)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr_t,
            weight_decay=tc.weight_decay,
            capturable=True,
        )
        arng = np.random.default_rng([seed, 2])  # the graphed step's own stream for anchors
        stepper = GraphedStep(model, opt, tc.amp, min(tc.batch_size, len(data.train)), data.vocab)
        warm = 3  # eager steps before recording: real training steps, each run once
    else:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=tc.lr,
            weight_decay=tc.weight_decay,
            fused=tc.fused and dev.type == "cuda",
        )

    started = time.monotonic()
    metrics_file = (out / "metrics.jsonl").open("w", encoding="utf-8")
    stopped_by_time = False
    step = 0
    best = {"step": -1, "validation_loss": math.inf, "state": None}
    for step in range(tc.steps):
        if (time.monotonic() - started) / 60 > tc.max_minutes:
            stopped_by_time = True
            break
        picks = rng.choice(len(data.train), size=min(tc.batch_size, len(data.train)), replace=False)
        if gpacked:
            lr_t.fill_(_lr(step, tc))
            spans = [data.train[i] for i in picks]
            t = max(b - a for a, b in spans)
            host = torch.full((len(spans), t), data.vocab, dtype=torch.int64)
            for i, (a, b) in enumerate(spans):
                host[i, : b - a] = data.data[a:b]
            key, ins = plan_packed(
                host,
                data.vocab,
                data.anchor,
                data.longest,
                arng,
                future=model.future if tc.pack_future else 0,
            )
            ins = [x.pin_memory().to(dev, non_blocking=True) for x in ins]
            loss = pstep.eager(ins) if step < warm else pstep(key, ins)
        elif graphed:
            lr_t.fill_(_lr(step, tc))
            spans = [data.train[i] for i in picks]
            t = max(b - a for a, b in spans)
            T = min(data.longest, -(-t // GRAPH_PAD) * GRAPH_PAD)
            host = torch.full((len(spans), T), data.vocab, dtype=torch.int64)
            for i, (a, b) in enumerate(spans):
                host[i, : b - a] = data.data[a:b]
            rows, cols = graphed_anchors(host, data.anchor, T, arng)
            tok = host.pin_memory().to(dev, non_blocking=True)
            rows = rows.pin_memory().to(dev, non_blocking=True)
            cols = cols.pin_memory().to(dev, non_blocking=True)
            if step < warm:
                # The eager steps before recording run on a side stream, as CUDA graph
                # recording requires (autograd must not hold on to the default stream).
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc.amp):
                        loss = model.loss(tok, anchors=(rows, cols))
                    opt.zero_grad(set_to_none=False)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                torch.cuda.current_stream().wait_stream(side)
            else:
                loss = stepper(tok, rows, cols)
        else:
            for g in opt.param_groups:
                g["lr"] = _lr(step, tc)
            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=tc.amp and dev.type == "cuda"
            ):
                batch = data.batch([data.train[i] for i in picks])
                if tc.packed and stream == "lang":
                    loss = model.loss_packed(*batch)
                elif tc.packed:
                    loss = model.loss(*batch, packed=True)
                else:
                    loss = model.loss(*batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step % tc.eval_every == 0 or step == tc.steps - 1:
            val = mean_loss(model, data, data.validation, tc.batch_size, tc)
            if val < best["validation_loss"]:
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best = {"step": step, "validation_loss": val, "state": state}
            row = {
                "step": step,
                "train_loss": loss.item(),
                "validation_loss": val,
                "minutes": (time.monotonic() - started) / 60,
            }
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
    else:
        step = tc.steps
    metrics_file.close()
    if best["state"] is not None:
        model.load_state_dict(best["state"])

    summary = {
        "stream": stream,
        "steps": step,
        "stopped_by_time": stopped_by_time,
        "best_step": best["step"],
        "validation_loss": best["validation_loss"],
        "held_out_loss": mean_loss(model, data, data.held_out, tc.batch_size),
        "parameters": count_parameters(model),
        "minutes": (time.monotonic() - started) / 60,
        "device": str(dev),
    }
    torch.save(
        {
            "stream": stream,
            "model": asdict(model_cfg),
            "size": data.vocab if stream == "lang" else data.frame_size,
            "anchor": data.anchor if stream == "lang" and model_cfg.future else None,
            "state": model.state_dict(),
            "summary": summary,
        },
        out / "model.pt",
    )
    config = {"model": asdict(model_cfg), "train": asdict(tc), "stream": stream, "pair_seed": root}
    write_record(out, make_record(config, seed))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# Decision 15: the pilot language model is larger than the frame model (decision 13).
DEFAULT_CONFIGS = {
    "lang": Path("configs/pilot-lang.yaml"),
    "obs": Path("configs/pilot-models.yaml"),
}


def load_model(model_dir: Path, device: str = "cpu") -> torch.nn.Module:
    saved = torch.load(Path(model_dir) / "model.pt", map_location=device, weights_only=True)
    cfg = ModelConfig(**saved["model"])
    if saved["stream"] == "lang":
        model = LanguageModel(saved["size"], cfg, anchor=saved.get("anchor"))
    else:
        model = FrameModel(saved["size"], cfg)
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pair", type=Path)
    p.add_argument("--stream", choices=("lang", "obs"), required=True)
    p.add_argument("--config", type=Path, default=None, help="default: DEFAULT_CONFIGS[stream]")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=None, help="model folder; default: models/<stream>")
    args = p.parse_args()
    config = ModelsConfig.from_yaml(args.config or DEFAULT_CONFIGS[args.stream])
    summary = train(args.pair, args.stream, config, args.device, out=args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
