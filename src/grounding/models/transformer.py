"""The two models, built on one small causal transformer.

Both models read one episode at a time and predict what comes next, using only
what came before (causal attention):

- ``LanguageModel`` reads token numbers and predicts the next token. With
  ``future > 0`` it also has a predictive-state head (technical decision 17): at
  each sentence end, a ``summary``-sized vector must predict the next ``future``
  tokens on its own, through a small decoder. What comes next depends on where
  everything is, so the summary is pushed to hold the whole state of the world.
- ``FrameModel`` reads state-vector frames and predicts the next frame. By
  default each value is an independent yes/no. With ``joint`` (technical
  decision 18) the values are predicted one after another, each given the
  history and the values before it, so the model gives the probability of a
  whole frame and can sample valid frames. Either way it is not told which
  values form a block, so it must learn the structure of the world itself
  (technical decision 13).

Episodes in a batch are padded at the end. Causal attention means real
positions never attend to padding, so no padding mask is needed; padded
positions are simply left out of the loss.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn


@dataclass(frozen=True)
class ModelConfig:
    layers: int = 4
    width: int = 128
    heads: int = 4
    context: int = 1024  # longest episode, in tokens or frames
    dropout: float = 0.0
    future: int = 0  # language only: tokens the summary must predict; 0 turns the head off
    summary: int = 64  # language only: size of the summary at each sentence end
    future_layers: int = 2  # language only: layers in the decoder that reads the summary
    joint: bool = False  # frames only: predict whole next frames, value by value
    joint_hidden: int = 256  # frames only: hidden units in the joint head


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.dropout = cfg.dropout
        self.norm1 = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(), nn.Linear(4 * cfg.width, cfg.width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(w, dim=-1)
        q, k, v = (z.view(b, t, self.heads, w // self.heads).transpose(1, 2) for z in (q, k, v))
        drop = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, w))
        return x + self.mlp(self.norm2(x))

    def forward_packed(self, x: torch.Tensor, cu: torch.Tensor, longest: int) -> torch.Tensor:
        """``forward`` for episodes packed end to end, shape (tokens, width): ``cu`` holds each
        episode's start and the total (int32), ``longest`` the longest episode's length. Causal
        attention within each episode only, so the same mathematics as padded episodes, without
        the padding's work."""
        n, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(w, dim=-1)
        q, k, v = (z.view(n, self.heads, w // self.heads) for z in (q, k, v))
        a = varlen_attn(q, k, v, cu, cu, longest, longest, window_size=(-1, 0))
        x = x + self.proj(a.reshape(n, w))
        return x + self.mlp(self.norm2(x))


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError("width must be divisible by heads")
        self.cfg = cfg
        self.pos = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)

    def forward(self, x: torch.Tensor, all_layers: bool = False):
        """Hidden states: the last layer's, or every layer's if ``all_layers``."""
        t = x.shape[1]
        if t > self.cfg.context:
            raise ValueError(f"episode of length {t} exceeds context {self.cfg.context}")
        x = x + self.pos(torch.arange(t, device=x.device))
        layers = [x]
        for block in self.blocks:
            x = block(x)
            layers.append(x)
        x = self.norm(x)
        return torch.stack(layers[:-1] + [x]) if all_layers else x

    def forward_packed(self, x, pos, cu, longest: int) -> torch.Tensor:
        """``forward`` for packed episodes (``Block.forward_packed``); ``pos``: each token's
        position in its episode."""
        if longest > self.cfg.context:
            raise ValueError(f"episode of length {longest} exceeds context {self.cfg.context}")
        x = x + self.pos(pos)
        for block in self.blocks:
            x = block.forward_packed(x, cu, longest)
        return self.norm(x)


class LanguageModel(nn.Module):
    """Next-token prediction. Token number ``vocab`` is reserved for padding.

    ``anchor`` is the sentence-end token, where summaries are taken; it is public
    structure. It is needed only when ``cfg.future > 0``.
    """

    def __init__(self, vocab: int, cfg: ModelConfig, anchor: int | None = None):
        super().__init__()
        self.vocab = vocab
        self.anchor = anchor
        self.future = cfg.future
        self.embed = nn.Embedding(vocab + 1, cfg.width)
        self.backbone = Backbone(cfg)
        self.head = nn.Linear(cfg.width, vocab)
        if cfg.future:
            if anchor is None:
                raise ValueError("a predictive-state head needs the sentence-end token")
            dec = ModelConfig(
                layers=cfg.future_layers, width=cfg.width, heads=cfg.heads, context=cfg.future + 1
            )
            self.down = nn.Linear(cfg.width, cfg.summary)
            self.up = nn.Linear(cfg.summary, cfg.width)
            self.future_embed = nn.Embedding(vocab + 1, cfg.width)
            self.future_decoder = Backbone(dec)
            self.future_head = nn.Linear(cfg.width, vocab)

    @property
    def pad(self) -> int:
        return self.vocab

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(self.embed(tokens)))

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        """Every layer's hidden states, shape (layers + 1, batch, time, width)."""
        return self.backbone(self.embed(tokens), all_layers=True)

    def summaries(self, tokens: torch.Tensor) -> torch.Tensor:
        """The predictive-state summary at every position, shape (batch, time, summary)."""
        return self.down(self.backbone(self.embed(tokens)))

    def _anchors(self, tokens: torch.Tensor, per_episode: int = 16, host=None):
        """Sentence ends to train the summary at: random ones while training, evenly
        spaced ones otherwise, so validation loss is deterministic.

        ``host``: the same tokens, already in the computer's memory. The ends are then found
        there, so the CPU need not wait for the GPU to finish the forward pass before launching
        the rest of the step (decision 32). The same ends, in the same order, with the same
        random draws on the device."""
        # Every episode's sentence ends are found at once and read on the host, then cut per
        # episode on the device. Finding them episode by episode made the CPU wait for the GPU
        # once per episode in every training step (decision 32). The ends, their order and the
        # random draws are the same as found one by one.
        if host is not None:
            found_h = torch.nonzero(host == self.anchor)
            counts = torch.bincount(found_h[:, 0], minlength=host.shape[0]).tolist()
            ends_h = found_h[:, 1]
            all_ends = (
                ends_h.pin_memory().to(tokens.device, non_blocking=True)
                if tokens.is_cuda
                else ends_h.to(tokens.device)
            )
        else:
            found = torch.nonzero(tokens == self.anchor)  # (episode, position), row-major order
            counts = torch.bincount(found[:, 0], minlength=tokens.shape[0]).tolist()  # one wait
            all_ends = found[:, 1]
        rows, cols = [], []
        start = 0
        for b in range(tokens.shape[0]):
            ends = all_ends[start : start + counts[b]]
            start += counts[b]
            if len(ends) == 0:
                continue
            if len(ends) > per_episode:
                if self.training:
                    pick = torch.randperm(len(ends), device=ends.device)[:per_episode]
                else:
                    pick = torch.linspace(0, len(ends) - 1, per_episode, device=ends.device).long()
                ends = ends[pick]
            rows.append(torch.full_like(ends, b))
            cols.append(ends)
        return torch.cat(rows), torch.cat(cols)

    def loss_planned(self, flat, tgt, pos, cu, starts, tokens, rows, cols, *fplan, longest: int):
        """``loss_packed`` from inputs planned on the computer's side, in fixed shapes for a
        recorded CUDA graph (``train.plan_packed``): the packed tokens with their targets and
        positions (a padding episode last, whose targets are ignored), episode bounds ``cu``, each
        episode's start, the padded batch ``tokens`` (episodes x the longest episode) for the
        summary's future targets, and the sentence ends ``rows``, ``cols`` (dummy ones, whose
        futures are all padding, fill a fixed count). ``fplan``: the summary decoder's runs packed
        (``train.plan_future``), or nothing for the padded decoder."""
        h = self.backbone.forward_packed(self.embed(flat), pos, cu, longest)
        loss = F.cross_entropy(self.head(h), tgt, ignore_index=self.pad)
        if not self.future:
            return loss
        if fplan:
            fa, fj, ftok, ftgt, is_sum, fcu = fplan
            s_ = self.up(self.down(h[starts[rows] + cols]))
            x = torch.where(is_sum[:, None], s_[fa], self.future_embed(ftok))
            hf = self.future_decoder.forward_packed(x, fj, fcu, self.future)
            return loss + F.cross_entropy(self.future_head(hf), ftgt, ignore_index=self.pad)
        padded = F.pad(tokens, (0, self.future), value=self.pad)
        fut = padded[rows[:, None], cols[:, None] + 1 + torch.arange(self.future, device=h.device)]
        x = torch.cat(
            [self.up(self.down(h[starts[rows] + cols]))[:, None], self.future_embed(fut[:, :-1])],
            1,
        )
        fut_logits = self.future_head(self.future_decoder(x))
        fut_loss = F.cross_entropy(
            fut_logits.reshape(-1, self.vocab), fut.reshape(-1), ignore_index=self.pad
        )
        return loss + fut_loss

    def loss_packed(self, tokens: torch.Tensor, host: torch.Tensor) -> torch.Tensor:
        """``loss`` with the backbone run on the batch's episodes packed end to end rather than
        padded to the longest (``Backbone.forward_packed``): the same tokens, targets, sentence
        ends and random draws, so the same loss up to the rounding of different shapes, with
        about a third less work (episodes average two thirds of a batch's longest). ``host``: the
        padded tokens in the computer's memory, from which the packing is planned without waiting
        for the GPU."""
        b, t = host.shape
        lens = (host != self.pad).sum(1)
        lens_l = lens.tolist()
        starts = torch.cumsum(lens, 0) - lens
        idx = torch.cat([i * t + torch.arange(n) for i, n in enumerate(lens_l)])
        pos = torch.cat([torch.arange(n) for n in lens_l])
        # Each token's target: the next token in its episode, padding (ignored) after the last.
        ext = F.pad(host, (0, 1), value=self.pad).reshape(-1)
        tgt = ext[idx + idx // t + 1]
        cu = torch.cat([starts, lens.sum()[None]]).to(torch.int32)
        dev = tokens.device

        def put(x):
            return x.pin_memory().to(dev, non_blocking=True) if tokens.is_cuda else x.to(dev)

        flat, tgt, pos, cu, starts_d = (
            put(x) for x in (host.reshape(-1)[idx], tgt, pos, cu, starts)
        )
        h = self.backbone.forward_packed(self.embed(flat), pos, cu, max(lens_l))
        loss = F.cross_entropy(self.head(h), tgt, ignore_index=self.pad)
        if not self.future:
            return loss
        rows, cols = self._anchors(tokens, host=host)
        padded = F.pad(tokens, (0, self.future), value=self.pad)
        fut = padded[rows[:, None], cols[:, None] + 1 + torch.arange(self.future, device=dev)]
        x = torch.cat(
            [self.up(self.down(h[starts_d[rows] + cols]))[:, None], self.future_embed(fut[:, :-1])],
            1,
        )
        fut_logits = self.future_head(self.future_decoder(x))
        fut_loss = F.cross_entropy(
            fut_logits.reshape(-1, self.vocab), fut.reshape(-1), ignore_index=self.pad
        )
        return loss + fut_loss

    def loss(
        self, tokens: torch.Tensor, host: torch.Tensor | None = None, anchors=None
    ) -> torch.Tensor:
        """``host``: the same tokens in the computer's memory, if at hand (``_anchors``).
        ``anchors``: the (rows, cols) of the sentence ends to train the summary at, if already
        chosen (the graphed training step, ``train.graphed_anchors``); an anchor whose next tokens
        are all padding adds nothing to the loss."""
        h = self.backbone(self.embed(tokens))
        logits = self.head(h[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab), tokens[:, 1:].reshape(-1), ignore_index=self.pad
        )
        if not self.future:
            return loss
        rows, cols = anchors if anchors is not None else self._anchors(tokens, host=host)
        # The next `future` tokens after each anchor, padded past the end of the episode.
        padded = F.pad(tokens, (0, self.future), value=self.pad)
        fut = padded[rows[:, None], cols[:, None] + 1 + torch.arange(self.future, device=h.device)]
        x = torch.cat(
            [self.up(self.down(h[rows, cols]))[:, None], self.future_embed(fut[:, :-1])], 1
        )
        fut_logits = self.future_head(self.future_decoder(x))
        fut_loss = F.cross_entropy(
            fut_logits.reshape(-1, self.vocab), fut.reshape(-1), ignore_index=self.pad
        )
        return loss + fut_loss


class MaskedLinear(nn.Linear):
    def __init__(self, n_in: int, n_out: int, mask: torch.Tensor, bias: bool = True):
        super().__init__(n_in, n_out, bias=bias)
        self.register_buffer("mask", mask.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class JointHead(nn.Module):
    """Logits for each value of the next frame, given a context vector and the
    next frame's earlier values (a masked network, after MADE). Value ``v``'s
    logit depends only on values ``0..v-1``, so the product of the yes/no
    probabilities is the probability of the whole frame."""

    def __init__(self, frame_size: int, width: int, hidden: int):
        super().__init__()
        d = frame_size
        m1 = torch.arange(hidden) % d  # how many earlier values each hidden unit may see
        m2 = torch.arange(hidden) % d
        self.l1 = MaskedLinear(d, hidden, m1[:, None] >= torch.arange(1, d + 1)[None])
        self.l2 = MaskedLinear(hidden, hidden, m2[:, None] >= m1[None])
        self.out = MaskedLinear(hidden, d, torch.arange(d)[:, None] >= m2[None])
        self.c1, self.c2, self.co = (nn.Linear(width, n) for n in (hidden, hidden, d))

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        a = F.gelu(self.l1(x) + self.c1(h))
        a = F.gelu(self.l2(a) + self.c2(h))
        return self.out(a) + self.co(h)


class FrameModel(nn.Module):
    """Next-frame prediction: each value an independent yes/no, or, with
    ``cfg.joint``, whole frames value by value."""

    def __init__(self, frame_size: int, cfg: ModelConfig):
        super().__init__()
        self.frame_size = frame_size
        self.embed = nn.Linear(frame_size, cfg.width)
        self.backbone = Backbone(cfg)
        self.joint = JointHead(frame_size, cfg.width, cfg.joint_hidden) if cfg.joint else None
        if self.joint is None:
            self.head = nn.Linear(cfg.width, frame_size)

    def context(self, frames: torch.Tensor) -> torch.Tensor:
        """Last-layer hidden state at every frame: what the model knows so far."""
        return self.backbone(self.embed(frames))

    # -- incremental context: one new frame at a time, earlier frames' keys and values kept ----
    def context_cache(self, n: int, length: int) -> list[list[torch.Tensor]]:
        """Room for the keys and values of ``n`` histories of up to ``length`` frames."""
        bb = self.backbone
        hd = bb.cfg.width // bb.cfg.heads
        dev = self.embed.weight.device
        return [
            [torch.zeros(n, bb.cfg.heads, length, hd, device=dev) for _ in range(2)]
            for _ in bb.blocks
        ]

    @torch.no_grad()
    def context_at(
        self,
        cache,
        frames: torch.Tensor,
        pos: torch.Tensor,
        rows: torch.Tensor,
        upto: int | None = None,
    ) -> torch.Tensor:
        """The hidden state after adding frame ``frames[i]`` at position ``pos[i]`` of history
        ``rows[i]``, whose earlier frames' keys and values are in ``cache``; this frame's are
        written there too. The model is causal, so this is what ``context`` would give at that
        position for the whole history, up to the order of floating-point sums.

        ``upto``: if given, every ``pos`` is below it, and attention reads only the cache's first
        ``upto`` positions. Masked positions add nothing, so the result is the same bit for bit
        (``scripts/diagnostics/filter_options_exact.py``), as long as the positions left out hold
        finite numbers."""
        bb = self.backbone
        x = self.embed(frames) + bb.pos(pos)  # m x w
        m, w = x.shape
        heads = bb.cfg.heads
        hd = w // heads
        length = cache[0][0].shape[2] if upto is None else upto
        # Each history sees its own frames up to and including this one.
        see = torch.arange(length, device=x.device)[None] <= pos[:, None]  # m x length
        mask = see[:, None, None, :]  # m x 1 x 1 x length
        for (K, V), block in zip(cache, bb.blocks, strict=True):
            q, k, v = block.qkv(block.norm1(x)).split(w, dim=-1)
            q, k, v = (z.view(m, heads, hd) for z in (q, k, v))
            K[rows, :, pos] = k
            V[rows, :, pos] = v
            if upto is None:
                Kr, Vr = K[rows], V[rows]
            else:
                Kr, Vr = K[rows, :, :upto], V[rows, :, :upto]
            a = F.scaled_dot_product_attention(q[:, :, None], Kr, Vr, attn_mask=mask)
            x = x + block.proj(a[:, :, 0].reshape(m, w))
            x = x + block.mlp(block.norm2(x))
        return bb.norm(x)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Independent yes/no logits for the frame after each position."""
        if self.joint is not None:
            raise TypeError("a joint frame model needs the next frame: use next_logits")
        return self.head(self.context(frames))

    def next_logits(self, h: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
        """Logits for ``nxt`` (a next frame for each context ``h``). With the joint head,
        value ``v``'s logit is conditioned on ``nxt``'s values before ``v``."""
        return self.joint(h, nxt) if self.joint is not None else self.head(h)

    def log_prob_next(self, h: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
        """Log probability of each whole next frame."""
        logits = self.next_logits(h, nxt)
        return -F.binary_cross_entropy_with_logits(logits, nxt, reduction="none").sum(-1)

    @torch.no_grad()
    def sample_next(
        self,
        h: torch.Tensor,
        generator: torch.Generator | None = None,
        repeat: int = 1,
        live: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One next frame per context ``h`` (shape ``(n, width)``); with ``repeat``, that many
        next frames per context, in the order of ``h.repeat_interleave(repeat, 0)``.

        With ``share_context`` set, the context's projections are computed once per context and
        repeated, instead of being computed for every repeated row (decision 32; only exact if
        the matrix products give each row the same result whatever the number of rows, which
        ``scripts/diagnostics/filter_options_exact.py`` checks). Otherwise the contexts are
        repeated first, as before.

        With ``sampler_kernel`` set (and a shape whose library orders are known), the sampler is
        one GPU kernel (``sampler_kernel``; decision 32); otherwise the plain loop.

        ``live``: per context, whether its frames will be used; only the sampler kernel uses it,
        to skip the work for those that won't (their frames are zeros).

        With ``use_graph`` set and ``h`` on a GPU, the value-by-value loop is recorded once as a
        CUDA graph and replayed: the same operations in the same order, launched as one job
        instead of about 6,000 (entry 82)."""
        if repeat > 1 and not (self.joint is not None and getattr(self, "share_context", False)):
            if live is not None:
                live = live.repeat_interleave(repeat, 0)  # one flag per row, as the contexts
            h, repeat = h.repeat_interleave(repeat, 0), 1
        if getattr(self, "sampler_kernel", False):
            from grounding.models.sampler_kernel import supported

            if not supported(self):  # a shape whose library orders aren't known: plain sampler
                self.sampler_kernel = False
        if not (self.joint is not None and getattr(self, "sampler_kernel", False)):
            live = None
        if self.joint is not None and h.is_cuda and getattr(self, "use_graph", False):
            return self._sample_graph(h, generator, repeat, live)
        return self._sample_eager(h, generator, repeat, live)

    @torch.no_grad()
    def sample_next_speculative(
        self,
        h: torch.Tensor,
        draft: torch.Tensor,
        generator: torch.Generator | None = None,
        repeat: int = 1,
        live: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``sample_next`` by speculative sampling (a method option; decision 49): each frame
        starts as ``draft`` (one per context, e.g. the particle's current frame), and in rounds one
        parallel pass of the joint head gives every value's probability given the frame so far;
        values are drawn from them in order, those equal to the draft accepted up to the first that
        differs, which is set, and the rows that changed go round again from the next value. Every
        value is drawn from its own conditional, so the frames have the plain sampler's
        distribution; a frame needs one round more than its number of values that differ from the
        draft (about 3 at the main grid's size). Not the same random draws as the plain sampler.

        ``live``: per context, whether its frames will be used; the others are returned as the
        draft, unsampled."""
        j = self.joint
        c1, c2, co = (x.repeat_interleave(repeat, 0) for x in (j.c1(h), j.c2(h), j.co(h)))
        x = draft.repeat_interleave(repeat, 0).float().clone()
        n, d = x.shape
        pos = torch.zeros(n, dtype=torch.long, device=x.device)
        cols = torch.arange(d, device=x.device)
        active = torch.ones(n, dtype=torch.bool, device=x.device)
        if live is not None:
            active &= live.repeat_interleave(repeat, 0)
        idx = torch.nonzero(active).flatten()
        while len(idx):
            xi = x[idx]
            a1 = F.gelu(j.l1(xi) + c1[idx])
            a2 = F.gelu(j.l2(a1) + c2[idx])
            p = torch.sigmoid(j.out(a2) + co[idx])
            s = (torch.rand(p.shape, device=p.device, generator=generator) < p).float()
            diff = (s != xi) & (cols[None] >= pos[idx, None])
            changed = diff.any(1)
            first = torch.argmax(diff.to(torch.int8), 1)
            rows = idx[changed]
            f = first[changed]
            x[rows, f] = s[changed, f]
            pos[rows] = f + 1
            idx = rows[pos[rows] < d]
        return x

    def _contexts(self, h: torch.Tensor, repeat: int):
        """The joint head's three context projections, one row per sampled frame."""
        j = self.joint
        c = (j.c1(h), j.c2(h), j.co(h))
        return c if repeat == 1 else tuple(x.repeat_interleave(repeat, 0) for x in c)

    def _sample_graph(
        self, h: torch.Tensor, generator: torch.Generator | None, repeat: int = 1, live=None
    ):
        if generator is None:
            generator = torch.cuda.default_generators[h.device.index or 0]
        self._sample_plan()  # built outside the recording: building it waits for the GPU
        if getattr(self, "sampler_kernel", False):
            from grounding.models.sampler_kernel import compile_for, kernel_plan

            kernel_plan(self)  # likewise, and the kernel compiled before recording
            compile_for(self)
        order = getattr(self, "sampler_order", "plain")
        if order == "degree":
            self._sorted_plan()
        key = (h.shape, h.device, order, repeat, live is None)
        graphs = self.__dict__.setdefault("_graphs", {})
        # One generator at a time: a fit makes a new one for each pass, and a recording draws from
        # the generator it was recorded with. The cache holds that generator and is checked by
        # identity: keyed by ``id(generator)``, a pass's new generator often got a freed one's id,
        # and replayed a recording that drew from the old generator's state, not the new seed.
        if graphs and next(iter(graphs.values()))[-1] is not generator:
            graphs.clear()
        if key not in graphs:
            static_h = h.clone()
            static_live = None if live is None else live.clone()
            # Warm up on a side stream with a throwaway generator, so the real one's draws are
            # untouched, as recording requires.
            spare = torch.Generator(device=h.device).manual_seed(0)
            side = torch.cuda.Stream(device=h.device)
            side.wait_stream(torch.cuda.current_stream(h.device))
            with torch.cuda.stream(side):
                self._sample_eager(static_h, spare, repeat, static_live)
            torch.cuda.current_stream(h.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_x = self._sample_eager(static_h, generator, repeat, static_live)
            graphs[key] = (graph, static_h, static_x, static_live, generator)
        graph, static_h, static_x, static_live, _ = graphs[key]
        static_h.copy_(h)
        if live is not None:
            static_live.copy_(live)
        graph.replay()
        return static_x.clone()

    def _sample_eager(
        self, h: torch.Tensor, generator: torch.Generator | None, repeat: int = 1, live=None
    ) -> torch.Tensor:
        if self.joint is not None and getattr(self, "sampler_order", "plain") == "degree":
            if repeat > 1:
                h = h.repeat_interleave(repeat, 0)
            return self._sample_sorted(h, generator)
        if self.joint is not None and h.is_cuda and getattr(self, "sampler_kernel", False):
            from grounding.models.sampler_kernel import sample_kernel

            return sample_kernel(self, h, generator, repeat, live=live)
        n = h.shape[0] * repeat
        x = torch.zeros(n, self.frame_size, device=h.device)
        if self.joint is None:
            p = torch.sigmoid(self.head(h))
            return (torch.rand(p.shape, device=h.device, generator=generator) < p).float()
        j = self.joint
        c1, c2, co = self._contexts(h, repeat)  # the context's part, the same for every value
        plan, wo = self._sample_plan()
        a1 = torch.zeros(n, j.l1.weight.shape[0], device=h.device)
        a2 = torch.zeros(n, j.l2.weight.shape[0], device=h.device)
        for v in range(self.frame_size):
            g1, w1g, b1g, g2, w2g, b2g = plan[v]
            if g1 is not None:
                a1[:, g1] = F.gelu(x @ w1g.T + b1g + c1[:, g1])
            if g2 is not None:
                a2[:, g2] = F.gelu(a1 @ w2g.T + b2g + c2[:, g2])
            logit = a2 @ wo[v] + j.out.bias[v] + co[:, v]
            x[:, v] = (
                torch.rand(n, device=h.device, generator=generator) < torch.sigmoid(logit)
            ).float()
        return x

    def _sample_plan(self):
        """Which hidden units ``sample_next`` computes at each value, with their weights sliced
        out once. Each hidden unit depends only on the values before its degree, so it is computed
        once, at the step where those values are all known, instead of recomputing the whole
        network for every value; the result is exactly that of a full pass per value.

        Built once and kept while the weights are unchanged: building it costs a GPU-to-CPU wait
        per value (about 480 per call on grid video), and the masks never change."""
        j = self.joint
        version = tuple(p._version for p in (j.l1.weight, j.l1.bias, j.l2.weight, j.l2.bias))
        version += (j.out.weight._version, j.l1.weight.device)
        if getattr(self, "_plan_version", None) == version:
            return self._plan
        m1 = j.l1.mask.sum(1).long()  # first-layer unit k sees values 0 .. m1[k]-1
        # Second-layer unit k sees first-layer units of degree <= m2[k], all known by step m2[k].
        m2 = torch.where(j.l2.mask > 0, m1[None].float(), -1.0).max(1).values.long()
        w1 = j.l1.weight * j.l1.mask
        w2 = j.l2.weight * j.l2.mask
        wo = j.out.weight * j.out.mask
        plan = []
        for v in range(self.frame_size):
            g1 = torch.nonzero(m1 == v).flatten()
            g2 = torch.nonzero(m2 == v).flatten()
            p1 = (g1, w1[g1], j.l1.bias[g1]) if len(g1) else (None, None, None)
            p2 = (g2, w2[g2], j.l2.bias[g2]) if len(g2) else (None, None, None)
            plan.append(p1 + p2)
        self._plan, self._plan_version = (plan, wo), version
        return self._plan

    # -- the same sampler with the hidden units sorted by degree (sampler_order: degree) --------
    def _sorted_plan(self):
        """The joint head's weights with its hidden units sorted by degree (the value from which
        each can be computed), and for each value how many units of each layer are known by then.

        With the units in that order, the units known at value ``v`` are a prefix of each layer,
        so each step multiplies only that prefix: on average half of what the plain sampler reads,
        whose layers interleave the degrees and so multiply whole layers, mostly zeros. The same
        network and the same draws; only the rounding of the hidden units' sums differs (their
        terms are added over different lengths), so this is a method choice (decision 32)."""
        j = self.joint
        version = tuple(p._version for p in (j.l1.weight, j.l1.bias, j.l2.weight, j.l2.bias))
        version += (j.out.weight._version, j.out.bias._version, j.l1.weight.device)
        if getattr(self, "_splan_version", None) == version:
            return self._splan
        d = self.frame_size
        m1 = j.l1.mask.sum(1).long()  # first-layer unit k sees values 0 .. m1[k]-1
        m2 = torch.where(j.l2.mask > 0, m1[None].float(), -1.0).max(1).values.long()
        p1 = torch.argsort(m1, stable=True)
        p2 = torch.argsort(m2, stable=True)
        w1 = (j.l1.weight * j.l1.mask)[p1]
        w2 = (j.l2.weight * j.l2.mask)[p2][:, p1]
        wo = (j.out.weight * j.out.mask)[:, p2]
        e1 = torch.cumsum(torch.bincount(m1, minlength=d), 0).tolist()  # units of degree <= v
        e2 = torch.cumsum(torch.bincount(m2.clamp(min=0), minlength=d), 0).tolist()
        # The prefixes must hold every weight that matters, or this isn't the same network.
        if (m2 < 0).any():
            raise ValueError("a second-layer unit of the joint head sees no first-layer unit")
        for v in range(d):
            s1 = e1[v - 1] if v else 0
            s2 = e2[v - 1] if v else 0
            if w1[s1 : e1[v], v:].any() or w2[s2 : e2[v], e1[v] :].any() or wo[v, e2[v] :].any():
                raise ValueError("the joint head's masks don't order its units by degree")
        self._splan = (w1, w2, wo, j.l1.bias[p1], j.l2.bias[p2], p1, p2, e1, e2)
        self._splan_version = version
        return self._splan

    def _sample_sorted(
        self, h: torch.Tensor, generator: torch.Generator | None, record: list | None = None
    ) -> torch.Tensor:
        """``_sample_eager`` with the hidden units sorted by degree (``_sorted_plan``).
        ``record``: if given, each value's logits are appended to it (for tests)."""
        j = self.joint
        n, d = h.shape[0], self.frame_size
        w1, w2, wo, b1, b2, p1, p2, e1, e2 = self._sorted_plan()
        x = torch.zeros(n, d, device=h.device)
        c1, c2, co = j.c1(h)[:, p1], j.c2(h)[:, p2], j.co(h)
        a1 = torch.zeros(n, w1.shape[0], device=h.device)
        a2 = torch.zeros(n, w2.shape[0], device=h.device)
        s1 = s2 = 0
        for v in range(d):
            if e1[v] > s1:
                pre = x[:, :v] @ w1[s1 : e1[v], :v].T
                a1[:, s1 : e1[v]] = F.gelu(pre + b1[s1 : e1[v]] + c1[:, s1 : e1[v]])
                s1 = e1[v]
            if e2[v] > s2:
                pre = a1[:, : e1[v]] @ w2[s2 : e2[v], : e1[v]].T
                a2[:, s2 : e2[v]] = F.gelu(pre + b2[s2 : e2[v]] + c2[:, s2 : e2[v]])
                s2 = e2[v]
            logit = a2[:, : e2[v]] @ wo[v, : e2[v]] + j.out.bias[v] + co[:, v]
            if record is not None:
                record.append(logit)
            x[:, v] = (
                torch.rand(n, device=h.device, generator=generator) < torch.sigmoid(logit)
            ).float()
        return x

    def hidden(self, frames: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.embed(frames), all_layers=True)

    def loss(self, frames: torch.Tensor, mask: torch.Tensor, packed: bool = False) -> torch.Tensor:
        """``mask[b, t]`` is true where frame ``t`` of episode ``b`` is real, not padding.

        ``packed``: the head runs on the real frames only, not on the padding too (the joint head
        is most of a step's work): the same values averaged in the same order, the products'
        rounding aside (their order can depend on the number of rows)."""
        target, keep = frames[:, 1:], mask[:, 1:]
        h = self.context(frames[:, :-1])
        if packed:
            target = target[keep]
            logits = self.next_logits(h[keep], target)
            return F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean()
        logits = self.next_logits(h, target)
        per_value = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return per_value[keep].mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
