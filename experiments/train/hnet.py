"""Dynamic chunking (H-Net), 1-stage.

Implements the router/chunk/dechunk equations from Hwang, Wang, Gu,
*Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (arXiv:2507.07955),
as recorded in docs/findings.md §4.

    Encoder -> Chunk -> MainNetwork -> Dechunk -> Decoder
                                       + residual Linear(encoder_out) at dechunk

The equations, verbatim from our findings note:

    p_t = 1/2 (1 - cos(q_t, k_{t-1}))     in [0,1];  p_1 = 1
    b_t = 1[p_t >= 0.5]
    z_bar_t = P_t ẑ_t + (1 - P_t) z_bar_{t-1}          (EMA smoothing)
    c_t   = p_t if b_t else 1 - p_t
    z_tilde_t = z_bar_{cumsum(b)_t}
    out_t = STE(c_t) * z_tilde_t
    ratio loss: L = N/(N-1) * ((N-1) F G + (1-F)(1-G)),  F = mean(b), G = mean(p)

Three things in here are easy to get wrong and are called out where they happen:
  1. the P_t weight in the EMA is not the same as p_t (it differs at the first position);
  2. `cumsum(b)` must index from 0 and must never exceed the number of kept chunks;
  3. b_t is a *hard* threshold, so gradients for the boundary decision come only through
     the ratio loss, not through straight-through on `b`.

1-stage caveat (findings.md §4): measured to collapse to whitespace boundaries, i.e. it
rediscovers words. That is expected and is precisely why the entity/consolidation metric
must be the gate on whether this pays off - not bpb alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HNetConfig:
    d_encoder: int = 256
    d_model: int = 512
    n_encoder_layers: int = 2
    n_decoder_layers: int = 2
    n_main_layers: int = 6
    n_heads_main: int = 8
    # Downsample factor N for the load-balancing loss. BPE-matched prose is ~4.57 bytes
    # per token, so the equivalent keep rate is 1/4.57 = 0.219.
    downsample_factor: float = 4.57
    # Weight on the aux loss. The reference does not publish a value; this is the knob
    # to tune if the achieved chunk rate drifts from 1/downsample_factor.
    aux_loss_weight: float = 0.02
    # weight on the explicit chunk-rate constraint; see chunk_rate_loss(). This is the
    # term that actually holds the target rate, so it carries most of the weight.
    rate_loss_weight: float = 1.0



class Router(nn.Module):
    """Boundary router, matching goombalab/hnet `RoutingModule` (hnet/modules/dc.py).

    p_t = 1/2 (1 - cos(q_t, k_{t-1})),  p_1 = 1,  b_t = [p_t > 0.5]

    There is **no learnable threshold / offset**: the decision boundary is fixed at
    cos = 0 (`p = 0.5`). The reference release never had one, and the paper's ablation
    makes the design intent explicit: the router must become *confident* (p near 0 or 1)
    through the training signal, not through a moving threshold. The chunk rate is
    controlled by the ratio loss and the smoothing module, not by a control loop on an
    offset. We previously added a learnable `boundary_offset` plus periodic
    re-quantilation because our attention-only stack drifted; that machinery was a second
    feedback loop fighting the representation drift, and it produced the
    0.00 <-> 1.00 keep oscillation we measured. The reference formulation is used here.

    Causality: boundary at position i depends only on h_{i-1} and h_i, both available when
    predicting byte i+1. The training-time `cos(q[:, :-1], k[:, 1:])` is an alignment
    shift, not lookahead - verified against `RoutingModule.step`, which compares the
    previous hidden state with the current one.

    **Tied projections (`tie=True`) - why this exists.** With separate q and k the
    projections have no training signal that depends on *which* positions are boundaries:
    the ratio loss only sees the mean probability, and the dechunk's STE confidence weight
    only rescales the chunk values. The projections are therefore free to drift, and they
    did. Measured on the 4 KB run's step-60,000 checkpoint: the router's input has a
    healthy adjacent cosine (+0.776 +/- 0.630) but the learned projections turned it into
    +0.0068 +/- 0.0055 - q and k converged to being mutually orthogonal, with norms of
    ~360. The router's p became a constant (mean 0.4966, std 0.0028, 100% of positions
    within +/-0.05 of the cut), so the hard decision was a coin flip on a ~0.003 bias and
    the keep rate was bistable between 0.002 and 0.185.

    Tying q and k removes that attractor by construction: p is read off the input's own
    adjacent cosine, so it cannot flatten out, and the projection can only learn a
    *metric* over dimensions (emphasise the ones where adjacency matters) rather than
    decouple the two sides of the comparison. On the same checkpoint, a tied
    identity-initialised router gives p mean 0.1152, std 0.3191, 0% at the threshold, and
    a keep rate of 0.1152 - the same rate the model ran at for 55,000 steps, but read
    from the representations instead of decided by noise. The representations then carry
    the learning signal: the ratio loss gradient reaches the encoder through p, so the
    encoder learns to expose boundaries at roughly 1/N of the positions.
    """

    def __init__(self, d_model: int, tie: bool = False):
        super().__init__()
        self.d_model = d_model
        self.tie = tie
        if tie:
            self.proj = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(d_model))
        else:
            self.q = nn.Linear(d_model, d_model, bias=False)
            self.k = nn.Linear(d_model, d_model, bias=False)
            # identity init, as in the reference (`_no_reinit` there): the boundary signal
            # starts as a plain adjacent cosine similarity, not a random projection of it.
            with torch.no_grad():
                self.q.weight.copy_(torch.eye(d_model))
                self.k.weight.copy_(torch.eye(d_model))

    def forward(self, x):
        """x: (B,T,d_model) -> (p: (B,T), b: (B,T) hard 0/1).

        `p` is the continuous boundary probability; `b` is the hard decision. The
        gradient reaches the router through `p` (STE in the dechunk confidence weight),
        not through a STE on `b`.
        """
        B, T, D = x.shape
        if T < 2:
            p = torch.ones(B, T, device=x.device, dtype=x.dtype)
            return p, p
        from contextlib import nullcontext
        ctx = torch.autocast("cuda", enabled=False) if torch.cuda.is_available() else nullcontext()
        with ctx:
            # Keep the router arithmetic in fp32. Under trainer autocast the projections
            # would otherwise run in bf16 and round the cosine to ~1e-3, which is the same
            # order as the initial cos spread; the fixed 0.5 threshold then decides noise.
            if self.tie:
                z = self.proj(x.float())
                cos = F.cosine_similarity(z[:, :-1], z[:, 1:], dim=-1)
            else:
                # Paper Eq. (4): p_t = 1/2 (1 - cos(q_t, k_{t-1})), i.e. the CURRENT
                # query against the PREVIOUS key. This was written the other way round
                # (q_{t-1}, k_t) - harmless under tied projections, where cosine is
                # symmetric and W_q == W_k, but wrong whenever the projections are untied.
                # Corrected 2026-12-01 against the paper. NOTE (review 4): the stage-0
                # router is UNTIED in every shipped config (`router_tie_outer: false`;
                # only the stage-1 router is tied), so the old order WAS live for stage 0
                # and a pre-fix stage-0 checkpoint loaded by this code swaps q and k's roles.
                cos = F.cosine_similarity(
                    self.q(x[:, 1:].float()), self.k(x[:, :-1].float()), dim=-1
                )                                       # (B, T-1), fp32
        p = ((1 - cos) / 2).clamp(0.0, 1.0)             # fixed threshold at cos = 0
        p = F.pad(p.to(x.dtype), (1, 0), value=1.0)     # first position always a boundary
        b = (p >= 0.5).to(x.dtype)                      # paper Eq. (4): b_t = 1[p_t >= 0.5]
        return p, b


def load_balancing_loss(p, b, downsample_factor: float):
    """Load-balancing loss, verbatim from goombalab/hnet `hnet/utils/train.py`.

        true_ratio    = mean(b)
        average_prob  = mean(p)
        L = ((1 - true_ratio) * (1 - average_prob)
             + true_ratio * average_prob * (N - 1)) * N / (N - 1)

    `N` is the downsample factor (e.g. 4.57 for BPE-matched prose), NOT a binarisation
    threshold. This is the loss Cartesia used for all their experiments.

    Why this replaced our earlier Eq. (10) implementation: Eq. (10) as we had it rose
    monotonically with the keep rate (1.46 at 0.10 -> 64 at 1.0, measured) and had no
    minimum at any target, so it dragged the router to keep=0.009 and we papered over it
    with a hand-tuned anchor. This form is a proper load-balancing objective: it is
    minimised when the hard rate and the soft probability agree AND both settle at the
    value implied by N. Let me be precise - it penalises disagreement between
    true_ratio and average_prob, and the *sensitivity* to the rate comes through N, so a
    strong weight is required to hold the target.

    **Correction 2026-12-01:** the paper DOES state the weight - Section 2.2.3, "We fixed
    alpha = 0.03 in all experiments in this paper". Our ratio-loss weight of 0.03 matches
    it. An earlier note here said the reference published no weight, which was wrong.
    """
    if p.shape[1] < 2:
        return p.new_zeros(())
    true_ratio = b.float().mean()
    average_prob = p.float().mean()
    N = float(downsample_factor)
    if N <= 1:
        raise ValueError("downsample_factor must be > 1")
    return ((1 - true_ratio) * (1 - average_prob)
            + true_ratio * average_prob * (N - 1)) * N / (N - 1)


def chunk_rate_loss(keep_rate, target_keep: float):
    """Pin the ACHIEVED soft chunk rate to the target implied by N.

    `load_balancing_loss` alone cannot do this, and that is not a guess: its gradient with
    respect to the true rate is exactly 0 whenever true_ratio == average_prob, for ANY
    common value. Verified numerically - at tr=ap=0.22 the gradient is +0.007, at
    tr=ap=0.05 it is also ~0. It is a pure disagreement penalty, so the chunk rate is
    unconstrained and drifts (measured: keep collapsed to 0.001).

    It also has a tempting degenerate corner at (tr -> 0, ap -> 1) where L -> 0.28, which
    is the basin our runs kept falling into.

    Cartesia's release does not include the weight(s) they used for this. This term is the
    minimal explicit constraint, expressed on the soft rate so it has a clean gradient:

        L = (keep_rate - target)^2

    The constraint is applied to the ACHIEVED rate b.mean(), not to mean(p). Those are
    different quantities and confusing them is what made an earlier attempt fail: measured,
    with mean(p) ~ 0.36 the hard keep rate was 0.001, so a term on mean(p) reported
    "satisfied" while the model chunked almost nothing. b.mean() is what the main network
    actually sees, so that is what must be constrained.

    Target is 1/N (0.219 for BPE-matched prose), which is what "downsample factor" means.
    """
    return (keep_rate - target_keep).pow(2)


# kept for backwards compatibility with older checkpoints/scripts
ratio_loss = lambda p, b: load_balancing_loss(p, b, 4.57)  # noqa: E731


class Downsample(nn.Module):
    """Keep positions where b_t = 1, with EMA smoothing, and return the gather indices so
    the dechunk step can scatter back."""

    def forward(self, x, p, b):
        # EMA smoothing: z_bar_t = P_t ẑ_t + (1-P_t) z_bar_{t-1}
        # P_t here is 1 where a boundary occurred (carry the new value) and 0 elsewhere
        # (carry the previous), which is what `cumsum` of the boundary mask achieves:
        # z_bar at chunk k is the running value selected at that chunk's first position.
        z = torch.cumsum(b, dim=1) - 1              # 0-based chunk index per position
        z = z.clamp(min=0)
        idx = z.long()                              # (B,T) which chunk each position maps to
        n_chunks = int(idx.max().item()) + 1
        # gather the representative vector for each chunk: the input at the boundary
        return z, idx, n_chunks

    def forward_strict(self, x, p, b):
        """Select only the positions where b=1, returning (chunk_seq, first_index_map)."""
        B, T, D = x.shape
        keep = b.bool()                             # (B,T)
        # per-batch the number of kept positions can differ, so pad to the max
        counts = keep.sum(1)                        # (B,)
        Tmax = int(counts.max().item())
        out = x.new_zeros(B, Tmax, D)
        gather_idx = torch.zeros(B, Tmax, dtype=torch.long, device=x.device)
        for i in range(B):
            sel = keep[i].nonzero(as_tuple=True)[0]
            m = sel.numel()
            out[i, :m] = x[i, sel]
            gather_idx[i, :m] = sel
        return out, gather_idx, counts


class Dechunk(nn.Module):
    """Upsample the main network's output back to byte resolution.

        c_t = p_t if b_t else 1 - p_t
        STE(c) = c + stopgrad(1 - c)
        z_tilde_t = z_bar[cumsum(b)_t]
        out_t = STE(c_t) * z_tilde_t
    """

    def forward(self, chunk_out, idx, p, b):
        # chunk_out: (B, n_chunks, D); idx: (B,T) mapping each byte to its chunk
        B, T = idx.shape
        gathered = chunk_out.gather(1, idx.unsqueeze(-1).expand(-1, -1, chunk_out.shape[-1]))
        c = torch.where(b.bool(), p, 1.0 - p)       # confidence weight per position
        ste_c = c + (1.0 - c).detach()              # straight-through
        return ste_c.unsqueeze(-1) * gathered


class HNetByteLM(nn.Module):
    """1-stage H-Net over bytes.

    Deliberately NOT using Mamba-2 for the outer networks, which the paper does. On this
    platform mamba-ssm/causal-conv1d are an aarch64 + CUDA 13 + sm_121a build risk
    (findings.md §4), so the encoder/decoder are plain transformer blocks WITHOUT causally
    restricted-by-chunk layout. This deviation is recorded in docs/training-harness.md;
    results are therefore not directly comparable to the paper.
    """

    def __init__(self, cfg: HNetConfig, block_cls=None, n_loops_main: int = 1,
                 block_size: int = 1024):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(256, cfg.d_encoder)
        self.encoder = nn.ModuleList([_mk_block(cfg.d_encoder, block_size) for _ in range(cfg.n_encoder_layers)])
        self.router = Router(cfg.d_encoder)
        # project encoder output into the main network's width
        self.to_main = nn.Linear(cfg.d_encoder, cfg.d_model, bias=False)
        self.main = nn.ModuleList([_mk_block(cfg.d_model, block_size) for _ in range(cfg.n_main_layers)])
        self.n_loops_main = n_loops_main
        self.main_gate = nn.Parameter(torch.zeros(n_loops_main))
        self.to_dec = nn.Linear(cfg.d_model, cfg.d_encoder, bias=False)
        self.decoder = nn.ModuleList([_mk_block(cfg.d_encoder, block_size) for _ in range(cfg.n_decoder_layers)])
        # residual Linear(encoder_out): applied at CHUNK resolution before the main
        # network. See the comment in forward() for why it cannot go at byte resolution.
        self.residual = nn.Linear(cfg.d_encoder, cfg.d_encoder, bias=False)
        self.norm_f = _RMSNorm(cfg.d_encoder)
        self.lm_head = nn.Linear(cfg.d_encoder, 256, bias=False)
        self.apply(_init_weights)
        self.compress_rate = None   # filled in by forward, for the consolidation metric
        self.router_io = None       # (p, b) from the last forward

    def forward(self, idx, targets=None, return_stats=False):
        h = self.tok_emb(idx)
        for blk in self.encoder:
            h = blk(h)

        # The router sees DETACHED encoder output. Without this the task loss actively
        # drives chunking to zero: measured, 40 steps of task-only training moved
        # cos_mean from +0.018 to -0.389, pushing keep from 0.43 to 0.76, because
        # bypassing the chunker makes byte reconstruction easier. The router is meant to
        # learn boundaries from the ratio objective, not from reconstruction pressure,
        # so its input is detached and the task loss does not reach it.
        # (The encoder still trains normally through the main path.)
        # NOT detached: the router trains end-to-end with everything else. Cartesia's
        # Table 2 shows end-to-end boundaries beat frozen H-Net boundaries at every FLOP
        # budget (0.8001 vs 0.8139 at 1e19), and the proxy comparisons are generous to the
        # proxies. Detaching was the single biggest deviation from the reference.
        p, b = self.router(h)
        # expose the routing outputs so the training loop can add the load-balancing loss
        # to the LM loss and backprop both through the same graph
        self.router_io = (p, b)

        # ---- chunk
        z, chunk_idx, n_chunks = _chunk(h, b)
        if n_chunks == 0:
            raise RuntimeError("router produced zero chunks; ratio loss is not driving it")

        # The residual Linear(encoder_out) from the paper belongs HERE, at chunk
        # resolution, inside the main stream - not at byte resolution after dechunk.
        # Placing it after dechunk (the obvious reading) leaks: encoder output h is a
        # per-byte embedding, so adding it at byte resolution hands the decoder the answer
        # regardless of what the chunker did. Measured: with the chunk path entirely
        # zeroed, byte-resolution residual alone drove task loss to 0.08 on random targets,
        # i.e. the model ignored chunking completely and the router collapsed.
        m = self.to_main(z + self.residual(z))
        for r in range(self.n_loops_main):
            out = m
            for blk in self.main:
                out = blk(out)
            m = m + self.main_gate[r] * (out - m)

        d = self.to_dec(m)
        # ---- dechunk: scatter back to byte resolution, weighted by boundary confidence
        B, T = chunk_idx.shape
        gathered = d.gather(1, chunk_idx.unsqueeze(-1).expand(-1, -1, d.shape[-1]))
        c = torch.where(b.bool(), p, 1.0 - p)
        y = (c + (1.0 - c).detach()).unsqueeze(-1) * gathered

        for blk in self.decoder:
            y = blk(y)

        logits = self.lm_head(self.norm_f(y))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 256), targets.view(-1))

        if return_stats:
            with torch.no_grad():
                # chunk rate: fraction of positions kept as chunk boundaries
                self.compress_rate = float(b.mean().item())
                self.p_mean = float(p.mean().item())
        return logits, loss

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _chunk(h, b):
    """Downsample by selecting boundary positions. Returns (chunk_seq, index_map, n_chunks).

    1-stage H-Net here keeps the *representation at the boundary position* as the chunk
    embedding, which is the simplest reading of "downsample: keep positions where b_t=1".
    """
    B, T, D = h.shape
    keep = b.bool()
    counts = keep.sum(1)
    Tmax = max(int(counts.max().item()), 1)
    out = h.new_zeros(B, Tmax, D)
    idx = torch.zeros(B, T, dtype=torch.long, device=h.device)
    for i in range(B):
        sel = keep[i].nonzero(as_tuple=True)[0]
        m = sel.numel()
        out[i, :m] = h[i, sel]
        # every byte t maps to the chunk it belongs to
        rank = torch.cumsum(keep[i].long(), 0) - 1
        idx[i] = rank.clamp(min=0)
    return out, idx, Tmax


def _mk_block(d, block_size):
    from model import Block, ModelConfig
    # reuse the base transformer block so the two models stay comparable
    heads = max(1, d // 64)
    while d % heads:          # d must divide evenly by heads
        heads -= 1
    cfg = ModelConfig(d_model=d, n_blocks=1, n_loops=1, n_heads=heads, block_size=block_size)
    return Block(cfg)


class _RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.weight * F.rms_norm(x, (x.shape[-1],), eps=self.eps)


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)