"""2-stage byte-level H-Net with a looped innermost main network (windowed attn outer/mid stages).

Invariants: stage-1 chunker is strictly causal wrt stage-2 future chunks, and
`cumsum(b) - 1` stays within chunk bounds even when a sequence yields few chunks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import WindowedAttention
from hnet import Router, load_balancing_loss, chunk_rate_loss  # reuse the corrected router


@dataclass
class HNet2Config:
    # stage widths (outer -> inner), mirroring the reference's d_model list
    d_outer: int = 256
    d_middle: int = 384
    d_inner: int = 768

    # layers per stage
    outer_layers: int = 4
    middle_layers: int = 5          # reference is T1m4
    inner_layers: int = 8           # reference is T26; we are ~100M not 1.2B
    decoder_layers: int = 4

    # loops at the innermost stage
    inner_loops: int = 2

    # attention
    window: int = 256               # reference uses 1023; ours is 256 for a 1024 block
    block_size: int = 1024

    # chunking
    downsample_factor: float = 4.57
    aux_loss_weight: float = 0.02
    rate_loss_weight: float = 1.0

    ffn_mult: float = 3.6

    # Compounded per-stage LR multipliers: stage 0 m[0], stage 1 m[0]*m[1], inner m[0]*m[1]*m[2].
    lr_multipliers: tuple = (3.0, 1.7, 0.9)

    # Sliding window used by the hybrid KV: loop 1 keeps only this many positions of its
    # OWN KV, and reads the rest from the shared (loop 0) cache.
    inner_window: int = 64


def _heads(d: int) -> int:
    h = max(1, d // 64)
    while d % h:
        h -= 1
    return h


class FFN(nn.Module):
    def __init__(self, d_model: int, mult: float = 3.6, align: int = 0, hidden_dim: int = 0):
        super().__init__()
        if hidden_dim > 0:
            hidden = int(hidden_dim)
        else:
            hidden = int(d_model * mult * 2 / 3)
            a = int(align) if align and align > 0 else 64
            hidden = a * max(1, round(hidden / a))
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x, pass_idx: int = 0):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, d_model: int, block_size: int, window: int, mult: float = 3.6):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = WindowedAttention(d_model, _heads(d_model), block_size, window=window)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, mult)

    def forward(self, x, cache=None, shared=None):
        # cache/shared are per-attention-layer state for incremental decoding; they are
        # None during training and full-forward evaluation, so training is unaffected.
        x = x + self.attn(self.norm1(x), cache=cache, shared=shared)
        x = x + self.ffn(self.norm2(x))
        return x


def chunk(x, b):
    """Select boundary positions. Returns (chunk_seq, index_map, n_chunks).

    `b` is hard 0/1 in forward. index_map maps every byte to the chunk it belongs to, so
    the dechunk can gather back. n_chunks is the max index + 1, used by the tests.
    """
    keep = b.bool()
    counts = keep.sum(1)
    Tmax = max(int(counts.max().item()), 1)
    B, T, D = x.shape
    out = x.new_zeros(B, Tmax, D)
    idx = torch.zeros(B, T, dtype=torch.long, device=x.device)
    for i in range(B):
        sel = keep[i].nonzero(as_tuple=True)[0]
        m = sel.numel()
        out[i, :m] = x[i, sel]
        rank = torch.cumsum(keep[i].long(), 0) - 1
        idx[i] = rank.clamp(min=0)
    return out, idx, Tmax


def dechunk_weight(p_sel):
    """Confidence weight applied to each gathered chunk vector (p is already differentiable)."""
    return p_sel


def dechunk_weight_is_one() -> bool:
    """False since replacing the constant-1 STE weight with router confidence p."""
    return False


def chunk_start_positions(b):
    """Byte index of the start boundary (largest t' <= t with b[t'] == 1) for each byte t."""
    T = b.shape[1]
    pos = torch.arange(T, device=b.device).unsqueeze(0).expand_as(b)
    return torch.where(b.bool(), pos, torch.full_like(pos, -1)).cummax(dim=1).values


def dechunk(x, idx, p, b):
    """Gather chunk vectors to byte positions, weighted by start-byte router confidence p."""
    gathered = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    starts = chunk_start_positions(b)
    p_sel = p.gather(1, starts)
    w = dechunk_weight(p_sel)                # confidence-weighted
    return w.unsqueeze(-1) * gathered


class _Stage(nn.Module):
    """One hierarchical level: encoder -> router -> chunk -> inner -> dechunk -> decoder."""

    def __init__(self, d_in: int, d_out: int, n_enc: int, n_dec: int, block_size: int,
                 window: int, mult: float):
        super().__init__()
        self.enc = nn.ModuleList([Block(d_in, block_size, window, mult) for _ in range(n_enc)])
        self.router = Router(d_in)
        self.proj_in = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()
        self.proj_out = nn.Linear(d_out, d_in, bias=False) if d_in != d_out else nn.Identity()
        # zero-init residual projection at dechunk, as in the reference (residual_proj)
        self.residual_proj = nn.Linear(d_in, d_in, bias=False)
        nn.init.zeros_(self.residual_proj.weight)
        self.dec = nn.ModuleList([Block(d_in, block_size, window, mult) for _ in range(n_dec)])

    def forward(self, x, call_inner):
        h = x
        for blk in self.enc:
            h = blk(h)
        p, b = self.router(h)
        z, idx, n = chunk(h, b)
        z = z + self.residual_proj(z)            # chunk-resolution residual
        z = self.proj_in(z)
        out = call_inner(z)
        out = self.proj_out(out)
        d = dechunk(out, idx, p, b)
        y = d + h                                # byte-resolution skip
        for blk in self.dec:
            y = blk(y)
        return y, p, b


class HNet2ByteLM(nn.Module):
    def __init__(self, cfg: HNet2Config):
        super().__init__()
        self.cfg = cfg
        bs, w, m = cfg.block_size, cfg.window, cfg.ffn_mult
        self.tok_emb = nn.Embedding(256, cfg.d_outer)

        self.stage0 = _Stage(cfg.d_outer, cfg.d_middle, cfg.outer_layers, cfg.decoder_layers,
                             bs, w, m)
        self.stage1 = _Stage(cfg.d_middle, cfg.d_inner, cfg.middle_layers, cfg.decoder_layers,
                             bs, w, m)

        # innermost: the LOOPED main network, global attention
        self.inner = nn.ModuleList([Block(cfg.d_inner, bs, -1, m) for _ in range(cfg.inner_layers)])
        self.inner_inject = nn.Parameter(torch.zeros(cfg.inner_loops, cfg.d_inner))
        # Per-token zero-init loop gates [loops, d_inner] so passes start as identity and adapt per token.
        self.inner_gate = nn.Parameter(torch.zeros(cfg.inner_loops, cfg.d_inner))

        self.norm_f = nn.LayerNorm(cfg.d_outer)
        self.head = nn.Linear(cfg.d_outer, 256, bias=False)

        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("ffn.w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / max(1, cfg.inner_layers) ** 0.5)
        self.router_ios = []      # (p, b) per level, for the aux losses
        self.apply(self._init)

    @staticmethod
    def _init(mod):
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def _inner(self, z):
        m = z
        for r in range(self.cfg.inner_loops):
            h_in = m + self.inner_inject[r]
            out = h_in
            for blk in self.inner:
                out = blk(out)
            m = m + self.inner_gate[r].unsqueeze(0).unsqueeze(0) * (out - h_in)
        return m

    def _inner_hybrid(self, z):
        """Hybrid KV inner loop: pass 0 caches full KV; subsequent passes attend to shared KV + local window."""
        m = z
        w = self.cfg.inner_window
        saved = []
        for r in range(self.cfg.inner_loops):
            h_in = m + self.inner_inject[r]
            out = h_in
            if r == 0:
                caps = []
                for blk in self.inner:
                    cap = {}
                    blk.attn._capture = cap
                    out = blk(out)
                    blk.attn._capture = None
                    caps.append(cap)
                saved = caps
            else:
                for i, blk in enumerate(self.inner):
                    shared = None
                    if saved:
                        c = saved[i]
                        if c.get("k") is not None:
                            shared = (c["k"], c["v"], c["pos"])
                    out = blk(out, shared=shared)
            m = m + self.inner_gate[r].unsqueeze(0).unsqueeze(0) * (out - h_in)
        return m

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        # stage 0's inner network IS stage 1; stage 1's inner network is the looped net.
        inner_io = {}
        def run_stage1(z):
            y, p1, b1 = self.stage1(z, self._inner)
            inner_io["p1"], inner_io["b1"] = p1, b1
            return y
        x, p0, b0 = self.stage0(x, run_stage1)
        logits = self.head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 256), targets.view(-1))
        self.router_ios = [(p0, b0), (inner_io["p1"], inner_io["b1"])]
        return logits, loss

    @torch.no_grad()
    def scale_trace(self, idx):
        """RMS norm of the residual stream at each stage boundary (detects inter-stage collapse)."""
        x = self.tok_emb(idx)
        out = {"emb": x.float().pow(2).mean().sqrt().item()}
        h = x
        for blk in self.stage0.enc:
            h = blk(h)
        out["s0_enc"] = h.float().pow(2).mean().sqrt().item()
        _, b0 = self.stage0.router(h)
        z, _, _ = chunk(h, b0)
        zp = self.stage0.proj_in(z + self.stage0.residual_proj(z))
        out["s1_in"] = zp.float().pow(2).mean().sqrt().item()
        h1 = zp
        for blk in self.stage1.enc:
            h1 = blk(h1)
        out["s1_enc"] = h1.float().pow(2).mean().sqrt().item()
        _, b1 = self.stage1.router(h1)
        w, _, _ = chunk(h1, b1)
        wp = self.stage1.proj_in(w + self.stage1.residual_proj(w))
        out["inner_in"] = wp.float().pow(2).mean().sqrt().item()
        inner = self._inner(wp)
        out["inner_out"] = inner.float().pow(2).mean().sqrt().item()
        out["inner_delta"] = (inner - wp).float().pow(2).mean().sqrt().item()
        return out

    def param_stage(self, name: str) -> int:
        """Which hierarchy stage a parameter belongs to (0 outer, 1 middle, 2 inner)."""
        if name.startswith("tok_emb") or name.startswith("stage0."):
            return 0
        if name.startswith("stage1."):
            return 1
        return 2   # inner looped network, norm_f, head

    def lr_multiplier_for(self, name: str) -> float:
        """Compounded multiplier, matching the reference's recursive application."""
        stage = self.param_stage(name)
        m = 1.0
        for i in range(stage + 1):
            m *= self.cfg.lr_multipliers[i]
        return m

    def param_groups(self, base_lr: float, weight_decay: float):
        """AdamW groups with per-stage LR and no decay on norms/biases."""
        groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            wd = 0.0 if (name.endswith(".bias") or "norm" in name) else weight_decay
            key = (round(base_lr * self.lr_multiplier_for(name), 10), wd)
            groups.setdefault(key, []).append(p)
        return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]

    def load_state_dict(self, state_dict, strict=True, **kw):
        """Broadcast legacy 1D scalar `inner_gate` checkpoints to `[loops, d_inner]`."""
        sd = dict(state_dict)
        key = "inner_gate"
        if key in sd and sd[key].dim() == 1 and key in self.state_dict():
            target = self.state_dict()[key]
            if tuple(sd[key].shape) != tuple(target.shape):
                sd[key] = sd[key].unsqueeze(-1).expand_as(target).clone()
        return super().load_state_dict(sd, strict=strict, **kw)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())