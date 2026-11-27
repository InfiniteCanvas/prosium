"""H-NeNeNet — v5 from-scratch model: 2-stage dynamic chunking + a looped inner network.

Reference-faithful translation of goombalab/hnet (`hnet/models/hnet.py`,
`hnet/modules/isotropic.py`, `hnet/modules/dc.py`) with the Mamba-2 mixers replaced by
windowed attention — the same substitution hnet2.py makes (docs/hnet-2stage.md). The
differences from hnet2.py are each a fix for a measured failure, not a preference:

1. **Width changes use a learned zero padding + truncation**, exactly as the reference's
   `HNet.pad_dimension`: the child stage pads its input to its own width and truncates its
   output back to the parent width. hnet2 used bare `proj_in`/`proj_out` linears; findings
   §9 names those unnormalised projections as the defect that collapsed the inner path.

2. **Every sub-network ends in RMSNorm** (the reference's `Isotropic.rmsnorm`), so each
   stage's output is unit scale. hnet2 had no between-stage norm: the stream went
   0.021 → 0.007 RMS through the inner path (findings §9). Here it cannot.

3. **The stage residual is the reference `residual_func`**:
   `y = dechunk(main) * ste(p) + residual`, `residual = residual_proj(encoder_out)`,
   `residual_proj` zero-initialised. hnet2 used a full `y = d + h` skip, which let the
   model ignore the inner path (it did: 19% of its own input, findings §9).

4. **The dechunk weight is the reference STE**: `ste_func(p)` has forward 1.0 and backward
   `dp`; that is algebraically `p + (1-p).detach()`. This is the **v2** weight, which left
   invented names as one token (1.1% split). The v3/v4 "fix" to `w = p` inverted the name
   preference (100% split, v4-spec §15/§17). It was never the bug.

5. **The loop carries a fixed per-pass signal.** The reference has no loops; GLM-5.4 /
   SenseNova-Loop do. v4 measured that a *learned* per-pass inject is free to shrink and
   the passes then correlate 97–99.6% (v4-spec §14/§15). Here the signal is a buffer (not
   a Parameter, no weight decay) added after the loop norm, at `loop_pos_std` of the unit
   loop input, so it cannot be learned away. R=2; the gates are per-dimension and
   zero-init, as in v2/v3, and both gate means and cross-pass correlations are logged.

No donor, no tokenizer, no frozen weights: the whole stack trains jointly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import WindowedAttention
try:
    from attention_flex import FlexWindowedAttention
except Exception:                      # pragma: no cover
    FlexWindowedAttention = None
try:
    from mixers import make_linear_mixer
except Exception:                      # pragma: no cover
    make_linear_mixer = None
from hnet import Router
from hnet2 import FFN, _heads, chunk, chunk_start_positions


@dataclass
class HNetV5Config:
    # widths: v5's scaled 2-stage H-Net (plan §1)
    d_outer: int = 512
    d_middle: int = 768
    d_inner: int = 1536

    # depths per sub-network
    outer_layers: int = 8
    middle_layers: int = 12
    inner_layers: int = 12
    decoder_layers: int = 8

    # loops at the innermost stage (GLM-5.4 / SenseNova-Loop element)
    inner_loops: int = 2

    window: int = 256            # stage-0 window (local mixing over bytes)
    # Stage 1's sequence is ~250 tokens, so a 256 window is *global* attention: six blocks
    # of it average all chunk representations together and collapse them to rank-1 (measured:
    # cos 0.999993, singular values 344 vs 1 after 300 steps; the router then only sees a
    # constant and its keep rate becomes 0 or 1). A small window keeps stage-1 mixing local.
    window_stage1: int = 32
    # LayerScale on the two residual branches (Touvron et al. / DeepNet residual scaling).
    # Stage-1's residual stream develops a large shared component and the per-token
    # variation disappears (measured cos 0.999993, sv ratio 344): six blocks of attention +
    # FFN with full-strength residual branches smooth the tokens together. A learnable
    # per-channel scale, initialised small, keeps the branches from dominating the residual
    # while still allowing the model to grow them. 0.0 disables it (plain reference block).
    layer_scale_init: float = 0.0
    # Running-mean centering. Measured on the real corpus: the stage-1 encoder output
    # develops a huge shared component (mean/token norm 0.99) that hides the per-token
    # variation (raw adjacent cos 0.99, but 0.31 after subtracting the batch mean). The
    # shared component changes as the network trains, so the centre is a running mean
    # buffer updated from training batches and frozen at eval/decode (a running statistic,
    # like a BatchNorm mean; decode stays exact because the buffer does not change in eval).
    center_stage1: bool = True
    center_inner: bool = False
    # Hybrid stack: 'A' = full attention, 'G' = the linear mixer named by mixer_kind.
    # The reference H-Net interleaves Mamba-2 and attention (m4 / T1m4); with mamba_ssm
    # unavailable we tested fla's GatedDeltaNet and GLA instead. "GGGA" = 3:1.
    mixer_kind: str = "attn"          # "attn" | "gdn" | "gla"
    mixer_pattern: str = "A"
    # GLM-5.4 loop KV cache: pass 0 computes the full K/V; later passes reuse it as a
    # globally-shared stream and keep only their own sliding window of K/V. Training uses
    # the same attention pattern, so decoding is exact.
    loop_kv_sharing: bool = False
    loop_local_window: int = 8
    block_size: int = 1024

    # chunking rates. Stage 0 is BPE-matched (4.57 bytes/chunk). Stage 1 is deliberately
    # coarser (user decision 2026-11-27): keep 1/8 -> ~37 bytes per inner token, so a name
    # or a multi-word place can be ONE token at the level the looped net consumes.
    stage0_downsample_factor: float = 4.57
    stage1_downsample_factor: float = 8.0
    aux_loss_weight: float = 0.02
    rate_loss_weight: float = 1.0

    ffn_mult: float = 3.6

    # fixed per-pass loop signal, as a fraction of the unit loop input
    loop_pos_std: float = 0.10

    # compounded per-stage LR multipliers (reference example 3.0 / 1.7 / 0.9)
    lr_multipliers: tuple = (3.0, 1.7, 0.9)
    # training-speed option: windowed attention via flex_attention block masks (same
    # mask, ~2.7x faster on stage 0). Off by default; validated in attention_flex.py
    flex_attention: bool = False
    # The router offsets are a controller, not a feature: at stage 1 the hidden states are
    # so correlated that cos has a tiny spread, and an Adam step at the normal LR moves the
    # threshold across the whole distribution (measured: keep oscillated 0.00 <-> 1.00).
    # Give them their own much smaller LR.
    router_lr_mult: float = 0.02

    @classmethod
    def small(cls) -> "HNetV5Config":
        """The confirmed v5-small run (user decision 2026-11-27): 96.0M params, R=4.

        256/448/768, 4 enc0 / 6 enc1 / 10 inner / 4 dec, looped 4x, stage-1 keep 0.125.
        Instantiated at 96.0M; positions per 1024 bytes: 1024 -> ~224 -> ~28.
        """
        return cls(
            d_outer=256, d_middle=448, d_inner=768,
            outer_layers=4, middle_layers=6, inner_layers=10, decoder_layers=4,
            inner_loops=4,
            window=256, block_size=1024,
            stage0_downsample_factor=4.57, stage1_downsample_factor=8.0,
            aux_loss_weight=0.02, rate_loss_weight=1.0,
            ffn_mult=3.6, loop_pos_std=0.10,
            lr_multipliers=(3.0, 1.7, 0.9),
        )


def _amp_ctx():
    """bf16 autocast where available: fla's CUDA kernels require bf16 activations, and the
    trainer's training forward already runs under autocast, so eval/diagnostics must match."""
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext
    return nullcontext()


def ste_weight(p_sel):
    """Reference `STE` (hnet/models/hnet.py): forward 1.0, backward identity.

    Algebraically `p + (1 - p).detach()`: forward exactly 1, gradient dp. This is the
    reference H-Net's residual gate and the weight v2 trained with. It is NOT the
    `w = p` of v3/v4 — that confidence weighting was the change that made the router split
    invented names (v4-spec §17).
    """
    return p_sel + (1.0 - p_sel).detach()


def dechunk(x, idx, p, b):
    """Gather chunk vectors back to bytes, weighted by the reference STE gate.

    `x` is chunk-resolution (B,N,d); `idx` maps every byte to its chunk; the weight for a
    byte is the router confidence at its chunk's first byte (see hnet2.chunk_start_positions).
    """
    gathered = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    p_sel = p.gather(1, chunk_start_positions(b))
    return ste_weight(p_sel).unsqueeze(-1) * gathered


class RMSBlock(nn.Module):
    """Reference `Block`: RMSNorm pre-norm, mixer, RMSNorm pre-norm, SwiGLU MLP, residual."""

    def __init__(self, d_model: int, block_size: int, window: int, mult: float = 3.6,
                 flex: bool = False, ls_init: float = 0.0, mixer: str = "attn",
                 layer_idx: int | None = None):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.mixer_kind = mixer
        if mixer != "attn":
            if make_linear_mixer is None:
                raise RuntimeError("fla mixers unavailable")
            self.attn = make_linear_mixer(mixer, d_model, layer_idx=layer_idx)
        else:
            # flex only pays off for genuinely local masks; a 4-token window has almost no
            # masked-out blocks and its varying T caused torch.compile to hit the recompile
            # limit and fall back to the unfused path (measured warning). Use it for the
            # stage-0 window and keep the small-window/global layers on the base module.
            use_flex = flex and FlexWindowedAttention is not None and window >= 64
            cls = FlexWindowedAttention if use_flex else WindowedAttention
            # Global layers are position-capped at their trained range; allow a little
            # headroom so evaluation prompts (e.g. the recall probe's ~1070-byte prompt)
            # are not rejected by the cap.
            attn_block = block_size if window > 0 else max(block_size, 2048)
            self.attn = cls(d_model, _heads(d_model), attn_block, window=window)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = FFN(d_model, mult)
        self.ls1 = self.ls2 = None
        if ls_init > 0:
            self.ls1 = nn.Parameter(torch.full((d_model,), float(ls_init)))
            self.ls2 = nn.Parameter(torch.full((d_model,), float(ls_init)))

    def forward(self, x, cache=None, shared=None, window_override=None):
        a = self.attn(self.norm1(x), cache=cache, shared=shared,
                      window_override=window_override)
        x = x + (a * self.ls1 if self.ls1 is not None else a)
        f = self.ffn(self.norm2(x))
        x = x + (f * self.ls2 if self.ls2 is not None else f)
        return x


class PadTo(nn.Module):
    """Reference `pad_dimension`: a learned zero-initialised vector appended to reach the
    child stage's width. The child truncates its output back to this module's input width."""

    def __init__(self, d_from: int, d_to: int):
        super().__init__()
        if d_to < d_from:
            raise ValueError(f"cannot pad down: {d_from} -> {d_to}")
        self.delta = d_to - d_from
        if self.delta:
            self.pad = nn.Parameter(torch.zeros(self.delta))
        else:
            self.pad = None

    def forward(self, x):
        if self.pad is None:
            return x
        return torch.cat([x, self.pad.expand(*x.shape[:-1], self.delta)], dim=-1)


class InnerLoopedNet(nn.Module):
    """Innermost stage: shared blocks applied R times, gated, then RMSNorm + truncation."""

    def __init__(self, cfg: HNetV5Config, d_parent: int):
        super().__init__()
        self.d_parent = d_parent
        self.d = cfg.d_inner
        self.kv_sharing = cfg.loop_kv_sharing
        self.local_window = cfg.loop_local_window
        self.pad = PadTo(d_parent, self.d)
        self.blocks = nn.ModuleList([
            RMSBlock(self.d, cfg.block_size, -1, cfg.ffn_mult, flex=cfg.flex_attention,
                     ls_init=cfg.layer_scale_init) for _ in range(cfg.inner_layers)
        ])
        self.loop_norm = nn.RMSNorm(self.d)
        # fixed per-pass signal: buffer, so the model cannot learn it toward zero
        gen = torch.Generator().manual_seed(20261127)
        pos = torch.randn(cfg.inner_loops, self.d, generator=gen) * cfg.loop_pos_std
        self.register_buffer("loop_pos", pos)
        # per-dimension gates, zero-init: the stack starts as an identity on the residual
        self.gate = nn.Parameter(torch.zeros(cfg.inner_loops, self.d))
        self.out_norm = nn.RMSNorm(self.d)
        if cfg.center_inner:
            self.register_buffer("out_center", torch.zeros(self.d))
        else:
            self.out_center = None

    def forward(self, z):
        m = self.pad(z)
        sharing = self.kv_sharing
        local_w = self.local_window
        captured = None
        for r in range(self.gate.shape[0]):
            h_in = self.loop_norm(m) + self.loop_pos[r]
            out = h_in
            win = None if (r == 0 or not sharing) else local_w
            for i, blk in enumerate(self.blocks):
                shared = captured[i] if (r > 0 and captured is not None) else None
                if r == 0 and sharing:
                    blk.attn._capture = {}
                out = blk(out, shared=shared, window_override=win)
            if r == 0 and sharing:
                captured = [(c["k"], c["v"], c["pos"])
                            for c in (blk.attn._capture for blk in self.blocks)]
                for blk in self.blocks:
                    blk.attn._capture = None
            m = m + self.gate[r].unsqueeze(0).unsqueeze(0) * (out - h_in)
        if self.out_center is not None:
            if self.training:
                with torch.no_grad():
                    mc = m.detach().float().reshape(-1, m.shape[-1]).mean(0)
                    self.out_center.mul_(0.9).add_(mc, alpha=0.1)
            m = m - self.out_center.to(m.dtype)
        return self.out_norm(m)[..., : self.d_parent]


class Stage(nn.Module):
    """One H-Net stage: encoder -> RMSNorm -> router -> chunk -> child -> dechunk+residual
    -> decoder -> RMSNorm. Receives and returns `d_parent`-wide vectors; internally
    `d_stage`-wide (reference HNet.forward pads at entry, truncates at exit)."""

    def __init__(self, cfg: HNetV5Config, d_parent: int, d_stage: int,
                 n_enc: int, n_dec: int, child: nn.Module, window: int,
                 center: bool = False):
        super().__init__()
        self.d_parent = d_parent
        self.d = d_stage
        self.pad = PadTo(d_parent, d_stage)
        pattern = cfg.mixer_pattern or "A"
        hybrid = any(ch.upper() != "A" for ch in pattern)

        def make_blocks(n: int, base: int) -> list:
            blocks = []
            for i in range(n):
                ch = pattern[(base + i) % len(pattern)]
                kind = "attn" if ch.upper() == "A" else cfg.mixer_kind
                # The full-attention layer in a hybrid stack is the *local exactness* layer;
                # the linear mixers provide the global context. Making it global instead
                # (window=-1) reproduced the stage-0 mean dominance: measured keep0 collapsed
                # to 0.001 on the first GDN "GGGA" run. Keep the stage window.
                win = window
                blocks.append(RMSBlock(
                    d_stage, cfg.block_size, win, cfg.ffn_mult,
                    flex=cfg.flex_attention, ls_init=cfg.layer_scale_init,
                    mixer=kind, layer_idx=base + i))
            return blocks

        self.enc = nn.ModuleList(make_blocks(n_enc, 0))
        self.enc_norm = nn.RMSNorm(d_stage)
        self.router = Router(d_stage)
        if center:
            self.register_buffer("enc_center", torch.zeros(d_stage))
        else:
            self.enc_center = None
        self.child = child
        self.residual_proj = nn.Linear(d_stage, d_stage, bias=False)
        nn.init.zeros_(self.residual_proj.weight)
        self.dec = nn.ModuleList(make_blocks(n_dec, n_enc))
        self.dec_norm = nn.RMSNorm(d_stage)
        self._last_ios = None

    def forward(self, x):
        x = self.pad(x)
        h = x
        for blk in self.enc:
            h = blk(h)
        if self.enc_center is not None:
            if self.training:
                with torch.no_grad():
                    m = h.detach().float().reshape(-1, h.shape[-1]).mean(0)
                    self.enc_center.mul_(0.9).add_(m, alpha=0.1)
                h = h - self.enc_center.to(h.dtype)
            else:
                h = h - self.enc_center.to(h.dtype)
        h = self.enc_norm(h)
        residual = self.residual_proj(h)
        p, b = self.router(h)
        self._last_ios = (p, b)
        z, idx, _ = chunk(h, b)
        out = self.child(z)                      # back at d_stage after the child truncates
        d = dechunk(out, idx, p, b)              # STE weight: forward 1, backward dp
        y = d + residual
        for blk in self.dec:
            y = blk(y)
        y = self.dec_norm(y)
        return y[..., : self.d_parent]


class HNetV5ByteLM(nn.Module):
    """Byte-level LM: stage0 -> stage1 -> looped inner net -> two dechunks -> byte head."""

    def __init__(self, cfg: HNetV5Config):
        super().__init__()
        self.cfg = cfg
        inner = InnerLoopedNet(cfg, d_parent=cfg.d_middle)
        stage1 = Stage(cfg, d_parent=cfg.d_outer, d_stage=cfg.d_middle,
                       n_enc=cfg.middle_layers, n_dec=cfg.decoder_layers, child=inner,
                       window=cfg.window_stage1, center=cfg.center_stage1)
        stage0 = Stage(cfg, d_parent=cfg.d_outer, d_stage=cfg.d_outer,
                       n_enc=cfg.outer_layers, n_dec=cfg.decoder_layers, child=stage1,
                       window=cfg.window, center=False)
        self.tok_emb = nn.Embedding(256, cfg.d_outer)
        self.stage0 = stage0
        self.head = nn.Linear(cfg.d_outer, 256, bias=False)
        self.router_ios = []
        pattern = cfg.mixer_pattern or "A"
        self.supports_incremental = (cfg.mixer_kind == "attn"
                                     or all(ch.upper() == "A" for ch in pattern))
        self._init_weights(cfg)

    # ---- init -----------------------------------------------------------------
    @staticmethod
    def _scale_out(block: RMSBlock, n_residuals: int):
        """Reference `_init_weights`: output projections scaled by 1/sqrt(#residual adds)."""
        std = 0.02 / math.sqrt(max(n_residuals, 1))
        if hasattr(block.attn, "proj"):
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=std)
        elif hasattr(block.attn, "mixer") and hasattr(block.attn.mixer, "o_proj"):
            nn.init.normal_(block.attn.mixer.o_proj.weight, mean=0.0, std=std)
        nn.init.normal_(block.ffn.w2.weight, mean=0.0, std=std)

    def _init_weights(self, cfg: HNetV5Config):
        # 1. default init everywhere. Routers are skipped: the reference gives their q/k an
        #    IDENTITY init, and hnet2's second `self.apply(self._init)` used to overwrite it
        #    (so v2/v3 routers actually started random). Here identity is restored below and
        #    nothing re-inits afterwards.
        for name, m in self.named_modules():
            if ".attn.mixer" in name:
                continue          # fla mixers ship their own init (A_log, dt_bias, conv)
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        # 1b. residual_proj must stay zero-initialised (reference `_no_reinit`), and the
        #     router q/k get identity below. Undo the generic std-0.02 init for both.
        for st in (self.stage0, self.stage0.child):
            nn.init.zeros_(st.residual_proj.weight)

        # 2. depth-scaled output projections per stack (reference counts residual additions;
        #    every block here has two: attention and FFN).
        n0 = 2 * (cfg.outer_layers + cfg.decoder_layers)
        n1 = n0 + 2 * (cfg.middle_layers + cfg.decoder_layers)
        n2 = n1 + 2 * cfg.inner_layers * max(1, cfg.inner_loops)
        stage1 = self.stage0.child
        inner = stage1.child
        for blk in self.stage0.enc:
            self._scale_out(blk, n0)
        for blk in self.stage0.dec:
            self._scale_out(blk, n0)
        for blk in stage1.enc:
            self._scale_out(blk, n1)
        for blk in stage1.dec:
            self._scale_out(blk, n1)
        for blk in inner.blocks:
            self._scale_out(blk, n2)

        # 3. routers: identity q/k, zero offset (reference RoutingModule; hnet2 overwrote it)
        for st in (self.stage0, stage1):
            with torch.no_grad():
                st.router.q.weight.copy_(torch.eye(st.d))
                st.router.k.weight.copy_(torch.eye(st.d))
                st.router.boundary_offset.zero_()

        # 4. zero-init head: logits exactly 0 at step 0, loss ln(256) = 5.545
        nn.init.zeros_(self.head.weight)

    # ---- forward --------------------------------------------------------------
    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        h = self.stage0(x)
        logits = self.head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 256), targets.view(-1))
        self.router_ios = [self.stage0._last_ios, self.stage0.child._last_ios]
        return logits, loss

    # ---- instruments ----------------------------------------------------------
    @torch.no_grad()
    def scale_trace(self, idx):
        """Elementwise RMS at every boundary we introduced. findings §9: correctness checks
        did not catch a 20-40x collapse, magnitude did."""
        rms = lambda t: round(t.float().pow(2).mean().sqrt().item(), 5)  # noqa: E731
        out = {}
        x = self.tok_emb(idx)
        out["emb"] = rms(x)
        s0 = self.stage0
        h = s0.pad(x)
        for blk in s0.enc:
            h = blk(h)
        h = s0.enc_norm(h)
        out["s0_enc"] = rms(h)
        out["s0_res"] = rms(s0.residual_proj(h))
        p0, b0 = s0.router(h)
        z, idx0, _ = chunk(h, b0)
        out["s0_chunk"] = rms(z)

        s1 = s0.child
        h1 = s1.pad(z)
        for blk in s1.enc:
            h1 = blk(h1)
        h1 = s1.enc_norm(h1)
        out["s1_enc"] = rms(h1)
        p1, b1 = s1.router(h1)
        z1, idx1, _ = chunk(h1, b1)
        out["s1_chunk"] = rms(z1)

        inner = s1.child
        m = inner.pad(z1)
        out["inner_in"] = rms(m)
        for r in range(inner.gate.shape[0]):
            h_in = inner.loop_norm(m) + inner.loop_pos[r]
            o = h_in
            for blk in inner.blocks:
                o = blk(o)
            m = m + inner.gate[r].unsqueeze(0).unsqueeze(0) * (o - h_in)
        out["inner_out"] = rms(inner.out_norm(m))
        di = dechunk(inner.out_norm(m)[..., : inner.d_parent], idx1, p1, b1)
        y1 = s1.dec_norm(self._run_dec(s1, di + s1.residual_proj(h1)))[..., : s1.d_parent]
        out["s1_out"] = rms(y1)
        d0 = dechunk(y1, idx0, p0, b0)
        y0 = s0.dec_norm(self._run_dec(s0, d0 + s0.residual_proj(h)))[..., : s0.d_parent]
        out["s0_out"] = rms(y0)
        return out

    @staticmethod
    def _run_dec(stage: Stage, x):
        for blk in stage.dec:
            x = blk(x)
        return x

    @torch.no_grad()
    def chunk_boundaries(self, idx):
        """(b0 byte-level, b1 mapped back to byte positions), for the entity probe.

        b0 is the stage-0 boundary mask over bytes. b1 is the stage-1 boundary mask
        expressed at byte positions: a stage-1 boundary starts one stage-1 chunk, which
        starts at the first byte of the stage-0 chunk with that index.
        """
        x = self.tok_emb(idx)
        s0 = self.stage0
        h = s0.pad(x)
        for blk in s0.enc:
            h = blk(h)
        h = s0.enc_norm(h)
        p0, b0 = s0.router(h)
        z, idx0, _ = chunk(h, b0)
        s1 = s0.child
        h1 = s1.pad(z)
        for blk in s1.enc:
            h1 = blk(h1)
        h1 = s1.enc_norm(h1)
        _, b1 = s1.router(h1)
        b1_bytes = torch.zeros_like(b0)
        for i in range(idx.shape[0]):
            sel = idx0[i]
            nchunks = int(sel.max().item()) + 1
            first = torch.full((nchunks,), -1, dtype=torch.long, device=idx.device)
            for pos in range(sel.numel() - 1, -1, -1):
                first[sel[pos]] = pos
            boundary_ids = b1[i].nonzero(as_tuple=True)[0]
            boundary_ids = boundary_ids[boundary_ids < nchunks]
            first_bytes = first[boundary_ids]
            first_bytes = first_bytes[first_bytes >= 0]
            b1_bytes[i, first_bytes] = 1
        return b0, b1_bytes

    # ---- router calibration ---------------------------------------------------
    @torch.no_grad()
    def _router_offsets(self, batch_fn, target0: float, target1: float, n_batches: int):
        """Offsets that put each router's hard keep rate at its target on fresh data."""
        was_training = self.training
        self.eval()
        cos0 = []
        for _ in range(n_batches):
            x = batch_fn()
            with _amp_ctx():
                h = self.tok_emb(x)
                h = self.stage0.pad(h)
                for blk in self.stage0.enc:
                    h = blk(h)
                h = self.stage0.enc_norm(h)
                q = self.stage0.router.q(h)
                k = self.stage0.router.k(h)
            cos0.append(torch.nn.functional.cosine_similarity(
                q[:, :-1], k[:, 1:], dim=-1).reshape(-1))
        off0 = torch.quantile(torch.cat(cos0).float(), target0)
        self.stage0.router.boundary_offset.fill_(off0)

        s1 = self.stage0.child
        cos1 = []
        for _ in range(n_batches):
            x = batch_fn()
            with _amp_ctx():
                h = self.tok_emb(x)
                h = self.stage0.pad(h)
                for blk in self.stage0.enc:
                    h = blk(h)
                h = self.stage0.enc_norm(h)
                p0, b0 = self.stage0.router(h)
                z, _, _ = chunk(h, b0)
                h1 = s1.pad(z)
                for blk in s1.enc:
                    h1 = blk(h1)
            if s1.enc_center is not None:
                mc = h1.detach().float().reshape(-1, h1.shape[-1]).mean(0)
                s1.enc_center.copy_(mc)
                h1 = h1 - s1.enc_center.to(h1.dtype)
            h1 = s1.enc_norm(h1)
            if h1.shape[1] > 2:
                q = s1.router.q(h1)
                k = s1.router.k(h1)
                cos1.append(torch.nn.functional.cosine_similarity(
                    q[:, :-1], k[:, 1:], dim=-1).reshape(-1))
        off1 = torch.quantile(torch.cat(cos1).float(), target1)
        if was_training:
            self.train()
        return float(off0), float(off1)

    @torch.no_grad()
    def calibrate_routers(self, batch_fn, target0: float, target1: float,
                          n_batches: int = 16):
        """One-time data-calibrated operating point for the two routers.

        The reference initialises the routers with the *identity* projection and no offset.
        At init the encoder's adjacent hidden states are correlated (cos > 0), so
        p = (1-cos)/2 < 0.5 almost everywhere and the achieved keep rate is ~0.004 —
        roughly 50x below target. The rate loss does move the offset, but only after the
        LR warmup, which is thousands of steps. Instead we set each `boundary_offset` to
        the quantile of the observed cosine that yields the target keep rate:
        b = 1[cos < offset], so offset = quantile(cos, target_keep).

        This keeps the reference's identity q/k while starting at a sane rate. Called by
        the trainer once, before the optimizer is created (resumes keep the checkpointed
        offsets). Returns (offset0, offset1).
        """
        self.eval()
        off0, off1 = self._router_offsets(batch_fn, target0, target1, n_batches)
        self.stage0.router.boundary_offset.fill_(off0)
        self.stage0.child.router.boundary_offset.fill_(off1)
        self.train()
        return off0, off1

    @torch.no_grad()
    def recalibrate_routers(self, batch_fn, target0: float, target1: float,
                            n_batches: int = 4):
        """Re-quantile the two router thresholds on current representations.

        The offsets are a rate controller, not a learned feature: an Adam update at the
        normal LR moved the stage-1 threshold across the whole cosine distribution
        (measured keep oscillating 0.00 <-> 1.00, and 0.00 steadily once the encoder
        drifted). Re-measuring the quantile keeps each level at its target rate while
        costing ~0.3 s per 100 steps. `calibrate_routers` is the same measurement with
        more batches, used once at init."""
        self.eval()
        off0, off1 = self._router_offsets(batch_fn, target0, target1, n_batches)
        self.stage0.router.boundary_offset.fill_(off0)
        self.stage0.child.router.boundary_offset.fill_(off1)
        self.train()
        return off0, off1

    # ---- optimisation ---------------------------------------------------------
    def param_stage(self, name: str) -> int:
        """0 = outer stage0, 1 = middle stage1, 2 = inner looped net + head."""
        if name.startswith("tok_emb"):
            return 0
        if not name.startswith("stage0"):
            return 2
        depth = name.count(".child.")
        return min(depth, 2)

    def lr_multiplier_for(self, name: str) -> float:
        m = 1.0
        for i in range(self.param_stage(name) + 1):
            m *= self.cfg.lr_multipliers[i]
        return m

    def param_groups(self, base_lr: float, weight_decay: float):
        groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = (
                name.endswith(".bias")
                or "norm" in name
                or "gate" in name
                or ".pad" in name
                or "loop_pos" in name
            )
            wd = 0.0 if no_decay else weight_decay
            if "boundary_offset" in name:
                continue          # rate controller output, recalibrated by the trainer
            key = (round(base_lr * self.lr_multiplier_for(name), 12), wd)
            groups.setdefault(key, []).append(p)
        return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ---- representation diagnostic --------------------------------------------
    @torch.no_grad()
    def representation_stats(self, x) -> dict:
        """Adjacent-token cosine and singular-value ratio for each stage.

        A healthy stage encoder keeps its per-chunk representations distinguishable: adjacent
        cos well below 1 and a modest sv1/sv2. Stage-1 global attention collapsed this to
        cos=0.999993 / sv ratio 344 in the first real validation run, which silently made the
        router and the looped path useless. The trainer logs this every eval.
        """
        was_training = self.training
        self.eval()
        F = torch.nn.functional
        with _amp_ctx():
            h = self.tok_emb(x)
            h = self.stage0.pad(h)
            for blk in self.stage0.enc:
                h = blk(h)
            h = self.stage0.enc_norm(h)
        c0 = F.cosine_similarity(h[:, :-1].float(), h[:, 1:].float(), dim=-1).flatten()
        with _amp_ctx():
            p0, b0 = self.stage0.router(h)
            z, _, _ = chunk(h, b0)
            s1 = self.stage0.child
            h1 = s1.pad(z)
            for blk in s1.enc:
                h1 = blk(h1)
        if s1.enc_center is not None:
            h1 = h1 - s1.enc_center.to(h1.dtype)
        h1 = s1.enc_norm(h1)
        out = {"stage0_cos_mean": float(c0.mean()), "stage0_cos_std": float(c0.std()),
               "stage1_tokens": int(h1.shape[1])}
        if h1.shape[1] > 2:
            c1 = F.cosine_similarity(h1[:, :-1].float(), h1[:, 1:].float(), dim=-1).flatten()
            sv = torch.linalg.svdvals(h1[0].float())
            out.update(stage1_cos_mean=float(c1.mean()), stage1_cos_std=float(c1.std()),
                       stage1_sv_ratio=float(sv[0] / sv[1]))
        else:
            out.update(stage1_cos_mean=float("nan"), stage1_cos_std=float("nan"),
                       stage1_sv_ratio=float("nan"))
        if was_training:
            self.train()
        return out

    # ---- loop instrument ------------------------------------------------------
    @torch.no_grad()
    def loop_instrument(self) -> dict:
        inner = self.stage0.child.child
        gates = inner.gate.float()
        means = gates.abs().mean(-1).tolist()
        # correlation between pass 0 and pass r across dimensions
        def corr(a, b):
            a = a - a.mean()
            b = b - b.mean()
            return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
        corrs = [round(corr(gates[0], gates[r]), 4) for r in range(1, gates.shape[0])]
        return {"gate_means": [round(v, 6) for v in means],
                "gate_corr_vs_0": corrs,
                "loop_pos_rms": round(float(inner.loop_pos.float().pow(2).mean().sqrt()), 5)}


# The model's name (user, 2026-11-27): H-Net with looped inner layers.
HNeNeNet = HNetV5ByteLM


# ---- tests a caller can run without pytest ------------------------------------
def _self_test():
    """Fast CPU checks: shapes, init logits, STE, identity router, pad/truncate, causality."""
    torch.manual_seed(0)
    cfg = HNetV5Config(d_outer=64, d_middle=96, d_inner=128, outer_layers=2,
                       middle_layers=2, inner_layers=2, decoder_layers=2,
                       inner_loops=2, window=32, window_stage1=8, block_size=64, ffn_mult=2.0,
                       stage0_downsample_factor=4.57, stage1_downsample_factor=8.0)
    m = HNetV5ByteLM(cfg).eval()
    idx = torch.randint(0, 256, (2, 64))
    logits, loss = m(idx, idx)
    assert logits.shape == (2, 64, 256), logits.shape
    assert abs(loss.item() - math.log(256)) < 1e-4, f"init loss {loss.item()} != ln256"
    # identity router init survived the model's init
    assert torch.allclose(m.stage0.router.q.weight, torch.eye(64)), "router q not identity"
    assert torch.allclose(m.stage0.router.k.weight, torch.eye(64)), "router k not identity"
    # STE weight: forward 1, backward dp
    p = torch.tensor([0.2, 0.8], requires_grad=True)
    w = ste_weight(p)
    assert torch.allclose(w, torch.ones_like(w)), "STE forward is not 1"
    w.sum().backward()
    assert torch.allclose(p.grad, torch.ones_like(p)), "STE backward is not dp"
    # pad/truncate widths
    assert m.stage0.pad.delta == 0
    assert m.stage0.child.pad.delta == 32
    assert m.stage0.child.child.pad.delta == 32
    # causality: a boundary at byte t must not depend on bytes > t
    b_full, b1_full = m.chunk_boundaries(idx)
    b_prefix, _ = m.chunk_boundaries(idx[:, :48])
    assert torch.equal(b_full[:, :48], b_prefix), "stage-0 boundary looks ahead"
    # scale trace has every boundary and none are collapsed at init
    sc = m.scale_trace(idx[:1])
    for k in ("emb", "s0_enc", "s0_chunk", "s1_enc", "s1_chunk", "inner_in", "inner_out",
              "s1_out", "s0_out"):
        assert k in sc, f"missing scale {k}"
    for k in ("s0_enc", "s1_enc", "inner_out", "s0_out"):
        assert sc[k] > 1e-3, f"{k} collapsed at init: {sc[k]}"
    # checkpoint round trip (including the fixed loop_pos buffer)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    m2 = HNetV5ByteLM(cfg)
    m2.load_state_dict(sd)
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k
    # router calibration hits the rate targets from step 0
    m = HNetV5ByteLM(HNetV5Config(d_outer=64, d_middle=96, d_inner=128,
                                  outer_layers=2, middle_layers=2, inner_layers=2,
                                  decoder_layers=2, inner_loops=2, window=32, window_stage1=8,
                                  block_size=128, ffn_mult=2.0))
    torch.manual_seed(1)
    def _batch():
        return torch.randint(0, 256, (4, 128))
    o0, o1 = m.calibrate_routers(_batch, 1 / 4.57, 1 / 8.0)
    with torch.no_grad():
        x = _batch()
        s0 = m.stage0
        s1 = s0.child
        h = s0.enc_norm(s0.enc[-1](s0.enc[-2](s0.pad(m.tok_emb(x)))))
        for blk in s0.enc:
            pass
        _, b0 = s0.router(h)
        keep0 = b0.float().mean().item()
        z, _, _ = chunk(h, b0)
        h1 = s1.enc_norm(s1.pad(z))
        _, b1 = s1.router(h1)
        keep1 = b1.float().mean().item()
    assert 0.10 < keep0 < 0.35, f"calibrated keep0 {keep0}"
    assert 0.05 < keep1 < 0.25, f"calibrated keep1 {keep1}"
    print(f"router calibration: offsets {o0:.3f}/{o1:.3f} -> keep {keep0:.3f}/{keep1:.3f}")

    # the confirmed small config instantiates and keeps the init contract
    m = HNetV5ByteLM(HNetV5Config.small())
    assert 90e6 < m.n_params() < 100e6, f"small preset {m.n_params()/1e6:.1f}M not <100M"
    print(f"HNetV5 small preset: {m.n_params()/1e6:.1f}M params")
    print("HNetV5 self-test PASS")


if __name__ == "__main__":
    _self_test()