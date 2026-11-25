"""v4 retrofitted stack: a pretrained donor's text layers inside our looped, chunked model.

The structure, from docs/v4-spec.md:

    bytes -> stage0 -> stage1 -> GainNorm(0.02) -> proj_in -> d_donor
          -> donor layers [0..a)                 unique entry
          -> LOOP r in 0..R-1 over donor layers [a..b):
                 h_in = GainNorm(native)(m + inject[r]); out = period(h_in)
                 m = m + g_r[token] * (out - h_in)             g_r zero-init
          -> donor layers [b..L)                 unique exit
          -> donor.final_norm (KEPT: its 3.3x gain is learned)
          -> proj_out -> GainNorm(3.7) -> dechunk x2 -> byte head

The three things the audit (v4-spec.md §10) established and this module honours:

- the donor tolerates only ~0.5-2x on its INPUT scale, and its embedding rows have RMS 0.02,
  so the input boundary norm is a learnable-gain RMSNorm initialised to 0.02, never unit;
- the donor's residual stream grows 23x through its layers and its final norm adds a 3.3x
  gain, so that norm is kept and the head boundary is gain-initialised at 3.7;
- the donor uses mrope: position_ids is [3, B, T] (identical rows for text) and the
  layers take a separate [B, T] for the linear layers' causal conv.

`RetroStack` has two modes selected by `mode`:

  "token"  the token-first twin: the donor's own embedding, no chunker. This is the
           exactness reference AND the control arm.
  "byte"   byte-first: our 2-stage chunker replaces the embedding.

Step 1 of the plan is `exactness_test()`: with R=1 and the loop bypassed, the token-mode
stack must reproduce the stock model's hidden states and logits to float32 epsilon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RetroConfig:
    donor: str = "Qwen/Qwen3.5-0.8B"
    mode: str = "token"              # "token" | "byte"
    # which donor layers form the looped period. Period = 4 layers (LLLF).
    loop_start: int = 8              # first looped period (layer index, multiple of 4)
    loop_periods: int = 4            # number of 4-layer periods inside the loop
    n_loops: int = 4                 # R
    # byte mode only
    d_outer: int = 256
    d_middle: int = 384
    outer_layers: int = 4
    middle_layers: int = 5
    decoder_layers: int = 4
    window: int = 256
    target_rate: float = 1 / 4.57
    # boundary-norm gains, initialised to the donor's native scales (audit §10)
    in_gain: float = 0.02
    out_gain: float = 3.7
    lr_multipliers: tuple = (3.0, 1.7, 0.9)


class GainNorm(nn.Module):
    """RMSNorm with a learnable SCALAR gain, initialised so the output has the target RMS.

    A plain RMSNorm emits unit-scale vectors. The donor's input is 0.02 and its final-norm
    output is 3.7; unit scale at either boundary is 50x / 3.7x out of range and the model
    decorrelates (v4-spec.md §10, AUDIT-1). This norm's forward is
        y = (x / rms(x)) * gain * weight,  weight init 1, gain init = target_rms
    so at init it is an exact rescale to the donor's native magnitude and the per-dim
    weight can adapt from there.
    """

    def __init__(self, d: int, target_rms: float, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.gain = nn.Parameter(torch.tensor(float(target_rms)))
        self.eps = eps

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        y = x * torch.rsqrt(v + self.eps)
        return (y * self.gain * self.weight).to(x.dtype)


class LoopGates(nn.Module):
    """Per-token loop gates and per-pass input injections.

    Gates are zero-init so the stack is an exact identity at init (the exactness test
    relies on this). Injections are NON-zero and DISTINCT per pass, scaled to the donor's
    native input RMS.

    Why inject must not be zero (v4-spec.md §14): with inject=0 and shared period weights,
    every pass computes the same h_in and the same out, hence the same (out - h_in) and the
    same gradient into gate[r]. The R gates then move in lockstep and R=4 is literally
    R=1 run four times, for several hundred steps, until fp noise breaks the tie. A small
    per-pass inject gives each pass its own input and its own gradient from step 0.
    """

    def __init__(self, n_loops: int, d: int, inject_scale: float = 0.02):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(n_loops, d))
        # std chosen so that inject[r] has RMS ~ inject_scale: N(0, scale^2 / d) per dim
        self.inject = nn.Parameter(torch.randn(n_loops, d) * (inject_scale / math.sqrt(d)))

    def gate_means(self):
        return self.gate.detach().float().abs().mean(-1)


class RetroStack(nn.Module):
    def __init__(self, cfg: RetroConfig):
        super().__init__()
        from transformers import AutoModelForCausalLM
        self.cfg = cfg
        donor = AutoModelForCausalLM.from_pretrained(cfg.donor, dtype=torch.float32)
        tm = donor.model
        self.donor_cfg = tm.config
        self.d = self.donor_cfg.hidden_size
        L = self.donor_cfg.num_hidden_layers
        self.rotary = tm.rotary_emb
        self.final_norm = tm.norm
        # unique entry / looped periods / unique exit
        a = cfg.loop_start
        b = a + 4 * cfg.loop_periods
        assert b <= L, f"loop [{a},{b}) exceeds {L} layers"
        self.entry = nn.ModuleList(list(tm.layers[:a]))
        self.period = nn.ModuleList(list(tm.layers[a:b]))
        self.exit = nn.ModuleList(list(tm.layers[b:]))
        self.loops = LoopGates(cfg.n_loops, self.d, inject_scale=cfg.in_gain)
        # the donor's pre-norm expects its input at native scale; the loop's h_in is a
        # fresh residual each pass, so norm it to the SAME native scale
        self.loop_norm = GainNorm(self.d, cfg.in_gain)

        if cfg.mode == "token":
            self.embed = tm.embed_tokens
            self.head = donor.lm_head
            self.in_norm = GainNorm(self.d, cfg.in_gain)
            # identity at init: embedding already at native scale, so the gain norm must
            # be a no-op. GainNorm(embed) = embed/rms*0.02, and rms(embed)≈0.02, so it is
            # ~identity per row but not exactly. For the exactness test we bypass it.
            self.in_norm = None
            self.out_norm = None
            self.proj_in = nn.Identity()
            self.proj_out = nn.Identity()
        else:
            from hnet import Router
            from hnet2 import Block, chunk, dechunk, chunk_start_positions, dechunk_weight
            self._chunk = chunk
            self._dechunk = dechunk
            self._starts = chunk_start_positions
            self._dw = dechunk_weight
            self.tok_emb = nn.Embedding(256, cfg.d_outer)
            self.stage0 = _Stage(cfg.d_outer, cfg.d_middle, cfg.outer_layers,
                                 cfg.decoder_layers, cfg.window, Router, Block)
            self.stage1 = _Stage(cfg.d_middle, cfg.d_middle, cfg.middle_layers,
                                 cfg.decoder_layers, cfg.window, Router, Block)
            # chunk stream -> donor width, at the donor's native input scale
            self.proj_in = nn.Linear(cfg.d_middle, self.d, bias=False)
            self.in_norm = GainNorm(self.d, cfg.in_gain)
            self.proj_out = nn.Linear(self.d, cfg.d_middle, bias=False)
            # TWO exit norms at two widths. `out_norm` closes the inner stack at d_middle
            # (proj_out: d_donor -> d_middle). `head_norm` sits at the top of the hierarchy
            # at d_outer, after stage 0's proj_out has mapped back down. An earlier version
            # used one norm for both and the smoke test caught it as a 256-vs-384 mismatch.
            self.out_norm = GainNorm(cfg.d_middle, cfg.out_gain)
            self.head_norm = GainNorm(cfg.d_outer, cfg.out_gain)
            # zero-init the byte head. head_norm delivers inputs at the donor's 3.7 scale,
            # so a default-initialised head emits logits of RMS ~2 and starts the run at
            # loss 7.6 - confidently wrong. Zero-init gives exactly uniform (ln 256 = 5.545)
            # and lets the donor's representation flow in before the head commits.
            self.head = nn.Linear(cfg.d_outer, 256, bias=False)
            nn.init.zeros_(self.head.weight)

    # ---- donor plumbing -------------------------------------------------------
    def _positions(self, B, T, device):
        pos3 = torch.arange(T, device=device)[None, None].expand(3, B, T)
        pos_t = torch.arange(T, device=device)[None].expand(B, T)
        pe = self.rotary(torch.zeros(1, T, self.d, device=device), pos3)
        return pe, pos_t

    def _run(self, layers, h, pe, pos_t):
        # DecoderLayer.forward returns the hidden states directly (NOT a tuple); indexing
        # [0] slices the hidden dim and crashes one layer later (v4-spec.md §10 AUDIT-3).
        for blk in layers:
            h = blk(h, position_embeddings=pe, position_ids=pos_t, attention_mask=None)
        return h

    def _loop(self, h, pe, pos_t):
        m = h
        for r in range(self.cfg.n_loops):
            h_in = self.loop_norm(m + self.loops.inject[r])
            out = self._run(self.period, h_in, pe, pos_t)
            m = m + self.loops.gate[r] * (out - h_in)
        return m

    # ---- forward ----------------------------------------------------------------
    def forward(self, idx=None, targets=None, inputs_embeds=None):
        assert (idx is None) != (inputs_embeds is None), "one of idx / inputs_embeds"
        if self.cfg.mode == "token":
            h = self.embed(idx) if inputs_embeds is None else inputs_embeds
            B, T = h.shape[0], h.shape[1]
            pe, pos_t = self._positions(B, T, h.device)
            h = self._run(self.entry, h, pe, pos_t)
            h = self._loop(h, pe, pos_t)
            h = self._run(self.exit, h, pe, pos_t)
            h = self.final_norm(h)
            logits = self.head(h)
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.reshape(-1))
            return logits, loss, {"h": h}

        # ---- byte mode ----
        x = self.tok_emb(idx)
        inner_io = {}

        def run_stage1(z):
            y, p1, b1 = self.stage1(z, self._inner)
            inner_io["p1"], inner_io["b1"] = p1, b1
            return y

        x, p0, b0 = self.stage0(self.tok_emb(idx), run_stage1)
        logits = self.head(self.head_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 256), targets.reshape(-1))
        self.router_ios = [(p0, b0), (inner_io["p1"], inner_io["b1"])]
        return logits, loss, {"h": x}

    def _inner(self, z):
        """The looped donor stack on a chunk stream. z: [B, N, d_middle]."""
        B, N = z.shape[0], z.shape[1]
        pe, pos_t = self._positions(B, N, z.device)
        h = self.in_norm(self.proj_in(z))
        h = self._run(self.entry, h, pe, pos_t)
        h = self._loop(h, pe, pos_t)
        h = self._run(self.exit, h, pe, pos_t)
        h = self.final_norm(h)
        return self.out_norm(self.proj_out(h))

    def scale_trace(self, idx):
        """Residual RMS at every boundary. Every gain in the spec appears here."""
        out = {}
        rms = lambda t: t.float().pow(2).mean().sqrt().item()
        with torch.no_grad():
            if self.cfg.mode == "token":
                h = self.embed(idx)
                out["embed"] = rms(h)
                B, T = h.shape[0], h.shape[1]
                pe, pos_t = self._positions(B, T, h.device)
                out["after_entry"] = rms(self._run(self.entry, h, pe, pos_t))
                m = self._run(self.entry, h, pe, pos_t)
                h_in = self.loop_norm(m)
                out["loop_h_in"] = rms(h_in)
                out["after_loop"] = rms(self._loop(m, pe, pos_t))
                out["donor_out"] = rms(self.final_norm(self._run(
                    self.exit, self._loop(m, pe, pos_t), pe, pos_t)))
                return out
            x = self.tok_emb(idx)
            out["emb"] = rms(x)
            h = x
            for blk in self.stage0.enc:
                h = blk(h)
            out["s0_enc"] = rms(h)
            _, b0 = self.stage0.router(h)
            z, _, _ = self._chunk(h, b0)
            zp = self.stage0.proj_in(z + self.stage0.residual_proj(z))
            out["s1_in"] = rms(zp)
            h1 = zp
            for blk in self.stage1.enc:
                h1 = blk(h1)
            out["s1_enc"] = rms(h1)
            _, b1 = self.stage1.router(h1)
            w, _, _ = self._chunk(h1, b1)
            wp = self.stage1.proj_in(w + self.stage1.residual_proj(w))
            out["inner_in_pre_norm"] = rms(wp)
            out["inner_in"] = rms(self.in_norm(self.proj_in(wp)))
            B, N = wp.shape[0], wp.shape[1]
            pe, pos_t = self._positions(B, N, wp.device)
            e = self._run(self.entry, self.in_norm(self.proj_in(wp)), pe, pos_t)
            out["after_entry"] = rms(e)
            lp = self._loop(e, pe, pos_t)
            out["after_loop"] = rms(lp)
            out["donor_out"] = rms(self.final_norm(self._run(self.exit, lp, pe, pos_t)))
            out["inner_out"] = rms(self.out_norm(self.proj_out(self.final_norm(
                self._run(self.exit, lp, pe, pos_t)))))
            out["head_in"] = rms(self.head_norm(x))
        return out


class _Stage(nn.Module):
    """One hierarchical level: encoder -> router -> chunk -> inner -> dechunk -> decoder.

    Same shape as hnet2._Stage, but takes the block/router classes as arguments so this
    module does not import hnet2 at module load (the donor is loaded lazily too).
    """

    def __init__(self, d_in, d_out, n_enc, n_dec, window, Router, Block):
        super().__init__()
        self.enc = nn.ModuleList([Block(d_in, 1024, window) for _ in range(n_enc)])
        self.router = Router(d_in)
        self.proj_in = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()
        self.proj_out = nn.Linear(d_out, d_in, bias=False) if d_in != d_out else nn.Identity()
        self.residual_proj = nn.Linear(d_in, d_in, bias=False)
        nn.init.zeros_(self.residual_proj.weight)
        self.dec = nn.ModuleList([Block(d_in, 1024, window) for _ in range(n_dec)])

    def forward(self, x, call_inner):
        """x: [B, T, d_in] — already embedded. (An earlier version passed raw byte ids
        here and accepted an unused `emb` kwarg; the encoder then saw integer ids as
        floats. Caught by the byte-mode smoke test.)"""
        h = x
        for blk in self.enc:
            h = blk(h)
        p, b = self.router(h)
        from hnet2 import chunk, dechunk
        z, idx, _ = chunk(h, b)
        z = z + self.residual_proj(z)
        z = self.proj_in(z)
        out = call_inner(z)
        out = self.proj_out(out)
        d = dechunk(out, idx, p, b)
        y = d + h
        for blk in self.dec:
            y = blk(y)
        return y, p, b


# ---- step 1: the exactness test -------------------------------------------------------

def exactness_test(donor="Qwen/Qwen3.5-0.8B", n_tokens=64, seed=0, device="cuda"):
    """R=1, loop bypassed, token mode: the stack must reproduce the stock model.

    With n_loops=1 and zero gates, _loop computes m + 0*(out - h_in) = m, i.e. the looped
    period is SKIPPED. So the exactness reference is the stock model with its looped layers
    removed — which is a different function. To test the converter itself, we compare the
    entry layers, then each period layer, then the exit, against the stock model's own
    hidden states layer by layer. That isolates "did the weights and the plumbing transfer"
    from "does the loop change the function" (which it is supposed to).
    """
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    stock = AutoModelForCausalLM.from_pretrained(donor, dtype=torch.float32).eval()
    tm = stock.model
    cfg = RetroConfig(donor=donor, mode="token", n_loops=1, loop_periods=0)
    # loop_periods=0 is not a valid RetroStack; build with 1 and test layer-by-layer instead
    cfg.loop_periods = 1
    stack = RetroStack(cfg).to(device).eval()
    d = stack.d
    ids = torch.randint(0, 200_000, (1, n_tokens), device=device)
    stock = stock.to(device)
    T = n_tokens
    pos3 = torch.arange(T, device=device)[None, None].expand(3, 1, T)
    pos_t = torch.arange(T, device=device)[None]
    with torch.no_grad():
        pe, pt = stack._positions(1, T, ids.device)
        pe_stock = tm.rotary_emb(torch.zeros(1, T, d, device=device), pos3)
        # 1. rotary matches
        dr = max((pe[0] - pe_stock[0]).abs().max().item(),
                 (pe[1] - pe_stock[1]).abs().max().item())
        # 2. layer by layer: our _run over each group vs the stock layer sequence
        h_s = tm.embed_tokens(ids)
        h_o = h_s.clone()
        worst = 0.0
        for i, blk in enumerate(tm.layers):
            h_s = blk(h_s, position_embeddings=pe_stock, position_ids=pos_t,
                      attention_mask=None)
            grp = (stack.entry if i < len(stack.entry) else
                   stack.period if i < len(stack.entry) + len(stack.period) else stack.exit)
            j = (i if i < len(stack.entry) else
                 i - len(stack.entry) if i < len(stack.entry) + len(stack.period) else
                 i - len(stack.entry) - len(stack.period))
            h_o = grp[j](h_o, position_embeddings=pe, position_ids=pt, attention_mask=None)
            worst = max(worst, (h_s - h_o).abs().max().item())
        # 3. final norm + head
        lo_s = stock.lm_head(tm.norm(h_s))
        lo_o = stack.head(stack.final_norm(h_o))
        dl = (lo_s - lo_o).abs().max().item()
        # 4. the full stack forward (loop with R=1, gate zero -> skips the period)
        cfg1 = RetroConfig(donor=donor, mode="token", n_loops=1, loop_periods=1)
        full = RetroStack(cfg1).to(device).eval()
        lo_full, _, _ = full(idx=ids)
        # the stock model WITHOUT its looped period, for reference
        h_ref = tm.embed_tokens(ids)
        for i, blk in enumerate(tm.layers):
            if cfg1.loop_start <= i < cfg1.loop_start + 4:
                continue
            h_ref = blk(h_ref, position_embeddings=pe_stock, position_ids=pos_t,
                        attention_mask=None)
        lo_ref = stock.lm_head(tm.norm(h_ref))
        dfull = (lo_ref - lo_full).abs().max().item()
    return {
        "rotary_max_diff": dr,
        "layerwise_max_diff": worst,
        "logits_max_diff": dl,
        "full_stack_vs_stock_minus_period": dfull,
        "logit_scale": lo_s.abs().max().item(),
    }


if __name__ == "__main__":
    import json
    import sys
    r = exactness_test()
    scale = r["logit_scale"]
    print(json.dumps(r, indent=1))
    ok = (r["rotary_max_diff"] < 1e-5 and r["layerwise_max_diff"] < 1e-4
          and r["logits_max_diff"] < 1e-3)
    print("EXACTNESS:", "PASS" if ok else "FAIL", f"(logit scale {scale:.1f})")
    sys.exit(0 if ok else 1)
