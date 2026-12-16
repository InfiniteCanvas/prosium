"""Static-buffer, CUDA-graph-captured & torch.compile streaming decoder for v16 (n_stages=1).

Splits per-byte streaming decode into 3 static-shape graphs (`_enc_step`, `_inner_step`,
`_dec_step`) backed by preallocated fixed-address GPU buffers:
  * Stage-0 GatedDeltaNet: static `rec_buf` + `conv_bufs` with explicit `rec_buf.copy_()`
    after `fused_recurrent_gated_delta_rule` so CUDA graph replays preserve state across steps.
  * Stage-0 WindowedAttention(w=16): circular `(W + 1)`-slot static KV ring buffers.
  * Stage-0 ByteEngram: rolling `byte_tail` + static `engram_conv_state`.
  * InnerLoopedNet (L=5, R=4, `--inner-write-norm`, `--loop-kv-sharing`): preallocated
    shared pass-0 KV table (`max_chunks`) + circular `(local_w + 1)`-slot buffers for `r >= 1`.

Modes supported:
  - "eager_static"
  - "cudagraph"
  - "compile_inner_cudagraph"
  - "compile_all_cudagraph"
"""

from __future__ import annotations

import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from incremental_v5 import DecodeState, prefill as eager_prefill


def _sdpa_static(attn, q_in: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor,
                 pos_idx: torch.Tensor, mask_bool: torch.Tensor,
                 slot: torch.Tensor, pos_buf: torch.Tensor | None = None,
                 rope_cos: torch.Tensor | None = None, rope_sin: torch.Tensor | None = None) -> torch.Tensor:
    B, T, C = q_in.shape
    q, k, v = attn.qkv(q_in).split(C, dim=2)
    q = q.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = k.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    v = v.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    q, k = attn._apply_qk_norm(q, k)

    cos = rope_cos.index_select(0, pos_idx).to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = rope_sin.index_select(0, pos_idx).to(q.dtype).unsqueeze(0).unsqueeze(0)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q = q * cos + torch.cat((-q2, q1), dim=-1) * sin
    k = k * cos + torch.cat((-k2, k1), dim=-1) * sin

    k_buf.index_copy_(2, slot, k)
    v_buf.index_copy_(2, slot, v)
    if pos_buf is not None:
        pos_buf.index_copy_(0, slot, pos_idx)

    y = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=mask_bool.view(1, 1, 1, -1))
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return attn.proj(y)


def _sdpa_static_shared(attn, q_in: torch.Tensor,
                         shared_k: torch.Tensor, shared_v: torch.Tensor,
                         own_k_buf: torch.Tensor, own_v_buf: torch.Tensor, own_pos_buf: torch.Tensor,
                         pos_idx: torch.Tensor, mask_bool: torch.Tensor, slot: torch.Tensor,
                         rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
    B, T, C = q_in.shape
    q, k, v = attn.qkv(q_in).split(C, dim=2)
    q = q.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = k.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    v = v.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    q, k = attn._apply_qk_norm(q, k)

    cos = rope_cos.index_select(0, pos_idx).to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = rope_sin.index_select(0, pos_idx).to(q.dtype).unsqueeze(0).unsqueeze(0)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q = q * cos + torch.cat((-q2, q1), dim=-1) * sin
    k = k * cos + torch.cat((-k2, k1), dim=-1) * sin

    own_k_buf.index_copy_(2, slot, k)
    own_v_buf.index_copy_(2, slot, v)
    own_pos_buf.index_copy_(0, slot, pos_idx)

    k_cat = torch.cat([shared_k, own_k_buf], dim=2)
    v_cat = torch.cat([shared_v, own_v_buf], dim=2)
    y = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=mask_bool.view(1, 1, 1, -1))
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return attn.proj(y)


def _rms_block_linear_static(blk, x: torch.Tensor, fla_cache, layer_idx: int,
                             rec_buf: torch.Tensor, conv_bufs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Run an RMSBlock whose mixer is FLA (e.g. GatedDeltaNet) preserving fixed GPU buffers."""
    def _mix(norm_x: torch.Tensor) -> torch.Tensor:
        layer_st = fla_cache.layers[layer_idx].state
        layer_st["recurrent_state"] = rec_buf
        layer_st["conv_state"] = conv_bufs
        out, _, _ = blk.attn.mixer(norm_x, past_key_values=fla_cache, use_cache=True)
        new_rec = layer_st["recurrent_state"]
        if new_rec is not None:
            rec_buf.copy_(new_rec)
            layer_st["recurrent_state"] = rec_buf
        new_convs = layer_st["conv_state"]
        if new_convs is not None:
            for dst, src in zip(conv_bufs, new_convs):
                if src is not None and src.data_ptr() != dst.data_ptr():
                    dst.copy_(src)
            layer_st["conv_state"] = conv_bufs
        return out

    if blk.residual_fp32:
        residual = x.float()
        a = _mix(blk.norm1(residual)).float()
        residual = residual + (a * blk.ls1 if blk.ls1 is not None else a)
        f = blk.ffn(blk.norm2(residual)).float()
        return residual + (f * blk.ls2 if blk.ls2 is not None else f)

    a = _mix(blk.norm1(x))
    x = x + (a * blk.ls1 if blk.ls1 is not None else a)
    f = blk.ffn(blk.norm2(x))
    return x + (f * blk.ls2 if blk.ls2 is not None else f)


def _rms_block_ffn_tail(blk, x: torch.Tensor, a: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
    if blk.residual_fp32:
        residual = x.float() + (a.float() * blk.ls1 if blk.ls1 is not None else a.float())
        f = blk.ffn(blk.norm2(residual), pass_idx=pass_idx).float()
        return residual + (f * blk.ls2 if blk.ls2 is not None else f)
    x = x + (a * blk.ls1 if blk.ls1 is not None else a)
    f = blk.ffn(blk.norm2(x), pass_idx=pass_idx)
    return x + (f * blk.ls2 if blk.ls2 is not None else f)


class StaticV16Decoder:
    """Zero-alloc static-buffer, CUDA-graph & compile-capable decoder for n_stages=1 HNetV5ByteLM."""

    VALID_MODES = ("eager_static", "cudagraph", "compile_inner_cudagraph", "compile_all_cudagraph")

    def __init__(
        self,
        model,
        mode: str = "cudagraph",
        max_bytes: int = 2048,
        max_chunks: int | None = None,
        device: str | torch.device = "cuda",
    ):
        assert model.cfg.n_stages == 1, "StaticV16Decoder supports 1-stage models"
        assert model.supports_incremental, "Model reports supports_incremental=False"
        assert mode in self.VALID_MODES, f"unknown mode {mode!r}"

        self.model = model
        self.model.eval()
        self.mode = mode
        self.dev = torch.device(device) if not isinstance(device, torch.device) else device
        self.max_bytes = int(max_bytes)
        self.max_chunks = int(max_chunks or max(512, self.max_bytes // 2))
        self.act_dtype = torch.bfloat16 if self.dev.type == "cuda" else torch.float32

        s0 = model.stage0
        inner = s0.child
        self.s0 = s0
        self.inner = inner
        self.R = int(inner.gate.shape[0])
        self.L = len(inner.blocks)
        self.sharing = bool(inner.kv_sharing and any(inner.is_attn))
        self.local_w = int(inner.local_window)
        self.own_buf_len = self.local_w + 1 if self.sharing else self.max_chunks
        self.s0_win = int(model.cfg.stage0_window if model.cfg.stage0_window > 0 else model.cfg.window)
        self.s0_buf_len = self.s0_win + 1 if self.s0_win > 0 else self.max_bytes

        # Extend RoPE tables up front so no _extend_rope() calls happen during decode/capture
        for blk in list(s0.enc) + list(s0.dec):
            if blk.mixer_kind == "attn" and blk.attn._cache_len < self.max_bytes:
                blk.attn._extend_rope(self.max_bytes)
        for blk in inner.blocks:
            if blk.mixer_kind == "attn" and blk.attn._cache_len < self.max_chunks:
                blk.attn._extend_rope(self.max_chunks)

        # Static index / scalar buffers
        self.tok_in = torch.zeros((1, 1), dtype=torch.long, device=self.dev)
        self.byte_pos = torch.zeros((1,), dtype=torch.long, device=self.dev)
        self.chunk_pos = torch.zeros((1,), dtype=torch.long, device=self.dev)
        self.ones_1 = torch.ones((1,), dtype=torch.float32, device=self.dev)
        self.ar_chunks = torch.arange(self.max_chunks, dtype=torch.long, device=self.dev)
        self.ar_s0 = torch.arange(self.s0_buf_len, dtype=torch.long, device=self.dev)

        # Engram static rolling state
        self.engram_need = max(0, s0.engram.max_order - 1) if s0.engram is not None else 0
        self.byte_tail = (
            torch.full((1, self.engram_need), 256, dtype=torch.long, device=self.dev)
            if self.engram_need > 0
            else None
        )
        if s0.engram is not None and s0.engram.conv1d is not None and s0.engram.conv_kernel > 1:
            e_dtype = torch.float32 if s0.residual_fp32 else self.act_dtype
            self.engram_conv_state = torch.zeros(
                (1, s0.engram.d_model, s0.engram.conv_kernel - 1),
                dtype=e_dtype,
                device=self.dev,
            )
            self.engram_cache = {"conv_state": self.engram_conv_state}
        else:
            self.engram_conv_state = None
            self.engram_cache = None

        # Router / dechunk / output static buffers
        s0_dtype = torch.float32 if s0.residual_fp32 else self.act_dtype
        self.prev_h0 = torch.zeros((1, 1, s0.enc_norm.normalized_shape[0]), dtype=s0_dtype, device=self.dev)
        self.h_buf = torch.zeros_like(self.prev_h0)
        self.p0_buf = torch.ones((1,), dtype=torch.float32, device=self.dev)
        self.b0_buf = torch.ones((1,), dtype=torch.float32, device=self.dev)
        self.smooth0_buf = torch.zeros((s0.d_parent,), dtype=torch.float32, device=self.dev)
        self.logits_out = torch.zeros((256,), dtype=torch.float32, device=self.dev)

        # Stage-0 block caches (either FLA static rec+conv or circular WindowedAttention KV)
        self.s0_enc_caches = self._alloc_stage_caches(s0.enc)
        self.s0_dec_caches = self._alloc_stage_caches(s0.dec)

        # Inner block caches
        self.in_shared_k: list[torch.Tensor] = []
        self.in_shared_v: list[torch.Tensor] = []
        self.in_rope_cos: list[torch.Tensor] = []
        self.in_rope_sin: list[torch.Tensor] = []
        self.in_own_k: list[list[torch.Tensor]] = [[] for _ in range(self.R)]
        self.in_own_v: list[list[torch.Tensor]] = [[] for _ in range(self.R)]
        self.in_own_pos: list[list[torch.Tensor]] = [[] for _ in range(self.R)]

        in_dtype = torch.float32 if inner.residual_fp32 else self.act_dtype
        for blk in inner.blocks:
            attn = blk.attn
            nh, hd = attn.n_heads, attn.head_dim
            self.in_shared_k.append(torch.zeros((1, nh, self.max_chunks, hd), dtype=in_dtype, device=self.dev))
            self.in_shared_v.append(torch.zeros((1, nh, self.max_chunks, hd), dtype=in_dtype, device=self.dev))
            self.in_rope_cos.append(attn._cos.to(device=self.dev, dtype=in_dtype).contiguous())
            self.in_rope_sin.append(attn._sin.to(device=self.dev, dtype=in_dtype).contiguous())
            for r in range(1, self.R):
                self.in_own_k[r].append(torch.zeros((1, nh, self.own_buf_len, hd), dtype=in_dtype, device=self.dev))
                self.in_own_v[r].append(torch.zeros((1, nh, self.own_buf_len, hd), dtype=in_dtype, device=self.dev))
                self.in_own_pos[r].append(torch.full((self.own_buf_len,), -1_000_000, dtype=torch.long, device=self.dev))

        self.n_chunk0 = 0
        self.last_was_boundary = False
        self.g_enc = self.g_inner = self.g_dec = None
        self._enc_fn = self._enc_step
        self._inner_fn = self._inner_step
        self._dec_fn = self._dec_step

        t0 = time.perf_counter()
        self._prepare_mode()
        self.setup_s = time.perf_counter() - t0
        self.reset()

    def _alloc_stage_caches(self, blocks):
        from fla.models.utils import Cache

        caches = []
        s0_dtype = torch.float32 if self.s0.residual_fp32 else self.act_dtype
        for blk in blocks:
            if blk.mixer_kind == "attn":
                attn = blk.attn
                nh, hd = attn.n_heads, attn.head_dim
                caches.append({
                    "kind": "attn",
                    "k": torch.zeros((1, nh, self.s0_buf_len, hd), dtype=s0_dtype, device=self.dev),
                    "v": torch.zeros((1, nh, self.s0_buf_len, hd), dtype=s0_dtype, device=self.dev),
                    "pos": torch.full((self.s0_buf_len,), -1_000_000, dtype=torch.long, device=self.dev),
                    "rope_cos": attn._cos.to(device=self.dev, dtype=s0_dtype).contiguous(),
                    "rope_sin": attn._sin.to(device=self.dev, dtype=s0_dtype).contiguous(),
                })
            else:
                fla_cache = Cache()
                dummy = torch.zeros((1, 1, self.s0.enc_norm.normalized_shape[0]), dtype=s0_dtype, device=self.dev)
                with torch.no_grad(), self._amp():
                    blk.attn.mixer(dummy, past_key_values=fla_cache, use_cache=True)
                lidx = blk.attn.mixer.layer_idx
                lst = fla_cache.layers[lidx].state
                rec_buf = torch.zeros_like(lst["recurrent_state"])
                conv_bufs = tuple(torch.zeros_like(c) for c in lst["conv_state"])
                lst["recurrent_state"] = rec_buf
                lst["conv_state"] = conv_bufs
                caches.append({
                    "kind": "fla",
                    "fla_cache": fla_cache,
                    "layer_idx": lidx,
                    "rec_buf": rec_buf,
                    "conv_bufs": conv_bufs,
                })
        return caches

    def _amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.dev.type == "cuda" else nullcontext()

    def _run_stage_blk(self, blk, x: torch.Tensor, c: dict) -> torch.Tensor:
        if c["kind"] == "fla":
            return _rms_block_linear_static(
                blk, x, c["fla_cache"], c["layer_idx"], c["rec_buf"], c["conv_bufs"]
            )
        norm_x = blk.norm1(x.float() if blk.residual_fp32 else x)
        if self.s0_win > 0:
            slot = self.byte_pos % self.s0_buf_len
            pbuf = c["pos"]
            pbuf.index_copy_(0, slot, self.byte_pos)
            allowed = (pbuf >= 0) & (pbuf <= self.byte_pos) & ((self.byte_pos - pbuf) <= self.s0_win)
            a = _sdpa_static(
                blk.attn, norm_x, c["k"], c["v"], self.byte_pos, allowed, slot,
                pos_buf=None, rope_cos=c["rope_cos"], rope_sin=c["rope_sin"],
            )
        else:
            slot = self.byte_pos
            allowed = self.ar_s0 <= self.byte_pos
            a = _sdpa_static(
                blk.attn, norm_x, c["k"], c["v"], self.byte_pos, allowed, slot,
                pos_buf=None, rope_cos=c["rope_cos"], rope_sin=c["rope_sin"],
            )
        return _rms_block_ffn_tail(blk, x, a)

    @torch.no_grad()
    def _enc_step(self) -> None:
        s0 = self.s0
        with self._amp():
            x = self.model.tok_emb(self.tok_in)
            h = s0.pad(x.float()) if s0.residual_fp32 else s0.pad(x).to(self.act_dtype)

            byte_hashes = None
            if s0.engram is not None:
                if self.byte_tail is not None:
                    seq_ids = torch.cat([self.byte_tail, self.tok_in], dim=1)
                    self.byte_tail.copy_(seq_ids[:, -self.engram_need:])
                else:
                    seq_ids = self.tok_in
                byte_hashes = s0.engram.hash_bytes(seq_ids)[:, -1:, :]

            for i_blk, (blk, c) in enumerate(zip(s0.enc, self.s0_enc_caches)):
                h = self._run_stage_blk(blk, h, c)
                if (
                    i_blk == 0
                    and s0.engram is not None
                    and s0.engram_mode == "stage0"
                    and byte_hashes is not None
                ):
                    if self.engram_conv_state is not None:
                        # Explicit static conv_state copy inside graph
                        gv_tmp = s0.engram(h, byte_hashes, cache=self.engram_cache)
                        # s0.engram updated self.engram_cache["conv_state"] to new tensor; copy back
                        new_cs = self.engram_cache["conv_state"]
                        if new_cs.data_ptr() != self.engram_conv_state.data_ptr():
                            self.engram_conv_state.copy_(new_cs)
                            self.engram_cache["conv_state"] = self.engram_conv_state
                        h = h + gv_tmp
                    else:
                        h = h + s0.engram(h, byte_hashes)

            if s0.enc_center is not None:
                h = h - s0.enc_center.to(h.dtype)
            h = s0.enc_norm(h)

            hp = torch.cat([self.prev_h0, h], dim=1)
            p_all, b_all = s0.router(hp)
            is_first = self.byte_pos == 0
            p0 = torch.where(is_first, self.ones_1, p_all[:, 1].float())
            b0 = torch.where(is_first, self.ones_1, b_all[:, 1].float())

            self.prev_h0.copy_(h)
            self.h_buf.copy_(h)
            self.p0_buf.copy_(p0)
            self.b0_buf.copy_(b0)

    @torch.no_grad()
    def _inner_step(self) -> None:
        inner = self.inner
        with self._amp():
            z = self.h_buf
            if inner.use_proj:
                x = inner.in_norm(inner.proj_in(z))
                if not inner.residual_fp32:
                    x = x.to(z.dtype)
            else:
                x = inner.pad(z)
            m = F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x
            x_read = inner.input_proj(x) if inner.input_proj is not None else None

            n_passes = inner._passes_override or self.R
            allow_shared = self.ar_chunks <= self.chunk_pos
            own_slot = (self.chunk_pos % self.own_buf_len) if self.sharing else self.chunk_pos

            for r in range(n_passes):
                if inner.input_mix and r > 0:
                    alpha = torch.sigmoid(inner.input_mix_logit).to(m.dtype)
                    m_in = (1.0 - alpha) * m + alpha * x
                else:
                    m_in = m
                h_in = inner.loop_norm(m_in) + inner.loop_pos[r]
                if not inner.residual_fp32:
                    h_in = h_in.to(m.dtype)
                if x_read is not None:
                    h_in = h_in + x_read
                out = h_in

                if r == 0:
                    for i, blk in enumerate(inner.blocks):
                        norm_o = blk.norm1(out.float() if blk.residual_fp32 else out)
                        a = _sdpa_static(
                            blk.attn, norm_o, self.in_shared_k[i], self.in_shared_v[i],
                            self.chunk_pos, allow_shared, self.chunk_pos,
                            pos_buf=None, rope_cos=self.in_rope_cos[i], rope_sin=self.in_rope_sin[i],
                        )
                        out = _rms_block_ffn_tail(blk, out, a, pass_idx=r)
                elif self.sharing:
                    for i, blk in enumerate(inner.blocks):
                        norm_o = blk.norm1(out.float() if blk.residual_fp32 else out)
                        pbuf = self.in_own_pos[r][i]
                        pbuf.index_copy_(0, own_slot, self.chunk_pos)
                        allow_own = (pbuf >= 0) & (pbuf <= self.chunk_pos) & ((self.chunk_pos - pbuf) <= self.local_w)
                        mask_cat = torch.cat([allow_shared, allow_own], dim=0)
                        a = _sdpa_static_shared(
                            blk.attn, norm_o,
                            self.in_shared_k[i], self.in_shared_v[i],
                            self.in_own_k[r][i], self.in_own_v[r][i], pbuf,
                            self.chunk_pos, mask_cat, own_slot,
                            self.in_rope_cos[i], self.in_rope_sin[i],
                        )
                        out = _rms_block_ffn_tail(blk, out, a, pass_idx=r)
                else:
                    for i, blk in enumerate(inner.blocks):
                        norm_o = blk.norm1(out.float() if blk.residual_fp32 else out)
                        a = _sdpa_static(
                            blk.attn, norm_o, self.in_own_k[r][i], self.in_own_v[r][i],
                            self.chunk_pos, allow_shared, self.chunk_pos,
                            pos_buf=None, rope_cos=self.in_rope_cos[i], rope_sin=self.in_rope_sin[i],
                        )
                        out = _rms_block_ffn_tail(blk, out, a, pass_idx=r)

                delta = out - h_in
                if inner.orthogonal_write:
                    hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
                if inner.write_norm:
                    delta = F.rms_norm(delta, (delta.shape[-1],))
                if not inner.residual_fp32:
                    delta = delta.to(m.dtype)
                m = m + inner.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta

            o_fp32 = inner._exit_proj(m)[0, 0].float()
            new_sm = self.p0_buf * o_fp32 + (1.0 - self.p0_buf) * self.smooth0_buf
            self.smooth0_buf.copy_(new_sm)
            self.chunk_pos.add_(1)

    @torch.no_grad()
    def _dec_step(self) -> None:
        s0 = self.s0
        with self._amp():
            c0_conf = torch.where(self.b0_buf > 0.5, self.p0_buf, 1.0 - self.p0_buf)
            ste_c = c0_conf + (1.0 - c0_conf)  # exact STE forward = 1.0 in fp32
            d = ste_c.view(1, 1, 1) * self.smooth0_buf.view(1, 1, -1)
            residual0 = s0.residual_of(self.h_buf)
            y = d if residual0 is None else d + residual0
            if not s0.residual_fp32:
                y = y.to(self.act_dtype)
            for blk, c in zip(s0.dec, self.s0_dec_caches):
                y = self._run_stage_blk(blk, y, c)
            y = s0.dec_norm(y)[..., : s0.d_parent]
            lg = self.model.head(y)[0, 0].float()
            self.logits_out.copy_(lg)
            self.byte_pos.add_(1)

    def _prepare_mode(self) -> None:
        if self.mode == "eager_static":
            return

        if self.mode == "compile_inner_cudagraph":
            self._inner_fn = torch.compile(self._inner_step, mode="default", fullgraph=True)
        elif self.mode == "compile_all_cudagraph":
            self._enc_fn = torch.compile(self._enc_step, mode="default")
            self._inner_fn = torch.compile(self._inner_step, mode="default", fullgraph=True)
            self._dec_fn = torch.compile(self._dec_step, mode="default")

        assert self.dev.type == "cuda", "CUDA graphs require CUDA device"
        # Warmup all 3 paths on a side stream before capturing graphs
        self.reset()
        self.tok_in.fill_(65)
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._enc_fn()
                self._inner_fn()
                self._dec_fn()
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        torch.cuda.synchronize(self.dev)

        # Capture the 3 static graphs
        self.reset()
        self.tok_in.fill_(65)
        self.g_enc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_enc):
            self._enc_fn()

        self.g_inner = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_inner):
            self._inner_fn()

        self.g_dec = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_dec):
            self._dec_fn()
        torch.cuda.synchronize(self.dev)

    @torch.no_grad()
    def reset(self) -> None:
        self.byte_pos.zero_()
        self.chunk_pos.zero_()
        self.prev_h0.zero_()
        self.h_buf.zero_()
        self.p0_buf.fill_(1.0)
        self.b0_buf.fill_(1.0)
        self.smooth0_buf.zero_()
        self.logits_out.zero_()
        if self.byte_tail is not None:
            self.byte_tail.fill_(256)
        if self.engram_conv_state is not None:
            self.engram_conv_state.zero_()
            self.engram_cache["conv_state"] = self.engram_conv_state

        for c in self.s0_enc_caches + self.s0_dec_caches:
            if c["kind"] == "attn":
                c["k"].zero_()
                c["v"].zero_()
                c["pos"].fill_(-1_000_000)
            else:
                c["rec_buf"].zero_()
                for cb in c["conv_bufs"]:
                    cb.zero_()
                lst = c["fla_cache"].layers[c["layer_idx"]].state
                if lst is not None:
                    lst["recurrent_state"] = c["rec_buf"]
                    lst["conv_state"] = c["conv_bufs"]

        for i in range(self.L):
            self.in_shared_k[i].zero_()
            self.in_shared_v[i].zero_()
            for r in range(1, self.R):
                self.in_own_k[r][i].zero_()
                self.in_own_v[r][i].zero_()
                self.in_own_pos[r][i].fill_(-1_000_000)

        self.n_chunk0 = 0
        self.last_was_boundary = False

    @torch.no_grad()
    def load_from_eager_state(self, est: DecodeState) -> None:
        self.reset()
        T = int(est.n_byte)
        M = int(est.n_chunk0)
        self.byte_pos.fill_(T)
        self.chunk_pos.fill_(M)
        self.n_chunk0 = M

        if est.prev_h0 is not None:
            self.prev_h0.copy_(est.prev_h0.view(1, 1, -1).to(self.prev_h0.dtype))
        if est.smooth0 is not None:
            self.smooth0_buf.copy_(est.smooth0.float())
        if self.byte_tail is not None and est.byte_tail is not None:
            bt = est.byte_tail.to(self.dev)
            k = bt.shape[1]
            self.byte_tail[:, -k:].copy_(bt)
        if self.engram_conv_state is not None and "conv_state" in est.engram_cache:
            self.engram_conv_state.copy_(est.engram_cache["conv_state"].to(self.engram_conv_state.dtype))
            self.engram_cache["conv_state"] = self.engram_conv_state

        def _copy_stage(prefix: str, caches: list[dict]):
            for i_blk, c in enumerate(caches):
                ec = est.c[f"{prefix}.{i_blk}"]
                if c["kind"] == "fla":
                    lst = ec["fla_cache"].layers[c["layer_idx"]].state
                    if lst["recurrent_state"] is not None:
                        c["rec_buf"].copy_(lst["recurrent_state"])
                    if lst["conv_state"] is not None:
                        for dst, src in zip(c["conv_bufs"], lst["conv_state"]):
                            dst.copy_(src)
                    c_lst = c["fla_cache"].layers[c["layer_idx"]].state
                    c_lst["recurrent_state"] = c["rec_buf"]
                    c_lst["conv_state"] = c["conv_bufs"]
                else:
                    if ec["k"] is not None:
                        ck, cv, cpos = ec["k"], ec["v"], ec["pos"].to(self.dev)
                        if self.s0_win > 0:
                            slots = cpos % self.s0_buf_len
                            c["k"].index_copy_(2, slots, ck.to(c["k"].dtype))
                            c["v"].index_copy_(2, slots, cv.to(c["v"].dtype))
                            c["pos"].index_copy_(0, slots, cpos)
                        else:
                            ln = ck.shape[2]
                            c["k"][:, :, :ln].copy_(ck.to(c["k"].dtype))
                            c["v"][:, :, :ln].copy_(cv.to(c["v"].dtype))

        _copy_stage("s0.enc", self.s0_enc_caches)
        _copy_stage("s0.dec", self.s0_dec_caches)

        for i in range(self.L):
            ec0 = est.c[f"in.b{i}"]
            if ec0["k"] is not None:
                m_len = ec0["k"].shape[2]
                self.in_shared_k[i][:, :, :m_len].copy_(ec0["k"].to(self.in_shared_k[i].dtype))
                self.in_shared_v[i][:, :, :m_len].copy_(ec0["v"].to(self.in_shared_v[i].dtype))
            for r in range(1, self.R):
                ecr = est.c[f"in.r{r}.b{i}"]
                if ecr["k"] is not None:
                    ck, cv, cpos = ecr["k"], ecr["v"], ecr["pos"].to(self.dev)
                    if self.sharing:
                        slots = cpos % self.own_buf_len
                        self.in_own_k[r][i].index_copy_(2, slots, ck.to(self.in_own_k[r][i].dtype))
                        self.in_own_v[r][i].index_copy_(2, slots, cv.to(self.in_own_v[r][i].dtype))
                        self.in_own_pos[r][i].index_copy_(0, slots, cpos)
                    else:
                        m_len = ck.shape[2]
                        self.in_own_k[r][i][:, :, :m_len].copy_(ck.to(self.in_own_k[r][i].dtype))
                        self.in_own_v[r][i][:, :, :m_len].copy_(cv.to(self.in_own_v[r][i].dtype))

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        est = DecodeState()
        with self._amp():
            logits = eager_prefill(self.model, prompt_ids, est)
        self.load_from_eager_state(est)
        self.logits_out.copy_(logits.float())
        return self.logits_out

    @torch.no_grad()
    def decode_step(self, byte_id: int) -> torch.Tensor:
        self.tok_in.fill_(int(byte_id))
        if self.g_enc is not None:
            self.g_enc.replay()
            is_bd = bool(self.b0_buf.item() > 0.5)
            if is_bd:
                self.g_inner.replay()
                self.n_chunk0 += 1
            self.g_dec.replay()
        else:
            self._enc_fn()
            is_bd = bool(self.b0_buf.item() > 0.5)
            if is_bd:
                self._inner_fn()
                self.n_chunk0 += 1
            self._dec_fn()
        self.last_was_boundary = is_bd
        return self.logits_out

    @torch.no_grad()
    def generate_bytes(
        self,
        prompt_ids: torch.Tensor,
        n_bytes: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 1337,
    ) -> bytes:
        logits = self.prefill(prompt_ids)
        g = torch.Generator(device=self.dev).manual_seed(seed) if temperature > 0.0 else None
        out = bytearray()
        for _ in range(n_bytes):
            lg = logits.float()
            if temperature <= 0.0:
                nxt = int(lg.argmax().item())
            else:
                pr = torch.softmax(lg / max(temperature, 1e-6), dim=-1)
                if 0.0 < top_p < 1.0:
                    sp, si = torch.sort(pr, descending=True, dim=-1)
                    cs = torch.cumsum(sp, dim=-1)
                    keep = (cs - sp) < top_p
                    keep[0] = True
                    pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
                    pr = pr / pr.sum(dim=-1, keepdim=True)
                nxt = int(torch.multinomial(pr, 1, generator=g).item())
            out.append(nxt)
            logits = self.decode_step(nxt)
        return bytes(out)
