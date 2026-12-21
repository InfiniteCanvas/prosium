"""Incremental KV/recurrent/Engram/MoE streaming decoders (eager cached + static CUDA-graph)."""
from __future__ import annotations

import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from common import amp_ctx as _amp_ctx
from hnet_ops import gather_chunk_hash_ids
from hnet_v5 import chunk_fast, chunk_start_probs, smooth_chunks, ste_weight


class DecodeState:
    def __init__(self):
        self.c: dict[str, dict] = {}
        self.n_byte = self.n_chunk0 = self.n_chunk1 = self.n_bytes_seen = 0
        self.h_bytes: list[torch.Tensor] = []
        self.h1_chunks: list[torch.Tensor] = []
        self.inner_out: list[torch.Tensor] = []
        self.out1_chunks: list[torch.Tensor] = []
        self.p0: list[torch.Tensor] = []
        self.p1: list[torch.Tensor] = []
        self.p0_bytes: list[torch.Tensor] = []
        self.p1_decisions: list[torch.Tensor] = []
        self.b0: list[int] = []
        self.b1: list[int] = []
        self.inner_shared: list | None = None
        self.smooth0 = self.smooth1 = None
        self.smooth0_chunks: list = []
        self.smooth1_chunks: list = []
        self.prev_h0: torch.Tensor | None = None
        self.byte_tail: torch.Tensor | None = None
        self.engram_cache: dict = {}

    def attn(self, name: str) -> dict:
        if name not in self.c:
            self.c[name] = {"k": None, "v": None, "n": 0, "pos": None}
        return self.c[name]


def _cast_autocast_dtype(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.get_autocast_dtype("cuda")) if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x


def _run_blocks(blocks, x, prefix: str, state: DecodeState):
    for i, blk in enumerate(blocks):
        x = blk(x, cache=state.attn(f"{prefix}.{i}"))
    return x


def _router_two_position(router, prev_h, h):
    p, b = router(torch.cat([prev_h.view(1, 1, -1), h], dim=1))
    return float(p[0, 1].item()), int(b[0, 1].item()), p[0, 1]


def _ste_weight(p: torch.Tensor) -> torch.Tensor:
    return p + (1.0 - p).detach()


def _inner_step_delta(inner, h_in: torch.Tensor, out: torch.Tensor, m: torch.Tensor, r: int) -> torch.Tensor:
    delta = out - h_in
    if inner.orthogonal_write:
        hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
    if inner.write_norm:
        delta = F.rms_norm(delta, (delta.shape[-1],))
    if not inner.residual_fp32:
        delta = delta.to(m.dtype)
    return m + inner.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta


def _run_inner_cached(inner, z: torch.Tensor, state: DecodeState) -> torch.Tensor:
    x = inner.in_norm(inner.proj_in(z)).to(z.dtype if not inner.residual_fp32 else None) if inner.use_proj else inner.pad(z)
    for blk in inner.pre_blocks:
        x = blk(x, cache=state.attn(f"in.pre.{id(blk)}"))
    m = torch.zeros_like(x) if inner.latent_init == "zero" else (F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x)
    x_read = inner.input_proj(x) if inner.input_proj is not None else None
    sharing, local_w = inner.kv_sharing and any(inner.is_attn), inner.local_window
    for r in range(inner._passes_override or inner.gate.shape[0]):
        alpha = torch.sigmoid(inner.input_mix_logit).to(m.dtype) if (inner.input_mix and r > 0) else None
        m_in = ((1.0 - alpha) * m + alpha * x) if alpha is not None else m
        h_in = inner.loop_norm(m_in) + inner.loop_pos[r]
        if not inner.residual_fp32:
            h_in = h_in.to(m.dtype)
        if x_read is not None:
            h_in = h_in + x_read
        out = h_in
        for i, blk in enumerate(inner.blocks):
            if r == 0:
                out = blk(out, cache=state.attn(f"in.b{i}"), pass_idx=r)
            elif sharing and inner.is_attn[i]:
                c = state.attn(f"in.r{r}.b{i}")
                c["max_len"] = local_w + 1
                out = blk(out, cache=c, shared=state.inner_shared[i], window_override=local_w, pass_idx=r)
            else:
                out = blk(out, cache=state.attn(f"in.r{r}.b{i}"), pass_idx=r)
        if r == 0 and sharing:
            state.inner_shared = [
                (state.c[f"in.b{i}"]["k"], state.c[f"in.b{i}"]["v"], state.c[f"in.b{i}"]["pos"]) if inner.is_attn[i] else None
                for i in range(len(inner.blocks))
            ]
        m = _inner_step_delta(inner, h_in, out, m, r)
    return inner._exit_proj(m)


@torch.no_grad()
def prefill(model, prompt_ids: torch.Tensor, state: DecodeState) -> torch.Tensor:
    assert prompt_ids.ndim == 2 and prompt_ids.shape[0] == 1 and prompt_ids.shape[1] >= 1
    if model.cfg.n_stages != 1:
        logits = None
        for b in prompt_ids[0].tolist():
            logits = decode_step(model, int(b), state)
        return logits
    s0 = model.stage0
    T = int(prompt_ids.shape[1])
    x = model.tok_emb(prompt_ids)
    h = s0.pad(x.float()) if s0.residual_fp32 else _cast_autocast_dtype(s0.pad(x))
    byte_hashes = None
    if s0.engram is not None:
        byte_hashes = s0.engram.hash_bytes(prompt_ids)
        need = max(0, s0.engram.max_order - 1)
        if need > 0:
            state.byte_tail = prompt_ids[:, -need:].detach()
    for i_blk, blk in enumerate(s0.enc):
        h = blk(h, cache=state.attn(f"s0.enc.{i_blk}"))
        if i_blk == 0 and s0.engram is not None and s0.engram_mode == "stage0" and byte_hashes is not None:
            h = h + s0.engram(h, byte_hashes, cache=state.engram_cache)
    if s0.enc_center is not None:
        h = h - s0.enc_center.to(h.dtype)
    h = s0.enc_norm(h)
    state.prev_h0 = h[0, -1].detach().clone()
    p, b = s0.router(h)
    state.b0.extend(b[0].long().tolist())
    state.n_byte += T
    residual = s0.residual_of(h)
    z, idx, M = chunk_fast(h if s0.residual_fp32 else _cast_autocast_dtype(h), b, bucket=1)
    if s0.engram is not None and s0.engram_mode == "inner" and byte_hashes is not None:
        z = z + s0.engram(z, gather_chunk_hash_ids(byte_hashes, b, bucket=1, tmax=z.shape[1]), cache=state.engram_cache)
    state.n_chunk0 += int(M)
    out = _run_inner_cached(s0.child, z, state)
    p64 = p.float()
    zbar = smooth_chunks(out.float(), chunk_start_probs(p64, b, out.shape[1]))
    state.smooth0 = zbar[0, int(M) - 1].detach().clone()
    gathered = zbar.gather(1, idx.unsqueeze(-1).expand(-1, -1, zbar.shape[-1]))
    d = ste_weight(torch.where(b > 0.5, p64, 1.0 - p64)).unsqueeze(-1) * gathered
    y = d if residual is None else d + residual
    if not s0.residual_fp32:
        y = _cast_autocast_dtype(y)
    y = _run_blocks(s0.dec, y, "s0.dec", state)
    return model.head(s0.dec_norm(y)[..., : s0.d_parent])[0, -1]


@torch.no_grad()
def decode_step(model, byte_id: int, state: DecodeState) -> torch.Tensor:
    dev = next(model.parameters()).device
    tok = torch.tensor([[int(byte_id)]], dtype=torch.long, device=dev)
    s0 = model.stage0
    if model.cfg.n_stages == 1:
        x = model.tok_emb(tok)
        h = s0.pad(x.float()) if s0.residual_fp32 else _cast_autocast_dtype(s0.pad(x))
        byte_hashes = None
        if s0.engram is not None:
            need = max(0, s0.engram.max_order - 1)
            seq_ids = torch.cat([state.byte_tail.to(dev), tok], dim=1) if (state.byte_tail is not None and need > 0) else tok
            byte_hashes = s0.engram.hash_bytes(seq_ids)[:, -1:, :]
            if need > 0:
                state.byte_tail = seq_ids[:, -need:].detach()
        for i_blk, blk in enumerate(s0.enc):
            h = blk(h, cache=state.attn(f"s0.enc.{i_blk}"))
            if i_blk == 0 and s0.engram is not None and s0.engram_mode == "stage0" and byte_hashes is not None:
                h = h + s0.engram(h, byte_hashes, cache=state.engram_cache)
        if s0.enc_center is not None:
            h = h - s0.enc_center.to(h.dtype)
        h = s0.enc_norm(h)
        p0v, b0v, p0t = (1.0, 1, torch.tensor(1.0, dtype=h.dtype, device=dev)) if state.prev_h0 is None else _router_two_position(s0.router, state.prev_h0.to(dev), h)
        state.prev_h0 = h[0, 0].detach().clone()
        state.b0.append(b0v)
        p0_fp32 = p0t.float()
        if b0v == 1:
            state.n_chunk0 += 1
            z = h if s0.residual_fp32 else _cast_autocast_dtype(h)
            if s0.engram is not None and s0.engram_mode == "inner" and byte_hashes is not None:
                z = z + s0.engram(z, byte_hashes, cache=state.engram_cache)
            o_fp32 = _run_inner_cached(s0.child, z, state)[0, 0].float()
            if state.smooth0 is None:
                state.smooth0 = torch.zeros_like(o_fp32)
            state.smooth0 = (p0_fp32 * o_fp32 + (1.0 - p0_fp32) * state.smooth0).detach()
        d = _ste_weight(p0_fp32 if b0v == 1 else (1.0 - p0_fp32)) * state.smooth0
        residual0 = s0.residual_of(h)
        y = d.view(1, 1, -1) if residual0 is None else d.view(1, 1, -1) + residual0
        if not s0.residual_fp32:
            y = _cast_autocast_dtype(y)
        y = _run_blocks(s0.dec, y, "s0.dec", state)
        state.n_byte += 1
        return model.head(s0.dec_norm(y)[..., : s0.d_parent])[0, 0]

    s1 = s0.child
    h = s0.enc_norm(_run_blocks(s0.enc, model.tok_emb(tok), "s0.enc", state))
    state.h_bytes.append(h[0, 0].clone())
    p0v, b0v, p0t = (1.0, 1, torch.tensor(1.0, dtype=h.dtype, device=dev)) if len(state.h_bytes) == 1 else _router_two_position(s0.router, state.h_bytes[-2].to(dev), h)
    state.p0_bytes.append(torch.tensor(p0v, dtype=h.dtype, device=dev))
    state.b0.append(b0v)
    if b0v == 1:
        c0 = state.n_chunk0
        state.n_chunk0 += 1
        state.p0.append(p0t.detach().clone())
        h1 = s1.enc_norm(_run_blocks(s1.enc, s1.pad(h), "s1.enc", state))
        state.h1_chunks.append(h1[0, 0].clone())
        p1v, b1v, p1t = (1.0, 1, torch.tensor(1.0, dtype=h1.dtype, device=dev)) if len(state.h1_chunks) == 1 else _router_two_position(s1.router, state.h1_chunks[-2].to(dev), h1)
        state.p1_decisions.append(torch.tensor(p1v, dtype=h1.dtype, device=dev))
        state.b1.append(b1v)
        if b1v == 1:
            c1 = state.n_chunk1
            state.n_chunk1 += 1
            state.p1.append(p1t.detach().clone())
            o = _run_inner_cached(s1.child, h1, state)
            state.inner_out.append(o[0, 0].clone())
            if state.smooth1 is None:
                state.smooth1 = torch.zeros_like(o[0, 0])
            p1t_v = state.p1[c1].to(o.dtype)
            state.smooth1 = p1t_v * o[0, 0] + (1.0 - p1t_v) * state.smooth1
            state.smooth1_chunks.append(state.smooth1.clone())
        c1 = state.n_chunk1 - 1
        d1 = _ste_weight(state.p1_decisions[c0] if state.b1[c0] == 1 else (1.0 - state.p1_decisions[c0])) * state.smooth1_chunks[c1]
        r1 = s1.residual_of(state.h1_chunks[c0].view(1, 1, -1))
        y1 = s1.dec_norm(_run_blocks(s1.dec, d1.float().view(1, 1, -1) if r1 is None else (d1.float().view(1, 1, -1) + r1), "s1.dec", state))[..., : s1.d_parent]
        if state.smooth0 is None:
            state.smooth0 = torch.zeros_like(y1[0, 0])
        p0t_v = state.p0[c0].to(y1.dtype)
        state.smooth0 = p0t_v * y1[0, 0] + (1.0 - p0t_v) * state.smooth0
        state.smooth0_chunks.append(state.smooth0.clone())
    c0 = state.n_chunk0 - 1
    d = _ste_weight(state.p0_bytes[-1] if b0v == 1 else (1.0 - state.p0_bytes[-1])) * state.smooth0_chunks[c0]
    r0 = s0.residual_of(state.h_bytes[-1].view(1, 1, -1))
    y = s0.dec_norm(_run_blocks(s0.dec, d.float().view(1, 1, -1) if r0 is None else (d.float().view(1, 1, -1) + r0), "s0.dec", state))
    state.n_byte += 1
    return model.head(y)[0, 0]


def _sample_from_logits(logits: torch.Tensor, g: torch.Generator | None, temperature: float, top_p: float, top_k: int, min_p: float) -> int:
    lg = logits.float()
    if temperature <= 0.0:
        return int(lg.argmax().item())
    pr = torch.softmax(lg / max(temperature, 1e-6), dim=-1)
    if min_p > 0.0:
        keep = pr >= (min_p * pr.max())
        keep[int(pr.argmax().item())] = True
        pr = pr * keep
        pr = pr / pr.sum(dim=-1, keepdim=True)
    if top_k and 0 < top_k < pr.numel():
        v, idx = torch.topk(pr, top_k)
        pr_k = torch.zeros_like(pr)
        pr_k[idx] = v
        pr = pr_k / pr_k.sum(dim=-1, keepdim=True)
    if 0.0 < top_p < 1.0:
        sp, si = torch.sort(pr, descending=True, dim=-1)
        keep = (torch.cumsum(sp, dim=-1) - sp) < top_p
        keep[0] = True
        pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
        pr = pr / pr.sum(dim=-1, keepdim=True)
    return int(torch.multinomial(pr, 1, generator=g).item())


@torch.no_grad()
def generate_bytes(
    model, prompt: bytes, n_bytes: int, temperature: float = 0.9,
    top_p: float = 1.0, top_k: int = 0, min_p: float = 0.0, seed: int = 0, use_prefill: bool = True,
) -> bytes:
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    state, out = DecodeState(), bytearray()
    try:
        with _amp_ctx(dev):
            prompt = prompt or b"\n"
            if use_prefill:
                logits = prefill(model, torch.tensor([list(prompt)], dtype=torch.long, device=dev), state)
            else:
                for b in prompt:
                    logits = decode_step(model, b, state)
            g = torch.Generator(device=dev).manual_seed(seed) if temperature > 0.0 else None
            for _ in range(n_bytes):
                nxt = _sample_from_logits(logits, g, temperature, top_p, top_k, min_p)
                out.append(nxt)
                logits = decode_step(model, nxt, state)
    finally:
        model.train(was_training)
    return bytes(out)


def _exactness_check(model, ids: torch.Tensor, prefill_len: int = 0, randomize: bool = True, seed: int = 0) -> dict:
    dev = ids.device
    torch.manual_seed(seed)
    if randomize:
        for _, p in model.named_parameters():
            if p.dim() >= 1:
                p.add_(torch.randn_like(p) * 0.02)
    model.eval()
    with _amp_ctx(dev):
        full_logits, _, ios = model(ids, return_router_ios=True)
        state = DecodeState()
        if prefill_len > 0:
            inc = [prefill(model, ids[:, :prefill_len], state)] + [
                decode_step(model, int(ids[0, t].item()), state) for t in range(prefill_len, ids.shape[1])
            ]
            target = full_logits[0, prefill_len - 1 : -1].float()
        else:
            inc = [decode_step(model, int(ids[0, t].item()), state) for t in range(ids.shape[1])]
            target = full_logits[0, :-1].float()
    inc_f = torch.stack(inc)[:-1].float()
    b_full = ios[0][1][0].long().tolist()
    return {
        "max_abs_diff": (inc_f - target).abs().max().item(),
        "mean_abs_diff": (inc_f - target).abs().mean().item(),
        "argmax_agreement": float((inc_f.argmax(-1) == target.argmax(-1)).float().mean().item()),
        "boundary_agreement": sum(int(a == b) for a, b in zip(b_full, state.b0)) / max(len(b_full), 1),
        "device": str(dev),
    }


@torch.no_grad()
def exactness_test(model, n_bytes: int = 128, seed: int = 0, device: str | None = None, randomize: bool = True):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    return _exactness_check(model.to(dev), torch.randint(0, 256, (1, n_bytes), device=dev), 0, randomize, seed) | {"n_bytes": n_bytes}


@torch.no_grad()
def prefill_exactness_test(model, prefill_len: int = 64, decode_len: int = 64, seed: int = 0, device: str | None = None, randomize: bool = True):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    return _exactness_check(model.to(dev), torch.randint(0, 256, (1, prefill_len + decode_len), device=dev), prefill_len, randomize, seed) | {"prefill_len": prefill_len, "decode_len": decode_len}


# ---- Static-Buffer CUDA-Graph & Compile Streaming Decoder --------------------

def _sdpa_static(
    attn, q_in: torch.Tensor, own_k_buf: torch.Tensor, own_v_buf: torch.Tensor,
    pos_idx: torch.Tensor, mask_bool: torch.Tensor, slot: torch.Tensor,
    rope_cos: torch.Tensor, rope_sin: torch.Tensor, *,
    shared_k: torch.Tensor | None = None, shared_v: torch.Tensor | None = None,
    own_pos_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, C = q_in.shape
    q, k, v = [t.view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2) for t in attn.qkv(q_in).split(C, dim=2)]
    q, k = attn._apply_qk_norm(q, k)
    cos = rope_cos.index_select(0, pos_idx).to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin = rope_sin.index_select(0, pos_idx).to(q.dtype).unsqueeze(0).unsqueeze(0)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q = q * cos + torch.cat((-q2, q1), dim=-1) * sin
    k = k * cos + torch.cat((-k2, k1), dim=-1) * sin
    own_k_buf.index_copy_(2, slot, k)
    own_v_buf.index_copy_(2, slot, v)
    if own_pos_buf is not None:
        own_pos_buf.index_copy_(0, slot, pos_idx)
    k_use = torch.cat([shared_k, own_k_buf], dim=2) if shared_k is not None else own_k_buf
    v_use = torch.cat([shared_v, own_v_buf], dim=2) if shared_v is not None else own_v_buf
    y = F.scaled_dot_product_attention(q, k_use, v_use, attn_mask=mask_bool.view(1, 1, 1, -1))
    return attn.proj(y.transpose(1, 2).contiguous().view(B, T, C))


def _rms_block_ffn_tail(blk, x: torch.Tensor, a: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
    if blk.residual_fp32:
        res = x.float() + (a.float() * blk.ls1 if blk.ls1 is not None else a.float())
        f = blk.ffn(blk.norm2(res), pass_idx=pass_idx).float()
        return res + (f * blk.ls2 if blk.ls2 is not None else f)
    x = x + (a * blk.ls1 if blk.ls1 is not None else a)
    f = blk.ffn(blk.norm2(x), pass_idx=pass_idx)
    return x + (f * blk.ls2 if blk.ls2 is not None else f)


def _rms_block_linear_static(blk, x: torch.Tensor, fla_cache, layer_idx: int, rec_buf: torch.Tensor, conv_bufs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    norm_x = blk.norm1(x.float() if blk.residual_fp32 else x)
    lst = fla_cache.layers[layer_idx].state
    lst["recurrent_state"], lst["conv_state"] = rec_buf, conv_bufs
    a, _, _ = blk.attn.mixer(norm_x, past_key_values=fla_cache, use_cache=True)
    if lst["recurrent_state"] is not None:
        rec_buf.copy_(lst["recurrent_state"])
        lst["recurrent_state"] = rec_buf
    if lst["conv_state"] is not None:
        for dst, src in zip(conv_bufs, lst["conv_state"]):
            if src is not None and src.data_ptr() != dst.data_ptr():
                dst.copy_(src)
        lst["conv_state"] = conv_bufs
    return _rms_block_ffn_tail(blk, x, a)


class StaticV16Decoder:
    """Zero-alloc static-buffer, CUDA-graph & compile-capable decoder for n_stages=1 HNetV5ByteLM."""

    VALID_MODES = ("eager_static", "cudagraph", "compile_inner_cudagraph", "compile_all_cudagraph")

    def __init__(self, model, mode: str = "cudagraph", max_bytes: int = 2048, max_chunks: int | None = None, device: str | torch.device = "cuda"):
        assert model.cfg.n_stages == 1 and model.supports_incremental and mode in self.VALID_MODES
        self.model = model.eval()
        self.mode, self.dev = mode, (device if isinstance(device, torch.device) else torch.device(device))
        self.max_bytes = int(max_bytes)
        self.max_chunks = int(max_chunks or max(512, self.max_bytes // 2))
        self.act_dtype = torch.bfloat16 if self.dev.type == "cuda" else torch.float32
        self.s0, self.inner = model.stage0, model.stage0.child
        self.R, self.L = int(self.inner.gate.shape[0]), len(self.inner.blocks)
        self.sharing = bool(self.inner.kv_sharing and any(self.inner.is_attn))
        self.local_w = int(self.inner.local_window)
        self.own_buf_len = self.local_w + 1 if self.sharing else self.max_chunks
        self.s0_win = int(model.cfg.stage0_window if model.cfg.stage0_window > 0 else model.cfg.window)
        self.s0_buf_len = self.s0_win + 1 if self.s0_win > 0 else self.max_bytes

        for blk in list(self.s0.enc) + list(self.s0.dec):
            if blk.mixer_kind == "attn" and blk.attn._cache_len < self.max_bytes:
                blk.attn._build_rope(max(self.max_bytes, blk.attn._cache_len * 2))
        for blk in self.inner.blocks:
            if blk.mixer_kind == "attn" and blk.attn._cache_len < self.max_chunks:
                blk.attn._build_rope(max(self.max_chunks, blk.attn._cache_len * 2))

        self.tok_in = torch.zeros((1, 1), dtype=torch.long, device=self.dev)
        self.byte_pos = torch.zeros((1,), dtype=torch.long, device=self.dev)
        self.chunk_pos = torch.zeros((1,), dtype=torch.long, device=self.dev)
        self.ones_1 = torch.ones((1,), dtype=torch.float32, device=self.dev)
        self.ar_chunks = torch.arange(self.max_chunks, dtype=torch.long, device=self.dev)
        self.ar_s0 = torch.arange(self.s0_buf_len, dtype=torch.long, device=self.dev)

        s0 = self.s0
        self.engram_need = max(0, s0.engram.max_order - 1) if s0.engram is not None else 0
        self.byte_tail = torch.full((1, self.engram_need), 256, dtype=torch.long, device=self.dev) if self.engram_need > 0 else None
        if s0.engram is not None and s0.engram.conv1d is not None and s0.engram.conv_kernel > 1:
            e_dt = torch.float32 if s0.residual_fp32 else self.act_dtype
            self.engram_conv_state = torch.zeros((1, s0.engram.d_model, s0.engram.conv_kernel - 1), dtype=e_dt, device=self.dev)
            self.engram_cache = {"conv_state": self.engram_conv_state}
        else:
            self.engram_conv_state = self.engram_cache = None

        s0_dt = torch.float32 if s0.residual_fp32 else self.act_dtype
        self.prev_h0 = torch.zeros((1, 1, s0.enc_norm.normalized_shape[0]), dtype=s0_dt, device=self.dev)
        self.h_buf = torch.zeros_like(self.prev_h0)
        self.p0_buf, self.b0_buf = torch.ones((1,), dtype=torch.float32, device=self.dev), torch.ones((1,), dtype=torch.float32, device=self.dev)
        self.smooth0_buf = torch.zeros((s0.d_parent,), dtype=torch.float32, device=self.dev)
        self.logits_out = torch.zeros((256,), dtype=torch.float32, device=self.dev)
        self.s0_enc_caches = self._alloc_stage_caches(s0.enc)
        self.s0_dec_caches = self._alloc_stage_caches(s0.dec)

        self.in_shared_k, self.in_shared_v, self.in_rope_cos, self.in_rope_sin = [], [], [], []
        self.in_own_k = [[] for _ in range(self.R)]
        self.in_own_v = [[] for _ in range(self.R)]
        self.in_own_pos = [[] for _ in range(self.R)]
        in_dt = torch.float32 if self.inner.residual_fp32 else self.act_dtype
        for blk in self.inner.blocks:
            nh, hd = blk.attn.n_heads, blk.attn.head_dim
            self.in_shared_k.append(torch.zeros((1, nh, self.max_chunks, hd), dtype=in_dt, device=self.dev))
            self.in_shared_v.append(torch.zeros((1, nh, self.max_chunks, hd), dtype=in_dt, device=self.dev))
            self.in_rope_cos.append(blk.attn._cos.to(device=self.dev, dtype=in_dt).contiguous())
            self.in_rope_sin.append(blk.attn._sin.to(device=self.dev, dtype=in_dt).contiguous())
            for r in range(1, self.R):
                self.in_own_k[r].append(torch.zeros((1, nh, self.own_buf_len, hd), dtype=in_dt, device=self.dev))
                self.in_own_v[r].append(torch.zeros((1, nh, self.own_buf_len, hd), dtype=in_dt, device=self.dev))
                self.in_own_pos[r].append(torch.full((self.own_buf_len,), -1_000_000, dtype=torch.long, device=self.dev))

        self.n_chunk0, self.last_was_boundary = 0, False
        self.g_enc = self.g_inner = self.g_dec = None
        self._enc_fn, self._inner_fn, self._dec_fn = self._enc_step, self._inner_step, self._dec_step
        t0 = time.perf_counter()
        self._prepare_mode()
        self.setup_s = time.perf_counter() - t0
        self.reset()

    def _alloc_stage_caches(self, blocks):
        from fla.models.utils import Cache
        caches = []
        s0_dt = torch.float32 if self.s0.residual_fp32 else self.act_dtype
        for blk in blocks:
            if blk.mixer_kind == "attn":
                nh, hd = blk.attn.n_heads, blk.attn.head_dim
                caches.append({
                    "kind": "attn",
                    "k": torch.zeros((1, nh, self.s0_buf_len, hd), dtype=s0_dt, device=self.dev),
                    "v": torch.zeros((1, nh, self.s0_buf_len, hd), dtype=s0_dt, device=self.dev),
                    "pos": torch.full((self.s0_buf_len,), -1_000_000, dtype=torch.long, device=self.dev),
                    "rope_cos": blk.attn._cos.to(device=self.dev, dtype=s0_dt).contiguous(),
                    "rope_sin": blk.attn._sin.to(device=self.dev, dtype=s0_dt).contiguous(),
                })
            else:
                fc = Cache()
                with torch.no_grad(), _amp_ctx(self.dev):
                    blk.attn.mixer(torch.zeros((1, 1, self.s0.enc_norm.normalized_shape[0]), dtype=s0_dt, device=self.dev), past_key_values=fc, use_cache=True)
                lidx = blk.attn.mixer.layer_idx
                lst = fc.layers[lidx].state
                rb = torch.zeros_like(lst["recurrent_state"])
                cbs = tuple(torch.zeros_like(c) for c in lst["conv_state"])
                lst["recurrent_state"], lst["conv_state"] = rb, cbs
                caches.append({"kind": "fla", "fla_cache": fc, "layer_idx": lidx, "rec_buf": rb, "conv_bufs": cbs})
        return caches

    def _run_stage_blk(self, blk, x: torch.Tensor, c: dict) -> torch.Tensor:
        if c["kind"] == "fla":
            return _rms_block_linear_static(blk, x, c["fla_cache"], c["layer_idx"], c["rec_buf"], c["conv_bufs"])
        norm_x = blk.norm1(x.float() if blk.residual_fp32 else x)
        if self.s0_win > 0:
            slot = self.byte_pos % self.s0_buf_len
            pbuf = c["pos"]
            pbuf.index_copy_(0, slot, self.byte_pos)
            allowed = (pbuf >= 0) & (pbuf <= self.byte_pos) & ((self.byte_pos - pbuf) <= self.s0_win)
        else:
            slot, allowed = self.byte_pos, (self.ar_s0 <= self.byte_pos)
        a = _sdpa_static(blk.attn, norm_x, c["k"], c["v"], self.byte_pos, allowed, slot, c["rope_cos"], c["rope_sin"])
        return _rms_block_ffn_tail(blk, x, a)

    @torch.no_grad()
    def _enc_step(self) -> None:
        s0 = self.s0
        with _amp_ctx(self.dev):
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
                if i_blk == 0 and s0.engram is not None and s0.engram_mode == "stage0" and byte_hashes is not None:
                    if self.engram_conv_state is not None:
                        gv = s0.engram(h, byte_hashes, cache=self.engram_cache)
                        new_cs = self.engram_cache["conv_state"]
                        if new_cs.data_ptr() != self.engram_conv_state.data_ptr():
                            self.engram_conv_state.copy_(new_cs)
                            self.engram_cache["conv_state"] = self.engram_conv_state
                        h = h + gv
                    else:
                        h = h + s0.engram(h, byte_hashes)
            if s0.enc_center is not None:
                h = h - s0.enc_center.to(h.dtype)
            h = s0.enc_norm(h)
            p_all, b_all = s0.router(torch.cat([self.prev_h0, h], dim=1))
            is_first = self.byte_pos == 0
            self.prev_h0.copy_(h)
            self.h_buf.copy_(h)
            self.p0_buf.copy_(torch.where(is_first, self.ones_1, p_all[:, 1].float()))
            self.b0_buf.copy_(torch.where(is_first, self.ones_1, b_all[:, 1].float()))

    @torch.no_grad()
    def _inner_step(self) -> None:
        inner = self.inner
        with _amp_ctx(self.dev):
            z = self.h_buf
            x = inner.in_norm(inner.proj_in(z)).to(z.dtype if not inner.residual_fp32 else None) if inner.use_proj else inner.pad(z)
            m = F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x
            x_read = inner.input_proj(x) if inner.input_proj is not None else None
            allow_shared = self.ar_chunks <= self.chunk_pos
            own_slot = (self.chunk_pos % self.own_buf_len) if self.sharing else self.chunk_pos
            for r in range(inner._passes_override or self.R):
                alpha = torch.sigmoid(inner.input_mix_logit).to(m.dtype) if (inner.input_mix and r > 0) else None
                m_in = ((1.0 - alpha) * m + alpha * x) if alpha is not None else m
                h_in = inner.loop_norm(m_in) + inner.loop_pos[r]
                if not inner.residual_fp32:
                    h_in = h_in.to(m.dtype)
                if x_read is not None:
                    h_in = h_in + x_read
                out = h_in
                for i, blk in enumerate(inner.blocks):
                    norm_o = blk.norm1(out.float() if blk.residual_fp32 else out)
                    if r == 0:
                        a = _sdpa_static(blk.attn, norm_o, self.in_shared_k[i], self.in_shared_v[i], self.chunk_pos, allow_shared, self.chunk_pos, self.in_rope_cos[i], self.in_rope_sin[i])
                    elif self.sharing:
                        pbuf = self.in_own_pos[r][i]
                        pbuf.index_copy_(0, own_slot, self.chunk_pos)
                        mask_cat = torch.cat([allow_shared, (pbuf >= 0) & (pbuf <= self.chunk_pos) & ((self.chunk_pos - pbuf) <= self.local_w)], dim=0)
                        a = _sdpa_static(blk.attn, norm_o, self.in_own_k[r][i], self.in_own_v[r][i], self.chunk_pos, mask_cat, own_slot, self.in_rope_cos[i], self.in_rope_sin[i], shared_k=self.in_shared_k[i], shared_v=self.in_shared_v[i], own_pos_buf=pbuf)
                    else:
                        a = _sdpa_static(blk.attn, norm_o, self.in_own_k[r][i], self.in_own_v[r][i], self.chunk_pos, allow_shared, self.chunk_pos, self.in_rope_cos[i], self.in_rope_sin[i])
                    out = _rms_block_ffn_tail(blk, out, a, pass_idx=r)
                m = _inner_step_delta(inner, h_in, out, m, r)
            o_fp32 = inner._exit_proj(m)[0, 0].float()
            self.smooth0_buf.copy_(self.p0_buf * o_fp32 + (1.0 - self.p0_buf) * self.smooth0_buf)
            self.chunk_pos.add_(1)

    @torch.no_grad()
    def _dec_step(self) -> None:
        s0 = self.s0
        with _amp_ctx(self.dev):
            d = self.smooth0_buf.view(1, 1, -1)
            r0 = s0.residual_of(self.h_buf)
            y = d if r0 is None else d + r0
            if not s0.residual_fp32:
                y = y.to(self.act_dtype)
            for blk, c in zip(s0.dec, self.s0_dec_caches):
                y = self._run_stage_blk(blk, y, c)
            self.logits_out.copy_(self.model.head(s0.dec_norm(y)[..., : s0.d_parent])[0, 0].float())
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
        assert self.dev.type == "cuda"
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
        self.reset()
        self.tok_in.fill_(65)
        self.g_enc, self.g_inner, self.g_dec = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        for g, fn in ((self.g_enc, self._enc_fn), (self.g_inner, self._inner_fn), (self.g_dec, self._dec_fn)):
            with torch.cuda.graph(g):
                fn()
        torch.cuda.synchronize(self.dev)

    @torch.no_grad()
    def reset(self) -> None:
        for buf in (self.byte_pos, self.chunk_pos, self.prev_h0, self.h_buf, self.smooth0_buf, self.logits_out):
            buf.zero_()
        self.p0_buf.fill_(1.0)
        self.b0_buf.fill_(1.0)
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
                    lst["recurrent_state"], lst["conv_state"] = c["rec_buf"], c["conv_bufs"]
        for i in range(self.L):
            self.in_shared_k[i].zero_()
            self.in_shared_v[i].zero_()
            for r in range(1, self.R):
                self.in_own_k[r][i].zero_()
                self.in_own_v[r][i].zero_()
                self.in_own_pos[r][i].fill_(-1_000_000)
        self.n_chunk0, self.last_was_boundary = 0, False

    @torch.no_grad()
    def load_from_eager_state(self, est: DecodeState) -> None:
        self.reset()
        self.byte_pos.fill_(int(est.n_byte))
        self.chunk_pos.fill_(int(est.n_chunk0))
        self.n_chunk0 = int(est.n_chunk0)
        if est.prev_h0 is not None:
            self.prev_h0.copy_(est.prev_h0.view(1, 1, -1).to(self.prev_h0.dtype))
        if est.smooth0 is not None:
            self.smooth0_buf.copy_(est.smooth0.float())
        if self.byte_tail is not None and est.byte_tail is not None:
            bt = est.byte_tail.to(self.dev)
            self.byte_tail[:, -bt.shape[1]:].copy_(bt)
        if self.engram_conv_state is not None and "conv_state" in est.engram_cache:
            self.engram_conv_state.copy_(est.engram_cache["conv_state"].to(self.engram_conv_state.dtype))
            self.engram_cache["conv_state"] = self.engram_conv_state
        for prefix, caches in (("s0.enc", self.s0_enc_caches), ("s0.dec", self.s0_dec_caches)):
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
                    c_lst["recurrent_state"], c_lst["conv_state"] = c["rec_buf"], c["conv_bufs"]
                elif ec["k"] is not None:
                    ck, cv, cpos = ec["k"], ec["v"], ec["pos"].to(self.dev)
                    if self.s0_win > 0:
                        slots = cpos % self.s0_buf_len
                        c["k"].index_copy_(2, slots, ck.to(c["k"].dtype))
                        c["v"].index_copy_(2, slots, cv.to(c["v"].dtype))
                        c["pos"].index_copy_(0, slots, cpos)
                    else:
                        c["k"][:, :, : ck.shape[2]].copy_(ck.to(c["k"].dtype))
                        c["v"][:, :, : ck.shape[2]].copy_(cv.to(c["v"].dtype))
        for i in range(self.L):
            ec0 = est.c[f"in.b{i}"]
            if ec0["k"] is not None:
                ml = ec0["k"].shape[2]
                self.in_shared_k[i][:, :, :ml].copy_(ec0["k"].to(self.in_shared_k[i].dtype))
                self.in_shared_v[i][:, :, :ml].copy_(ec0["v"].to(self.in_shared_v[i].dtype))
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
                        self.in_own_k[r][i][:, :, : ck.shape[2]].copy_(ck.to(self.in_own_k[r][i].dtype))
                        self.in_own_v[r][i][:, :, : ck.shape[2]].copy_(cv.to(self.in_own_v[r][i].dtype))

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        est = DecodeState()
        with _amp_ctx(self.dev):
            logits = prefill(self.model, prompt_ids, est)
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
    def generate_bytes(self, prompt_ids: torch.Tensor, n_bytes: int, temperature: float = 0.0, top_p: float = 1.0, seed: int = 1337) -> bytes:
        logits = self.prefill(prompt_ids)
        g = torch.Generator(device=self.dev).manual_seed(seed) if temperature > 0.0 else None
        out = bytearray()
        for _ in range(n_bytes):
            nxt = _sample_from_logits(logits, g, temperature, top_p, 0, 0.0)
            out.append(nxt)
            logits = self.decode_step(nxt)
        return bytes(out)


if __name__ == "__main__":
    from hnet_v5 import HNetV5Config, HNetV5ByteLM
    torch.manual_seed(0)
    out2 = exactness_test(HNetV5ByteLM(HNetV5Config.small()), n_bytes=128, device="cpu")
    print("2-stage incremental exactness (cpu):", out2)
    assert out2["max_abs_diff"] < 1e-4, out2
    cfg1 = HNetV5Config(
        n_stages=1, d_outer=64, d_inner=96, outer_layers=2, inner_layers=2, decoder_layers=2,
        inner_loops=3, window=16, block_size=256, inner_write_norm=True, loop_kv_sharing=True,
        loop_local_window=8, residual_fp32=False, engram_mode="stage0", engram_vocab_size=512,
        engram_head_dim=16, engram_heads_per_ngram=2, engram_orders=(2, 3, 4, 6), engram_conv_kernel=4,
    )
    for d in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        tol = 1e-4 if d == "cpu" else 2e-2
        out1 = exactness_test(HNetV5ByteLM(cfg1), n_bytes=128, seed=1, device=d)
        assert out1["max_abs_diff"] < tol and out1["boundary_agreement"] == 1.0, (d, out1)
        out1_pf = prefill_exactness_test(HNetV5ByteLM(cfg1), prefill_len=64, decode_len=64, seed=2, device=d)
        assert out1_pf["max_abs_diff"] < tol and out1_pf["boundary_agreement"] == 1.0, (d, out1_pf)
        print(f"1-stage exactness ({d}): step={out1['max_abs_diff']:.2e}, prefill={out1_pf['max_abs_diff']:.2e} PASS")
    print("ALL INCREMENTAL EXACTNESS TESTS PASS")
