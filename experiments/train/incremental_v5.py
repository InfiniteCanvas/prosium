"""Incremental (KV- & recurrent-state-cached) decoding for HNetV5ByteLM.

Supports both:
  * 2-stage attention-only models (`n_stages=2`), and
  * 1-stage hybrid models (`n_stages=1`), including Stage-0 `GatedDeltaNet` / `GLA`
    recurrent states, Stage-0 `ByteEngram` rolling hash/conv state, `--inner-write-norm`,
    and `--loop-kv-sharing`.

Also provides vectorized `prefill(model, prompt_ids, state)` for fast prompt ingestion
alongside byte-by-byte `decode_step(model, byte_id, state)`. Exactness against a full
forward pass is verified by `exactness_test()` and `prefill_exactness_test()`.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from engram import gather_chunk_hash_ids
from hnet_v5 import chunk_fast, chunk_start_probs, smooth_chunks, ste_weight


class DecodeState:
    """Streaming decode state (KV caches, FLA recurrent caches, Engram & dechunk state)."""

    def __init__(self):
        self.c: dict[str, dict] = {}
        self.n_byte = 0
        self.n_chunk0 = 0
        self.n_chunk1 = 0
        self.h_bytes: list[torch.Tensor] = []      # 2-stage stage-0 encoder history
        self.h1_chunks: list[torch.Tensor] = []    # 2-stage stage-1 encoder history
        self.inner_out: list[torch.Tensor] = []
        self.out1_chunks: list[torch.Tensor] = []
        self.p0: list[torch.Tensor] = []
        self.p1: list[torch.Tensor] = []
        self.p0_bytes: list[torch.Tensor] = []
        self.p1_decisions: list[torch.Tensor] = []
        self.b0: list[int] = []
        self.b1: list[int] = []
        self.inner_shared: list | None = None      # pass-0 K/V reused by later loop passes
        self.smooth0 = None                        # fp32 EMA state for stage-0 dechunk
        self.smooth1 = None                        # fp32 EMA state for stage-1 dechunk
        self.smooth0_chunks: list = []
        self.smooth1_chunks: list = []
        self.n_bytes_seen = 0
        # 1-stage / v16 rolling streaming state
        self.prev_h0: torch.Tensor | None = None
        self.byte_tail: torch.Tensor | None = None
        self.engram_cache: dict = {}

    def attn(self, name: str) -> dict:
        if name not in self.c:
            self.c[name] = {"k": None, "v": None, "n": 0, "pos": None}
        return self.c[name]


def _amp_ctx(dev: torch.device):
    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _cast_autocast_dtype(x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return x.to(torch.get_autocast_dtype("cuda"))
    return x


def _run_blocks(blocks, x, prefix: str, state: DecodeState):
    for i, blk in enumerate(blocks):
        x = blk(x, cache=state.attn(f"{prefix}.{i}"))
    return x


def _router_two_position(router, prev_h, h):
    """Route the current position given the previous one."""
    hp = torch.cat([prev_h.view(1, 1, -1), h], dim=1)
    p, b = router(hp)
    return float(p[0, 1].item()), int(b[0, 1].item()), p[0, 1]


def _ste_weight(p: torch.Tensor) -> torch.Tensor:
    return p + (1.0 - p).detach()


def _run_inner_cached(inner, z: torch.Tensor, state: DecodeState) -> torch.Tensor:
    """Run InnerLoopedNet over `[1, M, d_parent]` (`M >= 1`) updating inner KV caches."""
    if inner.use_proj:
        x = inner.in_norm(inner.proj_in(z))
        if not inner.residual_fp32:
            x = x.to(z.dtype)
    else:
        x = inner.pad(z)
    for blk in inner.pre_blocks:
        x = blk(x, cache=state.attn(f"in.pre.{id(blk)}"))
    if inner.latent_init == "zero":
        m = torch.zeros_like(x)
    else:
        m = F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x
    x_read = inner.input_proj(x) if inner.input_proj is not None else None
    sharing = inner.kv_sharing and any(inner.is_attn)
    local_w = inner.local_window
    n_passes = inner._passes_override or inner.gate.shape[0]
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
        for i, blk in enumerate(inner.blocks):
            is_attn = inner.is_attn[i]
            if r == 0:
                out = blk(out, cache=state.attn(f"in.b{i}"), pass_idx=r)
            elif sharing and is_attn:
                c = state.attn(f"in.r{r}.b{i}")
                c["max_len"] = local_w + 1
                out = blk(
                    out,
                    cache=c,
                    shared=state.inner_shared[i],
                    window_override=local_w,
                    pass_idx=r,
                )
            else:
                out = blk(out, cache=state.attn(f"in.r{r}.b{i}"), pass_idx=r)
        if r == 0 and sharing:
            state.inner_shared = [
                (
                    state.c[f"in.b{i}"]["k"],
                    state.c[f"in.b{i}"]["v"],
                    state.c[f"in.b{i}"]["pos"],
                )
                if inner.is_attn[i]
                else None
                for i in range(len(inner.blocks))
            ]
        delta = out - h_in
        if inner.orthogonal_write:
            hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
        if inner.write_norm:
            delta = F.rms_norm(delta, (delta.shape[-1],))
        if not inner.residual_fp32:
            delta = delta.to(m.dtype)
        m = m + inner.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
    return inner._exit_proj(m)


@torch.no_grad()
def prefill(model, prompt_ids: torch.Tensor, state: DecodeState) -> torch.Tensor:
    """Vectorized cached prefill over `prompt_ids` (`[1, T]`, `T >= 1`).

    Returns logits for the next byte after the prompt (`[256]`).
    """
    assert prompt_ids.ndim == 2 and prompt_ids.shape[0] == 1 and prompt_ids.shape[1] >= 1
    if model.cfg.n_stages != 1:
        logits = None
        for b in prompt_ids[0].tolist():
            logits = decode_step(model, int(b), state)
        return logits

    s0 = model.stage0
    inner = s0.child
    T = int(prompt_ids.shape[1])

    x = model.tok_emb(prompt_ids)
    if s0.residual_fp32:
        h = s0.pad(x.float())
    else:
        h = _cast_autocast_dtype(s0.pad(x))

    byte_hashes = None
    if s0.engram is not None:
        byte_hashes = s0.engram.hash_bytes(prompt_ids)
        need = max(0, s0.engram.max_order - 1)
        if need > 0:
            state.byte_tail = prompt_ids[:, -need:].detach()

    for i_blk, blk in enumerate(s0.enc):
        h = blk(h, cache=state.attn(f"s0.enc.{i_blk}"))
        if (
            i_blk == 0
            and s0.engram is not None
            and s0.engram_mode == "stage0"
            and byte_hashes is not None
        ):
            h = h + s0.engram(h, byte_hashes, cache=state.engram_cache)

    if s0.enc_center is not None:
        h = h - s0.enc_center.to(h.dtype)
    h = s0.enc_norm(h)
    state.prev_h0 = h[0, -1].detach().clone()

    p, b = s0.router(h)
    state.b0.extend(b[0].long().tolist())
    state.n_byte += T

    residual = s0.residual_of(h)
    h_chunk = h if s0.residual_fp32 else _cast_autocast_dtype(h)
    z, idx, M = chunk_fast(h_chunk, b, bucket=1)
    if s0.engram is not None and s0.engram_mode == "inner" and byte_hashes is not None:
        chunk_hashes = gather_chunk_hash_ids(byte_hashes, b, bucket=1, tmax=z.shape[1])
        z = z + s0.engram(z, chunk_hashes, cache=state.engram_cache)
    state.n_chunk0 += int(M)

    out = _run_inner_cached(inner, z, state)
    p64 = p.float()
    p_starts = chunk_start_probs(p64, b, out.shape[1])
    zbar = smooth_chunks(out.float(), p_starts)
    state.smooth0 = zbar[0, int(M) - 1].detach().clone()
    gathered = zbar.gather(1, idx.unsqueeze(-1).expand(-1, -1, zbar.shape[-1]))
    c = torch.where(b > 0.5, p64, 1.0 - p64)
    d = ste_weight(c).unsqueeze(-1) * gathered

    y = d if residual is None else d + residual
    if not s0.residual_fp32:
        y = _cast_autocast_dtype(y)
    y = _run_blocks(s0.dec, y, "s0.dec", state)
    y = s0.dec_norm(y)[..., : s0.d_parent]
    return model.head(y)[0, -1]


@torch.no_grad()
def decode_step(model, byte_id: int, state: DecodeState) -> torch.Tensor:
    """Consume one byte; return the logits for the next byte (shape [256])."""
    dev = next(model.parameters()).device
    tok = torch.tensor([[int(byte_id)]], dtype=torch.long, device=dev)
    s0 = model.stage0

    if model.cfg.n_stages == 1:
        inner = s0.child
        x = model.tok_emb(tok)
        if s0.residual_fp32:
            h = s0.pad(x.float())
        else:
            h = _cast_autocast_dtype(s0.pad(x))

        byte_hashes = None
        if s0.engram is not None:
            need = max(0, s0.engram.max_order - 1)
            if state.byte_tail is not None and need > 0:
                seq_ids = torch.cat([state.byte_tail.to(dev), tok], dim=1)
            else:
                seq_ids = tok
            byte_hashes = s0.engram.hash_bytes(seq_ids)[:, -1:, :]
            if need > 0:
                state.byte_tail = seq_ids[:, -need:].detach()

        for i_blk, blk in enumerate(s0.enc):
            h = blk(h, cache=state.attn(f"s0.enc.{i_blk}"))
            if (
                i_blk == 0
                and s0.engram is not None
                and s0.engram_mode == "stage0"
                and byte_hashes is not None
            ):
                h = h + s0.engram(h, byte_hashes, cache=state.engram_cache)

        if s0.enc_center is not None:
            h = h - s0.enc_center.to(h.dtype)
        h = s0.enc_norm(h)

        if state.prev_h0 is None:
            p0v, b0v, p0t = 1.0, 1, torch.tensor(1.0, dtype=h.dtype, device=dev)
        else:
            p0v, b0v, p0t = _router_two_position(s0.router, state.prev_h0.to(dev), h)
        state.prev_h0 = h[0, 0].detach().clone()
        state.b0.append(b0v)

        if b0v == 1:
            state.n_chunk0 += 1
            z = h if s0.residual_fp32 else _cast_autocast_dtype(h)
            if s0.engram is not None and s0.engram_mode == "inner" and byte_hashes is not None:
                z = z + s0.engram(z, byte_hashes, cache=state.engram_cache)
            out = _run_inner_cached(inner, z, state)
            o_fp32 = out[0, 0].float()
            p0_fp32 = p0t.float()
            if state.smooth0 is None:
                state.smooth0 = torch.zeros_like(o_fp32)
            state.smooth0 = (p0_fp32 * o_fp32 + (1.0 - p0_fp32) * state.smooth0).detach()

        p0_fp32 = p0t.float()
        c0_conf = p0_fp32 if b0v == 1 else (1.0 - p0_fp32)
        d = _ste_weight(c0_conf) * state.smooth0
        residual0 = s0.residual_of(h)
        y = d.view(1, 1, -1) if residual0 is None else d.view(1, 1, -1) + residual0
        if not s0.residual_fp32:
            y = _cast_autocast_dtype(y)
        y = _run_blocks(s0.dec, y, "s0.dec", state)
        y = s0.dec_norm(y)[..., : s0.d_parent]
        logits = model.head(y)[0, 0]
        state.n_byte += 1
        return logits

    # ---- 2-stage path ------------------------------------------------------
    s1 = s0.child
    inner = s1.child

    x = model.tok_emb(tok)
    x = _run_blocks(s0.enc, x, "s0.enc", state)
    h = s0.enc_norm(x)
    state.h_bytes.append(h[0, 0].clone())

    if len(state.h_bytes) == 1:
        p0v, b0v, p0t = 1.0, 1, torch.tensor(1.0, dtype=h.dtype, device=dev)
    else:
        prev = state.h_bytes[-2].to(dev)
        p0v, b0v, p0t = _router_two_position(s0.router, prev, h)
    state.p0_bytes.append(torch.tensor(p0v, dtype=h.dtype, device=dev))
    state.b0.append(b0v)

    if b0v == 1:
        c0 = state.n_chunk0
        state.n_chunk0 += 1
        state.p0.append(p0t.detach().clone())

        z = s1.pad(h)
        z = _run_blocks(s1.enc, z, "s1.enc", state)
        h1 = s1.enc_norm(z)
        state.h1_chunks.append(h1[0, 0].clone())

        if len(state.h1_chunks) == 1:
            p1v, b1v, p1t = 1.0, 1, torch.tensor(1.0, dtype=h1.dtype, device=dev)
        else:
            prev1 = state.h1_chunks[-2].to(dev)
            p1v, b1v, p1t = _router_two_position(s1.router, prev1, h1)
        state.p1_decisions.append(torch.tensor(p1v, dtype=h1.dtype, device=dev))
        state.b1.append(b1v)

        if b1v == 1:
            c1 = state.n_chunk1
            state.n_chunk1 += 1
            state.p1.append(p1t.detach().clone())

            o = _run_inner_cached(inner, h1, state)
            state.inner_out.append(o[0, 0].clone())
            if state.smooth1 is None:
                state.smooth1 = torch.zeros_like(o[0, 0])
            p1t_vec = state.p1[c1].to(o.dtype)
            state.smooth1 = p1t_vec * o[0, 0] + (1.0 - p1t_vec) * state.smooth1
            state.smooth1_chunks.append(state.smooth1.clone())

        c1 = state.n_chunk1 - 1
        p1_conf = state.p1_decisions[c0]
        c1_confidence = p1_conf if state.b1[c0] == 1 else (1.0 - p1_conf)
        d1 = _ste_weight(c1_confidence) * state.smooth1_chunks[c1]
        residual1 = s1.residual_of(state.h1_chunks[c0].view(1, 1, -1))
        y1 = d1.float().view(1, 1, -1) if residual1 is None else (d1.float().view(1, 1, -1) + residual1)
        y1 = _run_blocks(s1.dec, y1, "s1.dec", state)
        y1 = s1.dec_norm(y1)[..., : s1.d_parent]
        if state.smooth0 is None:
            state.smooth0 = torch.zeros_like(y1[0, 0])
        p0t_vec = state.p0[c0].to(y1.dtype)
        state.smooth0 = p0t_vec * y1[0, 0] + (1.0 - p0t_vec) * state.smooth0
        state.smooth0_chunks.append(state.smooth0.clone())

    c0 = state.n_chunk0 - 1
    p0_conf = state.p0_bytes[-1]
    c0_confidence = p0_conf if b0v == 1 else (1.0 - p0_conf)
    d = _ste_weight(c0_confidence) * state.smooth0_chunks[c0]
    residual0 = s0.residual_of(state.h_bytes[-1].view(1, 1, -1))
    y = d.float().view(1, 1, -1) if residual0 is None else (d.float().view(1, 1, -1) + residual0)
    y = _run_blocks(s0.dec, y, "s0.dec", state)
    y = s0.dec_norm(y)
    logits = model.head(y)[0, 0]
    state.n_byte += 1
    return logits


@torch.no_grad()
def generate_bytes(
    model,
    prompt: bytes,
    n_bytes: int,
    temperature: float = 0.9,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int = 0,
    use_prefill: bool = True,
) -> bytes:
    """Sample `n_bytes` bytes after `prompt` using the incremental decoder."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    state = DecodeState()
    out = bytearray()
    try:
        with _amp_ctx(dev):
            if len(prompt) == 0:
                prompt = b"\n"
            if use_prefill:
                p_ids = torch.tensor([list(prompt)], dtype=torch.long, device=dev)
                logits = prefill(model, p_ids, state)
            else:
                logits = None
                for b in prompt:
                    logits = decode_step(model, b, state)
            g = torch.Generator(device=dev).manual_seed(seed) if temperature > 0.0 else None
            for _ in range(n_bytes):
                lg = logits.float()
                if temperature <= 0.0:
                    nxt = int(lg.argmax().item())
                else:
                    pr = torch.softmax(lg / max(temperature, 1e-6), dim=-1)
                    if min_p > 0.0:
                        thresh = min_p * pr.max()
                        keep_mp = pr >= thresh
                        keep_mp[int(pr.argmax().item())] = True
                        pr = pr * keep_mp
                        pr = pr / pr.sum(dim=-1, keepdim=True)
                    if top_k and 0 < top_k < pr.numel():
                        v, idx = torch.topk(pr, top_k)
                        pr_k = torch.zeros_like(pr)
                        pr_k[idx] = v
                        pr = pr_k / pr_k.sum(dim=-1, keepdim=True)
                    if 0.0 < top_p < 1.0:
                        sp, si = torch.sort(pr, descending=True, dim=-1)
                        cs = torch.cumsum(sp, dim=-1)
                        keep = (cs - sp) < top_p
                        keep[0] = True
                        pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
                        pr = pr / pr.sum(dim=-1, keepdim=True)
                    nxt = int(torch.multinomial(pr, 1, generator=g).item())
                out.append(nxt)
                logits = decode_step(model, nxt, state)
    finally:
        model.train(was_training)
    return bytes(out)


@torch.no_grad()
def exactness_test(model, n_bytes: int = 128, seed: int = 0, device: str | None = None,
                   randomize: bool = True):
    """Step-by-step incremental logits vs full forward."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    model = model.to(dev)
    torch.manual_seed(seed)
    if randomize:
        for _, p in model.named_parameters():
            if p.dim() >= 1:
                p.add_(torch.randn_like(p) * 0.02)
    model.eval()
    ids = torch.randint(0, 256, (1, n_bytes), device=dev)
    with _amp_ctx(dev):
        full_logits, _, ios = model(ids, return_router_ios=True)
        state = DecodeState()
        inc = [decode_step(model, int(ids[0, t].item()), state) for t in range(n_bytes)]
    inc = torch.stack(inc)
    target = full_logits[0, :-1].float()
    inc_f = inc[:-1].float()
    diff = (inc_f - target).abs().max().item()
    mean_diff = (inc_f - target).abs().mean().item()
    agree = float((inc_f.argmax(-1) == target.argmax(-1)).float().mean().item())
    b_full = ios[0][1][0].long().tolist()
    b_agree = sum(int(a == b) for a, b in zip(b_full, state.b0)) / max(len(b_full), 1)
    return {
        "max_abs_diff": diff,
        "mean_abs_diff": mean_diff,
        "argmax_agreement": agree,
        "boundary_agreement": b_agree,
        "n_bytes": n_bytes,
        "device": str(dev),
    }


@torch.no_grad()
def prefill_exactness_test(
    model, prefill_len: int = 64, decode_len: int = 64, seed: int = 0,
    device: str | None = None, randomize: bool = True,
):
    """Vectorized `prefill(P)` + `decode_step(D)` logits vs full forward."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    model = model.to(dev)
    torch.manual_seed(seed)
    if randomize:
        for _, p in model.named_parameters():
            if p.dim() >= 1:
                p.add_(torch.randn_like(p) * 0.02)
    model.eval()
    T = prefill_len + decode_len
    ids = torch.randint(0, 256, (1, T), device=dev)
    with _amp_ctx(dev):
        full_logits, _, ios = model(ids, return_router_ios=True)
        state = DecodeState()
        lg_p = prefill(model, ids[:, :prefill_len], state)
        inc = [lg_p]
        for t in range(prefill_len, T):
            inc.append(decode_step(model, int(ids[0, t].item()), state))
    inc = torch.stack(inc)                     # [decode_len + 1, 256]
    target = full_logits[0, prefill_len - 1 : -1].float()
    inc_f = inc[:-1].float()
    diff = (inc_f - target).abs().max().item()
    mean_diff = (inc_f - target).abs().mean().item()
    agree = float((inc_f.argmax(-1) == target.argmax(-1)).float().mean().item())
    b_full = ios[0][1][0].long().tolist()
    b_agree = sum(int(a == b) for a, b in zip(b_full, state.b0)) / max(len(b_full), 1)
    return {
        "max_abs_diff": diff,
        "mean_abs_diff": mean_diff,
        "argmax_agreement": agree,
        "boundary_agreement": b_agree,
        "prefill_len": prefill_len,
        "decode_len": decode_len,
        "device": str(dev),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from hnet_v5 import HNetV5Config, HNetV5ByteLM

    torch.manual_seed(0)
    m2 = HNetV5ByteLM(HNetV5Config.small())
    out2 = exactness_test(m2, n_bytes=128)
    print("2-stage incremental exactness:", out2)
    assert out2["max_abs_diff"] < 1e-4, out2

    cfg1 = HNetV5Config(
        n_stages=1, d_outer=64, d_inner=96,
        outer_layers=2, inner_layers=2, decoder_layers=2,
        inner_loops=3, window=16, block_size=256,
        inner_write_norm=True, loop_kv_sharing=True, loop_local_window=8,
        residual_fp32=False, engram_mode="stage0", engram_vocab_size=512,
        engram_head_dim=16, engram_heads_per_ngram=2, engram_orders=(2, 3, 4, 6),
        engram_conv_kernel=4,
    )
    torch.manual_seed(1)
    m1 = HNetV5ByteLM(cfg1)
    out1_step = exactness_test(m1, n_bytes=128, seed=1)
    print("1-stage step exactness:", out1_step)
    assert out1_step["max_abs_diff"] < 1e-4, out1_step

    torch.manual_seed(2)
    m1b = HNetV5ByteLM(cfg1)
    out1_pf = prefill_exactness_test(m1b, prefill_len=64, decode_len=64, seed=2)
    print("1-stage prefill+decode exactness:", out1_pf)
    assert out1_pf["max_abs_diff"] < 1e-4, out1_pf
    print("ALL CPU INCREMENTAL EXACTNESS TESTS PASS")
