"""Incremental (KV-cached) decoding for HNetV5ByteLM.

v4 solved this for the donor retrofit (`retro_incremental.py`) and the lesson was
structural: *never store a cache on a layer*; create the caches per decode state and give
**each loop pass its own**. v4 verified 0.0 / 6.2e-06 / 7.6e-06 vs full forward. This module
applies the same design to the from-scratch v5 model:

  * stage-0 encoder/decoder: windowed-attention caches at byte resolution;
  * stage-1 encoder/decoder: windowed-attention caches at stage-0-chunk resolution;
  * inner looped net: **R separate cache sets, one per pass** (`in.r{r}.b{i}`), so pass r
    attends only to its own previous stage-1 tokens' K/V. The inner loop runs only when a
    stage-1 boundary fires (~once per 37 bytes), not per byte;
  * streaming chunker state: the last hidden state per level (the Router is a two-position
    operator), the byte->chunk0 and chunk0->chunk1 bookkeeping, and the current chunk
    vectors that dechunk broadcasts.

No output latency: `chunk()` selects the encoder output at a chunk's *first* byte, and
dechunk depends only on boundaries at or before the current byte, so every decision a byte
needs has already been made (the same argument as v2/v3's incremental.py).

Exactness is tested by `exactness_test()`: incremental logits must match a full forward to
float32 epsilon. Run it before using this for checkpoint samples.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class DecodeState:
    def __init__(self):
        self.c: dict[str, dict] = {}
        self.n_byte = 0
        self.n_chunk0 = 0
        self.n_chunk1 = 0
        self.h_bytes: list[torch.Tensor] = []      # stage-0 encoder output per byte
        self.h1_chunks: list[torch.Tensor] = []    # stage-1 encoder output per stage-0 chunk
        self.inner_out: list[torch.Tensor] = []    # inner output per stage-1 chunk
        self.out1_chunks: list[torch.Tensor] = []  # stage-1 decoder output per stage-0 chunk
        self.p0: list[torch.Tensor] = []           # router-0 p at each stage-0 chunk start
        self.p1: list[torch.Tensor] = []           # router-1 p at each stage-1 chunk start
        self.p0_bytes: list[torch.Tensor] = []     # router-0 p at every byte (confidence)
        self.p1_decisions: list[torch.Tensor] = [] # router-1 p at every stage-0 chunk
        self.b0: list[int] = []                    # boundary decision per byte
        self.b1: list[int] = []                    # boundary decision per stage-0 chunk
        self.inner_shared: list | None = None      # pass-0 K/V reused by later loop passes
        # reference dechunk: smoothing EMA over chunk vectors + confidence-weighted STE
        self.smooth0 = None                        # EMA state for stage-0 dechunk
        self.smooth1 = None                        # EMA state for stage-1 dechunk
        self.smooth0_chunks: list = []
        self.smooth1_chunks: list = []
        self.n_bytes_seen = 0

    def attn(self, name: str) -> dict:
        if name not in self.c:
            self.c[name] = {"k": None, "v": None, "n": 0, "pos": None}
        return self.c[name]


def _run_blocks(blocks, x, prefix: str, state: DecodeState):
    for i, blk in enumerate(blocks):
        x = blk(x, cache=state.attn(f"{prefix}.{i}"))
    return x


def _router_two_position(router, prev_h, h):
    """Route the current position given the previous one.

    Router.forward computes p from cos(h_{t-1}, h_t); calling it with a single position
    hits its T<2 branch and returns p=1 (every byte a boundary). So feed [prev, current]
    and take the second entry. The first byte is a forced boundary by construction.
    """
    hp = torch.cat([prev_h.view(1, 1, -1), h], dim=1)
    p, b = router(hp)
    return float(p[0, 1].item()), int(b[0, 1].item()), p[0, 1]


def _ste_weight(p: torch.Tensor) -> torch.Tensor:
    return p + (1.0 - p).detach()


@torch.no_grad()
def decode_step(model, byte_id: int, state: DecodeState):
    """Consume one byte; return the logits for the next byte (shape [256])."""
    dev = next(model.parameters()).device
    tok = torch.tensor([[int(byte_id)]], dtype=torch.long, device=dev)
    s0 = model.stage0
    s1 = s0.child
    inner = s1.child

    # ---- stage 0 encoder (byte resolution) --------------------------------
    x = model.tok_emb(tok)
    x = _run_blocks(s0.enc, x, "s0.enc", state)
    h = s0.enc_norm(x)                                   # [1,1,d_outer]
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

        # ---- stage 1 encoder (stage-0 chunk resolution) --------------------
        z = s1.pad(h)                                    # 512 -> 768
        z = _run_blocks(s1.enc, z, "s1.enc", state)
        h1 = s1.enc_norm(z)                              # [1,1,d_middle]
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

            # ---- looped inner net: one new stage-1 token, R passes.
            # GLM-5.4 loop cache: pass 0 keeps the full K/V; later passes reuse it as a
            # globally shared stream and cache only their own sliding window (local_w+1).
            sharing = getattr(model.cfg, "loop_kv_sharing", False)
            local_w = getattr(model.cfg, "loop_local_window", 8)
            m = inner.pad(h1)                            # 768 -> 1536
            for r in range(inner.gate.shape[0]):
                h_in = inner.loop_norm(m) + inner.loop_pos[r]
                out = h_in
                for i, blk in enumerate(inner.blocks):
                    if r == 0:
                        out = blk(out, cache=state.attn(f"in.b{i}"))
                    elif sharing:
                        out = blk(out, cache=state.attn(f"in.r{r}.b{i}"),
                                  shared=state.inner_shared[i],
                                  window_override=local_w)
                    else:
                        out = blk(out, cache=state.attn(f"in.r{r}.b{i}"))
                if r == 0 and sharing:
                    state.inner_shared = [
                        (state.c[f"in.b{i}"]["k"], state.c[f"in.b{i}"]["v"],
                         state.c[f"in.b{i}"]["pos"])
                        for i in range(len(inner.blocks))]
                m = m + inner.gate[r].unsqueeze(0).unsqueeze(0) * (out - h_in)
            if sharing:
                for rr in range(1, inner.gate.shape[0]):
                    for i in range(len(inner.blocks)):
                        state.c[f"in.r{rr}.b{i}"]["max_len"] = local_w + 1
            o = inner.out_norm(m)[..., : inner.d_parent]
            state.inner_out.append(o[0, 0].clone())
            if state.smooth1 is None:
                state.smooth1 = torch.zeros_like(o[0, 0])
            p1t_vec = state.p1[c1].to(o.dtype)
            state.smooth1 = p1t_vec * o[0, 0] + (1.0 - p1t_vec) * state.smooth1
            state.smooth1_chunks.append(state.smooth1.clone())

        # ---- stage-1 dechunk + decoder for this stage-0 chunk --------------
        # Reference dechunk: smoothed chunk vector multiplied by STE(c_t), where c_t is the
        # confidence in this stage-0 chunk's own boundary decision (p at a boundary,
        # 1 - p otherwise).
        c1 = state.n_chunk1 - 1
        p1_conf = state.p1_decisions[c0]
        c1_confidence = p1_conf if state.b1[c0] == 1 else (1.0 - p1_conf)
        d1 = _ste_weight(c1_confidence) * state.smooth1_chunks[c1]
        with torch.autocast("cuda", enabled=False) if torch.cuda.is_available() \
                else __import__("contextlib").nullcontext():
            residual1 = s1.residual_proj(state.h1_chunks[c0].float())
        y1 = (d1.float() + residual1).view(1, 1, -1)
        y1 = _run_blocks(s1.dec, y1, "s1.dec", state)
        y1 = s1.dec_norm(y1)[..., : s1.d_parent]
        # stage-0 dechunk smooths this stage-1 decoder output over stage-0 chunks
        if state.smooth0 is None:
            state.smooth0 = torch.zeros_like(y1[0, 0])
        p0t_vec = state.p0[c0].to(y1.dtype)
        state.smooth0 = p0t_vec * y1[0, 0] + (1.0 - p0t_vec) * state.smooth0
        state.smooth0_chunks.append(state.smooth0.clone())

    # ---- stage-0 dechunk + decoder for this byte --------------------------
    c0 = state.n_chunk0 - 1
    p0_conf = state.p0_bytes[-1]
    c0_confidence = p0_conf if b0v == 1 else (1.0 - p0_conf)
    d = _ste_weight(c0_confidence) * state.smooth0_chunks[c0]
    with torch.autocast("cuda", enabled=False) if torch.cuda.is_available() \
            else __import__("contextlib").nullcontext():
        residual0 = s0.residual_proj(state.h_bytes[-1].float())
    y = (d.float() + residual0).view(1, 1, -1)
    y = _run_blocks(s0.dec, y, "s0.dec", state)
    y = s0.dec_norm(y)
    logits = model.head(y)[0, 0]
    state.n_byte += 1
    return logits


@torch.no_grad()
def generate_bytes(model, prompt: bytes, n_bytes: int, temperature: float = 0.9,
                   top_k: int = 0, seed: int = 0):
    """Sample `n_bytes` bytes after `prompt` using the incremental decoder."""
    model.eval()
    state = DecodeState()
    logits = None
    for b in prompt:
        logits = decode_step(model, b, state)
    g = torch.Generator(device=logits.device).manual_seed(seed)
    out = bytearray()
    for _ in range(n_bytes):
        lg = logits.float() / max(temperature, 1e-6)
        if top_k and top_k < lg.numel():
            v, idx = torch.topk(lg, top_k)
            lg = torch.full_like(lg, float("-inf"))
            lg[idx] = v
        pr = torch.softmax(lg, -1)
        nxt = int(torch.multinomial(pr, 1, generator=g).item())
        out.append(nxt)
        logits = decode_step(model, nxt, state)
    return bytes(out)


@torch.no_grad()
def exactness_test(model, n_bytes: int = 128, seed: int = 0, device: str | None = None):
    """Incremental logits vs a full forward. Randomise first so the test is not trivial."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    torch.manual_seed(seed)
    with torch.no_grad():
        # make the comparison non-degenerate regardless of the init contract
        for n, p in model.named_parameters():
            if p.dim() >= 1:
                p.add_(torch.randn_like(p) * 0.02)
    model.eval()
    ids = torch.randint(0, 256, (1, n_bytes), device=device)
    full_logits, _ = model(ids)
    state = DecodeState()
    inc = [decode_step(model, int(ids[0, t].item()), state) for t in range(n_bytes)]
    inc = torch.stack(inc)                     # [T, 256], inc[t] predicts byte t+1
    target = full_logits[0, :-1]               # same predictions
    diff = (inc[:-1] - target).abs().max().item()
    agree = float((inc[:-1].argmax(-1) == target.argmax(-1)).float().mean().item())
    return {"max_abs_diff": diff, "argmax_agreement": agree, "n_bytes": n_bytes,
            "device": device}


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from hnet_v5 import HNetV5Config, HNetV5ByteLM

    torch.manual_seed(0)
    m = HNetV5ByteLM(HNetV5Config.small())
    out = exactness_test(m, n_bytes=128)
    print("incremental exactness:", out)
    assert out["max_abs_diff"] < 1e-4, out
    print("incremental PASS")
    # generation smoke (only a few bytes, random model)
    gen = generate_bytes(m.cpu(), b"The ", 8, seed=0)
    print("generated bytes:", gen)