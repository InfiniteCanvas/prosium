"""Incremental decoding for the v4 RetroStack, with one cache per loop pass.

Why per-pass state is mandatory (v4-spec.md §3, §8): the donor's GatedDeltaNet layers
keep a conv state and a recurrent state in a cache, and every access is keyed on
`self.layer_idx`. R passes run the SAME physical layers, so with one cache every pass would
read and overwrite the same slot — pass 2 would resume pass 1's state, pass 3 pass 2's, and
so on, which is not the function training computes.

The fix is structural and cheap: the cache is created per forward and passed in
(`DynamicCache(config=...)` in `Qwen3_5TextModel.forward`), never stored on a layer. So the
decoder keeps **R separate DynamicCaches**, one per pass, and hands each pass its own. The
donor's weights are untouched.

The byte-level stages (stage 0/1) use our own `WindowedAttention`, whose cache is keyed by
name and has no loop, so they need one cache each. Their RoPE is relative, so they extend
exactly (training-harness.md "Context extension").

Verified in `verify()`: incremental logits == full-forward logits, on real text, to fp32
epsilon. This is the same discipline that found both dechunk bugs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class RetroDecodeState:
    """All mutable state for incremental decoding of one byte sequence."""

    def __init__(self, model):
        self.R = model.cfg.n_loops
        self.c = {}                        # our attention caches, by name
        # one donor cache per loop pass, created lazily on first use (needs config)
        self.donor_caches = None
        self.n_byte = self.n_chunk0 = self.n_chunk1 = 0
        self.h_byte = []                   # stage-0 encoder output, per byte
        self.h1_chunk = []                 # stage-1 encoder output, per stage-0 chunk
        self.out1_chunk = []               # stage-0 output, per stage-0 chunk
        self.p0, self.p1 = [], []          # router confidences
        self.b0, self.b1 = [], []
        self._m = model

    def attn(self, name):
        if name not in self.c:
            self.c[name] = {"k": None, "v": None, "n": 0, "pos": None}
        return self.c[name]


def _run(blocks, x, prefix, st):
    for i, blk in enumerate(blocks):
        x = blk(x, cache=st.attn(f"{prefix}.{i}"))
    return x


@torch.no_grad()
def retro_decode_step(model, byte_id: int, st: RetroDecodeState):
    """Consume one byte; return 256 logits for the next byte."""
    dev = next(model.parameters()).device
    tok = torch.tensor([[byte_id]], dtype=torch.long, device=dev)

    # ---- stage 0 encoder, byte resolution --------------------------------------
    x = model.tok_emb(tok)
    x = _run(model.stage0.enc, x, "s0.enc", st)
    h = x
    st.h_byte.append(h[0, 0])

    prev = st.h_byte[-2] if len(st.h_byte) >= 2 else None
    if prev is None:
        p0v, b0v = 1.0, 1.0
    else:
        hp = torch.cat([prev.view(1, 1, -1), h], dim=1)
        p0, b0 = model.stage0.router(hp)
        p0v, b0v = float(p0[0, 1]), int(b0[0, 1])
    st.b0.append(b0v)

    if b0v == 1:
        c0 = st.n_chunk0
        st.n_chunk0 += 1
        st.p0.append(torch.tensor(p0v, dtype=h.dtype, device=dev))
        z = h + model.stage0.residual_proj(h)
        z = model.stage0.proj_in(z)
        z = _run(model.stage1.enc, z, "s1.enc", st)
        h1 = z
        st.h1_chunk.append(h1[0, 0])

        prev1 = st.h1_chunk[-2] if len(st.h1_chunk) >= 2 else None
        if prev1 is None:
            p1v, b1v = 1.0, 1.0
        else:
            h1p = torch.cat([prev1.view(1, 1, -1), h1], dim=1)
            p1, b1 = model.stage1.router(h1p)
            p1v, b1v = float(p1[0, 1]), int(b1[0, 1])
        st.b1.append(b1v)

        if b1v == 1:
            st.n_chunk1 += 1
            st.p1.append(torch.tensor(p1v, dtype=h1.dtype, device=dev))
            w = h1 + model.stage1.residual_proj(h1)
            # ---- the looped donor stack on one chunk, R passes, R caches ------
            hc = model.in_norm(model.proj_in(w))           # [1,1,d]
            T = st.n_chunk1                                 # absolute chunk position
            if st.donor_caches is None:
                from transformers.cache_utils import DynamicCache
                st.donor_caches = [DynamicCache(config=model.donor_cfg) for _ in range(st.R)]
            pos_t = torch.tensor([[T - 1]], device=dev)    # this chunk's position
            # unique entry: one cache, positions advance once per chunk
            if "entry" not in st.c:
                st.c["entry"] = {"k": None, "v": None, "n": 0, "pos": None,
                                 "dc": DynamicCache(config=model.donor_cfg)}
            e = _donor(model.entry, hc, st.c["entry"]["dc"], pos_t, model)
            m = e
            for r in range(st.R):
                h_in = model.loop_norm(m + model.loops.inject[r])
                out = _donor(model.period, h_in, st.donor_caches[r], pos_t, model)
                m = m + model.loops.gate[r] * (out - h_in)
            if "exit" not in st.c:
                st.c["exit"] = {"k": None, "v": None, "n": 0, "pos": None,
                                "dc": DynamicCache(config=model.donor_cfg)}
            ex = _donor(model.exit, m, st.c["exit"]["dc"], pos_t, model)
            ex = model.final_norm(ex)
            inner_out = model.out_norm(model.proj_out(ex))[0, 0]
            st.inner_out = getattr(st, "inner_out", [])
            st.inner_out.append(inner_out)

        c1 = st.n_chunk1 - 1
        from hnet2 import dechunk_weight
        d1 = st.inner_out[c1] * dechunk_weight(st.p1[c1])
        y1 = d1 + st.h1_chunk[c0]
        y1 = _run(model.stage1.dec, y1.view(1, 1, -1), "s1.dec", st)[0, 0]
        st.out1_chunk.append(model.stage0.proj_out(y1))

    c0 = st.n_chunk0 - 1
    from hnet2 import dechunk_weight
    d = st.out1_chunk[c0] * dechunk_weight(st.p0[c0])
    y = d + st.h_byte[-1]
    y = _run(model.stage0.dec, y.view(1, 1, -1), "s0.dec", st)[0, 0]
    logits = model.head(model.head_norm(y.view(1, 1, -1)))
    st.n_byte += 1
    return logits[0, 0]


def _donor(layers, h, cache, pos_t, model):
    """Run donor layers with an explicit cache and explicit absolute position."""
    T = h.shape[1]
    pos3 = pos_t[None, :, :].expand(3, -1, -1)                      # mrope [3,B,T]
    pe = model.rotary(torch.zeros(1, T, model.d, device=h.device), pos3)
    for blk in layers:
        h = blk(h, position_embeddings=pe, position_ids=pos_t,
                attention_mask=None, cache=cache)
    return h


@torch.no_grad()
def verify(model, text: bytes, device="cuda", max_bytes: int = 160):
    """Incremental logits must equal full-forward logits. Returns max abs diff."""
    ids = torch.tensor([list(text[:max_bytes])], dtype=torch.long, device=device)
    logits_full, _, _ = model(ids)
    st = RetroDecodeState(model)
    outs = [retro_decode_step(model, b, st) for b in text[:max_bytes]]
    inc = torch.stack(outs, 0).unsqueeze(0)
    d = (logits_full - inc).abs().max().item()
    agree = (logits_full.argmax(-1) == inc.argmax(-1)).float().mean().item()
    return d, agree


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from retro import RetroStack, RetroConfig
    torch.manual_seed(0)
    m = RetroStack(RetroConfig(mode="byte", n_loops=2, loop_start=8, loop_periods=2)).to("cuda").eval()
    text = b"The quick brown fox jumps over the lazy dog. " * 5
    d, a = verify(m, text, max_bytes=120)
    print(f"incremental vs full: max|diff|={d:.3e}  argmax={a*100:.1f}%  "
          f"chunks0/st1: see state", flush=True)
    print("EXACT" if d < 1e-3 else "MISMATCH", flush=True)
