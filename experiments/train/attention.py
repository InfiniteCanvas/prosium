"""Causal attention with an optional left-only sliding window.

The reference H-Net uses `flash_attn` with `window_size=(W, -1)`, i.e. each position
attends to at most the previous W positions (plus itself), causally. PyTorch's
`scaled_dot_product_attention` has no window argument, so the mask is built explicitly.

Why this matters architecturally: in the 2-stage layout the *outer* and *middle* stages use
a bounded window (`window_size: 1023`) and only the innermost main network is global
(`-1`). The outer stages therefore cannot see the whole sequence, which is what makes their
chunking a genuinely local judgement. If the outer stages were global, the "hierarchy"
would be decorative.

We substitute this for the reference's Mamba-2 blocks (see docs/hnet-2stage.md). It is not
equivalent - attention is O(W) per position rather than O(1) state, and it has no SSM
recurrence - but it preserves the local-receptive-field property that the experiment tests.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowedAttention(nn.Module):
    """Causal self-attention with RoPE and an optional left-only window.

    window:
        -1   global attention (causal only)
        W>0  attention limited to (t-W, t]
    """

    def __init__(self, d_model: int, n_heads: int, block_size: int, window: int = -1,
                 dropout: float = 0.0):
        super().__init__()
        # How many positions this layer may represent.
        #
        # A windowed layer may represent arbitrarily many positions: RoPE attention
        # scores depend only on the RELATIVE distance (m - n), because
        # q_m . k_n = q^T R(m-n) k. The window keeps every visible pair within W, so a
        # longer context never presents an out-of-distribution relative distance. This is
        # verified empirically: extending the RoPE cache leaves the first `block_size`
        # positions bit-identical.
        #
        # A global layer is different: it attends over the whole stream, so its positions
        # must stay inside the range it was trained on. It is therefore capped at
        # `block_size` positions.
        self.max_positions = None if (window is not None and window > 0) else block_size
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.window = window
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                                    / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache_len = 0
        self._build_rope(block_size)

    def _build_rope(self, seq_len: int):
        # keep the table on the same device as inv_freq: the model may be moved to CUDA
        # after construction, and _extend_rope rebuilds the table at decode time
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        # plain attributes, not buffers: they must not bloat the checkpoint, and they are
        # pure functions of the config
        self._cos = emb.cos()
        self._sin = emb.sin()
        self._cache_len = seq_len

    def _extend_rope(self, need: int):
        """Grow the RoPE table on demand.

        Only windowed layers get here: their attention depends on relative positions, so
        representing a longer context is exact rather than an extrapolation.
        """
        if need <= self._cache_len:
            return
        new_len = max(need, self._cache_len * 2, 1024)
        self._build_rope(new_len)

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _rope(self, q, k, T, pos_offset=0):
        """Apply RoPE at absolute positions [pos_offset, pos_offset+T).

        pos_offset matters for incremental decoding: the cached K were rotated at their own
        absolute positions, so the new q/k must continue the same sequence, not restart.
        """
        need = pos_offset + T
        if need > self._cache_len:
            if self.max_positions is not None and need > self.max_positions:
                raise ValueError(
                    f"sequence {need} exceeds the {self.max_positions}-position limit of "
                    "this layer (a global-attention layer is capped at its trained range)")
            self._extend_rope(need)
        # move lazily: the cache is built on CPU at construction and the model may be
        # moved to CUDA afterwards (this bit the 1-stage model too)
        cos = self._cos[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        sin = self._sin[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin

    def forward(self, x, attn_bias=None, cache=None, shared=None):
        """Causal self-attention.

        cache:
            Optional dict mutated in place. Keys: "k" [B,H,Tc,hd], "v", "n" (number of
            positions consumed so far), "pos" (absolute position of each cached key).
            When given, the cached K/V are prepended to this call's K/V, so the output for
            the new positions equals the output of a full forward over the whole prefix.
            The cache keeps only what the window needs: for a windowed layer that is the
            last W+1 positions; for a global layer, everything.

        shared:
            Optional (k, v, pos) from a previous pass (GLM-5.4's cross-loop KV sharing).
            Those keys are attended to in addition to this pass's own, and they may
            overlap in position with this pass's keys by design.

        Absolute positions are carried explicitly rather than inferred from lengths,
        because with two key streams the keys are not contiguous in position.
        """
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        pos_offset = cache["n"] if cache is not None else 0
        q, k = self._rope(q, k, T, pos_offset)

        new_pos = torch.arange(pos_offset, pos_offset + T, device=x.device)
        if shared is not None:
            sk, sv, spos = shared
            k = torch.cat([sk, k], dim=2)
            v = torch.cat([sv, v], dim=2)
            new_pos = torch.cat([spos.to(new_pos.device), new_pos])

        if cache is not None:
            ck, cv = cache["k"], cache["v"]
            if ck is not None:
                k = torch.cat([ck, k], dim=2)
                v = torch.cat([cv, v], dim=2)
                new_pos = torch.cat([cache["pos"].to(new_pos.device), new_pos])
            # keep only what the window can still attend to
            keep = None
            if self.window is not None and self.window > 0:
                keep = self.window + 1          # +1 for the current position itself
            if cache.get("max_len"):
                keep = min(keep, cache["max_len"]) if keep else cache["max_len"]
            if self.max_positions is not None:
                # a global layer must not see more positions than it was trained on
                keep = min(keep, self.max_positions) if keep else self.max_positions
            if keep is not None and k.shape[2] > keep:
                k = k[:, :, -keep:]
                v = v[:, :, -keep:]
                new_pos = new_pos[-keep:]
            cache["k"], cache["v"], cache["n"] = k, v, pos_offset + T
            cache["pos"] = new_pos

        Tk = k.shape[2]
        qpos = torch.arange(pos_offset, pos_offset + T, device=x.device)
        if self.window is not None and self.window > 0:
            # a query at absolute position q may attend to keys at absolute position >= q-W
            allowed = (qpos[:, None] - new_pos[None, :]) <= self.window
            allowed = allowed & (qpos[:, None] >= new_pos[None, :])       # causal
            mask = torch.zeros(T, Tk, device=x.device, dtype=q.dtype)
            mask.masked_fill_(~allowed, float("-inf"))
            if attn_bias is not None:
                mask = mask + attn_bias
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            # global causal. With a cache the new queries sit at the end, so the causal
            # mask must cover cached + new keys, not just the new ones.
            if Tk == T and pos_offset == 0:
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=True,
                )
            else:
                mask = torch.zeros(T, Tk, device=x.device, dtype=q.dtype)
                mask.masked_fill_(qpos[:, None] < new_pos[None, :], float("-inf"))
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask,
                    dropout_p=self.dropout if self.training else 0.0,
                )
        if getattr(self, "_capture", None) is not None:
            # save this pass's own K/V so a later loop can reuse it as shared context
            self._capture["k"], self._capture["v"] = k, v
            self._capture["pos"] = new_pos
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)