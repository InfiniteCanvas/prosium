"""Causal attention with an optional left-only sliding window.

The reference H-Net uses `flash_attn` with `window_size=(W, -1)`, i.e. each position
attends to at most the previous W positions (plus itself), causally. PyTorch's
`scaled_dot_product_attention` has no window argument, so the mask is built explicitly.

**Correction 2026-12-01, against the paper (arXiv:2507.07955 §2.1.2 and its config).** An
earlier version of this note claimed "the outer and middle stages use a bounded window and only
the innermost main network is global, which is what makes their chunking a genuinely local
judgement". That is wrong twice over:

- in the *reference*, `window_size` applies only to the attention layers (`t`/`T` in the layout
  string). The outer stages are dominated by Mamba-2 (`m`/`M`), whose recurrent state has no
  window at all, so the reference's encoders are not local either;
- in *our* GGGA blocks, three of every four layers are gated DeltaNet, which is also unbounded.
  Only the single attention layer per block honours `window`.

So neither model's outer stage is a local judgement. The window is a property of one layer type,
not of a stage, and the "hierarchy is local" intuition does not survive contact with the
architectures. Nothing about `window` needs to change; the *claim* about what it buys does.

We substitute this for the reference's Mamba-2 blocks (see docs/hnet-2stage.md). It is not
equivalent - attention is O(W) per position rather than O(1) state, and it has no SSM
recurrence - but it preserves the local-receptive-field property that the experiment tests.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from norms import make_rmsnorm


class WindowedAttention(nn.Module):
    """Causal self-attention with RoPE and an optional left-only window.

    window:
        -1   global attention (causal only)
        W>0  attention limited to (t-W, t]
    """

    def __init__(self, d_model: int, n_heads: int, block_size: int, window: int = -1,
                 dropout: float = 0.0, qk_norm: bool = False,
                 zero_centered_norm: bool = False, qk_norm_wd: bool = False):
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
        self.qk_norm = bool(qk_norm)
        if self.qk_norm:
            self.q_norm = make_rmsnorm(
                self.head_dim, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd
            )
            self.k_norm = make_rmsnorm(
                self.head_dim, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd
            )
        else:
            self.q_norm = None
            self.k_norm = None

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
        # non-persistent buffers: move with model.to(device) once, never bloat checkpoints
        self.register_buffer("_cos", emb.cos(), persistent=False)
        self.register_buffer("_sin", emb.sin(), persistent=False)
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

    def _apply_qk_norm(self, q, k):
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        return q, k

    def forward(self, x, attn_bias=None, cache=None, shared=None,
                window_override=None, return_kv: bool = False):
        """Causal self-attention.

        window_override:
            Optional per-call window. A loop pass can then use a small local window for
            its own keys while the shared (first-pass) keys stay global — GLM-5.4's
            "global sharing + independent sliding window" loop cache.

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
        w = self.window if window_override is None else window_override
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self._apply_qk_norm(q, k)
        pos_offset = cache["n"] if cache is not None else 0
        q, k = self._rope(q, k, T, pos_offset)

        new_pos = torch.arange(pos_offset, pos_offset + T, device=x.device)
        n_shared = 0
        shared_k = shared_v = shared_pos = None
        if shared is not None:
            shared_k, shared_v, spos = shared
            n_shared = shared_k.shape[2]
            shared_pos = spos.to(new_pos.device)

        # "own" keys = this pass's keys plus its own cached past; shared first-pass keys
        # are kept separate so the loop cache never stores them (GLM-5.4's design: the
        # shared stream is stored once, an extra pass costs only its own sliding window).
        own_k, own_v, own_pos = k, v, new_pos
        if cache is not None:
            ck, cv = cache["k"], cache["v"]
            if ck is not None:
                own_k = torch.cat([ck, own_k], dim=2)
                own_v = torch.cat([cv, own_v], dim=2)
                own_pos = torch.cat([cache["pos"].to(own_pos.device), own_pos])
            keep = None
            if w is not None and w > 0:
                keep = w + 1          # +1 for the current position itself
            if cache.get("max_len"):
                keep = min(keep, cache["max_len"]) if keep else cache["max_len"]
            if self.max_positions is not None:
                keep = min(keep, self.max_positions) if keep else self.max_positions
            if keep is not None and own_k.shape[2] > keep:
                save_k = own_k[:, :, -keep:]
                save_v = own_v[:, :, -keep:]
                save_pos = own_pos[-keep:]
            else:
                save_k, save_v, save_pos = own_k, own_v, own_pos
            cache["k"], cache["v"], cache["n"] = save_k, save_v, pos_offset + T
            cache["pos"] = save_pos

        if shared_k is not None:
            k = torch.cat([shared_k, own_k], dim=2)
            v = torch.cat([shared_v, own_v], dim=2)
            new_pos = torch.cat([shared_pos, own_pos])
        else:
            k, v, new_pos = own_k, own_v, own_pos

        Tk = k.shape[2]
        qpos = torch.arange(pos_offset, pos_offset + T, device=x.device)
        if w is not None and w > 0:
            # a query at absolute position q may attend to keys at absolute position >= q-W
            allowed = (qpos[:, None] - new_pos[None, :]) <= w
            if n_shared:
                # GLM-style: shared first-pass keys stay global; only this pass's own
                # keys are limited to the sliding window.
                is_own = torch.arange(Tk, device=x.device)[None, :] >= n_shared
                allowed = allowed | ~is_own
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
        kv_cap = None
        if return_kv:
            kv_cap = (own_k, own_v, own_pos)
        elif getattr(self, "_capture", None) is not None:
            # save this pass's own K/V so a later loop can reuse it as shared context
            self._capture["k"], self._capture["v"] = own_k, own_v
            self._capture["pos"] = own_pos
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(y)
        return (out, kv_cap) if return_kv else out

class WindowedAttention2D(nn.Module):
    """Windowed attention over a 2D grid of patches, with factorised (row, col) RoPE.

    Why this exists rather than reusing WindowedAttention: the text model's outer stages
    are 1D windowed attention over a sequence. A 32x32 patch grid flattened row-major
    breaks that receptive field - a 256-window spans 8 rows and sees nothing above or
    below. Image compressibility is spatial-local (measured, docs/vision-plan.md §3), so
    the vision outer stages need a window that is a square in the grid.

    RoPE is factorised: half the head dimensions rotate by ROW offset, half by COLUMN
    offset. Applying it to the flattened index would make relative position wrong across
    row boundaries (patch 31 and 32 are adjacent in the index, opposite ends of a row).

    window:
        -1   every patch attends to the whole grid (causal-free: an image is not a sequence)
        W>0  attends to the (2W+1) x (2W+1) neighbourhood

    No causal mask: there is no "next patch" to predict at this stage.
    """

    def __init__(self, d_model: int, n_heads: int, grid: int, window: int = -1,
                 dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (d_model // n_heads) % 4:
            # need an even number of (row, col) pairs
            raise ValueError("head_dim must be divisible by 4 for factorised 2D RoPE")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.grid = grid
        self.window = window
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        # half the rotation frequencies for rows, half for columns
        half = self.head_dim // 2
        inv = 1.0 / (10000 ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv, persistent=False)   # [half/2]
        self._build(grid)

    def _build(self, grid: int):
        """Precompute per-grid-position (cos, sin) tables of shape [grid, head_dim].

        Factorised RoPE: the head dimension has `half` ROW dims and `half` COLUMN dims.
        Within each half, consecutive pairs (2i, 2i+1) share one frequency inv_freq[i].
        """
        half = self.head_dim // 2
        pos = torch.arange(grid, dtype=torch.float32, device=self.inv_freq.device)
        f = torch.outer(pos, self.inv_freq)                  # [grid, half/2]
        emb = torch.cat((f, f), dim=-1)                      # [grid, half] -> pairs share a freq
        # [grid, head_dim]: row angles on the first half, column angles on the second
        ang = torch.cat((emb, emb), dim=-1)
        self._cos = ang.cos()
        self._sin = ang.sin()
        self._cache_grid = grid

    def _rope2d(self, x, device, dtype):
        """x: [B, H, G*G, hd] -> rotated by (row, col) of each grid position.

        Standard rotation, per consecutive pair (2i, 2i+1):
            out[2i]   = x[2i] cos - x[2i+1] sin
            out[2i+1] = x[2i+1] cos + x[2i] sin
        With rows driving the first half's angles and columns the second half's, this makes
        q_m . k_n depend only on (row_m - row_n, col_m - col_n). The property is tested.

        (Two earlier versions broke it: one used a rotate-half that was not the inverse
        pairing between q and k, the other split even/odd dims after building the angles
        the other way round. Both gave attention scores that depended on ABSOLUTE position -
        spread 0.33 and 5.02 across positions with the same relative offset.)
        """
        g = int(x.shape[2] ** 0.5)
        if g != getattr(self, "_cache_grid", None):
            self._build(g)
        hd = self.head_dim
        half = hd // 2
        idx = torch.arange(g * g, device=device)
        r, c = idx // g, idx % g
        cos, sin = self._cos.to(device=device, dtype=dtype), self._sin.to(device=device, dtype=dtype)
        # row angles for the first half of dims, column angles for the second
        cos_p = torch.cat((cos[r][:, :half], cos[c][:, half:]), dim=-1).view(1, 1, g * g, hd)
        sin_p = torch.cat((sin[r][:, :half], sin[c][:, half:]), dim=-1).view(1, 1, g * g, hd)

        x1, x2 = x[..., 0::2], x[..., 1::2]          # even / odd dims
        c1, s1 = cos_p[..., 0::2], sin_p[..., 0::2]
        o1 = x1 * c1 - x2 * s1
        o2 = x2 * c1 + x1 * s1
        out = torch.stack((o1, o2), dim=-1).flatten(-2)
        return out

    def forward(self, x):
        """x: [B, G*G, C]"""
        B, N, C = x.shape
        g = int(N ** 0.5)
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        q = self._rope2d(q, x.device, q.dtype)
        k = self._rope2d(k, x.device, k.dtype)

        if self.window is not None and self.window > 0:
            idx = torch.arange(N, device=x.device)
            r, c = idx // g, idx % g
            allowed = ((r[:, None] - r[None, :]).abs() <= self.window) & \
                      ((c[:, None] - c[None, :]).abs() <= self.window)
            mask = torch.zeros(N, N, device=x.device, dtype=q.dtype)
            mask.masked_fill_(~allowed, float("-inf"))
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, N, C)
        return self.proj(y)
