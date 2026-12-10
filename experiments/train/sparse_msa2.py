"""MSA2 Exp-Free Block-Sparse Attention with learned softmax key pooling and lookahead.

Adapted from MiniMax M4 / MSA2 (arXiv:2612.07395):
  * Partitions the sequence into coarse blocks of length `block_len` (default 16 chunks ~ 73 B).
  * Compresses index keys (`pool_factor=4` -> 4 pooled keys/block) via causal learned
    softmax pooling (`pool_gate`).
  * Scores blocks using exp-free max-reduction over index heads and pooled keys per block.
  * Forces causal local window blocks (`[qb - local_blocks, qb]`) and gathers top-K
    historical blocks (`< qb - local_blocks`) for O(M * S_keys) sparse main attention.
  * Supports cross-pass lookahead (`msa2_lookahead >= 1`) in InnerLoopedNet plus an
    auxiliary KL loss (`collect_msa2_aux_loss`) distilling detached main-branch block mass.
  * Wraps either standard MHA (`qkv`/`proj`, directly warm-startable from Stage-2 ckpts)
    or Shared-KV MQA (`q_proj`/`kv_proj`/`proj`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from norms import make_rmsnorm


class MSA2BlockSparseAttention(nn.Module):
    """MSA2 Block-Sparse Causal Attention supporting MHA and Shared-KV MQA backends."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int,
        window: int = -1,
        dropout: float = 0.0,
        qk_norm: bool = False,
        zero_centered_norm: bool = False,
        qk_norm_wd: bool = False,
        shared_kv_mqa: bool = False,
        kv_heads: int = 1,
        kv_rope_dim: int = 32,
        kv_nope_dim: int = 96,
        block_len: int = 16,
        pool_factor: int = 4,
        idx_heads: int = 4,
        idx_dim: int = 32,
        local_blocks: int = 2,
        top_k_blocks: int = 16,
        idx_loss_weight: float = 0.05,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.window = window
        self.dropout = float(dropout)
        self.shared_kv_mqa = bool(shared_kv_mqa)
        self.max_positions = None if (window is not None and window > 0) else max(int(block_size), 8192)

        if self.shared_kv_mqa:
            if n_heads % max(1, kv_heads):
                raise ValueError(f"n_heads ({n_heads}) must divide by kv_heads ({kv_heads})")
            self.kv_heads = int(kv_heads)
            self.kv_rope_dim = int(kv_rope_dim)
            self.kv_nope_dim = int(kv_nope_dim)
            self.d_qk = self.kv_rope_dim + self.kv_nope_dim
            self.d_v = self.kv_nope_dim
            self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_qk, bias=False)
            self.kv_proj = nn.Linear(self.d_model, self.kv_heads * self.d_qk, bias=False)
            self.qkv = None
            self.proj = nn.Linear(self.n_heads * self.d_v, self.d_model, bias=False)
        else:
            if d_model % n_heads:
                raise ValueError("d_model must divide by n_heads")
            self.kv_heads = self.n_heads
            self.d_qk = d_model // n_heads
            self.d_v = self.d_qk
            self.kv_rope_dim = self.d_qk
            self.kv_nope_dim = 0
            self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
            self.q_proj = None
            self.kv_proj = None
            self.proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.head_dim = self.d_qk
        self.qk_norm = bool(qk_norm)
        if self.qk_norm:
            self.q_norm = make_rmsnorm(
                self.d_qk, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd
            )
            self.k_norm = make_rmsnorm(
                self.d_qk, zero_centered=zero_centered_norm, allow_wd=qk_norm_wd
            )
        else:
            self.q_norm = None
            self.k_norm = None

        rope_d = self.kv_rope_dim
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_d, 2, dtype=torch.float32) / rope_d))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache_len = 0
        self._build_rope(max(int(block_size), 8192))

        # MSA2 Index branch
        assert block_len % pool_factor == 0, f"block_len ({block_len}) must divide by pool_factor ({pool_factor})"
        self.block_len = int(block_len)
        self.pool_factor = int(pool_factor)
        self.keys_per_block = self.block_len // self.pool_factor
        self.idx_heads = int(idx_heads)
        self.idx_dim = int(idx_dim)
        self.local_blocks = int(local_blocks)
        self.top_k_blocks = int(top_k_blocks)
        self.idx_loss_weight = float(idx_loss_weight)

        self.idx_q_proj = nn.Linear(self.d_model, self.idx_heads * self.idx_dim, bias=False)
        self.idx_k_proj = nn.Linear(self.d_model, self.idx_dim, bias=False)
        self.pool_gate = nn.Linear(self.idx_dim, 1, bias=False)
        self.last_aux_loss: torch.Tensor | None = None

    def _build_rope(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("_cos", emb.cos(), persistent=False)
        self.register_buffer("_sin", emb.sin(), persistent=False)
        self._cache_len = seq_len

    def _extend_rope(self, need: int):
        if need <= self._cache_len:
            return
        self._build_rope(max(need, self._cache_len * 2, 1024))

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _rope(
        self, q: torch.Tensor, k: torch.Tensor, T: int, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need = pos_offset + T
        if need > self._cache_len:
            if self.max_positions is not None and need > self.max_positions:
                raise ValueError(f"sequence {need} exceeds max_positions={self.max_positions}")
            self._extend_rope(need)
        cos = self._cos[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        sin = self._sin[pos_offset:need].to(device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0)
        dr = self.kv_rope_dim
        if dr == self.d_qk:
            return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin
        qr = q[..., :dr] * cos + self._rotate_half(q[..., :dr]) * sin
        kr = k[..., :dr] * cos + self._rotate_half(k[..., :dr]) * sin
        return torch.cat([qr, q[..., dr:]], dim=-1), torch.cat([kr, k[..., dr:]], dim=-1)

    def _project_qkv(
        self, x: torch.Tensor, pos_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if self.shared_kv_mqa:
            q = self.q_proj(x).view(B, T, self.n_heads, self.d_qk).transpose(1, 2)
            kv = self.kv_proj(x).view(B, T, self.kv_heads, self.d_qk).transpose(1, 2)
            if self.q_norm is not None:
                q = self.q_norm(q)
                kv = self.k_norm(kv)
            q, k = self._rope(q, kv, T, pos_offset=pos_offset)
            v = k[..., self.kv_rope_dim :]
            return q, k, v
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.n_heads, self.d_qk).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_qk).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_qk).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self._rope(q, k, T, pos_offset=pos_offset)
        return q, k, v

    def score_and_select_blocks(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exp-free block scores `[B, M, n_blocks]` and selected causal blocks `[B, M, S_blk]`."""
        B, M, _ = x.shape
        blen = self.block_len
        n_blocks = (M + blen - 1) // blen
        M_pad = n_blocks * blen

        qi = self.idx_q_proj(x).view(B, M, self.idx_heads, self.idx_dim).transpose(1, 2)  # [B, Hi, M, Di]
        ki = self.idx_k_proj(x)  # [B, M, Di]
        if M_pad > M:
            ki = F.pad(ki, (0, 0, 0, M_pad - M))
        # Learned softmax pooling over pool_factor=4 consecutive keys inside each block
        ki_grp = ki.view(B, n_blocks, self.keys_per_block, self.pool_factor, self.idx_dim)
        gate_logits = self.pool_gate(ki_grp).float()
        w = F.softmax(gate_logits, dim=-2).to(ki.dtype)
        k_pool = (w * ki_grp).sum(dim=-2).view(B, n_blocks * self.keys_per_block, self.idx_dim)

        # Exp-free scoring: max over idx_heads and pooled keys per block (use max.values for compile bwd stability)
        raw = torch.matmul(qi.float(), k_pool.float().unsqueeze(1).transpose(-2, -1)) * (self.idx_dim ** -0.5)
        raw = raw.view(B, self.idx_heads, M, n_blocks, self.keys_per_block)
        block_scores = raw.max(dim=4).values.max(dim=1).values  # [B, M, n_blocks]

        q_blk = torch.arange(M, device=x.device) // blen  # [M]
        b_ids = torch.arange(n_blocks, device=x.device)   # [n_blocks]

        # Disjoint partitioning:
        #   local:      [qb - local_blocks .. qb]  (always attended; fixed S_loc = local_blocks + 1)
        #   historical: [0 .. qb - local_blocks - 1] (top-K selected)
        loc_offsets = torch.arange(-self.local_blocks, 1, device=x.device)  # [S_loc]
        local_blk_idx = q_blk.unsqueeze(1) + loc_offsets.unsqueeze(0)       # [M, S_loc] (may be < 0)
        local_blk_idx = local_blk_idx.unsqueeze(0).expand(B, -1, -1)

        is_hist = b_ids.unsqueeze(0) < (q_blk.unsqueeze(1) - self.local_blocks)  # [M, n_blocks]
        hist_scores = block_scores.masked_fill(~is_hist.unsqueeze(0), -1e9)
        k_sel = min(self.top_k_blocks, n_blocks)
        if k_sel > 0:
            top_vals, top_idx = hist_scores.topk(k_sel, dim=-1)
            # Mark unavailable historical entries (early tokens) as -1
            top_idx = torch.where(top_vals > -1e8, top_idx, torch.full_like(top_idx, -1))
            selected_blocks = torch.cat([top_idx, local_blk_idx], dim=-1)  # [B, M, S_blk]
        else:
            selected_blocks = local_blk_idx

        causal_blk_mask = b_ids.unsqueeze(0) <= q_blk.unsqueeze(1)  # [M, n_blocks]
        return block_scores, selected_blocks, causal_blk_mask

    def _compute_idx_aux_loss(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        block_scores: torch.Tensor,
        causal_blk_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Train index branch via KL against detached true block-level attention mass on sampled queries."""
        B, Hq, M, _ = q.shape
        Hkv = k.shape[1]
        blen = self.block_len
        n_blocks = block_scores.shape[-1]
        n_probe = min(32, M)
        probe_pos = torch.linspace(0, M - 1, steps=n_probe, device=q.device, dtype=torch.long)

        with torch.no_grad():
            qp = q[:, :, probe_pos, :].detach()  # [B, Hq, P, Dqk]
            if Hkv != Hq:
                kd = k.detach().repeat_interleave(Hq // Hkv, dim=1)
            else:
                kd = k.detach()
            att_logits = torch.matmul(qp.float(), kd.float().transpose(-2, -1)) * (self.d_qk ** -0.5)
            kpos = torch.arange(M, device=q.device).unsqueeze(0)
            c_mask = kpos <= probe_pos.unsqueeze(1)
            att_logits = att_logits.masked_fill(~c_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            probs = F.softmax(att_logits, dim=-1).mean(dim=1)  # [B, P, M]
            M_pad = n_blocks * blen
            if M_pad > M:
                probs = F.pad(probs, (0, M_pad - M))
            target_blk = probs.view(B, n_probe, n_blocks, blen).sum(dim=-1).clamp_min(1e-8)
            target_blk = target_blk / target_blk.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        pred_scores = block_scores[:, probe_pos, :].float()
        cm = causal_blk_mask[probe_pos, :].unsqueeze(0)
        cm_f = cm.float()
        pred_logits = torch.where(cm, pred_scores, pred_scores.new_full((), -1e4))
        log_pred = F.log_softmax(pred_logits, dim=-1)
        target_c = target_blk * cm_f
        target_c = target_c / target_c.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ce = -(target_c * log_pred) * cm_f
        ent = (target_c * target_c.clamp_min(1e-8).log()) * cm_f
        kl = (ent + ce).sum(dim=-1).mean()
        return kl

    def _gathered_sparse_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        selected_blocks: torch.Tensor,
        q_chunk: int = 512,
    ) -> torch.Tensor:
        """O(M * S_blk * block_len) gathered block-sparse attention (chunked over query M)."""
        B, Hq, M, Dqk = q.shape
        Hkv = k.shape[1]
        Dv = v.shape[-1]
        blen = self.block_len
        S_blk = selected_blocks.shape[-1]
        S_keys = S_blk * blen
        scale = Dqk ** -0.5

        if Hkv != Hq:
            rep = Hq // Hkv
            k_exp = k.repeat_interleave(rep, dim=1)
            v_exp = v.repeat_interleave(rep, dim=1)
        else:
            k_exp = k
            v_exp = v

        # Token offsets inside each block: [B, M, S_keys]
        blk_ok = selected_blocks >= 0  # [B, M, S_blk]
        blk_safe = selected_blocks.clamp(min=0)
        in_blk = torch.arange(blen, device=q.device)
        key_pos_raw = blk_safe.unsqueeze(-1) * blen + in_blk.view(1, 1, 1, blen)  # [B, M, S_blk, blen]
        tok_ok = blk_ok.unsqueeze(-1) & (key_pos_raw < M)
        key_pos_flat = key_pos_raw.clamp(max=M - 1).view(B, M, S_keys)  # [B, M, S_keys]
        tok_ok_flat = tok_ok.view(B, M, S_keys)

        outs = []
        k_perm = k_exp.permute(0, 2, 1, 3)  # [B, M, Hq, Dqk]
        v_perm = v_exp.permute(0, 2, 1, 3)  # [B, M, Hq, Dv]
        b_ar = torch.arange(B, device=q.device)[:, None, None]

        for start in range(0, M, q_chunk):
            end = min(start + q_chunk, M)
            qc = q[:, :, start:end, :]  # [B, Hq, Mc, Dqk]
            qpos = torch.arange(start, end, device=q.device).view(1, end - start, 1)
            k_idx_c = key_pos_flat[:, start:end, :]  # [B, Mc, S_keys]
            valid_c = tok_ok_flat[:, start:end, :] & (k_idx_c <= qpos)  # strict causal mask

            kg = k_perm[b_ar, k_idx_c].permute(0, 3, 1, 2, 4)  # [B, Hq, Mc, S_keys, Dqk]
            vg = v_perm[b_ar, k_idx_c].permute(0, 3, 1, 2, 4)  # [B, Hq, Mc, S_keys, Dv]

            scores = torch.matmul(qc.unsqueeze(-2), kg.transpose(-2, -1)).squeeze(-2) * scale  # [B, Hq, Mc, S_keys]
            scores = scores.masked_fill(~valid_c.unsqueeze(1), float("-inf"))
            attn_w = F.softmax(scores.float(), dim=-1).to(qc.dtype)
            out_c = torch.matmul(attn_w.unsqueeze(-2), vg).squeeze(-2)  # [B, Hq, Mc, Dv]
            outs.append(out_c)
        return torch.cat(outs, dim=2)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        cache: dict | None = None,
        shared=None,
        window_override: int | None = None,
        return_kv: bool = False,
        block_indices_override: torch.Tensor | None = None,
        return_block_indices: bool = False,
        lookahead_x: torch.Tensor | None = None,
    ):
        B, T, _ = x.shape
        # Incremental cache mode (T=1 decode or small chunk): fall back cleanly to causal cached SDPA
        if cache is not None or attn_bias is not None:
            pos_offset = cache["n"] if cache is not None else 0
            q, own_k, own_v = self._project_qkv(x, pos_offset=pos_offset)
            own_pos = torch.arange(pos_offset, pos_offset + T, device=x.device)
            if cache is not None:
                if cache["k"] is not None:
                    own_k = torch.cat([cache["k"], own_k], dim=2)
                    own_v = torch.cat([cache["v"], own_v], dim=2)
                    own_pos = torch.cat([cache["pos"].to(x.device), own_pos])
                cache["k"], cache["v"], cache["n"] = own_k, own_v, pos_offset + T
                cache["pos"] = own_pos
            if shared is not None:
                sk, sv, sp = shared
                k = torch.cat([sk, own_k], dim=2)
                v = torch.cat([sv, own_v], dim=2)
                kpos = torch.cat([sp.to(x.device), own_pos])
            else:
                k, v, kpos = own_k, own_v, own_pos
            qpos = torch.arange(pos_offset, pos_offset + T, device=x.device)
            allowed = qpos[:, None] >= kpos[None, :]
            mask = torch.zeros(T, k.shape[2], device=x.device, dtype=q.dtype).masked_fill_(~allowed, float("-inf"))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(self.kv_heads != self.n_heads))
            y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
            out = self.proj(y)
            kv_cap = (own_k, own_v, own_pos) if return_kv else None
            if return_block_indices:
                return (out, kv_cap, None) if return_kv else (out, None)
            return (out, kv_cap) if return_kv else out

        q, k, v = self._project_qkv(x, pos_offset=0)
        if block_indices_override is not None:
            selected_blocks = block_indices_override
            block_scores = causal_blk_mask = None
        else:
            idx_src = lookahead_x if lookahead_x is not None else x
            block_scores, selected_blocks, causal_blk_mask = self.score_and_select_blocks(idx_src)

        if self.training and block_scores is not None and self.idx_loss_weight > 0.0:
            idx_term = self.idx_loss_weight * self._compute_idx_aux_loss(
                q, k, block_scores, causal_blk_mask
            )
            self.last_aux_loss = idx_term if self.last_aux_loss is None else (self.last_aux_loss + idx_term)
        elif not self.training:
            self.last_aux_loss = None

        y = self._gathered_sparse_attn(q, k, v, selected_blocks)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        out = self.proj(y)

        kv_cap = None
        if return_kv:
            pos = torch.arange(T, device=x.device)
            kv_cap = (k, v, pos)
        if return_block_indices:
            return (out, kv_cap, selected_blocks) if return_kv else (out, selected_blocks)
        return (out, kv_cap) if return_kv else out


def collect_msa2_aux_loss(model: nn.Module) -> torch.Tensor | None:
    """Sum cached MSA2 indexer losses across all sparse attention modules and clear them."""
    tot = None
    for m in model.modules():
        if isinstance(m, MSA2BlockSparseAttention) and m.last_aux_loss is not None:
            tot = m.last_aux_loss if tot is None else (tot + m.last_aux_loss)
            m.last_aux_loss = None
    return tot


def _self_test():
    torch.manual_seed(0)
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        for use_mqa in (False, True):
            attn = MSA2BlockSparseAttention(
                d_model=256, n_heads=4, block_size=256,
                shared_kv_mqa=use_mqa, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96,
                block_len=16, pool_factor=4, idx_heads=4, idx_dim=32,
                local_blocks=2, top_k_blocks=16, qk_norm=True, zero_centered_norm=True,
            ).to(dev)
            attn.eval()
            x = torch.randn(2, 96, 256, device=dev)

            # 1. Exact FP32 causality
            with torch.no_grad():
                yf = attn(x)
                yp = attn(x[:, :64])
            cdiff = float((yf[:, :64] - yp).abs().max())
            assert cdiff < 1e-5, f"{dev} mqa={use_mqa} causality diff={cdiff}"

            # 2. Exact dense equivalence when top_k_blocks >= n_blocks
            attn_all = MSA2BlockSparseAttention(
                d_model=256, n_heads=4, block_size=256,
                shared_kv_mqa=use_mqa, kv_heads=1, kv_rope_dim=32, kv_nope_dim=96,
                block_len=16, pool_factor=4, idx_heads=4, idx_dim=32,
                local_blocks=2, top_k_blocks=32, qk_norm=True, zero_centered_norm=True,
            ).to(dev).eval()
            attn_all.load_state_dict(attn.state_dict())
            with torch.no_grad():
                ys = attn_all(x)
                q, k, v = attn_all._project_qkv(x, 0)
                yd_h = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=(attn_all.kv_heads != attn_all.n_heads)
                )
                yd = attn_all.proj(yd_h.transpose(1, 2).contiguous().view(2, 96, -1))
            eq_diff = float((ys - yd).abs().max())
            assert eq_diff < 1e-5, f"{dev} mqa={use_mqa} dense parity diff={eq_diff}"

            # 3. Aux loss + lookahead gradient flow
            attn.train()
            xt = torch.randn(2, 96, 256, device=dev, requires_grad=True)
            xl = torch.randn(2, 96, 256, device=dev, requires_grad=True)
            attn.last_aux_loss = None
            _, sel = attn(xt, return_block_indices=True)
            y2 = attn(xt, lookahead_x=xl)
            aux = collect_msa2_aux_loss(attn)
            assert aux is not None and torch.isfinite(aux), "missing aux loss"
            loss = y2.pow(2).mean() + aux
            loss.backward()
            for pname in ("idx_q_proj", "idx_k_proj", "pool_gate"):
                g = getattr(attn, pname).weight.grad
                assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0, f"{pname} no grad"
            assert xl.grad is not None and torch.isfinite(xl.grad).all()

        print(f"MSA2BlockSparseAttention {dev} (MHA + SharedKV-MQA): causal + dense parity + grads PASS")


if __name__ == "__main__":
    _self_test()
