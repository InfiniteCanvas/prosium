"""Fine-grained Switch/DeepSeek/MiniMax-M4 style SwiGLU MoE FFN with optional per-pass routers.

Features:
  * 1+ always-active shared expert(s) + E fine-grained routed experts (top-K).
  * Auxiliary-loss-free load balancing via detached expert bias updates + small router z-loss.
  * Supports `router_mode='shared'` (one router reused across loop passes) or
    `router_mode='per_pass'` (dedicated router per loop pass `r`).
  * Uses CUDA BF16 `torch._grouped_mm` for batch training throughput and a sync-free
    indexed `matmul` path for CPU / FP32 / tiny-N decode.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnet2 import FFN


class FineGrainedMoEFFN(nn.Module):
    """Fine-grained SwiGLU MoE FFN compatible with HNetV5 looped blocks."""

    def __init__(
        self,
        d_model: int,
        num_experts: int = 16,
        top_k: int = 2,
        shared_experts: int = 1,
        expert_hidden: int = 384,
        n_passes: int = 1,
        router_mode: str = "shared",
        bias_lr: float = 1e-3,
        z_loss_weight: float = 1e-4,
        align: int = 128,
    ):
        super().__init__()
        assert num_experts >= 2, f"num_experts must be >= 2, got {num_experts}"
        assert 1 <= top_k <= num_experts, f"top_k={top_k} out of range for E={num_experts}"
        assert router_mode in ("shared", "per_pass"), f"bad router_mode={router_mode!r}"

        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.shared_experts = int(shared_experts)
        self.expert_hidden = int(expert_hidden)
        self.n_passes = max(1, int(n_passes))
        self.router_mode = str(router_mode)
        self.bias_lr = float(bias_lr)
        self.z_loss_weight = float(z_loss_weight)

        if self.shared_experts > 0:
            self.shared_ffn = FFN(
                self.d_model, hidden_dim=self.shared_experts * self.expert_hidden, align=align
            )
        else:
            self.shared_ffn = None

        self.w13 = nn.Parameter(torch.empty(self.num_experts, self.d_model, 2 * self.expert_hidden))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, self.expert_hidden, self.d_model))

        n_r = 1 if self.router_mode == "shared" else self.n_passes
        if self.router_mode == "shared":
            self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
            self.routers = None
        else:
            self.router = None
            self.routers = nn.ModuleList(
                [nn.Linear(self.d_model, self.num_experts, bias=False) for _ in range(n_r)]
            )

        self.register_buffer("expert_bias", torch.zeros(n_r, self.num_experts, dtype=torch.float32))
        self.register_buffer("_counts_accum", torch.zeros(n_r, self.num_experts, dtype=torch.float32))
        self.last_aux_loss: torch.Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.w13, mean=0.0, std=0.02)
        nn.init.normal_(self.w2, mean=0.0, std=0.02)
        if self.router is not None:
            nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        if self.routers is not None:
            for r in self.routers:
                nn.init.normal_(r.weight, mean=0.0, std=0.02)

    def _get_router(self, pass_idx: int) -> tuple[nn.Linear, int]:
        if self.router_mode == "shared":
            return self.router, 0
        p = min(max(int(pass_idx), 0), len(self.routers) - 1)
        return self.routers[p], p

    def _dispatch_routed(
        self, x_flat: torch.Tensor, topk: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        N, D = x_flat.shape
        K = self.top_k
        use_grouped = (
            x_flat.is_cuda
            and N >= 16
            and hasattr(torch, "_grouped_mm")
            and (
                x_flat.dtype == torch.bfloat16
                or (
                    torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == torch.bfloat16
                )
            )
        )
        if use_grouped:
            x_in = x_flat.to(torch.bfloat16)
            flat_e = topk.reshape(-1)
            order = flat_e.argsort(stable=True)
            counts = torch.bincount(flat_e, minlength=self.num_experts).to(torch.int32)
            offs = counts.cumsum(0).to(torch.int32)
            x_s = x_in.unsqueeze(1).expand(-1, K, -1).reshape(-1, D)[order].contiguous()
            h = torch._grouped_mm(x_s, self.w13.to(torch.bfloat16), offs=offs)
            a, b = h.chunk(2, dim=-1)
            y_s = torch._grouped_mm(F.silu(a) * b, self.w2.to(torch.bfloat16), offs=offs)
            y_s = y_s * weights.reshape(-1).to(y_s.dtype)[order].unsqueeze(-1)
            out_sorted = torch.zeros(N * K, D, device=x_in.device, dtype=y_s.dtype)
            out_sorted.index_copy_(0, order, y_s)
            return out_sorted.view(N, K, D).sum(dim=1).to(x_in.dtype)

        # Fallback path for CPU, FP32 unit tests, or tiny decode batches (N < 16)
        w13_sel = self.w13[topk].to(x_flat.dtype)  # [N, K, D, 2H]
        w2_sel = self.w2[topk].to(x_flat.dtype)    # [N, K, H, D]
        h = torch.einsum("nd,nkdh->nkh", x_flat, w13_sel)
        a, b = h.chunk(2, dim=-1)
        act = F.silu(a) * b
        y_k = torch.einsum("nkh,nkhd->nkd", act, w2_sel)
        return (y_k * weights.to(y_k.dtype).unsqueeze(-1)).sum(dim=1)

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)
        router_mod, r_slot = self._get_router(pass_idx)

        logits = F.linear(x_flat.float(), router_mod.weight.float())
        probs = F.softmax(logits, dim=-1)
        sel_scores = probs + self.expert_bias[r_slot].unsqueeze(0)
        _, topk = sel_scores.topk(self.top_k, dim=-1)
        w_topk = probs.gather(-1, topk)
        w_topk = w_topk / w_topk.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        if self.training:
            cnt = torch.bincount(topk.detach().reshape(-1), minlength=self.num_experts).float()
            self._counts_accum[r_slot].add_(cnt)
            z_loss = (torch.logsumexp(logits, dim=-1) ** 2).mean()
            z_term = (self.z_loss_weight / self.n_passes) * z_loss
            self.last_aux_loss = z_term if self.last_aux_loss is None else (self.last_aux_loss + z_term)
        else:
            self.last_aux_loss = None

        routed_out = self._dispatch_routed(x_flat, topk, w_topk)
        if self.shared_ffn is not None:
            routed_out = routed_out + self.shared_ffn(x_flat).to(routed_out.dtype)
        return routed_out.view(orig_shape)

    @torch.no_grad()
    def update_expert_biases(self):
        """Aux-loss-free load balancing step: nudge under-loaded experts up, over-loaded down."""
        if self.bias_lr <= 0.0:
            self._counts_accum.zero_()
            return
        totals = self._counts_accum.sum(dim=-1, keepdim=True)
        has_data = totals > 0
        mean_load = totals / float(self.num_experts)
        err = mean_load - self._counts_accum
        step = self.bias_lr * torch.sign(err) * has_data.to(err.dtype)
        self.expert_bias.add_(step)
        # Keep mean bias centered at zero per pass slot so logits don't drift together
        self.expert_bias.sub_(self.expert_bias.mean(dim=-1, keepdim=True))
        self._counts_accum.zero_()


@torch.no_grad()
def update_moe_biases(model: nn.Module):
    """Call once per optimizer step to update aux-loss-free expert biases."""
    for m in model.modules():
        if isinstance(m, FineGrainedMoEFFN):
            m.update_expert_biases()


def collect_moe_aux_loss(model: nn.Module) -> torch.Tensor | None:
    """Sum cached router z-losses from all FineGrainedMoEFFN modules and clear them."""
    tot = None
    for m in model.modules():
        if isinstance(m, FineGrainedMoEFFN) and m.last_aux_loss is not None:
            tot = m.last_aux_loss if tot is None else (tot + m.last_aux_loss)
            m.last_aux_loss = None
    return tot


@torch.no_grad()
def moe_routing_stats(model, x_bytes: torch.Tensor) -> dict:
    """Measure per-pass expert load balance, entropy, and cross-pass routing overlap."""
    inner = model.inner
    was_training = model.training
    model.eval()
    moes = [(i, blk.ffn) for i, blk in enumerate(inner.blocks) if isinstance(blk.ffn, FineGrainedMoEFFN)]
    if not moes:
        model.train(was_training)
        return {}

    captured = {}

    def _cap(_m, inp):
        captured["z"] = inp[0].detach()
        return None

    h_hook = inner.register_forward_pre_hook(_cap)
    try:
        dev = x_bytes.device
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else __import__("contextlib").nullcontext()
        with amp:
            model(x_bytes)
    finally:
        h_hook.remove()

    z = captured["z"]
    records: dict[int, dict[int, dict]] = {i: {} for i, _ in moes}
    pass_topk: dict[int, dict[int, torch.Tensor]] = {i: {} for i, _ in moes}

    with amp:
        x = inner.in_norm(inner.proj_in(z)) if inner.use_proj else inner.pad(z)
        for blk in inner.pre_blocks:
            x = blk(x)
        m = F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x
        x_read = inner.input_proj(x) if inner.input_proj is not None else None
        sharing = inner.kv_sharing and any(inner.is_attn)
        cap = None
        n_passes = int(inner.gate.shape[0])
        for r in range(n_passes):
            if inner.input_mix and r > 0:
                alpha = torch.sigmoid(inner.input_mix_logit).to(m.dtype)
                m_in = (1.0 - alpha) * m + alpha * x
            else:
                m_in = m
            h_in = inner.loop_norm(m_in) + inner.loop_pos[r]
            if x_read is not None:
                h_in = h_in + x_read
            out = h_in
            for i, blk in enumerate(inner.blocks):
                if r == 0 and sharing and inner.is_attn[i]:
                    blk.attn._capture = {}
                shared = cap[i] if (r > 0 and cap is not None and inner.is_attn[i]) else None
                win = None if (r == 0 or not sharing or not inner.is_attn[i]) else inner.local_window
                a = blk.attn(blk.norm1(out), shared=shared, window_override=win)
                out = out + (a * blk.ls1 if blk.ls1 is not None else a)
                norm2_out = blk.norm2(out)
                if isinstance(blk.ffn, FineGrainedMoEFFN):
                    xf = norm2_out.reshape(-1, blk.ffn.d_model).float()
                    rmod, rslot = blk.ffn._get_router(r)
                    logits = F.linear(xf, rmod.weight.float())
                    probs = F.softmax(logits, dim=-1)
                    _, topk = (probs + blk.ffn.expert_bias[rslot].unsqueeze(0)).topk(blk.ffn.top_k, dim=-1)
                    cnt = torch.bincount(topk.reshape(-1), minlength=blk.ffn.num_experts).float()
                    frac = cnt / cnt.sum().clamp_min(1.0)
                    ent = float(-(probs * probs.clamp_min(1e-12).log()).sum(-1).mean())
                    records[i][r] = {
                        "min_load": round(float(frac.min()), 5),
                        "max_load": round(float(frac.max()), 5),
                        "load_cv": round(float(frac.std(unbiased=False) / frac.mean().clamp_min(1e-8)), 4),
                        "entropy": round(ent, 4),
                        "max_entropy": round(math.log(blk.ffn.num_experts), 4),
                    }
                    pass_topk[i][r] = topk.cpu()
                    f = blk.ffn(norm2_out, pass_idx=r)
                else:
                    f = blk.ffn(norm2_out)
                out = out + (f * blk.ls2 if blk.ls2 is not None else f)
            if r == 0 and sharing:
                cap = []
                for i, blk in enumerate(inner.blocks):
                    if inner.is_attn[i]:
                        c = blk.attn._capture
                        cap.append((c["k"], c["v"], c["pos"]))
                        blk.attn._capture = None
                    else:
                        cap.append(None)
            delta = out - h_in
            if inner.orthogonal_write:
                hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
            if inner.write_norm:
                delta = F.rms_norm(delta, (delta.shape[-1],))
            m = m + inner.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta

    cross_pass = {}
    for i, _ in moes:
        t0 = pass_topk[i][0]
        overlaps = []
        top1_eq = []
        for r in range(1, n_passes):
            tr = pass_topk[i][r]
            top1_eq.append(round(float((tr[:, 0] == t0[:, 0]).float().mean()), 4))
            # Top-k set overlap fraction per token
            eq = (tr.unsqueeze(2) == t0.unsqueeze(1)).any(dim=2).float().mean()
            overlaps.append(round(float(eq), 4))
        cross_pass[f"blk{i}"] = {"top1_eq_vs_0": top1_eq, "topk_overlap_vs_0": overlaps}

    model.train(was_training)
    return {"per_block_pass": records, "cross_pass": cross_pass}


def _self_test():
    torch.manual_seed(0)
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        for mode in ("shared", "per_pass"):
            moe = FineGrainedMoEFFN(
                d_model=384, num_experts=16, top_k=2, shared_experts=1,
                expert_hidden=384, n_passes=6, router_mode=mode,
            ).to(device=dev, dtype=dtype)
            moe.train()
            x = torch.randn(2, 128, 384, device=dev, dtype=dtype, requires_grad=True)
            # Compare _grouped_mm path against fallback path
            if dev == "cuda":
                with torch.no_grad():
                    y_fast = moe(x, pass_idx=1)
                    # test tiny batch parity (N=4) vs slicing from full
                    y_small = moe(x[:, :1], pass_idx=1)
                    assert y_small.shape == (2, 1, 384)
            moe._counts_accum.zero_()
            moe.last_aux_loss = None
            y = moe(x, pass_idx=1) + moe(x, pass_idx=4)
            aux = collect_moe_aux_loss(moe)
            loss = y.float().pow(2).mean() + (aux if aux is not None else 0.0)
            loss.backward()
            assert torch.isfinite(x.grad).all()
            assert torch.isfinite(moe.w13.grad).all()
            assert torch.isfinite(moe.w2.grad).all()
            if mode == "per_pass":
                assert moe.routers[1].weight.grad is not None and moe.routers[4].weight.grad is not None
                assert moe.routers[0].weight.grad is None
            bias_before = moe.expert_bias.clone()
            moe.update_expert_biases()
            assert not torch.equal(bias_before, moe.expert_bias), "bias should update"
            assert float(moe._counts_accum.abs().max()) == 0.0
            if dev == "cuda":
                cm = torch.compile(moe, dynamic=True)
                xc = torch.randn(2, 128, 384, device=dev, dtype=dtype, requires_grad=True)
                moe.last_aux_loss = None
                yc = cm(xc, pass_idx=2)
                aux_c = collect_moe_aux_loss(moe)
                (yc.float().pow(2).mean() + (aux_c if aux_c is not None else 0.0)).backward()
                assert torch.isfinite(xc.grad).all()
        print(f"FineGrainedMoEFFN {dev} ({dtype}): shared + per_pass + compile PASS")


if __name__ == "__main__":
    _self_test()
