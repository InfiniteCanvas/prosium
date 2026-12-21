"""Fine-grained Switch/DeepSeek/MiniMax-M4 style SwiGLU MoE FFN with optional per-pass routers."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnet_ops import FFN


class FineGrainedMoEFFN(nn.Module):
    """Fine-grained SwiGLU MoE FFN compatible with HNetV5 looped blocks."""

    def __init__(
        self, d_model: int, num_experts: int = 16, top_k: int = 2, shared_experts: int = 1,
        expert_hidden: int = 384, n_passes: int = 1, router_mode: str = "shared",
        bias_lr: float = 1e-3, z_loss_weight: float = 1e-4, align: int = 128,
    ):
        super().__init__()
        assert num_experts >= 2 and 1 <= top_k <= num_experts and router_mode in ("shared", "per_pass")
        self.d_model, self.num_experts, self.top_k = int(d_model), int(num_experts), int(top_k)
        self.shared_experts, self.expert_hidden = int(shared_experts), int(expert_hidden)
        self.n_passes, self.router_mode = max(1, int(n_passes)), str(router_mode)
        self.bias_lr, self.z_loss_weight = float(bias_lr), float(z_loss_weight)

        self.shared_ffn = (
            FFN(self.d_model, hidden_dim=self.shared_experts * self.expert_hidden, align=align)
            if self.shared_experts > 0 else None
        )
        self.w13 = nn.Parameter(torch.empty(self.num_experts, self.d_model, 2 * self.expert_hidden))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, self.expert_hidden, self.d_model))

        n_r = 1 if self.router_mode == "shared" else self.n_passes
        if self.router_mode == "shared":
            self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
            self.routers = None
        else:
            self.router = None
            self.routers = nn.ModuleList([nn.Linear(self.d_model, self.num_experts, bias=False) for _ in range(n_r)])

        self.register_buffer("expert_bias", torch.zeros(n_r, self.num_experts, dtype=torch.float32))
        self.register_buffer("_counts_accum", torch.zeros(n_r, self.num_experts, dtype=torch.float32))
        self.last_aux_loss: torch.Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.w13, mean=0.0, std=0.02)
        nn.init.normal_(self.w2, mean=0.0, std=0.02)
        for r in ([self.router] if self.router is not None else list(self.routers)):
            nn.init.normal_(r.weight, mean=0.0, std=0.02)

    def _get_router(self, pass_idx: int) -> tuple[nn.Linear, int]:
        if self.router_mode == "shared":
            return self.router, 0
        p = min(max(int(pass_idx), 0), len(self.routers) - 1)
        return self.routers[p], p

    def _dispatch_routed(self, x_flat: torch.Tensor, topk: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        N, D = x_flat.shape
        K = self.top_k
        use_grouped = (
            x_flat.is_cuda and N >= 16 and hasattr(torch, "_grouped_mm")
            and (x_flat.dtype == torch.bfloat16 or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16))
        )
        if use_grouped:
            x_in = x_flat.to(torch.bfloat16)
            flat_e = topk.reshape(-1)
            order = flat_e.argsort(stable=True)
            offs = torch.bincount(flat_e, minlength=self.num_experts).to(torch.int32).cumsum(0).to(torch.int32)
            x_s = x_in.unsqueeze(1).expand(-1, K, -1).reshape(-1, D)[order].contiguous()
            a, b = torch._grouped_mm(x_s, self.w13.to(torch.bfloat16), offs=offs).chunk(2, dim=-1)
            y_s = torch._grouped_mm(F.silu(a) * b, self.w2.to(torch.bfloat16), offs=offs)
            y_s = y_s * weights.reshape(-1).to(y_s.dtype)[order].unsqueeze(-1)
            out_sorted = torch.zeros(N * K, D, device=x_in.device, dtype=y_s.dtype)
            out_sorted.index_copy_(0, order, y_s)
            return out_sorted.view(N, K, D).sum(dim=1).to(x_in.dtype)

        w13_sel, w2_sel = self.w13[topk].to(x_flat.dtype), self.w2[topk].to(x_flat.dtype)
        a, b = torch.einsum("nd,nkdh->nkh", x_flat, w13_sel).chunk(2, dim=-1)
        y_k = torch.einsum("nkh,nkhd->nkd", F.silu(a) * b, w2_sel)
        return (y_k * weights.to(y_k.dtype).unsqueeze(-1)).sum(dim=1)

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)
        router_mod, r_slot = self._get_router(pass_idx)
        logits = F.linear(x_flat.float(), router_mod.weight.float())
        probs = F.softmax(logits, dim=-1)
        _, topk = (probs + self.expert_bias[r_slot].unsqueeze(0)).topk(self.top_k, dim=-1)
        w_topk = probs.gather(-1, topk)
        w_topk = w_topk / w_topk.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        if self.training:
            self._counts_accum[r_slot].add_(torch.bincount(topk.detach().reshape(-1), minlength=self.num_experts).float())
            z_term = (self.z_loss_weight / self.n_passes) * (torch.logsumexp(logits, dim=-1) ** 2).mean()
            self.last_aux_loss = z_term if self.last_aux_loss is None else (self.last_aux_loss + z_term)
        else:
            self.last_aux_loss = None

        routed_out = self._dispatch_routed(x_flat, topk, w_topk)
        if self.shared_ffn is not None:
            routed_out = routed_out + self.shared_ffn(x_flat).to(routed_out.dtype)
        return routed_out.view(orig_shape)

    @torch.no_grad()
    def update_expert_biases(self):
        if self.bias_lr <= 0.0:
            self._counts_accum.zero_()
            return
        totals = self._counts_accum.sum(dim=-1, keepdim=True)
        err = (totals / float(self.num_experts)) - self._counts_accum
        self.expert_bias.add_(self.bias_lr * torch.sign(err) * (totals > 0).to(err.dtype))
        self.expert_bias.sub_(self.expert_bias.mean(dim=-1, keepdim=True))
        self._counts_accum.zero_()


@torch.no_grad()
def update_moe_biases(model: nn.Module):
    for m in model.modules():
        if isinstance(m, FineGrainedMoEFFN):
            m.update_expert_biases()


def collect_moe_aux_loss(model: nn.Module) -> torch.Tensor | None:
    tot = None
    for m in model.modules():
        if isinstance(m, FineGrainedMoEFFN) and m.last_aux_loss is not None:
            tot = m.last_aux_loss if tot is None else (tot + m.last_aux_loss)
            m.last_aux_loss = None
    return tot


@torch.no_grad()
def moe_routing_stats(model, x_bytes: torch.Tensor) -> dict:
    from common import amp_ctx
    inner = model.inner
    was_training = model.training
    model.eval()
    moes = [(i, blk.ffn) for i, blk in enumerate(inner.blocks) if isinstance(blk.ffn, FineGrainedMoEFFN)]
    if not moes:
        model.train(was_training)
        return {}
    captured = {}
    hook = inner.register_forward_pre_hook(lambda _m, inp: captured.setdefault("z", inp[0].detach()) and None)
    try:
        with amp_ctx(x_bytes.device):
            model(x_bytes)
    finally:
        hook.remove()
    z = captured["z"]
    records, pass_topk = {i: {} for i, _ in moes}, {i: {} for i, _ in moes}
    with amp_ctx(x_bytes.device):
        x = inner.in_norm(inner.proj_in(z)) if inner.use_proj else inner.pad(z)
        for blk in inner.pre_blocks:
            x = blk(x)
        m = F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x
        x_read = inner.input_proj(x) if inner.input_proj is not None else None
        sharing, cap, n_passes = inner.kv_sharing and any(inner.is_attn), None, int(inner.gate.shape[0])
        for r in range(n_passes):
            alpha = torch.sigmoid(inner.input_mix_logit).to(m.dtype) if (inner.input_mix and r > 0) else None
            m_in = ((1.0 - alpha) * m + alpha * x) if alpha is not None else m
            h_in = inner.loop_norm(m_in) + inner.loop_pos[r] + (x_read if x_read is not None else 0)
            out = h_in
            for i, blk in enumerate(inner.blocks):
                if r == 0 and sharing and inner.is_attn[i]:
                    blk.attn._capture = {}
                shared = cap[i] if (r > 0 and cap is not None and inner.is_attn[i]) else None
                win = None if (r == 0 or not sharing or not inner.is_attn[i]) else inner.local_window
                out = out + (blk.attn(blk.norm1(out), shared=shared, window_override=win) * (blk.ls1 if blk.ls1 is not None else 1))
                n2 = blk.norm2(out)
                if isinstance(blk.ffn, FineGrainedMoEFFN):
                    rmod, rslot = blk.ffn._get_router(r)
                    probs = F.softmax(F.linear(n2.reshape(-1, blk.ffn.d_model).float(), rmod.weight.float()), dim=-1)
                    _, topk = (probs + blk.ffn.expert_bias[rslot].unsqueeze(0)).topk(blk.ffn.top_k, dim=-1)
                    cnt = torch.bincount(topk.reshape(-1), minlength=blk.ffn.num_experts).float()
                    frac = cnt / cnt.sum().clamp_min(1.0)
                    ent = float(-(probs * probs.clamp_min(1e-12).log()).sum(-1).mean())
                    records[i][r] = {
                        "min_load": round(float(frac.min()), 5), "max_load": round(float(frac.max()), 5),
                        "load_cv": round(float(frac.std(unbiased=False) / frac.mean().clamp_min(1e-8)), 4),
                        "entropy": round(ent, 4), "max_entropy": round(math.log(blk.ffn.num_experts), 4),
                    }
                    pass_topk[i][r] = topk.cpu()
                    f = blk.ffn(n2, pass_idx=r)
                else:
                    f = blk.ffn(n2)
                out = out + (f * blk.ls2 if blk.ls2 is not None else f)
            if r == 0 and sharing:
                cap = [((c["k"], c["v"], c["pos"]) if inner.is_attn[i] else None) for i, blk in enumerate(inner.blocks) for c in ([blk.attn._capture] if inner.is_attn[i] else [None])]
                for i, blk in enumerate(inner.blocks):
                    if inner.is_attn[i]:
                        blk.attn._capture = None
            delta = out - h_in
            if inner.orthogonal_write:
                hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
            if inner.write_norm:
                delta = F.rms_norm(delta, (delta.shape[-1],))
            m = m + inner.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
    cross_pass = {
        f"blk{i}": {
            "top1_eq_vs_0": [round(float((pass_topk[i][r][:, 0] == pass_topk[i][0][:, 0]).float().mean()), 4) for r in range(1, n_passes)],
            "topk_overlap_vs_0": [round(float((pass_topk[i][r].unsqueeze(2) == pass_topk[i][0].unsqueeze(1)).any(dim=2).float().mean()), 4) for r in range(1, n_passes)],
        }
        for i, _ in moes
    }
    model.train(was_training)
    return {"per_block_pass": records, "cross_pass": cross_pass}


def _self_test():
    torch.manual_seed(0)
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        for mode in ("shared", "per_pass"):
            moe = FineGrainedMoEFFN(384, 16, 2, 1, 384, n_passes=6, router_mode=mode).to(device=dev, dtype=dtype).train()
            x = torch.randn(2, 128, 384, device=dev, dtype=dtype, requires_grad=True)
            if dev == "cuda":
                with torch.no_grad():
                    assert moe(x[:, :1], pass_idx=1).shape == (2, 1, 384)
            moe._counts_accum.zero_()
            moe.last_aux_loss = None
            y = moe(x, pass_idx=1) + moe(x, pass_idx=4)
            aux = collect_moe_aux_loss(moe)
            (y.float().pow(2).mean() + (aux if aux is not None else 0.0)).backward()
            assert torch.isfinite(x.grad).all() and torch.isfinite(moe.w13.grad).all() and torch.isfinite(moe.w2.grad).all()
            if mode == "per_pass":
                assert moe.routers[1].weight.grad is not None and moe.routers[0].weight.grad is None
            bias_before = moe.expert_bias.clone()
            moe.update_expert_biases()
            assert not torch.equal(bias_before, moe.expert_bias) and float(moe._counts_accum.abs().max()) == 0.0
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
