"""Manifold-Constrained Hyper-Connections (mHC) for `InnerLoopedNet` (Stage 3b).

Expands the single inner residual stream `[B, M, D]` into `C` streams `[B, M, C, D]`
with per-pass low-rank dynamic read (`H_pre`), write (`H_post`), and Sinkhorn-Knopp
doubly stochastic cross-stream mixing (`H_res`) before collapsing back with learned
softmax exit weights (`exit_logits`).

Log-space Sinkhorn-Knopp guarantees `H_res` is doubly stochastic (`row_sum == col_sum == 1`,
`spectral_norm <= 1`) across depth `R` without norm blow-up.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Project `logits [..., C, C]` onto the Birkhoff polytope in log-space fp32."""
    log_m = logits.float()
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class InnerHyperConnection(nn.Module):
    """Per-pass low-rank mHC routing over `hc_count` inner residual streams."""

    def __init__(
        self,
        d_model: int,
        n_passes: int,
        hc_count: int = 4,
        lowrank: int = 32,
        sinkhorn_iters: int = 10,
    ):
        super().__init__()
        assert d_model > 0 and n_passes >= 1
        assert hc_count > 1 and lowrank > 0 and sinkhorn_iters >= 1
        self.d_model = int(d_model)
        self.n_passes = int(n_passes)
        self.hc_count = int(hc_count)
        self.lowrank = int(lowrank)
        self.sinkhorn_iters = int(sinkhorn_iters)

        self.norm = nn.RMSNorm(self.d_model)
        out_dim = self.hc_count * self.hc_count + 2 * self.hc_count
        self.down = nn.ModuleList(
            [nn.Linear(self.d_model, self.lowrank, bias=False) for _ in range(self.n_passes)]
        )
        self.up = nn.ModuleList(
            [nn.Linear(self.hc_count * self.lowrank, out_dim, bias=False) for _ in range(self.n_passes)]
        )
        for m in list(self.down) + list(self.up):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

        self.alpha_pre = nn.Parameter(torch.full((self.n_passes,), 0.05))
        self.alpha_post = nn.Parameter(torch.full((self.n_passes,), 0.05))
        self.alpha_res = nn.Parameter(torch.full((self.n_passes,), 0.05))
        b_pre_init = torch.zeros(self.n_passes, self.hc_count)
        b_post_init = torch.full((self.n_passes, self.hc_count), -0.5)
        for r in range(self.n_passes):
            b_pre_init[r, r % self.hc_count] = 1.5
            b_post_init[r, r % self.hc_count] = 1.5
        self.b_pre = nn.Parameter(b_pre_init)
        self.b_post = nn.Parameter(b_post_init)
        self.b_res = nn.Parameter(
            4.0 * torch.eye(self.hc_count).unsqueeze(0).repeat(self.n_passes, 1, 1)
        )
        self.exit_logits = nn.Parameter(torch.zeros(self.hc_count))

        for p in (
            self.alpha_pre,
            self.alpha_post,
            self.alpha_res,
            self.b_pre,
            self.b_post,
            self.b_res,
            self.exit_logits,
        ):
            p._no_weight_decay = True

    def expand(self, x: torch.Tensor) -> torch.Tensor:
        """Broadcast `[B, M, D]` -> `[B, M, C, D]`."""
        return x.unsqueeze(2).expand(-1, -1, self.hc_count, -1)

    def routing(self, H: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(H_pre, H_post, H_res)` in fp32 for pass `r`."""
        B, M, C, _ = H.shape
        Hn = self.norm(H)
        u = self.down[r](Hn).reshape(B, M, C * self.lowrank)
        dyn = self.up[r](u).float()
        d_pre, d_post, d_res = dyn.split((C, C, C * C), dim=-1)
        d_res = d_res.view(B, M, C, C)

        H_pre = F.softmax(self.alpha_pre[r].float() * d_pre + self.b_pre[r].float(), dim=-1)
        H_post = 2.0 * torch.sigmoid(self.alpha_post[r].float() * d_post + self.b_post[r].float())
        H_res = sinkhorn_knopp(
            self.alpha_res[r].float() * d_res + self.b_res[r].float(),
            iters=self.sinkhorn_iters,
        )
        return H_pre, H_post, H_res

    def read(self, H: torch.Tensor, H_pre: torch.Tensor) -> torch.Tensor:
        """Weighted read `[B, M, C, D]` -> `[B, M, D]`."""
        return torch.einsum("bmc,bmcd->bmd", H_pre.to(H.dtype), H)

    def write(
        self,
        H: torch.Tensor,
        step: torch.Tensor,
        H_post: torch.Tensor,
        H_res: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Apply gated residual mix + write (`active` in `{0, 1}` avoids graph breaks)."""
        H_mixed = torch.einsum("bmij,bmjd->bmid", H_res.to(H.dtype), H)
        delta_h = (H_mixed - H) + H_post.to(H.dtype).unsqueeze(-1) * step.unsqueeze(2)
        return H + active * delta_h

    def collapse(self, H: torch.Tensor) -> torch.Tensor:
        """Softmax-weighted stream collapse `[B, M, C, D]` -> `[B, M, D]`."""
        w = F.softmax(self.exit_logits.float(), dim=0).to(H.dtype)
        return torch.einsum("c,bmcd->bmd", w, H)
