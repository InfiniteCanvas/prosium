"""Fused Triton forward and exact reverse-pass backward for H-Net EMA chunk smoothing.

Computes in FP32:
    z[:, m] = p[:, m:m+1] * x[:, m] + (1 - p[:, m:m+1]) * z[:, m-1]   (with z[:, -1] = 0)

Exact reverse-mode gradient (zero divisions, zero logs/exps -> safe at p=0 and p=1):
    g_tot  = gz[:, m] + g_next
    gx[:, m] = p[:, m:m+1] * g_tot
    gp[:, m] = sum_d( g_tot * (x[:, m] - z[:, m-1]) )
    g_next = (1 - p[:, m:m+1]) * g_tot
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAVE_TRITON = False


def smooth_chunks_ref(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
    """Reference Python recurrence in FP32."""
    x = x.float()
    p64 = p_starts.float()
    B, M, D = x.shape
    prev = x.new_zeros(B, D)
    outs = []
    for m in range(M):
        pm = p64[:, m : m + 1]
        prev = pm * x[:, m] + (1.0 - pm) * prev
        outs.append(prev)
    return torch.stack(outs, dim=1) if M > 0 else x.new_zeros(B, 0, D)


def smooth_chunks_bwd_ref(
    x: torch.Tensor, p_starts: torch.Tensor, z: torch.Tensor, gz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference Python reverse-mode backward in FP32."""
    x_f = x.float()
    p_f = p_starts.float()
    z_f = z.float()
    gz_f = gz.float()
    B, M, D = x_f.shape
    gx = torch.zeros_like(x_f)
    gp = torch.zeros_like(p_f)
    g_next = x_f.new_zeros(B, D)
    for m in range(M - 1, -1, -1):
        pm = p_f[:, m : m + 1]
        g_tot = gz_f[:, m] + g_next
        gx[:, m] = pm * g_tot
        z_prev = z_f[:, m - 1] if m > 0 else x_f.new_zeros(B, D)
        gp[:, m] = (g_tot * (x_f[:, m] - z_prev)).sum(dim=-1)
        g_next = (1.0 - pm) * g_tot
    return gx.to(x.dtype), gp.to(p_starts.dtype)


if _HAVE_TRITON:

    @triton.jit
    def _smooth_fwd_kernel(
        x_ptr,
        p_ptr,
        z_ptr,
        M,
        D,
        stride_xb,
        stride_xm,
        stride_pb,
        stride_pm,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        x_base = x_ptr + b * stride_xb + offs_d
        z_base = z_ptr + b * stride_xb + offs_d
        p_base = p_ptr + b * stride_pb

        prev = tl.zeros([BLOCK_D], dtype=tl.float32)
        for m in range(M):
            pm = tl.load(p_base + m * stride_pm).to(tl.float32)
            xm = tl.load(x_base + m * stride_xm, mask=mask_d, other=0.0).to(tl.float32)
            prev = pm * xm + (1.0 - pm) * prev
            tl.store(z_base + m * stride_xm, prev, mask=mask_d)

    @triton.jit
    def _smooth_bwd_kernel(
        x_ptr,
        p_ptr,
        z_ptr,
        gz_ptr,
        gx_ptr,
        gp_part_ptr,
        M,
        D,
        stride_xb,
        stride_xm,
        stride_pb,
        stride_pm,
        stride_gpb,
        stride_gpk,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        x_base = x_ptr + b * stride_xb + offs_d
        z_base = z_ptr + b * stride_xb + offs_d
        gz_base = gz_ptr + b * stride_xb + offs_d
        gx_base = gx_ptr + b * stride_xb + offs_d
        p_base = p_ptr + b * stride_pb
        gp_base = gp_part_ptr + b * stride_gpb + d_blk * stride_gpk

        g_next = tl.zeros([BLOCK_D], dtype=tl.float32)
        for step in range(M):
            m = M - 1 - step
            pm = tl.load(p_base + m * stride_pm).to(tl.float32)
            gzm = tl.load(gz_base + m * stride_xm, mask=mask_d, other=0.0).to(tl.float32)
            xm = tl.load(x_base + m * stride_xm, mask=mask_d, other=0.0).to(tl.float32)

            g_tot = gzm + g_next
            gx_m = pm * g_tot
            tl.store(gx_base + m * stride_xm, gx_m, mask=mask_d)

            if m > 0:
                z_prev = tl.load(z_base + (m - 1) * stride_xm, mask=mask_d, other=0.0).to(tl.float32)
            else:
                z_prev = tl.zeros([BLOCK_D], dtype=tl.float32)

            diff = tl.where(mask_d, g_tot * (xm - z_prev), 0.0)
            gp_val = tl.sum(diff, axis=0)
            tl.store(gp_base + m, gp_val)

            g_next = (1.0 - pm) * g_tot

    @torch.library.triton_op("prosium::smooth_chunks", mutates_args={})
    def smooth_chunks_op(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
        x_f = x.float().contiguous()
        p_f = p_starts.float().contiguous()
        B, M, D = x_f.shape
        z = torch.empty_like(x_f)
        if M > 0:
            BLOCK_D = 256
            grid = lambda meta: (B, triton.cdiv(D, meta["BLOCK_D"]))
            torch.library.wrap_triton(_smooth_fwd_kernel)[grid](
                x_f,
                p_f,
                z,
                M,
                D,
                x_f.stride(0),
                x_f.stride(1),
                p_f.stride(0),
                p_f.stride(1),
                BLOCK_D=BLOCK_D,
            )
        return z

    @smooth_chunks_op.register_kernel("cpu")
    def _smooth_chunks_cpu(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
        return smooth_chunks_ref(x, p_starts)

    @torch.library.triton_op("prosium::smooth_chunks_bwd", mutates_args={})
    def smooth_chunks_bwd_op(
        x: torch.Tensor, p_starts: torch.Tensor, z: torch.Tensor, gz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_f = x.float().contiguous()
        p_f = p_starts.float().contiguous()
        z_f = z.float().contiguous()
        gz_f = gz.float().contiguous()
        B, M, D = x_f.shape
        gx = torch.zeros_like(x_f)
        BLOCK_D = 256
        n_d_blocks = (D + BLOCK_D - 1) // BLOCK_D
        gp_part = torch.zeros((B, n_d_blocks, M), device=x_f.device, dtype=torch.float32)
        if M > 0:
            grid = lambda meta: (B, triton.cdiv(D, meta["BLOCK_D"]))
            torch.library.wrap_triton(_smooth_bwd_kernel)[grid](
                x_f,
                p_f,
                z_f,
                gz_f,
                gx,
                gp_part,
                M,
                D,
                x_f.stride(0),
                x_f.stride(1),
                p_f.stride(0),
                p_f.stride(1),
                gp_part.stride(0),
                gp_part.stride(1),
                BLOCK_D=BLOCK_D,
            )
        gp = gp_part.sum(dim=1)
        return gx.to(x.dtype), gp.to(p_starts.dtype)

    @smooth_chunks_bwd_op.register_kernel("cpu")
    def _smooth_chunks_bwd_cpu(
        x: torch.Tensor, p_starts: torch.Tensor, z: torch.Tensor, gz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return smooth_chunks_bwd_ref(x, p_starts, z, gz)

    def _smooth_setup_context(ctx, inputs, output):
        x, p_starts = inputs
        ctx.save_for_backward(x, p_starts, output)

    def _smooth_backward(ctx, gz: torch.Tensor):
        x, p_starts, z = ctx.saved_tensors
        return smooth_chunks_bwd_op(x, p_starts, z, gz)

    smooth_chunks_op.register_autograd(_smooth_backward, setup_context=_smooth_setup_context)


def smooth_chunks_fast(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
    """Fused Triton EMA smoothing (torch.library.triton_op); exact Python fallback if Triton absent."""
    if _HAVE_TRITON:
        return smooth_chunks_op(x, p_starts)
    return smooth_chunks_ref(x, p_starts)
