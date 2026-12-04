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


if _HAVE_TRITON:

    @triton.jit
    def _smooth_fwd_kernel(
        x_ptr,
        p_ptr,
        z_ptr,
        M: tl.constexpr,
        D: tl.constexpr,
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
        M: tl.constexpr,
        D: tl.constexpr,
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

    class _SmoothChunksFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
            x_f = x.float().contiguous()
            p_f = p_starts.float().contiguous()
            B, M, D = x_f.shape
            if M == 0:
                ctx.save_for_backward(x_f, p_f, x_f)
                return x_f.new_zeros(B, 0, D)

            z = torch.empty_like(x_f)
            BLOCK_D = 256
            grid = (B, triton.cdiv(D, BLOCK_D))
            _smooth_fwd_kernel[grid](
                x_f,
                p_f,
                z,
                M=M,
                D=D,
                stride_xb=x_f.stride(0),
                stride_xm=x_f.stride(1),
                stride_pb=p_f.stride(0),
                stride_pm=p_f.stride(1),
                BLOCK_D=BLOCK_D,
            )
            ctx.save_for_backward(x_f, p_f, z)
            return z

        @staticmethod
        def backward(ctx, gz: torch.Tensor):
            x_f, p_f, z = ctx.saved_tensors
            B, M, D = x_f.shape
            if M == 0:
                return torch.zeros_like(x_f), torch.zeros_like(p_f)

            gz_f = gz.float().contiguous()
            gx = torch.empty_like(x_f)
            BLOCK_D = 256
            n_d_blocks = triton.cdiv(D, BLOCK_D)
            gp_part = torch.empty((B, n_d_blocks, M), device=x_f.device, dtype=torch.float32)
            grid = (B, n_d_blocks)
            _smooth_bwd_kernel[grid](
                x_f,
                p_f,
                z,
                gz_f,
                gx,
                gp_part,
                M=M,
                D=D,
                stride_xb=x_f.stride(0),
                stride_xm=x_f.stride(1),
                stride_pb=p_f.stride(0),
                stride_pm=p_f.stride(1),
                stride_gpb=gp_part.stride(0),
                stride_gpk=gp_part.stride(1),
                BLOCK_D=BLOCK_D,
            )
            gp = gp_part[:, 0, :] if n_d_blocks == 1 else gp_part.sum(dim=1)
            return gx, gp


def smooth_chunks_fast(x: torch.Tensor, p_starts: torch.Tensor) -> torch.Tensor:
    """Fused Triton EMA smoothing on CUDA; exact Python fallback on CPU."""
    if _HAVE_TRITON and x.is_cuda:
        return _SmoothChunksFn.apply(x, p_starts)
    return smooth_chunks_ref(x, p_starts)
