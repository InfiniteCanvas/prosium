"""H-NeNeNet — v5 from-scratch model: 2-stage dynamic chunking + a looped inner network.

Reference-faithful translation of goombalab/hnet (`hnet/models/hnet.py`,
`hnet/modules/isotropic.py`, `hnet/modules/dc.py`) with the Mamba-2 mixers replaced by
windowed attention — the same substitution hnet2.py makes (docs/hnet-2stage.md). The
differences from hnet2.py are each a fix for a measured failure, not a preference:

1. **Width changes use a learned zero padding + truncation**, exactly as the reference's
   `HNet.pad_dimension`: the child stage pads its input to its own width and truncates its
   output back to the parent width. hnet2 used bare `proj_in`/`proj_out` linears; findings
   §9 names those unnormalised projections as the defect that collapsed the inner path.

2. **Every sub-network ends in RMSNorm** (the reference's `Isotropic.rmsnorm`), so each
   stage's output is unit scale. hnet2 had no between-stage norm: the stream went
   0.021 → 0.007 RMS through the inner path (findings §9). Here it cannot.

3. **The stage residual is the reference `residual_func`**:
   `y = dechunk(main) * ste(p) + residual`, `residual = residual_proj(encoder_out)`,
   `residual_proj` zero-initialised. hnet2 used a full `y = d + h` skip, which let the
   model ignore the inner path (it did: 19% of its own input, findings §9).

4. **The dechunk weight is the reference STE**: `ste_func(p)` has forward 1.0 and backward
   `dp`; that is algebraically `p + (1-p).detach()`. This is the **v2** weight, which left
   invented names as one token (1.1% split). The v3/v4 "fix" to `w = p` inverted the name
   preference (100% split, v4-spec §15/§17). It was never the bug.

5. **The loop carries a fixed per-pass signal.** The reference has no loops; GLM-5.4 /
   SenseNova-Loop do. v4 measured that a *learned* per-pass inject is free to shrink and
   the passes then correlate 97–99.6% (v4-spec §14/§15). Here the signal is a buffer (not
   a Parameter, no weight decay) added after the loop norm, at `loop_pos_std` of the unit
   loop input, so it cannot be learned away. R=2; the gates are per-dimension and
   zero-init, as in v2/v3, and both gate means and cross-pass correlations are logged.

No donor, no tokenizer, no frozen weights: the whole stack trains jointly.
"""

from __future__ import annotations

from contextlib import nullcontext
import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import WindowedAttention
from moe import FineGrainedMoEFFN
from norms import make_rmsnorm
from sparse_msa2 import MSA2BlockSparseAttention
from smooth_triton import smooth_chunks_fast, smooth_chunks_ref
try:
    from attention_flex import FlexWindowedAttention, get_kv_block_mask
except Exception:                      # pragma: no cover
    FlexWindowedAttention = None
    get_kv_block_mask = None
try:
    from attention_msa2 import SharedKVMQAAttention
except Exception:                      # pragma: no cover
    SharedKVMQAAttention = None
try:
    from mixers import make_linear_mixer
except Exception:                      # pragma: no cover
    make_linear_mixer = None
from engram import ByteEngram, gather_chunk_hash_ids
from hyper_conn import InnerHyperConnection
from hnet import Router
from hnet2 import FFN, _heads, chunk, chunk_start_positions


@dataclass
class HNetV5Config:
    # number of dynamic-chunking stages (1 = stage0 -> inner; 2 = stage0 -> stage1 -> inner)
    n_stages: int = 2
    # widths: v5's scaled 2-stage H-Net (plan §1)
    d_outer: int = 512
    d_middle: int = 768
    d_inner: int = 1536

    # depths per sub-network
    outer_layers: int = 8
    middle_layers: int = 12
    inner_layers: int = 12
    decoder_layers: int = 8

    # loops at the innermost stage (GLM-5.4 / SenseNova-Loop element)
    inner_loops: int = 2

    window: int = 256            # stage-0 window (local mixing over bytes)
    # Stage 1's sequence is ~250 tokens, so a 256 window is *global* attention: six blocks
    # of it average all chunk representations together and collapse them to rank-1 (measured:
    # cos 0.999993, singular values 344 vs 1 after 300 steps; the router then only sees a
    # constant and its keep rate becomes 0 or 1). A small window keeps stage-1 mixing local.
    window_stage1: int = 32
    # LayerScale on the two residual branches (Touvron et al. / DeepNet residual scaling).
    # Stage-1's residual stream develops a large shared component and the per-token
    # variation disappears (measured cos 0.999993, sv ratio 344): six blocks of attention +
    # FFN with full-strength residual branches smooth the tokens together. A learnable
    # per-channel scale, initialised small, keeps the branches from dominating the residual
    # while still allowing the model to grow them. 0.0 disables it (plain reference block).
    layer_scale_init: float = 0.0
    # Running-mean centering. Measured on the real corpus: the stage-1 encoder output
    # develops a huge shared component (mean/token norm 0.99) that hides the per-token
    # variation (raw adjacent cos 0.99, but 0.31 after subtracting the batch mean). The
    # shared component changes as the network trains, so the centre is a running mean
    # buffer updated from training batches and frozen at eval/decode (a running statistic,
    # like a BatchNorm mean; decode stays exact because the buffer does not change in eval).
    center_stage1: bool = True
    center_inner: bool = False
    # Hybrid stack: 'A' = full attention, 'G' = the linear mixer named by mixer_kind.
    # The reference H-Net interleaves Mamba-2 and attention (m4 / T1m4); with mamba_ssm
    # unavailable we tested fla's GatedDeltaNet and GLA instead. "GGGA" = 3:1.
    mixer_kind: str = "attn"          # "attn" | "gdn" | "gla" | "mamba2"
    mixer_pattern: str = "A"
    # Inner-loop mixer cycle. The user's choice is 7 linear : 1 full attention, i.e.
    # "GGGGGGGA" (8-block cycle). The single attention layer stays GLOBAL (the exact
    # long-range path); the seven linear mixers provide the rest at linear cost. Use an
    # inner depth that is a multiple of 8 for the exact 7:1 ratio (8 blocks = 7 G + 1 A).
    inner_pattern: str = "A"
    # GLM-5.4 loop KV cache: pass 0 computes the full K/V; later passes reuse it as a
    # globally-shared stream and keep only their own sliding window of K/V. Training uses
    # the same attention pattern, so decoding is exact.
    loop_kv_sharing: bool = False
    loop_local_window: int = 8
    block_size: int = 1024

    # chunking rates. Stage 0 is BPE-matched (4.57 bytes/chunk). Stage 1 is deliberately
    # coarser (user decision 2026-11-27): keep 1/8 -> ~37 bytes per inner token, so a name
    # or a multi-word place can be ONE token at the level the looped net consumes.
    stage0_downsample_factor: float = 4.57
    stage1_downsample_factor: float = 8.0
    # Cartesia H-Net's ratio loss (their Eq. 10), weight 0.03 in all paper experiments.
    # It is the *only* chunk-rate objective: no offset controller, no separate rate MSE.
    ratio_loss_weight: float = 0.03
    # Tie the router's q and k projections (see hnet.Router). With separate projections
    # they converge to mutual orthogonality (measured: cos +0.0068 +/- 0.0055 on an
    # input whose own adjacent cosine is +0.776 +/- 0.630), which flattens p to a
    # constant (std 0.0028, 100% of positions within +/-0.05 of the cut) and turns the
    # hard boundary decision into a coin flip on a ~0.003 bias. Tied, p is read straight
    # off the input's adjacent cosine (std 0.3191) and the keep rate tracks the
    # representations instead of noise.
    router_tie_outer: bool = False
    router_tie_middle: bool = False
    # Initial value of the inner loop's per-dimension gate. Zero means the loop starts as
    # an exact identity on the residual stream (the v2/v3 choice), but the gate multiplies
    # the block output, so a shut gate also scales the inner blocks' gradient down.
    # Measured on the 4 KB run: the gate settled at ~0.02, so the inner blocks' gradient
    # was ~2% of the outer stack's, they trained 31% (outer: 72%), and zeroing the whole
    # inner stack changed held-out bpb by 0.04%. A non-zero init lets the blocks learn
    # fast enough for the loop to become useful; the gate stays learnable either way.
    inner_gate_init: float = 0.0
    # Blocks that frame the loop at the inner resolution: applied once before the
    # repeated passes and once after them. Inkling-2-Mini does exactly this - its config
    # has 24 layers with loop_config core_start 6 / core_end 18, i.e. 6 layers before
    # the looped core, 12 inside it (3 passes), 6 after. Our inner net had nothing at
    # its own resolution except the shared blocks, so every pass had to serve both the
    # input preparation and the readout with the same weights - and the gate that
    # multiplies them was shut (0.02), so the whole path was damped.
    # Middle stage's residual, which is what lets the inner net stay decorative. The
    # decoder gets residual_proj(encoder_state) - a linear projection of the full-resolution
    # encoder output - alongside the inner path's dechunked chunk vectors. Measured on the
    # 600-step checkpoint: cos(inner output, residual) = 0.78 at stage 1, the inner net gets
    # 0.03% of stage0's gradient, and both ablations (zero the inner output, replace it with
    # its own input) move the loss by 2.5e-4 nats. The cheap solution is to reproduce the
    # residual, so the loop never has to be load-bearing.
    #   residual_rank > 0 : bottleneck the projection (d_stage -> rank -> d_stage)
    #   residual_off      : drop it at this stage entirely
    # The loop's write-back, m += gate*(out - h_in). Measured on f6: the 12 blocks amplify
    # their input 193x while staying parallel to it (cos(out, h_in) = 0.9956), and because
    # the closing RMSNorm cancels a pure scale, that enormous amplification is invisible to
    # the loss - the loop had learned a scalar gain and was decorative (replacing it with
    # its own input cost 0.0007 nats). Removing the component of the write along h_in makes
    # scale useless: the loop can only move the representation by rotating it.
    # v2: the loop's state starts empty and is conditioned on the input at every pass,
    # so the representation must be BUILT by the blocks rather than inherited. In v1 the
    # state started as pad(z) ("input"), which made the output passthrough-dominated: the
    # blocks wrote small corrections the decoder could ignore, and the loop's parameters
    # took 0.1-0.2% of stage-0's gradient from step 5,000 on.
    # v5: adaptive computation time. Each position decides when to stop looping, inside
    # [inner_act_min, inner_loops]. With a fixed R the gradient is dominated by the easy
    # majority of tokens, so the cheapest global solution is one pass that suffices for
    # everything and the loop goes idle. A per-position halt with a cost per pass makes the
    # marginal pass valuable exactly where it helps.
    inner_act: bool = False
    inner_act_min: int = 1
    # Budget conditioning: the price is an INPUT to the halting head, sampled per batch from
    # [act_price_min, act_price_max] during training. That makes the head learn a family of
    # policies - one per price - instead of a single policy calibrated to a number that has
    # no meaning at deploy time. At inference the price is set explicitly, which is the dial.
    inner_act_cond: bool = False
    act_price_min: float = 0.002
    act_price_max: float = 0.05
    # Scalar stop counter, from the user: the stop parameter rides WITH the loop as a scalar
    # that enters at the loop input as 0 and is done at 1. Per pass a small head emits an
    # increment; the position halts when the running total reaches 1. Unlike a free halting
    # logit this cannot collapse to "always stop at the minimum" for free - stopping early
    # requires emitting large increments every pass, which is itself a visible choice.
    inner_stop_scalar: bool = False
    # Byte-reconstruction on the stage-1 chunk state. Eighth finding: the chunk the loop reads
    # does not carry its bytes (seed R-squared 0.025), because nothing ever required it to - the
    # byte head reads digits from stage 0's byte-level path, so the chunked path only ever had
    # to carry structure. This loss makes every byte in a chunk's span decodable from the chunk
    # state, conditioned on its offset. Then the loop has the operands, and only then is a pass
    # curve a measurement of the loop rather than of a reading failure upstream.
    # Byte lookback. Eighth finding: the chunk the loop reads does not carry its bytes, and
    # reconstruction could not make it. So give the loop the bytes by construction: for every
    # stage-1 chunk, a learned summary of the W bytes BEFORE its boundary is added to the loop's
    # input. The chunk state is what the chunk means; the lookback is what it says. Causal-safe
    # (only bytes behind the boundary), no auxiliary loss, nothing to fight the router.
    # Zero-initialised, so the model is unchanged at init and learns to use it.
    inner_lookback: int = 0
    chunk_recon: bool = False
    chunk_recon_weight: float = 0.5
    chunk_recon_max_offset: int = 64
    # Global stop: one counter for the whole window instead of one per position. The state is
    # mean-pooled over the sequence before the increment head, so the loop stops for every
    # token at once. That is the version that actually saves compute - per-position halting
    # only masks; it still runs every pass for every token.
    inner_stop_global: bool = False
    # Weighted vote: the window counter is a learned softmax-weighted mean over positions, so
    # tokens that are still working dominate the decision to stop. A plain mean lets the
    # easiest tokens veto stopping - their state is converged, their increment is tiny, and
    # they drag the average down while nothing is being computed.
    inner_stop_weighted: bool = False
    # Argmax voting: forward takes the single highest-poll position's state, backward uses
    # the softmax gradient (straight-through). Hard argmax alone would leave poll_head with
    # no gradient at all and let the selected token flip between passes; this keeps argmax's
    # semantics - the most-demanding token decides, so the loop errs toward quality - while
    # the selector still learns. act_poll_temp < 1 sharpens the soft direction.
    inner_stop_argmax: bool = False
    # Ramped floor on the pass count. Measured failure: with the counter free from step 0 it
    # collapsed to 1.00 passes within 200 steps, because at init the loop's random increments
    # add noise and halting immediately lowers the loss. The option to skip the loop is taken
    # whenever compute is not yet useful, and then it never becomes useful. So the floor
    # starts at the maximum and decays: the loop is forced to run while it learns to be worth
    # running, and only then is skipping allowed.
    act_min_final: int = 1
    # Convergence-trained halting. The ponder cost cannot work in training (skipping a useless
    # loop lowers the loss, so the cheapest policy is always to stop) and does not exist at
    # deployment at all. So the halt signal is instead trained against a self-supervised
    # target: the relative change in the loop state between this pass and the next. A state
    # still moving has not converged, and that is measurable at inference from the loop alone.
    # Correctness-gated halting, from the user: do not stop looping while the answer is wrong,
    # and do not depend on the loss at deployment. In training the target comes from whether
    # the window is actually answered correctly; at deployment the head predicts it from the
    # loop state alone, so the deployed rule needs no labels and no loss.
    inner_stop_correctness: bool = False
    inner_stop_convergence: bool = False
    conv_tau: float = 0.15
    act_poll_temp: float = 1.0
    act_ponder_weight: float = 0.0
    inner_latent_init: str = "input"        # "input" | "zero"
    inner_input_each_pass: bool = False     # project the input into every pass's read
    inner_input_mix: bool = False           # Closing the Loop scalar input mix (1-a)*m + a*x
    inner_orthogonal_write: bool = False
    # Normalise the increment to unit RMS so the loop cannot express itself through scale.
    inner_write_norm: bool = False
    # v12b: channel projections on inner entry/exit + parameter-free state RMSNorm per pass.
    inner_proj: bool = False
    inner_state_norm: bool = False
    middle_residual_rank: int = 0
    middle_residual_off: bool = False
    inner_pre_blocks: int = 0
    inner_post_blocks: int = 0
    # Mixer cycle for the pre/post groups. The user chose the outer stack's "GGGA"
    # (3 GDN + 1 attention) as the smallest building block, so a framing group is a
    # whole GGGA cycle, not a single layer.
    inner_frame_pattern: str = "GGGA"
    # Reference blocks keep the residual stream in fp32 (residual_in_fp32=True) while the
    # mixers run in bf16. That numerical headroom is part of their training stability.
    residual_fp32: bool = True

    ffn_mult: float = 3.6
    ffn_align: int = 0
    chunk_bucket: int = 1
    flex_kv_sharing: bool = False

    # fixed per-pass loop signal, as a fraction of the unit loop input
    loop_pos_std: float = 0.10

    # Per-stage LR multipliers, applied DIRECTLY to the base rate: entry i is the multiplier
    # for stage i (0 = outer, 1 = middle, 2 = inner net + head). The reference's `lambda^s`
    # is "lambda for stage s" - a superscript label, not an exponent.
    #
    # This was compounded (`m *= lr_multipliers[i]` down the stack), which turns
    # (3.0, 1.7, 0.9) into 3.0 / 5.1 / 4.59 and *inverts* the intended ordering: the inner
    # net trained at 4.59x base while the outer stack trained at 3.0x. An external reviewer
    # caught this against arXiv:2507.07955 Appendix C. Every run before 2026-12-01 used the
    # compounded version. See docs/provenance.md item 9.7.
    lr_multipliers: tuple = (3.0, 1.7, 0.9)
    # training-speed option: windowed attention via flex_attention block masks (same
    # mask, ~2.7x faster on stage 0). Off by default; validated in attention_flex.py
    flex_attention: bool = False

    # ---- v10 (external review §4C): give the chunked path a consumer ----
    # Per-stage overrides so stage 0 can be demoted to a local codec. -1 / "" = inherit.
    stage0_pattern: str = ""
    stage0_window: int = -1
    stage0_encoder_layers: int = -1
    stage0_decoder_layers: int = -1
    # v10-b: a forward next-J-bytes head on the stage-1 output. The twin of chunk_recon, but
    # asking for the FUTURE (what the LM objective wants) through a route that does not pass
    # through the stage-0 decoder that has learned to ignore the chunked path.
    next_chunk_head: bool = False
    next_chunk_bytes: int = 8
    next_chunk_weight: float = 0.2

    # ---- Stage 3a (Qwen4-inspired hashed n-gram Engram memory) ----
    engram_mode: str = "none"            # "none" | "stage0" (E1) | "inner" (E2)
    engram_vocab_size: int = 262144
    engram_head_dim: int = 32
    engram_heads_per_ngram: int = 2
    engram_orders: tuple[int, ...] = (2, 3, 4, 6)
    engram_conv_kernel: int = 4

    # ---- Stage 3b (mHC 4-branch Hyper-Connections inside InnerLoopedNet) ----
    hc_count: int = 1
    hc_lowrank: int = 32
    hc_sinkhorn_iters: int = 10

    # ---- v17 (MiniMax M4 / MSA2 architectural upgrades; all default off for v16 parity) ----
    zero_centered_norm: bool = False
    qk_norm: bool = False
    qk_norm_wd: bool = False
    shared_kv_mqa: bool = False
    kv_heads: int = 1
    kv_rope_dim: int = 32
    kv_nope_dim: int = 96
    moe_experts: int = 0
    moe_top_k: int = 2
    moe_shared_experts: int = 1
    moe_expert_hidden: int = 384
    moe_router_mode: str = "shared"
    moe_bias_lr: float = 1e-3
    moe_z_loss_weight: float = 1e-4
    # ---- v17 Stage 3 (MSA2 Exp-Free Block-Sparse Indexer + Lookahead) ----
    msa2_sparse: bool = False
    msa2_block_len: int = 16
    msa2_pool_factor: int = 4
    msa2_idx_heads: int = 4
    msa2_idx_dim: int = 32
    msa2_local_blocks: int = 2
    msa2_top_k_blocks: int = 16
    msa2_lookahead: int = 1
    msa2_idx_loss_weight: float = 0.05

    @classmethod
    def small(cls) -> "HNetV5Config":
        """The confirmed v5-small run (user decision 2026-11-27): 96.0M params, R=4.

        256/448/768, 4 enc0 / 6 enc1 / 10 inner / 4 dec, looped 4x, stage-1 keep 0.125.
        Instantiated at 96.0M; positions per 1024 bytes: 1024 -> ~224 -> ~28.
        """
        return cls(
            d_outer=256, d_middle=448, d_inner=768,
            outer_layers=4, middle_layers=6, inner_layers=10, decoder_layers=4,
            inner_loops=4,
            window=256, block_size=1024,
            stage0_downsample_factor=4.57, stage1_downsample_factor=8.0,
            ratio_loss_weight=0.03, residual_fp32=True,
            ffn_mult=3.6, loop_pos_std=0.10,
            lr_multipliers=(3.0, 1.7, 0.9),
        )


def _amp_ctx():
    """bf16 autocast where available: fla's CUDA kernels require bf16 activations, and the
    trainer's training forward already runs under autocast, so eval/diagnostics must match."""
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _no_amp_ctx():
    """Disable autocast, for the fp32 residual projections (reference keeps them fp32)."""
    if torch.cuda.is_available():
        return torch.autocast("cuda", enabled=False)
    return nullcontext()


def chunk_fast(x, b, bucket: int = 1):
    """Vectorised equivalent of `hnet2.chunk` using trash-slot scatter (no `nonzero` sync).

    `b` is hard 0/1; returns (chunk_seq [B,tmax,D], index_map [B,T], tmax).
    """
    keep = b.bool()
    B, T, D = x.shape
    tmax = keep.sum(1).clamp_min(1).max().item()
    if bucket > 1:
        tmax = min(T, ((tmax + bucket - 1) // bucket) * bucket)
    torch._check(tmax >= 1)
    torch._check(tmax <= T)
    rank = torch.cumsum(keep.long(), dim=1) - 1
    idx = rank.clamp(min=0)
    dst = torch.where(keep & (rank >= 0) & (rank < tmax), rank, tmax)
    out = x.new_zeros(B, tmax + 1, D)
    out = out.scatter(1, dst.unsqueeze(-1).expand(-1, -1, D), x)[:, :tmax, :]
    return out, idx, tmax


def chunk_start_probs(p, b, n_chunks):
    """Boundary probability at each chunk's start, one value per chunk, padded to M."""
    keep = b.bool()
    rank = torch.cumsum(keep.long(), dim=1) - 1
    dst = torch.where(keep & (rank >= 0) & (rank < n_chunks), rank, n_chunks)
    out = p.new_ones((p.shape[0], n_chunks + 1))
    return out.scatter(1, dst, p)[:, :n_chunks]


def smooth_chunks(x, p_starts):
    """Reference smoothing module: zbar_m = P_m z_m + (1 - P_m) zbar_{m-1}.

    Note (why recurrence rather than triangular scan): differentiating a blockwise triangular
    exp scan through saturated P=1 boundaries caused NaNs in gradient w.r.t. P; the reverse
    recurrence is exact and NaN-free. Dispatches to Triton on CUDA (`smooth_triton.py`) and
    falls back to Python on CPU.
    """
    return smooth_chunks_fast(x, p_starts)

def ste_weight(p_sel):
    """Reference `STE` (hnet/models/hnet.py): forward 1.0, backward identity.

    Algebraically `p + (1 - p).detach()`: forward exactly 1, gradient dp. This is the
    reference H-Net's residual gate and the weight v2 trained with. It is NOT the
    `w = p` of v3/v4 — that confidence weighting was the change that made the router split
    invented names (v4-spec §17).
    """
    return p_sel + (1.0 - p_sel).detach()


def dechunk(x, idx, p, b):
    """Reference dechunking: smoothing module + confidence-weighted upsampler.

    1. smooth the chunk vectors over the chunk sequence with their start probabilities;
    2. expand each smoothed chunk vector over the positions it covers;
    3. multiply by STE(c_t), where c_t = p_t at a boundary and 1 - p_t otherwise
       (the router's confidence in its own decision; forward value 1).

    Cartesia's ablation is explicit that the smoothing module is what keeps the
    compression ratio stable; gathering chunk vectors directly (what we did before) is
    the "w/o smoothing" ablation.
    """
    x = x.float()
    p64 = p.float()
    p_starts = chunk_start_probs(p64, b, x.shape[1])
    zbar = smooth_chunks(x, p_starts)
    gathered = zbar.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    c = torch.where(b > 0.5, p64, 1.0 - p64)
    return ste_weight(c).unsqueeze(-1) * gathered


class RMSBlock(nn.Module):
    """Reference `Block`: RMSNorm pre-norm, mixer, RMSNorm pre-norm, SwiGLU MLP, residual."""

    def __init__(self, d_model: int, block_size: int, window: int, mult: float = 3.6,
                 flex: bool = False, ls_init: float = 0.0, mixer: str = "attn",
                 layer_idx: int | None = None, residual_fp32: bool = False,
                 ffn_align: int = 0, flex_kv_sharing: bool = False,
                 zero_centered_norm: bool = False, qk_norm: bool = False,
                 qk_norm_wd: bool = False, shared_kv_mqa: bool = False,
                 kv_heads: int = 1, kv_rope_dim: int = 32, kv_nope_dim: int = 96,
                 moe_experts: int = 0, moe_top_k: int = 2, moe_shared_experts: int = 1,
                 moe_expert_hidden: int = 384, moe_n_passes: int = 1,
                 moe_router_mode: str = "shared", moe_bias_lr: float = 1e-3,
                 moe_z_loss_weight: float = 1e-4,
                 msa2_sparse: bool = False, msa2_block_len: int = 16,
                 msa2_pool_factor: int = 4, msa2_idx_heads: int = 4,
                 msa2_idx_dim: int = 32, msa2_local_blocks: int = 2,
                 msa2_top_k_blocks: int = 16, msa2_idx_loss_weight: float = 0.05):
        super().__init__()
        self.residual_fp32 = residual_fp32
        self.norm1 = make_rmsnorm(
            d_model, zero_centered=zero_centered_norm, allow_wd=zero_centered_norm
        )
        self.mixer_kind = mixer
        if mixer != "attn":
            if make_linear_mixer is None:
                raise RuntimeError("fla mixers unavailable")
            self.attn = make_linear_mixer(mixer, d_model, layer_idx=layer_idx)
        elif msa2_sparse and window < 0:
            self.attn = MSA2BlockSparseAttention(
                d_model, _heads(d_model), max(block_size, 8192),
                window=window, qk_norm=qk_norm, zero_centered_norm=zero_centered_norm,
                qk_norm_wd=qk_norm_wd, shared_kv_mqa=shared_kv_mqa,
                kv_heads=kv_heads, kv_rope_dim=kv_rope_dim, kv_nope_dim=kv_nope_dim,
                block_len=msa2_block_len, pool_factor=msa2_pool_factor,
                idx_heads=msa2_idx_heads, idx_dim=msa2_idx_dim,
                local_blocks=msa2_local_blocks, top_k_blocks=msa2_top_k_blocks,
                idx_loss_weight=msa2_idx_loss_weight,
            )
        elif shared_kv_mqa and window < 0:
            if SharedKVMQAAttention is None:
                raise RuntimeError("SharedKVMQAAttention unavailable")
            self.attn = SharedKVMQAAttention(
                d_model, _heads(d_model), max(block_size, 2048),
                kv_heads=kv_heads, kv_rope_dim=kv_rope_dim, kv_nope_dim=kv_nope_dim,
                window=window, qk_norm=qk_norm, zero_centered_norm=zero_centered_norm,
                qk_norm_wd=qk_norm_wd, flex_kv_sharing=flex_kv_sharing,
            )
        else:
            # flex only pays off for genuinely local masks; a 4-token window has almost no
            # masked-out blocks and its varying T caused torch.compile to hit the recompile
            # limit and fall back to the unfused path (measured warning). Use it for the
            # stage-0 window and keep the small-window/global layers on the base module,
            # unless flex_kv_sharing is explicitly enabled for loop passes r >= 1.
            use_flex = flex and FlexWindowedAttention is not None and (
                window >= 16 or flex_kv_sharing
            )
            cls = FlexWindowedAttention if use_flex else WindowedAttention
            # Global layers are position-capped at their trained range; allow a little
            # headroom so evaluation prompts (e.g. the recall probe's ~1070-byte prompt)
            # are not rejected by the cap.
            attn_block = block_size if window > 0 else max(block_size, 2048)
            if use_flex and flex_kv_sharing and window < 0:
                self.attn = cls(d_model, _heads(d_model), attn_block, window=window,
                                qk_norm=qk_norm, zero_centered_norm=zero_centered_norm,
                                qk_norm_wd=qk_norm_wd, flex_kv_sharing=True)
            else:
                self.attn = cls(d_model, _heads(d_model), attn_block, window=window,
                                qk_norm=qk_norm, zero_centered_norm=zero_centered_norm,
                                qk_norm_wd=qk_norm_wd)
        self.norm2 = make_rmsnorm(
            d_model, zero_centered=zero_centered_norm, allow_wd=zero_centered_norm
        )
        if moe_experts > 0:
            self.ffn = FineGrainedMoEFFN(
                d_model,
                num_experts=moe_experts,
                top_k=moe_top_k,
                shared_experts=moe_shared_experts,
                expert_hidden=moe_expert_hidden,
                n_passes=moe_n_passes,
                router_mode=moe_router_mode,
                bias_lr=moe_bias_lr,
                z_loss_weight=moe_z_loss_weight,
                align=ffn_align,
            )
        else:
            self.ffn = FFN(d_model, mult, align=ffn_align)
        self.ls1 = self.ls2 = None
        if ls_init > 0:
            self.ls1 = nn.Parameter(torch.full((d_model,), float(ls_init)))
            self.ls2 = nn.Parameter(torch.full((d_model,), float(ls_init)))

    def forward(self, x, cache=None, shared=None, window_override=None,
                return_kv: bool = False, pass_idx: int = 0, lookahead_x=None):
        _la = {"lookahead_x": lookahead_x} if isinstance(self.attn, MSA2BlockSparseAttention) else {}
        if self.residual_fp32:
            residual = x.float()
            attn_out = self.attn(self.norm1(residual), cache=cache, shared=shared,
                                 window_override=window_override, return_kv=return_kv, **_la)
            if return_kv:
                a, kv_cap = attn_out
                a = a.float()
            else:
                a, kv_cap = attn_out.float(), None
            residual = residual + (a * self.ls1 if self.ls1 is not None else a)
            f = self.ffn(self.norm2(residual), pass_idx=pass_idx).float()
            out = residual + (f * self.ls2 if self.ls2 is not None else f)
            return (out, kv_cap) if return_kv else out
        attn_out = self.attn(self.norm1(x), cache=cache, shared=shared,
                             window_override=window_override, return_kv=return_kv, **_la)
        if return_kv:
            a, kv_cap = attn_out
        else:
            a, kv_cap = attn_out, None
        x = x + (a * self.ls1 if self.ls1 is not None else a)
        f = self.ffn(self.norm2(x), pass_idx=pass_idx)
        x = x + (f * self.ls2 if self.ls2 is not None else f)
        return (x, kv_cap) if return_kv else x


class PadTo(nn.Module):
    """Reference `pad_dimension`: a learned zero-initialised vector appended to reach the
    child stage's width. The child truncates its output back to this module's input width."""

    def __init__(self, d_from: int, d_to: int):
        super().__init__()
        if d_to < d_from:
            raise ValueError(f"cannot pad down: {d_from} -> {d_to}")
        self.delta = d_to - d_from
        if self.delta:
            self.pad = nn.Parameter(torch.zeros(self.delta))
        else:
            self.pad = None

    def forward(self, x):
        if self.pad is None:
            return x
        return torch.cat([x, self.pad.to(x.dtype).expand(*x.shape[:-1], self.delta)], dim=-1)


def inner_block_kinds(pattern: str, linear_kind: str, n: int) -> list[str]:
    """Expand an inner mixer cycle ("GGGGGGGA") to n block kinds."""
    pattern = pattern or "A"
    return ["attn" if pattern[i % len(pattern)].upper() == "A" else linear_kind
            for i in range(n)]


class InnerLoopedNet(nn.Module):
    """Innermost stage: shared blocks applied R times, gated, then RMSNorm + truncation."""

    def __init__(self, cfg: HNetV5Config, d_parent: int):
        super().__init__()
        self.d_parent = d_parent
        self.d = cfg.d_inner
        self.residual_fp32 = bool(cfg.residual_fp32)
        self.kv_sharing = cfg.loop_kv_sharing
        self.local_window = cfg.loop_local_window
        self.use_proj = bool(getattr(cfg, "inner_proj", False))
        self.state_norm = bool(getattr(cfg, "inner_state_norm", False))
        if self.use_proj:
            self.pad = None
            self.proj_in = nn.Linear(d_parent, self.d, bias=False)
            self.in_norm = make_rmsnorm(
                self.d, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm
            )
            self.proj_out = nn.Linear(self.d, d_parent, bias=False)
        else:
            self.pad = PadTo(d_parent, self.d)
            self.proj_in = None
            self.in_norm = None
            self.proj_out = None
        pattern = cfg.inner_pattern or "A"
        kinds = inner_block_kinds(pattern, cfg.mixer_kind, cfg.inner_layers)
        self.is_attn = [k == "attn" for k in kinds]
        self.has_msa2 = bool(getattr(cfg, "msa2_sparse", False))
        self.msa2_lookahead = int(getattr(cfg, "msa2_lookahead", 1))
        _idx_w = float(getattr(cfg, "msa2_idx_loss_weight", 0.05)) / max(1, int(cfg.inner_loops))
        blocks = [RMSBlock(
            self.d, cfg.block_size, -1, cfg.ffn_mult, flex=cfg.flex_attention,
            ls_init=cfg.layer_scale_init, mixer=k, layer_idx=i,
            residual_fp32=cfg.residual_fp32, ffn_align=cfg.ffn_align,
            flex_kv_sharing=bool(getattr(cfg, "flex_kv_sharing", False) and cfg.loop_kv_sharing),
            zero_centered_norm=cfg.zero_centered_norm, qk_norm=cfg.qk_norm,
            qk_norm_wd=cfg.qk_norm_wd, shared_kv_mqa=cfg.shared_kv_mqa,
            kv_heads=cfg.kv_heads, kv_rope_dim=cfg.kv_rope_dim, kv_nope_dim=cfg.kv_nope_dim,
            moe_experts=cfg.moe_experts, moe_top_k=cfg.moe_top_k,
            moe_shared_experts=cfg.moe_shared_experts, moe_expert_hidden=cfg.moe_expert_hidden,
            moe_n_passes=cfg.inner_loops, moe_router_mode=cfg.moe_router_mode,
            moe_bias_lr=cfg.moe_bias_lr, moe_z_loss_weight=cfg.moe_z_loss_weight,
            msa2_sparse=self.has_msa2,
            msa2_block_len=int(getattr(cfg, "msa2_block_len", 16)),
            msa2_pool_factor=int(getattr(cfg, "msa2_pool_factor", 4)),
            msa2_idx_heads=int(getattr(cfg, "msa2_idx_heads", 4)),
            msa2_idx_dim=int(getattr(cfg, "msa2_idx_dim", 32)),
            msa2_local_blocks=int(getattr(cfg, "msa2_local_blocks", 2)),
            msa2_top_k_blocks=int(getattr(cfg, "msa2_top_k_blocks", 16)),
            msa2_idx_loss_weight=_idx_w)
            for i, k in enumerate(kinds)]
        self.blocks = nn.ModuleList(blocks)
        # Pre/post blocks sit outside the loop, so they run once and are not multiplied
        # by the gate - they are the one part of the inner path that always gets a full
        # gradient. Global attention, like the inner net's attention blocks.
        frame_kinds = inner_block_kinds(cfg.inner_frame_pattern or "A",
                                        cfg.mixer_kind,
                                        max(cfg.inner_pre_blocks, cfg.inner_post_blocks))

        def frame_blocks(n: int) -> nn.ModuleList:
            out = []
            for i in range(n):
                kind = frame_kinds[i % len(frame_kinds)]
                out.append(RMSBlock(
                    self.d, cfg.block_size, -1, cfg.ffn_mult, flex=cfg.flex_attention,
                    ls_init=cfg.layer_scale_init, mixer=kind, layer_idx=100 + i,
                    residual_fp32=cfg.residual_fp32, ffn_align=cfg.ffn_align,
                    zero_centered_norm=cfg.zero_centered_norm, qk_norm=cfg.qk_norm,
                    qk_norm_wd=cfg.qk_norm_wd, shared_kv_mqa=cfg.shared_kv_mqa,
                    kv_heads=cfg.kv_heads, kv_rope_dim=cfg.kv_rope_dim, kv_nope_dim=cfg.kv_nope_dim))
            return nn.ModuleList(out)

        self.pre_blocks = frame_blocks(cfg.inner_pre_blocks)
        self.post_blocks = frame_blocks(cfg.inner_post_blocks)
        self.inner_pattern = pattern
        self.loop_norm = make_rmsnorm(
            self.d, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm
        )
        # fixed per-pass signal: buffer, so the model cannot learn it toward zero
        gen = torch.Generator().manual_seed(20261127)
        pos = torch.randn(cfg.inner_loops, self.d, generator=gen) * cfg.loop_pos_std
        self.register_buffer("loop_pos", pos)
        # per-dimension gates: zero-init makes the stack start as an identity on the
        # residual stream, so it cannot be learned away - but the gate also multiplies the
        # block output, so a shut gate scales the inner blocks' gradient to zero.
        # Measured on the 4 KB run: the gate settled at ~0.02, the inner blocks trained
        # 31% (outer stack: 72%), and zeroing the whole inner stack changed held-out bpb
        # by 0.04%. inner_gate_init > 0 trades the identity start for a usable gradient.
        self.latent_init = str(getattr(cfg, "inner_latent_init", "input"))
        self.input_each_pass = bool(getattr(cfg, "inner_input_each_pass", False))
        self.input_mix = bool(getattr(cfg, "inner_input_mix", False))
        if self.latent_init == "zero" and not self.input_each_pass:
            raise ValueError("inner_latent_init='zero' needs inner_input_each_pass=True, "
                             "otherwise the loop never sees the input")
        self.input_proj = (nn.Linear(self.d, self.d, bias=False)
                           if self.input_each_pass else None)
        self.input_mix_logit = (nn.Parameter(torch.tensor(-2.0))
                                if self.input_mix else None)
        self.orthogonal_write = bool(getattr(cfg, "inner_orthogonal_write", False))
        self.write_norm = bool(getattr(cfg, "inner_write_norm", False))
        self._passes_override = None
        self.gate = nn.Parameter(torch.full((cfg.inner_loops, self.d),
                                             float(cfg.inner_gate_init)))
        self.act = bool(getattr(cfg, "inner_act", False))
        self.act_min = int(getattr(cfg, "inner_act_min", 1))
        self.act_min_final = int(getattr(cfg, "act_min_final", self.act_min))
        self.act_min_now = self.act_min
        self.last_act = None
        # The scalar stop counter is an ALTERNATIVE to the free halting head, not an addition:
        # it rides with the loop as a value that starts at 0 and halts at 1. Its state must be
        # set up whether or not ACT is on, since the two are selected independently.
        self.stop_scalar = bool(getattr(cfg, "inner_stop_scalar", False))
        self.stop_global = bool(getattr(cfg, "inner_stop_global", False))
        self.stop_weighted = bool(getattr(cfg, "inner_stop_weighted", False))
        self.stop_argmax = bool(getattr(cfg, "inner_stop_argmax", False))
        self.poll_temp = float(getattr(cfg, "act_poll_temp", 1.0))
        self.stop_conv = bool(getattr(cfg, "inner_stop_convergence", False))
        self.stop_corr = bool(getattr(cfg, "inner_stop_correctness", False))
        self.conv_tau = float(getattr(cfg, "conv_tau", 0.15))
        self.last_conv = None
        if self.stop_scalar:
            if self.stop_conv or self.stop_corr:
                self.conv_head = nn.Linear(self.d, 1)
                nn.init.zeros_(self.conv_head.bias)
            if self.stop_weighted or self.stop_argmax:
                self.poll_head = nn.Linear(self.d, 1)      # learned voting power per token
            self.stop_head = nn.Linear(self.d, 1)
            nn.init.zeros_(self.stop_head.weight)
            self.stop_bias = nn.Parameter(torch.full((cfg.inner_loops,), -2.0))
            self.stop_proj = nn.Linear(1, self.d)
            nn.init.normal_(self.stop_proj.weight, std=0.02)
            nn.init.zeros_(self.stop_proj.bias)
        if self.act:
            self.act_cond = bool(getattr(cfg, "inner_act_cond", False))
            self.price_min = float(getattr(cfg, "act_price_min", 0.002))
            self.price_max = float(getattr(cfg, "act_price_max", 0.05))
            self.act_price = None
            self.act_price_override = None
            self.last_price = None
            if self.act_cond:
                self.price_proj = nn.Sequential(nn.Linear(1, 16), nn.SiLU(),
                                                nn.Linear(16, 16))
                self.halt_head = nn.Sequential(nn.Linear(self.d + 16, 64), nn.SiLU(),
                                               nn.Linear(64, 1))
                nn.init.zeros_(self.halt_head[-1].weight)
                nn.init.zeros_(self.halt_head[-1].bias)
            else:
                self.halt_head = nn.Linear(self.d, 1)
                nn.init.zeros_(self.halt_head.weight)
                nn.init.zeros_(self.halt_head.bias)
            self.halt_bias = nn.Parameter(torch.zeros(cfg.inner_loops))
        self.out_norm = make_rmsnorm(
            self.d, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm
        )
        self.hc_count = int(getattr(cfg, "hc_count", 1))
        if self.hc_count > 1:
            assert not self.act and not self.stop_scalar and not self.input_mix, (
                "hc_count > 1 requires fixed-R mode (not act/stop_scalar/input_mix)"
            )
            self.hc = InnerHyperConnection(
                self.d,
                cfg.inner_loops,
                hc_count=self.hc_count,
                lowrank=int(getattr(cfg, "hc_lowrank", 32)),
                sinkhorn_iters=int(getattr(cfg, "hc_sinkhorn_iters", 10)),
            )
        else:
            self.hc = None
        if cfg.center_inner:
            self.register_buffer("out_center", torch.zeros(self.d))
        else:
            self.out_center = None

    def _exit_proj(self, state):
        out_vec = self.out_norm(state)
        if self.use_proj:
            return self.proj_out(out_vec)
        return out_vec[..., : self.d_parent]

    def forward(self, z):
        # the input: framing blocks run on it either way. In v1 the loop's state started
        # here; in v2 the state starts empty and this is only ever read.
        if self.use_proj:
            x = self.in_norm(self.proj_in(z))
            if not self.residual_fp32:
                x = x.to(z.dtype)
        else:
            x = self.pad(z)
        for blk in self.pre_blocks:
            x = blk(x)
        if self.latent_init == "zero":
            m = torch.zeros_like(x)
        else:
            m = F.rms_norm(x.float(), (self.d,)).to(x.dtype) if self.state_norm else x
        x_read = self.input_proj(x) if self.input_proj is not None else None
        # GLM-style loop KV sharing only applies to the full-attention blocks; linear
        # mixers have no K/V to share (they keep a constant recurrent state in the decoder).
        sharing = self.kv_sharing and any(self.is_attn)
        local_w = self.local_window
        captured = None
        # v11: the pass count may be drawn per batch, so the pass curve is measured in
        # distribution rather than by ablation. None means "use every gate" (training).
        n_passes = self._passes_override or self.gate.shape[0]
        if self.stop_scalar:
            # the stop parameter enters at the loop input as exactly 0; it is done at 1
            n_slots = 1 if self.stop_global else m.shape[1]
            stop = torch.zeros(m.shape[0], n_slots, 1, device=m.device, dtype=m.dtype)
            hist, incs = [], []
            acc_s = torch.zeros_like(m)
            done = torch.zeros_like(stop)
            passes_s = torch.zeros_like(stop)
        if self.act:
            remaining = torch.ones(m.shape[0], m.shape[1], 1, device=m.device, dtype=m.dtype)
            cum = torch.zeros_like(remaining)
            acc = torch.zeros_like(m)
            passes_used = torch.zeros_like(remaining)
        for blk in self.blocks:
            if isinstance(blk.ffn, FineGrainedMoEFFN):
                blk.ffn.last_aux_loss = None
            if isinstance(blk.attn, MSA2BlockSparseAttention):
                blk.attn.last_aux_loss = None
        h_hist: list[torch.Tensor] = []
        H = self.hc.expand(m) if self.hc is not None else None
        for r in range(n_passes):
            if H is not None:
                H_pre, H_post, H_res = self.hc.routing(H, r)
                m_in = self.hc.read(H, H_pre)
            elif self.input_mix and r > 0:
                alpha = torch.sigmoid(self.input_mix_logit).to(m.dtype)
                m_in = (1.0 - alpha) * m + alpha * x
            else:
                m_in = m
            h_in = self.loop_norm(m_in) + self.loop_pos[r]
            if not self.residual_fp32:
                h_in = h_in.to(m.dtype)
            if self.stop_scalar:
                h_in = h_in + self.stop_proj(stop)       # the scalar rides into the read
            if x_read is not None:
                h_in = h_in + x_read
            la_x = (
                h_hist[r - self.msa2_lookahead]
                if (self.has_msa2 and self.msa2_lookahead > 0 and r >= self.msa2_lookahead)
                else None
            )
            out = h_in
            if r == 0 and sharing:
                caps = []
                for i, blk in enumerate(self.blocks):
                    if self.is_attn[i]:
                        out, kv_cap = blk(out, return_kv=True, pass_idx=r, lookahead_x=la_x)
                        caps.append(kv_cap)
                    else:
                        out = blk(out, pass_idx=r)
                        caps.append(None)
                captured = caps
            else:
                for i, blk in enumerate(self.blocks):
                    is_attn = self.is_attn[i]
                    shared = captured[i] if (r > 0 and captured is not None and is_attn) else None
                    win = None if (r == 0 or not sharing or not is_attn) else local_w
                    out = blk(out, shared=shared, window_override=win, pass_idx=r, lookahead_x=la_x)
            if self.has_msa2:
                h_hist.append(h_in.detach())
            delta = out - h_in
            if self.orthogonal_write:
                hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
            if self.write_norm:
                delta = torch.nn.functional.rms_norm(delta, (delta.shape[-1],))
            if not self.residual_fp32:
                delta = delta.to(m.dtype)
            if self.stop_scalar and not self.act:
                m = m + self.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
                if r < self.act_min_now:
                    # forced passes: no increment, so the counter cannot reach 1 yet. Zero, not
                    # one - saturating here would force a halt at the FIRST pass, which is the
                    # opposite of a floor.
                    inc = torch.zeros_like(stop)
                else:
                    # one counter per window, or one per position. Weighted/argmax modes
                    # reduce the window's state with a learned vote, so the positions still
                    # working decide when to stop rather than the converged easy ones.
                    if self.stop_weighted or self.stop_argmax:
                        logits = self.poll_head(out) / max(self.poll_temp, 1e-3)
                        soft = torch.softmax(logits, dim=1)
                        if self.stop_argmax:
                            # straight-through: hard one-hot forward, soft gradient backward
                            hot = torch.zeros_like(soft)
                            hot.scatter_(1, soft.argmax(dim=1, keepdim=True), 1.0)
                            w = hot + soft - soft.detach()
                        else:
                            w = soft
                        src = (w * out).sum(dim=1, keepdim=True)
                        self.last_stop_weights = soft.detach()
                    elif self.stop_global:
                        src = out.mean(dim=1, keepdim=True)
                    else:
                        src = out
                    if self.stop_conv or self.stop_corr:
                        # the increment IS the predicted probability that the state has
                        # converged. Trained against the relative state delta, which is
                        # computable at deployment - no loss, no labels.
                        inc = torch.sigmoid(self.conv_head(src))
                    else:
                        inc = torch.sigmoid(self.stop_head(src) + self.stop_bias[r])
                hist.append(m)
                incs.append(inc)
                self.last_incs = incs
                new_stop = (stop + inc).clamp(max=1.0)
                just = ((new_stop >= 1.0) & (done < 0.5)).to(m.dtype)
                acc_s = acc_s + just * m
                done = torch.maximum(done, just)
                # continuous, so the ponder term keeps a gradient path to stop_head. With the
                # hard `done` mask it is a constant and the increment head never learns.
                passes_s = passes_s + (1.0 - stop)
                stop = new_stop
            elif self.act:
                if self.act_cond:
                    # the price is an input, so the same weights express a family of policies
                    if self.act_price_override is not None:
                        price = float(self.act_price_override)
                    elif self.act_price is not None:
                        price = float(self.act_price)
                    elif self.training:
                        price = math.exp(random.uniform(math.log(self.price_min),
                                                        math.log(self.price_max)))
                    else:
                        price = self.price_max
                    self.last_price = price
                    pv = torch.tensor([[[price]]], device=out.device, dtype=out.dtype)
                    emb = self.price_proj(pv).expand(out.shape[0], out.shape[1], -1)
                    halt_in = torch.cat([out, emb], dim=-1)
                else:
                    halt_in = out
                p_halt = torch.sigmoid(
                    self.halt_head(halt_in).squeeze(-1).unsqueeze(-1) + self.halt_bias[r])
                if r < self.act_min_now:
                    p_halt = torch.zeros_like(p_halt)
                if r == n_passes - 1:
                    p_halt = torch.ones_like(p_halt)
                halt_now = p_halt * remaining
                m_next = m + self.gate[r].unsqueeze(0).unsqueeze(0) * delta
                acc = acc + halt_now * m_next
                cum = cum + halt_now
                remaining = (1.0 - cum).clamp_min(0.0)
                # NOT detached: the ponder cost is what teaches the halting head to stop.
                # Detached, it is a constant added to the loss whose gradient never reaches
                # halt_head, and the model spends every pass available - which is exactly what
                # happened at weight 0.01 and again at weight 0.1.
                passes_used = passes_used + remaining
                m = m + self.gate[r].unsqueeze(0).unsqueeze(0) * delta * \
                    (remaining > 1e-3).to(m.dtype)
            else:
                if H is not None:
                    step = self.gate[r].to(H.dtype).unsqueeze(0).unsqueeze(0) * delta
                    active = (self.gate[r].detach().abs().amax() > 0).to(H.dtype)
                    H = self.hc.write(H, step, H_post, H_res, active)
                else:
                    m = m + self.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
                    if self.state_norm:
                        m = F.rms_norm(m.float(), (self.d,)).to(m.dtype)
        if H is not None:
            m = self.hc.collapse(H)
        if self.out_center is not None:
            if self.training:
                with torch.no_grad():
                    mc = m.detach().float().reshape(-1, m.shape[-1]).mean(0)
                    self.out_center.mul_(0.9).add_(mc, alpha=0.1)
            m = m - self.out_center.to(m.dtype)
        for blk in self.post_blocks:
            m = blk(m)
        if self.stop_scalar and not self.act:
            if self.stop_conv and len(hist) > 1:
                # target_r = 1 when the state has stopped moving between r and r+1
                tg, lo, rel_dbg = [], [], []
                d0 = (hist[1] - hist[0]).norm(dim=-1) + 1e-6      # first pass sets the scale
                for r in range(len(hist) - 1):
                    d = (hist[r + 1] - hist[r]).norm(dim=-1)
                    rel = d / d0
                    rel_dbg.append(rel.detach())
                    # global counter: the window has converged only if EVERY position has.
                    # Erring toward quality - one position still moving keeps it running.
                    conv = (rel < self.conv_tau).to(m.dtype)
                    if self.stop_global or self.stop_weighted or self.stop_argmax:
                        conv = conv.amin(dim=1, keepdim=True).unsqueeze(-1)
                    else:
                        conv = conv.unsqueeze(-1)
                    tg.append(conv)
                    lo.append(incs[r])
                self.last_conv = (lo, tg)
                self.last_conv_rel = rel_dbg
            else:
                self.last_conv = None
            acc_s = acc_s + (1.0 - done) * m
            self.last_ponder = passes_s.mean()
            with torch.no_grad():
                self.last_act = {
                    "mean": float(passes_s.mean()), "std": float(passes_s.std()),
                    "p10": float(passes_s.quantile(0.1)),
                    "p50": float(passes_s.quantile(0.5)),
                    "p90": float(passes_s.quantile(0.9)),
                    "frac_at_min": float((passes_s <= self.act_min + 1e-3).float().mean()),
                    "frac_at_max": float((passes_s >= n_passes - 1e-3).float().mean()),
                }
            return self._exit_proj(acc_s)
        if self.act:
            # differentiable: the trainer adds ponder_weight * this to the loss, so using an
            # extra pass costs something and is only worth it where it buys accuracy
            self.last_ponder = passes_used.mean()
            with torch.no_grad():
                # The mean alone cannot tell adaptive computation from a fixed R in a new
                # costume: a model that halts at pass 11 for every position is just R=11.
                # The spread is the thing that distinguishes them.
                flat = passes_used.flatten()
                self.last_act = {
                    "mean": float(flat.mean()),
                    "std": float(flat.std()) if flat.numel() > 1 else 0.0,
                    "p10": float(flat.quantile(0.1)),
                    "p50": float(flat.quantile(0.5)),
                    "p90": float(flat.quantile(0.9)),
                    "frac_at_min": float((flat <= self.act_min + 1e-3).float().mean()),
                    "frac_at_max": float((flat >= n_passes - 1e-3).float().mean()),
                }
            return self._exit_proj(acc)
        return self._exit_proj(m)


class Stage(nn.Module):
    """One H-Net stage: encoder -> RMSNorm -> router -> chunk -> child -> dechunk+residual
    -> decoder -> RMSNorm. Receives and returns `d_parent`-wide vectors; internally
    `d_stage`-wide (reference HNet.forward pads at entry, truncates at exit)."""

    def __init__(self, cfg: HNetV5Config, d_parent: int, d_stage: int,
                 n_enc: int, n_dec: int, child: nn.Module, window: int,
                 center: bool = False, router_tie: bool = False,
                 stage_is_middle: bool = False, stage_pattern: str = ""):
        super().__init__()
        self.d_parent = d_parent
        self.d = d_stage
        self.residual_fp32 = bool(cfg.residual_fp32)
        self.chunk_bucket = int(getattr(cfg, "chunk_bucket", 1) or 1)
        self.need_diag_tensors = bool(
            cfg.chunk_recon or cfg.next_chunk_head or cfg.inner_lookback > 0
        )
        self.pad = PadTo(d_parent, d_stage)
        pattern = stage_pattern or cfg.mixer_pattern or "A"
        hybrid = any(ch.upper() != "A" for ch in pattern)

        def make_blocks(n: int, base: int) -> list:
            blocks = []
            for i in range(n):
                ch = pattern[(base + i) % len(pattern)]
                kind = "attn" if ch.upper() == "A" else cfg.mixer_kind
                # The full-attention layer in a hybrid stack is the *local exactness* layer;
                # the linear mixers provide the global context. Making it global instead
                # (window=-1) reproduced the stage-0 mean dominance: measured keep0 collapsed
                # to 0.001 on the first GDN "GGGA" run. Keep the stage window.
                win = window
                blocks.append(RMSBlock(
                    d_stage, cfg.block_size, win, cfg.ffn_mult,
                    flex=cfg.flex_attention, ls_init=cfg.layer_scale_init,
                    mixer=kind, layer_idx=base + i,
                    residual_fp32=cfg.residual_fp32, ffn_align=cfg.ffn_align,
                    zero_centered_norm=cfg.zero_centered_norm, qk_norm=cfg.qk_norm,
                    qk_norm_wd=cfg.qk_norm_wd))
            return blocks

        self.enc = nn.ModuleList(make_blocks(n_enc, 0))
        self.enc_norm = make_rmsnorm(
            d_stage, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm
        )
        self.router = Router(d_stage, tie=router_tie)
        if center:
            self.register_buffer("enc_center", torch.zeros(d_stage))
        else:
            self.enc_center = None
        self.child = child
        self.residual_proj = None
        self.residual_down = None
        self.residual_up = None
        rank = getattr(cfg, "middle_residual_rank", 0) if stage_is_middle else 0
        off = getattr(cfg, "middle_residual_off", False) if stage_is_middle else False
        if off:
            pass                                   # y = dechunk(inner) only
        elif rank:
            self.residual_down = nn.Linear(d_stage, rank, bias=False)
            self.residual_up = nn.Linear(rank, d_stage, bias=False)
            nn.init.zeros_(self.residual_up.weight)   # zero-init: residual starts at 0
        else:
            self.residual_proj = nn.Linear(d_stage, d_stage, bias=False)
            nn.init.zeros_(self.residual_proj.weight)
        self.dec = nn.ModuleList(make_blocks(n_dec, n_enc))
        self.dec_norm = make_rmsnorm(
            d_stage, zero_centered=cfg.zero_centered_norm, allow_wd=cfg.zero_centered_norm
        )
        self.engram_mode = str(getattr(cfg, "engram_mode", "none"))
        assert self.engram_mode in ("none", "stage0", "inner"), (
            f"engram_mode must be none|stage0|inner, got {self.engram_mode!r}"
        )
        if not stage_is_middle and self.engram_mode != "none":
            self.engram = ByteEngram(
                d_stage,
                vocab_size_target=int(cfg.engram_vocab_size),
                head_dim=int(cfg.engram_head_dim),
                heads_per_ngram=int(cfg.engram_heads_per_ngram),
                orders=tuple(cfg.engram_orders),
                conv_kernel=int(cfg.engram_conv_kernel),
            )
        else:
            self.engram = None
        self._last_ios = None

    def residual_of(self, h):
        """The middle stage's residual, or None when it is switched off. One place, so the
        trainer's diagnostics cannot get out of step with forward()."""
        if self.residual_proj is None and self.residual_up is None:
            return None
        with _no_amp_ctx():
            if self.residual_proj is not None:
                return self.residual_proj(h.float())
            return self.residual_up(self.residual_down(h.float()))

    def forward(self, x, collect_ios: list | None = None, byte_idx: torch.Tensor | None = None):
        if self.residual_fp32:
            x = self.pad(x.float())
        else:
            x = self.pad(x)
            if x.is_cuda and torch.is_autocast_enabled("cuda"):
                x = x.to(torch.get_autocast_dtype("cuda"))
        byte_hashes = (
            self.engram.hash_bytes(byte_idx)
            if (self.engram is not None and byte_idx is not None)
            else None
        )
        h = x
        for i_blk, blk in enumerate(self.enc):
            h = blk(h)
            if (
                i_blk == 0
                and self.engram is not None
                and self.engram_mode == "stage0"
                and byte_hashes is not None
            ):
                h = h + self.engram(h, byte_hashes)
        if self.enc_center is not None:
            if self.training:
                with torch.no_grad():
                    m = h.detach().float().reshape(-1, h.shape[-1]).mean(0)
                    self.enc_center.mul_(0.9).add_(m, alpha=0.1)
                h = h - self.enc_center.to(h.dtype)
            else:
                h = h - self.enc_center.to(h.dtype)
        h = self.enc_norm(h)
        p, b = self.router(h)
        ios = (p, b)
        if collect_ios is not None:
            collect_ios.append(ios)
        if not torch.compiler.is_compiling():
            self._last_ios = ios
        residual = self.residual_of(h)      # fp32 stream, zero-init at the start, or None
        h_chunk = (
            h if (self.residual_fp32 or not (h.is_cuda and torch.is_autocast_enabled("cuda")))
            else h.to(torch.get_autocast_dtype("cuda"))
        )
        z, idx, _ = chunk_fast(h_chunk, b, bucket=self.chunk_bucket)
        if (
            self.engram is not None
            and self.engram_mode == "inner"
            and byte_hashes is not None
        ):
            chunk_hashes = gather_chunk_hash_ids(
                byte_hashes, b, bucket=self.chunk_bucket, tmax=z.shape[1]
            )
            z = z + self.engram(z, chunk_hashes)
        if self.need_diag_tensors or not torch.compiler.is_compiling():
            self._last_idx = idx                     # byte -> chunk map, for diagnostics only
            self._last_z = z                         # live chunk state; the loop reads stage 1's
        if collect_ios is not None and isinstance(self.child, Stage):
            out = self.child(z, collect_ios=collect_ios)
        else:
            out = self.child(z)                      # back at d_stage after the child truncates
        if self.need_diag_tensors or not torch.compiler.is_compiling():
            self._last_child_out = out               # v10-b's target source, before dechunk
        d = dechunk(out, idx, p, b)              # smoothing + confidence-weighted STE
        y = d if residual is None else d + residual
        if not self.residual_fp32 and y.is_cuda and torch.is_autocast_enabled("cuda"):
            y = y.to(torch.get_autocast_dtype("cuda"))
        for blk in self.dec:
            y = blk(y)
        y = self.dec_norm(y)
        return y[..., : self.d_parent]


class HNetV5ByteLM(nn.Module):
    """Byte-level LM: stage0 -> stage1 -> looped inner net -> two dechunks -> byte head."""

    def __init__(self, cfg: HNetV5Config):
        super().__init__()
        assert cfg.n_stages in (1, 2), f"n_stages must be 1 or 2, got {cfg.n_stages}"
        if cfg.n_stages == 1:
            assert not cfg.chunk_recon, "chunk_recon requires n_stages=2"
            assert cfg.inner_lookback == 0, "inner_lookback requires n_stages=2"
        self.cfg = cfg
        s0_enc = cfg.stage0_encoder_layers if cfg.stage0_encoder_layers > 0 else cfg.outer_layers
        s0_dec = cfg.stage0_decoder_layers if cfg.stage0_decoder_layers > 0 else cfg.decoder_layers
        s0_win = cfg.stage0_window if cfg.stage0_window > 0 else cfg.window
        s0_pat = cfg.stage0_pattern or cfg.mixer_pattern
        if cfg.n_stages == 1:
            inner = InnerLoopedNet(cfg, d_parent=cfg.d_outer)
            stage0 = Stage(cfg, d_parent=cfg.d_outer, d_stage=cfg.d_outer,
                           n_enc=s0_enc, n_dec=s0_dec, child=inner,
                           window=s0_win, center=False,
                           router_tie=cfg.router_tie_outer, stage_pattern=s0_pat)
        else:
            inner = InnerLoopedNet(cfg, d_parent=cfg.d_middle)
            stage1 = Stage(cfg, d_parent=cfg.d_outer, d_stage=cfg.d_middle,
                           n_enc=cfg.middle_layers, n_dec=cfg.decoder_layers, child=inner,
                           window=cfg.window_stage1, center=cfg.center_stage1,
                           router_tie=cfg.router_tie_middle, stage_is_middle=True)
            # v10: stage 0 can be demoted to a local codec (review §4C.1) - attention-only, a
            # short window, fewer layers - so its reach is shorter than the distance to whatever
            # the chunked path has to supply.
            stage0 = Stage(cfg, d_parent=cfg.d_outer, d_stage=cfg.d_outer,
                           n_enc=s0_enc, n_dec=s0_dec, child=stage1,
                           window=s0_win, center=False,
                           router_tie=cfg.router_tie_outer, stage_pattern=s0_pat)
        self.tok_emb = nn.Embedding(256, cfg.d_outer)
        if cfg.chunk_recon:
            self.recon_head = nn.Linear(cfg.d_middle, 256)
            self.recon_pos = nn.Embedding(cfg.chunk_recon_max_offset, cfg.d_middle)
            nn.init.normal_(self.recon_pos.weight, std=0.02)
        self.last_recon = None
        self.last_lm = None
        self.stage0 = stage0
        self.head = nn.Linear(cfg.d_outer, 256, bias=False)
        if cfg.next_chunk_head:
            # Stage.forward returns `y[..., :self.d_parent]`, so the child's output for a
            # stage-0 chunk is already truncated to d_outer by the time we see it.
            self.next_head = nn.Linear(cfg.d_outer, 256)
            self.next_pos = nn.Embedding(cfg.next_chunk_bytes, cfg.d_outer)
        self.last_next = None
        self.router_ios = []
        pattern = cfg.stage0_pattern or cfg.mixer_pattern or "A"
        inner_pattern = cfg.inner_pattern or "A"
        mid_pattern = cfg.mixer_pattern or "A"
        self.supports_incremental = (
            cfg.mixer_kind in ("attn", "gdn", "gla")
            and all(ch.upper() in ("A", "G") for ch in pattern)
            and (cfg.n_stages == 1 or all(ch.upper() == "A" for ch in mid_pattern))
            and all(ch.upper() == "A" for ch in inner_pattern)
            and getattr(cfg, "hc_count", 1) <= 1
            and not getattr(cfg, "inner_act", False)
            and not getattr(cfg, "inner_stop_scalar", False)
            and getattr(cfg, "inner_pre_blocks", 0) == 0
            and getattr(cfg, "inner_post_blocks", 0) == 0
            and str(getattr(cfg, "engram_mode", "none")) in ("none", "stage0")
        )
        self._last_emb = None
        if cfg.inner_lookback > 0:
            W = int(cfg.inner_lookback)
            # depthwise conv over the window (sees position within it) then pointwise to d_middle
            self.lookback_dw = nn.Conv1d(cfg.d_outer, cfg.d_outer, kernel_size=W, groups=cfg.d_outer)
            self.lookback_pw = nn.Linear(cfg.d_outer, cfg.d_middle)
            inner.register_forward_pre_hook(self._lookback_hook)
        self._init_weights(cfg)

    @property
    def inner(self) -> InnerLoopedNet:
        return self.stage0.child if self.cfg.n_stages == 1 else self.stage0.child.child

    # ---- init -----------------------------------------------------------------
    @staticmethod
    def _scale_out(block: RMSBlock, n_residuals: int):
        """Reference `_init_weights`: output projections scaled by 1/sqrt(#residual adds)."""
        std = 0.02 / math.sqrt(max(n_residuals, 1))
        if hasattr(block.attn, "proj"):
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=std)
        elif hasattr(block.attn, "mixer"):
            mx = block.attn.mixer
            if hasattr(mx, "o_proj"):
                nn.init.normal_(mx.o_proj.weight, mean=0.0, std=std)
            elif hasattr(mx, "out_proj"):
                nn.init.normal_(mx.out_proj.weight, mean=0.0, std=std)
        if hasattr(block.ffn, "w2"):
            w2 = block.ffn.w2
            nn.init.normal_(w2.weight if hasattr(w2, "weight") else w2, mean=0.0, std=std)
        if getattr(block.ffn, "shared_ffn", None) is not None:
            nn.init.normal_(block.ffn.shared_ffn.w2.weight, mean=0.0, std=std)

    def _init_weights(self, cfg: HNetV5Config):
        # 1. default init everywhere. Routers are skipped: the reference gives their q/k an
        #    IDENTITY init, and hnet2's second `self.apply(self._init)` used to overwrite it
        #    (so v2/v3 routers actually started random). Here identity is restored below and
        #    nothing re-inits afterwards.
        for name, m in self.named_modules():
            if (
                ".attn.mixer" in name
                or ".engram.table" in name
                or ".engram.conv1d" in name
                or ".hc." in name
            ):
                continue          # fla mixers, engram table/conv, and hc keep their own init
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        # 1b. residual_proj must stay zero-initialised (reference `_no_reinit`), and the
        #     router q/k get identity below. Undo the generic std-0.02 init for both.
        stages = (self.stage0,) if cfg.n_stages == 1 else (self.stage0, self.stage0.child)
        for st in stages:
            if st.residual_proj is not None:
                nn.init.zeros_(st.residual_proj.weight)
            if st.residual_up is not None:
                nn.init.zeros_(st.residual_up.weight)
        if cfg.inner_lookback > 0:
            nn.init.zeros_(self.lookback_pw.weight)     # lookback starts as a no-op
            nn.init.zeros_(self.lookback_pw.bias)

        # 2. depth-scaled output projections per stack (reference counts residual additions;
        #    every block here has two: attention and FFN).
        # Review 4 (T8): count the stage-0 depth actually built, i.e. with the stage-0
        # overrides applied. v10-a has 2+2 blocks (8 residual adds) but was scaled for 4+4 (16).
        _s0_enc = cfg.stage0_encoder_layers if cfg.stage0_encoder_layers > 0 else cfg.outer_layers
        _s0_dec = cfg.stage0_decoder_layers if cfg.stage0_decoder_layers > 0 else cfg.decoder_layers
        n0 = 2 * (_s0_enc + _s0_dec)
        inner = self.inner
        for blk in self.stage0.enc:
            self._scale_out(blk, n0)
        for blk in self.stage0.dec:
            self._scale_out(blk, n0)
        if getattr(self.stage0, "engram", None) is not None:
            nn.init.normal_(
                self.stage0.engram.value_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(max(n0, 1)),
            )
        if cfg.n_stages == 1:
            n2 = n0 + 2 * (cfg.inner_layers * max(1, cfg.inner_loops) + cfg.inner_pre_blocks + cfg.inner_post_blocks)
        else:
            n1 = n0 + 2 * (cfg.middle_layers + cfg.decoder_layers)
            n2 = n1 + 2 * (cfg.inner_layers * max(1, cfg.inner_loops) + cfg.inner_pre_blocks + cfg.inner_post_blocks)
            stage1 = self.stage0.child
            for blk in stage1.enc:
                self._scale_out(blk, n1)
            for blk in stage1.dec:
                self._scale_out(blk, n1)
        for blk in inner.blocks:
            self._scale_out(blk, n2)
        # The pre/post framing blocks were missing this (external review, 2026-12-01). They sit
        # at the inner resolution outside the loop, so they contribute to the same residual
        # stream and are scaled against the same count.
        for blk in inner.pre_blocks:
            self._scale_out(blk, n2)
        for blk in inner.post_blocks:
            self._scale_out(blk, n2)

        # 3. routers: identity q/k, zero offset (reference RoutingModule; hnet2 overwrote it)
        for st in stages:
            with torch.no_grad():
                if getattr(st.router, "tie", False):
                    st.router.proj.weight.copy_(torch.eye(st.d))
                else:
                    st.router.q.weight.copy_(torch.eye(st.d))
                    st.router.k.weight.copy_(torch.eye(st.d))

        # 4. zero-init head: logits exactly 0 at step 0, loss ln(256) = 5.545
        nn.init.zeros_(self.head.weight)

    def prebuild_flex_masks(self, T: int):
        """Pre-populate shared FlexAttention BlockMasks before torch.compile traces."""
        if FlexWindowedAttention is None:
            return
        for m in self.modules():
            if isinstance(m, FlexWindowedAttention):
                w = m.window
                if w is not None and w > 0 and T > w and T >= 128 and (T % 128) == 0:
                    m._block_mask(T)
                if m.flex_kv_sharing and get_kv_block_mask is not None and self.cfg.loop_kv_sharing:
                    bucket = max(1, int(getattr(self.cfg, "chunk_bucket", 1) or 1))
                    if bucket >= 64:
                        dev = m.qkv.weight.device
                        for mb in range(bucket, T + 1, bucket):
                            get_kv_block_mask(mb, self.cfg.loop_local_window, dev)
            elif SharedKVMQAAttention is not None and isinstance(m, SharedKVMQAAttention):
                if m.flex_kv_sharing and get_kv_block_mask is not None and self.cfg.loop_kv_sharing:
                    bucket = max(1, int(getattr(self.cfg, "chunk_bucket", 1) or 1))
                    if bucket >= 64:
                        dev = m.q_proj.weight.device
                        for mb in range(bucket, T + 1, bucket):
                            get_kv_block_mask(mb, self.cfg.loop_local_window, dev)

    # ---- forward --------------------------------------------------------------
    def forward(self, idx, targets=None, return_router_ios: bool = False):
        x = self.tok_emb(idx)
        if self.cfg.inner_lookback > 0 or not torch.compiler.is_compiling():
            self._last_emb = x
        ios = [] if return_router_ios else None
        h = (
            self.stage0(x, collect_ios=ios, byte_idx=idx)
            if return_router_ios
            else self.stage0(x, byte_idx=idx)
        )
        logits = self.head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 256), targets.view(-1))
        if self.cfg.chunk_recon and self.training:
            loss = self._chunk_recon_loss(idx, x, loss)
        if self.cfg.next_chunk_head and self.training:
            loss = self._next_chunk_loss(idx, loss)
        if return_router_ios:
            return logits, loss, ios
        if not torch.compiler.is_compiling():
            if self.cfg.n_stages == 1:
                self.router_ios = [self.stage0._last_ios]
            else:
                self.router_ios = [self.stage0._last_ios, self.stage0.child._last_ios]
        return logits, loss

    def _lookback_hook(self, module, args):
        """Forward pre-hook on the inner net: add a learned summary of the W bytes behind each
        chunk boundary to the loop's input. byte -> stage-0 chunk -> stage-1 chunk; the first
        byte of each stage-1 chunk is its boundary; the window is the W bytes before it."""
        z = args[0]
        emb = self._last_emb
        if emb is None or emb.shape[0] != z.shape[0]:
            return None                                    # stale or absent: leave the input alone
        idx0 = self.stage0._last_idx                      # [B, T]   byte -> chunk0
        idx1 = self.stage0.child._last_idx                # [B, T0]  chunk0 -> chunk1
        B, T1, _ = z.shape
        T = emb.shape[1]
        c1 = idx1.gather(1, idx0.clamp(max=idx1.shape[1] - 1))
        ar = torch.arange(T, device=z.device).unsqueeze(0).expand(B, T)
        start = torch.full((B, T1), T, device=z.device, dtype=torch.long)
        start = start.scatter_reduce(1, c1, ar, reduce="amin", include_self=True)
        W = int(self.cfg.inner_lookback)
        pos = start.unsqueeze(-1) - W + torch.arange(W, device=z.device)      # [B, T1, W]
        valid = (pos >= 0).unsqueeze(-1)
        D = emb.shape[-1]
        win = emb.gather(1, pos.clamp(min=0).reshape(B, T1 * W).unsqueeze(-1).expand(-1, -1, D))
        win = (win.reshape(B, T1, W, D) * valid.to(win.dtype))   # before the sequence: zero
        x = win.permute(0, 1, 3, 2).reshape(B * T1, D, W)
        x = self.lookback_dw(x).squeeze(-1).reshape(B, T1, emb.shape[-1])
        return (z + self.lookback_pw(x).to(z.dtype),)

    def _next_chunk_loss(self, idx, loss):
        """v10-b (external review §4C.2): predict the NEXT J bytes after each chunk boundary.

        The twin of `_chunk_recon_loss`, with two differences that matter. It reads the output
        of the CHILD (stage 1's result for a stage-0 chunk, before dechunk and before the
        residual is added), and it asks for the FUTURE rather than the past.

        Why the direction is the whole point: reconstruction asked the chunk state for bytes it
        had already seen, which the LM objective has no use for, so nothing pressured the state
        to keep them (findings §16, the v7-recon dead end). Predicting forward is the LM
        objective at chunk granularity, and it delivers gradient to the chunked path through a
        route that does not pass through the stage-0 decoder that has learned to ignore it.

        A fixed horizon J is used rather than "up to the next boundary" so that moving
        boundaries cannot shrink the target and game the loss.

        Sanity floor (checked in probe_next_head.py, not here): the head must beat the
        offset-conditional byte marginal. If it cannot, the head is broken and `abl` should not
        be read.
        """
        if loss is None:
            # forward() without targets: there is no LM loss to add to, and returning a bare
            # aux term would silently change what `model(x)` means for every caller. The
            # gradient-share probe lost an entire run to this (gshare=nan for 5,000 steps)
            # because its caller wraps the forward in `except Exception`.
            return loss
        out = self.stage0._last_child_out          # [B, T0, d_middle], one per stage-0 chunk
        idx0 = self.stage0._last_idx               # [B, T]   byte -> stage-0 chunk
        B, T = idx.shape
        T0 = out.shape[1]
        J = self.cfg.next_chunk_bytes
        if T0 < 2:
            return loss
        ar = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        start = torch.full((B, T0), T, device=idx.device, dtype=torch.long)
        start = start.scatter_reduce(1, idx0, ar, reduce="amin", include_self=True)
        # Review 4 (T3/T9.5, v10-b'): the head is read at chunk c's own vector and asked for the
        # bytes AFTER chunk c's first byte, start_c + 1 + j. v10-b used `start[:, 1:] + j` with
        # `out[:, :-1]`, i.e. the vector of chunk c asked for the bytes from the start of chunk
        # c+1: a lag of L_c + j (L_c ~ 3.5 bytes) instead of 1 + j, with the rest of chunk c
        # skipped. The chunk vector is the hidden at the chunk's FIRST byte (causal), so
        # `start_c + 1 + j` is the true "next bytes" target.
        state = out                                # [B, T0, d]: every chunk's own vector
        valid_c = start < T                        # a real chunk (not padding)
        tot, n = state.new_zeros(()), 0
        for j in range(J):
            pos = start + 1 + j
            ok = valid_c & (pos < T)
            if not bool(ok.any()):
                continue
            logits = self.next_head(state + self.next_pos.weight[j])
            tgt = idx.gather(1, pos.clamp(max=T - 1))
            ce = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1),
                                 reduction="none").view(B, T0)
            tot = tot + (ce * ok).sum() / ok.sum().clamp(min=1)
            n += 1
        if n == 0:
            return loss
        aux = tot / n
        self.last_next = aux.detach()
        return loss + self.cfg.next_chunk_weight * aux

    def _chunk_recon_loss(self, idx, x, loss):
        """Every byte must be decodable from its stage-1 chunk state + offset within the chunk.

        byte -> stage-0 chunk (idx0) -> stage-1 chunk (idx1); the stage-1 chunk state is what
        the loop reads. Weighted into the LM loss so gradient reaches both chunkings."""
        z1 = self.stage0.child._last_z                   # [B, T1, d_middle]
        idx0 = self.stage0._last_idx                     # [B, T]   byte -> chunk0
        idx1 = self.stage0.child._last_idx               # [B, T0]  chunk0 -> chunk1
        B, T = idx.shape
        c1 = idx1.gather(1, idx0.clamp(max=idx1.shape[1] - 1))   # [B, T] byte -> chunk1
        T1 = z1.shape[1]
        ar = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        start = torch.full((B, T1), T, device=idx.device, dtype=torch.long)
        start = start.scatter_reduce(1, c1, ar, reduce="amin", include_self=True)   # first byte of each chunk
        # The chunk state is the hidden state AT a boundary and the encoder is causal, so it
        # has seen the bytes BEHIND the boundary and cannot know the ones ahead. Predicting a
        # byte from its own chunk's start was asking it to foresee the future; the first version
        # sat above the byte-marginal floor for exactly that reason. So each byte is predicted
        # from the NEXT boundary, which has seen it, at a backward offset. That is also the
        # property the loop needs: the chunk after the answer operator must recover the seed.
        nxt = (c1 + 1).clamp(max=T1 - 1)                 # the boundary that follows byte t
        # Digits only. A broad target was satisfied by collapsing the router to one chunk and
        # learning the line format, which reconstructs ~70% of bytes from position alone at
        # recon 0.86 while n1=1. The operands are the digits; a collapsed state cannot encode
        # hundreds of specific digit values in d_middle, a fine chunk can carry the few in its
        # span, so this target pushes the router toward finer chunks instead of coarser.
        valid = (c1 < (T1 - 1)) & (idx >= 0x30) & (idx <= 0x39)
        back = (start.gather(1, nxt) - ar).clamp(0, self.cfg.chunk_recon_max_offset - 1)
        state = z1.gather(1, nxt.unsqueeze(-1).expand(-1, -1, z1.shape[-1])) + self.recon_pos(back)
        lr = self.recon_head(state)
        rec = F.cross_entropy(lr.view(-1, 256), idx.reshape(-1), reduction="none")
        rec = (rec * valid.reshape(-1).float()).sum() / valid.sum().clamp(min=1)
        self.last_recon = rec.detach()
        self.last_lm = loss.detach() if loss is not None else None
        return rec * self.cfg.chunk_recon_weight + (loss if loss is not None else 0.0)

    # ---- instruments ----------------------------------------------------------
    @torch.no_grad()
    def scale_trace(self, idx):
        """Elementwise RMS at every boundary we introduced. findings §9: correctness checks
        did not catch a 20-40x collapse, magnitude did.

        **CAVEAT (external review, 2026-12-01): this re-implements the forward pass by hand and
        does NOT match the trained model when any of `inner_pre_blocks`, `inner_post_blocks`,
        `inner_orthogonal_write` or `inner_write_norm` is on** - it skips the pre/post framing
        blocks, the orthogonal projection and the write norm. Stage-1 centring (`enc_center`)
        is applied here since review 4, so `_matches_trained_forward` no longer lies about it.
        When any of the four above is on, `inner_cos`, `inner_delta_rel`, `inner_out`, `s1_out`
        and `s0_out` describe a different network from the one being trained. Treat them as a
        sanity sketch. Replacing this with hooks on the real modules is outstanding work.
        """
        rms = lambda t: round(t.float().pow(2).mean().sqrt().item(), 5)  # noqa: E731
        out = {"_matches_trained_forward": not (
            self.inner.pre_blocks or self.inner.post_blocks
            or self.inner.orthogonal_write or self.inner.write_norm
            or getattr(self.inner, "hc", None) is not None)}
        x = self.tok_emb(idx)
        out["emb"] = rms(x)
        s0 = self.stage0
        byte_hashes = s0.engram.hash_bytes(idx) if s0.engram is not None else None
        h = s0.pad(x)
        for i_blk, blk in enumerate(s0.enc):
            h = blk(h)
            if (
                i_blk == 0
                and s0.engram is not None
                and s0.engram_mode == "stage0"
                and byte_hashes is not None
            ):
                h = h + s0.engram(h, byte_hashes)
        h = s0.enc_norm(h)
        out["s0_enc"] = rms(h)
        _r0 = s0.residual_of(h)
        out["s0_res"] = rms(h if _r0 is None else _r0)
        p0, b0 = s0.router(h)
        z, idx0, _ = chunk_fast(h, b0)
        if s0.engram is not None and s0.engram_mode == "inner" and byte_hashes is not None:
            chunk_hashes = gather_chunk_hash_ids(
                byte_hashes, b0, bucket=s0.chunk_bucket, tmax=z.shape[1]
            )
            z = z + s0.engram(z, chunk_hashes)
        out["s0_chunk"] = rms(z)

        if self.cfg.n_stages == 1:
            inner = self.inner
            m = inner.in_norm(inner.proj_in(z)) if inner.use_proj else inner.pad(z)
            if inner.state_norm:
                m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
            out["inner_in"] = rms(m)
            m_in = m
            for r in range(inner.gate.shape[0]):
                h_in = inner.loop_norm(m) + inner.loop_pos[r]
                o = h_in
                for blk in inner.blocks:
                    o = blk(o, pass_idx=r)
                m = m + inner.gate[r].unsqueeze(0).unsqueeze(0) * (o - h_in)
                if inner.state_norm:
                    m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
            out["inner_out"] = rms(inner.out_norm(m))
            mi = m_in.float()
            mf = m.float()
            mi = mi / mi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            mf = mf / mf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            out["inner_cos"] = float((mi * mf).sum(-1).mean())
            out["inner_delta_rel"] = float(
                (m.float() - m_in.float()).norm() / m_in.float().norm().clamp_min(1e-6))
            d0 = dechunk(inner._exit_proj(m), idx0, p0, b0)
            r0 = s0.residual_of(h)
            y0 = s0.dec_norm(self._run_dec(s0, d0 if r0 is None else d0 + r0))[..., : s0.d_parent]
            out["s0_out"] = rms(y0)
            return out

        s1 = s0.child
        h1 = s1.pad(z)
        for blk in s1.enc:
            h1 = blk(h1)
        if s1.enc_center is not None:           # as Stage.forward (eval path): running mean
            h1 = h1 - s1.enc_center.to(h1.dtype)
        h1 = s1.enc_norm(h1)
        out["s1_enc"] = rms(h1)
        p1, b1 = s1.router(h1)
        z1, idx1, _ = chunk(h1, b1)
        out["s1_chunk"] = rms(z1)

        inner = s1.child
        m = inner.in_norm(inner.proj_in(z1)) if inner.use_proj else inner.pad(z1)
        if inner.state_norm:
            m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
        out["inner_in"] = rms(m)
        m_in = m
        for r in range(inner.gate.shape[0]):
            h_in = inner.loop_norm(m) + inner.loop_pos[r]
            o = h_in
            for blk in inner.blocks:
                o = blk(o, pass_idx=r)
            m = m + inner.gate[r].unsqueeze(0).unsqueeze(0) * (o - h_in)
            if inner.state_norm:
                m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
        out["inner_out"] = rms(inner.out_norm(m))
        # Does the loop change anything at all? The gated delta is scaled by the gate
        # (measured at 0.02 on the 4 KB run, so ~2% of the block output), so this cosine
        # is the direct measure of whether the inner stack is doing work: 1.0 means the
        # loop is a pass-through.
        mi = m_in.float()
        mf = m.float()
        mi = mi / mi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        mf = mf / mf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        out["inner_cos"] = float((mi * mf).sum(-1).mean())
        out["inner_delta_rel"] = float(
            (m.float() - m_in.float()).norm() / m_in.float().norm().clamp_min(1e-6))
        di = dechunk(inner._exit_proj(m), idx1, p1, b1)
        r1 = s1.residual_of(h1)
        y1 = s1.dec_norm(self._run_dec(s1, di if r1 is None else di + r1))[..., : s1.d_parent]
        out["s1_out"] = rms(y1)
        d0 = dechunk(y1, idx0, p0, b0)
        r0 = s0.residual_of(h)
        y0 = s0.dec_norm(self._run_dec(s0, d0 if r0 is None else d0 + r0))[..., : s0.d_parent]
        out["s0_out"] = rms(y0)
        return out

    @staticmethod
    def _run_dec(stage: Stage, x):
        for blk in stage.dec:
            x = blk(x)
        return x

    @torch.no_grad()
    def chunk_boundaries(self, idx):
        """(b0 byte-level, b1 mapped back to byte positions), for the entity probe.

        b0 is the stage-0 boundary mask over bytes. b1 is the stage-1 boundary mask
        expressed at byte positions: a stage-1 boundary starts one stage-1 chunk, which
        starts at the first byte of the stage-0 chunk with that index.
        """
        # Review 4 (T8): this used to re-implement the encoders by hand and skipped stage-1
        # centring, which biases the boundary mask. It now runs the REAL forward (eval mode,
        # same autocast as training) and reads the routers' own decisions.
        was_training = self.training
        self.eval()
        try:
            with _amp_ctx():
                self(idx)
        finally:
            self.train(was_training)
        b0 = self.stage0._last_ios[1]
        if self.cfg.n_stages == 1:
            return b0, torch.zeros_like(b0)
        idx0 = self.stage0._last_idx
        b1 = self.stage0.child._last_ios[1]
        b1_bytes = torch.zeros_like(b0)
        for i in range(idx.shape[0]):
            sel = idx0[i]
            nchunks = int(sel.max().item()) + 1
            first = torch.full((nchunks,), -1, dtype=torch.long, device=idx.device)
            for pos in range(sel.numel() - 1, -1, -1):
                first[sel[pos]] = pos
            boundary_ids = b1[i].nonzero(as_tuple=True)[0]
            boundary_ids = boundary_ids[boundary_ids < nchunks]
            first_bytes = first[boundary_ids]
            first_bytes = first_bytes[first_bytes >= 0]
            b1_bytes[i, first_bytes] = 1
        return b0, b1_bytes

    # ---- optimisation ---------------------------------------------------------
    def param_stage(self, name: str) -> int:
        """0 = outer stage0, 1 = middle stage1, 2 = inner looped net + head."""
        if name.startswith("tok_emb"):
            return 0
        if not name.startswith("stage0"):
            return 2
        depth = name.count(".child.")
        if self.cfg.n_stages == 1:
            return 2 if depth >= 1 else 0
        return min(depth, 2)

    def lr_multiplier_for(self, name: str) -> float:
        """The stage's own multiplier, applied to the base LR directly - never compounded."""
        return self.cfg.lr_multipliers[self.param_stage(name)]

    def param_groups(self, base_lr: float, weight_decay: float):
        groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            allow_wd = bool(getattr(p, "_allow_weight_decay", False))
            no_decay = (
                not allow_wd
                and (
                    name.endswith(".bias")
                    or "norm" in name
                    or "gate" in name
                    or ".pad" in name
                    or "loop_pos" in name
                    or getattr(p, "_no_weight_decay", False)
                )
            )
            wd = 0.0 if no_decay else weight_decay
            key = (round(base_lr * self.lr_multiplier_for(name), 12), wd)
            groups.setdefault(key, []).append(p)
        return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ---- representation diagnostic --------------------------------------------
    @torch.no_grad()
    def representation_stats(self, x) -> dict:
        """Adjacent-token cosine and singular-value ratio for each stage.

        A healthy stage encoder keeps its per-chunk representations distinguishable: adjacent
        cos well below 1 and a modest sv1/sv2. Stage-1 global attention collapsed this to
        cos=0.999993 / sv ratio 344 in the first real validation run, which silently made the
        router and the looped path useless. The trainer logs this every eval.
        """
        was_training = self.training
        self.eval()
        F = torch.nn.functional
        with _amp_ctx():
            h = self.tok_emb(x)
            byte_hashes = (
                self.stage0.engram.hash_bytes(x)
                if (self.stage0.engram is not None and self.stage0.engram_mode == "stage0")
                else None
            )
            h = self.stage0.pad(h)
            for i_blk, blk in enumerate(self.stage0.enc):
                h = blk(h)
                if (
                    i_blk == 0
                    and self.stage0.engram is not None
                    and self.stage0.engram_mode == "stage0"
                    and byte_hashes is not None
                ):
                    h = h + self.stage0.engram(h, byte_hashes)
            h = self.stage0.enc_norm(h)
        c0 = F.cosine_similarity(h[:, :-1].float(), h[:, 1:].float(), dim=-1).flatten()
        with _amp_ctx():
            p0, b0 = self.stage0.router(h)
            z, _, _ = chunk(h, b0)
            if self.cfg.n_stages == 1:
                p0f = p0.float().flatten()
                if was_training:
                    self.train()
                return {
                    "stage0_cos_mean": float(c0.mean()),
                    "stage0_cos_std": float(c0.std()),
                    "stage1_tokens": int(z.shape[1]),
                    "p0_mean": float(p0f.mean()),
                    "p0_std": float(p0f.std()),
                    "p0_frac_thr": float(((p0f > 0.45) & (p0f < 0.55)).float().mean()),
                    "stage1_cos_mean": float("nan"),
                    "stage1_cos_std": float("nan"),
                    "stage1_sv_ratio": float("nan"),
                    "p1_mean": float("nan"),
                    "p1_std": float("nan"),
                    "p1_frac_thr": float("nan"),
                }
            s1 = self.stage0.child
            h1 = s1.pad(z)
            for blk in s1.enc:
                h1 = blk(h1)
        if s1.enc_center is not None:
            h1 = h1 - s1.enc_center.to(h1.dtype)
        h1 = s1.enc_norm(h1)
        out = {"stage0_cos_mean": float(c0.mean()), "stage0_cos_std": float(c0.std()),
               "stage1_tokens": int(h1.shape[1])}
        # router probability statistics: a flat p (tiny std, everything at the threshold)
        # means the hard decision is noise, not a boundary judgement
        p0f = p0.float().flatten()
        out.update(p0_mean=float(p0f.mean()), p0_std=float(p0f.std()),
                   p0_frac_thr=float(((p0f > 0.45) & (p0f < 0.55)).float().mean()))
        if h1.shape[1] > 2:
            c1 = F.cosine_similarity(h1[:, :-1].float(), h1[:, 1:].float(), dim=-1).flatten()
            sv = torch.linalg.svdvals(h1[0].float())
            p1, _ = s1.router(h1)
            p1f = p1.float().flatten()
            out.update(stage1_cos_mean=float(c1.mean()), stage1_cos_std=float(c1.std()),
                       stage1_sv_ratio=float(sv[0] / sv[1]),
                       p1_mean=float(p1f.mean()), p1_std=float(p1f.std()),
                       p1_frac_thr=float(((p1f > 0.45) & (p1f < 0.55)).float().mean()))
        else:
            out.update(stage1_cos_mean=float("nan"), stage1_cos_std=float("nan"),
                       stage1_sv_ratio=float("nan"), p1_mean=float("nan"),
                       p1_std=float("nan"), p1_frac_thr=float("nan"))
        if was_training:
            self.train()
        return out

    # ---- loop instrument ------------------------------------------------------
    @torch.no_grad()
    def loop_instrument(self) -> dict:
        inner = self.inner
        gates = inner.gate.float()
        means = gates.abs().mean(-1).tolist()
        # correlation between pass 0 and pass r across dimensions
        def corr(a, b):
            a = a - a.mean()
            b = b - b.mean()
            return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
        corrs = [round(corr(gates[0], gates[r]), 4) for r in range(1, gates.shape[0])]
        out = {"gate_means": [round(v, 6) for v in means],
               "gate_corr_vs_0": corrs,
               "loop_pos_rms": round(float(inner.loop_pos.float().pow(2).mean().sqrt()), 5)}
        if getattr(inner, "input_mix_logit", None) is not None:
            out["input_mix_alpha"] = round(float(torch.sigmoid(inner.input_mix_logit)), 5)
        return out


# The model's name (user, 2026-11-27): H-Net with looped inner layers.
HNeNeNet = HNetV5ByteLM


# ---- tests a caller can run without pytest ------------------------------------
def _self_test():
    """Fast CPU checks: shapes, init logits, STE, identity router, pad/truncate, causality."""
    torch.manual_seed(0)
    cfg = HNetV5Config(d_outer=64, d_middle=96, d_inner=128, outer_layers=2,
                       middle_layers=2, inner_layers=2, decoder_layers=2,
                       inner_loops=2, window=32, window_stage1=8, block_size=64, ffn_mult=2.0,
                       stage0_downsample_factor=4.57, stage1_downsample_factor=8.0)
    m = HNetV5ByteLM(cfg).eval()
    idx = torch.randint(0, 256, (2, 64))
    logits, loss = m(idx, idx)
    assert logits.shape == (2, 64, 256), logits.shape
    assert abs(loss.item() - math.log(256)) < 1e-4, f"init loss {loss.item()} != ln256"
    # identity router init survived the model's init
    assert torch.allclose(m.stage0.router.q.weight, torch.eye(64)), "router q not identity"
    assert torch.allclose(m.stage0.router.k.weight, torch.eye(64)), "router k not identity"
    # STE weight: forward 1, backward dp
    p = torch.tensor([0.2, 0.8], requires_grad=True)
    w = ste_weight(p)
    assert torch.allclose(w, torch.ones_like(w)), "STE forward is not 1"
    w.sum().backward()
    assert torch.allclose(p.grad, torch.ones_like(p)), "STE backward is not dp"
    # pad/truncate widths
    assert m.stage0.pad.delta == 0
    assert m.stage0.child.pad.delta == 32
    assert m.stage0.child.child.pad.delta == 32
    # causality: a boundary at byte t must not depend on bytes > t
    b_full, b1_full = m.chunk_boundaries(idx)
    b_prefix, _ = m.chunk_boundaries(idx[:, :48])
    assert torch.equal(b_full[:, :48], b_prefix), "stage-0 boundary looks ahead"
    # scale trace has every boundary and none are collapsed at init
    sc = m.scale_trace(idx[:1])
    for k in ("emb", "s0_enc", "s0_chunk", "s1_enc", "s1_chunk", "inner_in", "inner_out",
              "s1_out", "s0_out"):
        assert k in sc, f"missing scale {k}"
    for k in ("s0_enc", "s1_enc", "inner_out", "s0_out"):
        assert sc[k] > 1e-3, f"{k} collapsed at init: {sc[k]}"
    # checkpoint round trip (including the fixed loop_pos buffer)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    m2 = HNetV5ByteLM(cfg)
    m2.load_state_dict(sd)
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k
    # reference routing: no learnable threshold, first position always a boundary
    assert not hasattr(m.stage0.router, "boundary_offset"), "router must not have an offset"
    pr = torch.randn(2, 7, 64)
    pp, bb = m.stage0.router(pr)
    assert pp.shape == (2, 7) and bb.shape == (2, 7)
    assert float(pp[:, 0].min()) == 1.0, "first position must be a boundary"
    assert torch.allclose(bb, (pp > 0.5).float()), "hard boundary must be 1[p>0.5]"
    assert float(pp.min()) >= 0.0 and float(pp.max()) <= 1.0, "p must lie in [0,1]"

    # smoothing module: EMA over chunk positions with the start probabilities
    xs = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]]])  # B=1, M=3, D=2
    ps = torch.tensor([[0.5, 0.25, 1.0]])
    zb = smooth_chunks(xs, ps)
    manual = torch.zeros_like(xs)
    prev = torch.zeros(1, 2)
    for i in range(3):
        prev = ps[:, i:i + 1] * xs[:, i] + (1 - ps[:, i:i + 1]) * prev
        manual[:, i] = prev
    assert torch.allclose(zb, manual, atol=1e-5, rtol=1e-4), "smoothing module is not the EMA"

    # ratio loss is the reference Eq. (10): minimum 1 at F = G = 1/N
    from hnet import load_balancing_loss
    N = 4.57
    p_hit = torch.full((1, 100), 1.0 / N)
    b_hit = (torch.arange(100)[None, :] % 4 == 0).float()
    assert abs(float(load_balancing_loss(p_hit, b_hit, N)) - 1.0) < 0.1, "ratio loss value off"
    p_bad = torch.ones(1, 100)
    b_bad = torch.ones(1, 100)
    assert float(load_balancing_loss(p_bad, b_bad, N)) > 2.0, "ratio loss must rise at F=G=1"
    print("router: fixed cos<0 threshold; smoothing EMA and ratio loss verified")

    # 7:1 inner cycle builds the right mixer types (8 blocks = 7 linear + 1 attention)
    kinds = inner_block_kinds("GGGGGGGA", "gdn", 8)
    assert kinds == ["gdn"] * 7 + ["attn"], kinds
    kinds16 = inner_block_kinds("GGGGGGGA", "gdn", 16)
    assert kinds16 == ["gdn"] * 7 + ["attn"] + ["gdn"] * 7 + ["attn"], kinds16

    # the confirmed small config instantiates and keeps the init contract
    m = HNetV5ByteLM(HNetV5Config.small())
    assert 90e6 < m.n_params() < 100e6, f"small preset {m.n_params()/1e6:.1f}M not <100M"
    print(f"HNetV5 small preset: {m.n_params()/1e6:.1f}M params")

    # 1-stage config: stage0 -> inner (no stage1)
    for tie_outer in (False, True):
        cfg1 = HNetV5Config(
            n_stages=1, d_outer=64, d_inner=128,
            stage0_encoder_layers=2, stage0_decoder_layers=2,
            stage0_pattern="A", stage0_window=16, router_tie_outer=tie_outer,
            inner_layers=2, inner_pattern="A", inner_loops=3, inner_gate_init=1.0,
            block_size=64, ffn_mult=2.0, stage0_downsample_factor=4.57,
        )
        m1 = HNetV5ByteLM(cfg1).eval()
        logits1, loss1 = m1(idx, idx)
        assert logits1.shape == (2, 64, 256), logits1.shape
        assert abs(loss1.item() - math.log(256)) < 1e-4, f"1-stage init loss {loss1.item()}"
        assert len(m1.router_ios) == 1
        if tie_outer:
            assert torch.allclose(m1.stage0.router.proj.weight, torch.eye(64))
        else:
            assert torch.allclose(m1.stage0.router.q.weight, torch.eye(64))
            assert torch.allclose(m1.stage0.router.k.weight, torch.eye(64))
        b1_full, b1_s1 = m1.chunk_boundaries(idx)
        b1_pref, _ = m1.chunk_boundaries(idx[:, :48])
        assert torch.equal(b1_full[:, :48], b1_pref), "1-stage stage-0 boundary looks ahead"
        assert torch.all(b1_s1 == 0)
        sc1 = m1.scale_trace(idx[:1])
        for k in ("emb", "s0_enc", "s0_chunk", "inner_in", "inner_out", "s0_out"):
            assert k in sc1 and sc1[k] > 1e-3, (k, sc1.get(k))
        rp1 = m1.representation_stats(idx[:1])
        assert not math.isnan(rp1["p0_std"]) and math.isnan(rp1["p1_std"])
        li1 = m1.loop_instrument()
        assert len(li1["gate_means"]) == 3
        assert m1.param_stage("tok_emb.weight") == 0
        assert m1.param_stage("stage0.enc.0.attn.qkv.weight") == 0
        assert m1.param_stage("stage0.child.blocks.0.attn.qkv.weight") == 2
        assert m1.param_stage("head.weight") == 2
        sd1 = {k: v.clone() for k, v in m1.state_dict().items()}
        m1_rt = HNetV5ByteLM(cfg1)
        m1_rt.load_state_dict(sd1)
        for k, v in m1.state_dict().items():
            assert torch.equal(v, m1_rt.state_dict()[k]), k

    # 1-stage with inner_proj + inner_state_norm + idempotence check for pass curve
    cfg1p = HNetV5Config(
        n_stages=1, d_outer=64, d_inner=128,
        stage0_encoder_layers=2, stage0_decoder_layers=2,
        stage0_pattern="A", stage0_window=16, router_tie_outer=False,
        inner_layers=2, inner_pattern="A", inner_loops=6, inner_gate_init=1.0,
        inner_proj=True, inner_state_norm=True,
        block_size=64, ffn_mult=2.0, stage0_downsample_factor=4.57,
    )
    m1p = HNetV5ByteLM(cfg1p).eval()
    lg1p, ls1p = m1p(idx, idx)
    assert lg1p.shape == (2, 64, 256)
    assert abs(ls1p.item() - math.log(256)) < 1e-4, f"1-stage proj init loss {ls1p.item()}"
    sc1p = m1p.scale_trace(idx[:1])
    assert abs(sc1p["inner_in"] - 1.0) < 1e-2, sc1p["inner_in"]
    with torch.no_grad():
        saved_g = m1p.inner.gate.detach().clone()
        m1p.inner.gate[2:].zero_()
        lg_full, _ = m1p(idx)
        m1p.inner._passes_override = 2
        lg_two, _ = m1p(idx)
        m1p.inner._passes_override = None
        m1p.inner.gate.copy_(saved_g)
        diff_idem = (lg_full - lg_two).abs().max().item()
        assert diff_idem < 1e-5, f"state_norm pass-curve idempotence failed: {diff_idem}"

    # 1-stage with inner_input_mix: scalar alpha gets gradient across passes r > 0
    cfg1m = HNetV5Config(
        n_stages=1, d_outer=64, d_inner=128,
        stage0_encoder_layers=2, stage0_decoder_layers=2,
        stage0_pattern="A", stage0_window=16, router_tie_outer=False,
        inner_layers=2, inner_pattern="A", inner_loops=3, inner_gate_init=1.0,
        inner_input_mix=True, block_size=64, ffn_mult=2.0, stage0_downsample_factor=4.57,
    )
    m1m = HNetV5ByteLM(cfg1m)
    m1m.head.weight.data.normal_(0, 0.02)
    lg1m, ls1m = m1m(idx, idx)
    ls1m.backward()
    assert m1m.inner.input_mix_logit.grad is not None, "input_mix_logit received no grad"
    assert "input_mix_alpha" in m1m.loop_instrument()
    print("HNetV5 1-stage self-test PASS")
    print("HNetV5 self-test PASS")


if __name__ == "__main__":
    _self_test()