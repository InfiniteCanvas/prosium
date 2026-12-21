# Provenance: what is ours and what is borrowed

Status tags: **faithful** (same algebra), **adapted** (same role, different operator/constants), **inspired only** (concept only), **library** (external dependency), **not used** (explicit exclusion).

> *Scope:* Cross-checked against code and `docs/` (`2026-12-01` audit + post-`v12` updates).

## 1. Summary Table

| component | source | status | lives in |
| --- | --- | --- | --- |
| 2-stage nesting (enc / main / dec) | arXiv:2507.07955 + goombalab/hnet `configs/hnet_2stage_L.json` | faithful | `hnet_v5.py::Stage`, `HNetV5ByteLM` |
| 1-stage local codec (`--n-stages 1`, `v12`) | arXiv:2507.07955 1-stage + `2+2 w=16` untied Stage 0 | adapted | `hnet_v5.py::HNetV5ByteLM` |
| Dynamic chunking (`Router`, `chunk`, `dechunk`) | arXiv:2507.07955; `hnet/modules/dc.py` | faithful | `hnet.py::Router`, `hnet_v5.py::chunk_fast`, `::dechunk` |
| `PadTo`, `RMSNorm` stage caps, `out * ste(p) + residual`, zero-init `residual_proj`, `_scale_out`, ratio loss Eq. (10) | `goombalab/hnet` (`hnet.py`, `isotropic.py`, `dc.py`) | faithful | `hnet_v5.py` (`PadTo`, `ste_weight`, `Stage`, `_init_weights`) |
| Boundary `Router` (identity init, fixed `p=0.5`, pos 0 boundary) | `goombalab/hnet` `RoutingModule` | faithful | `hnet.py::Router`, `hnet_v5.py::_init_weights` |
| Mamba-2 outer/inner mixers | `goombalab/hnet` | **not used** (`v16` rejected `S0-M2`) | Replaced by `GatedDeltaNet + Attn` (`GA`) in Stage 0 (`v16`+) |
| Per-token loop gates `[loops, d_model]` & looped inner net | GLM-5.4 / SenseNova-Loop-9B | inspired only | `hnet_v5.py` `gate[r]`, `--inner-loops` |
| GLM-5.4 weight retrofit recipe | GLM-5.4 | **not used** | Analysed in `findings.md` §8 |
| Low-rank per-pass gate (`gate_rank 64`) | Inkling-2-Mini | **not used** | Free per-dim vector gate |
| Pre/post framing blocks (`--inner-pre/post-blocks`) | Inkling-2-Mini | faithful in shape (now `pre=0, post=0`) | `hnet_v5.py` (`pre=0, post=0` won in `v14`) |
| `GatedDeltaNet` / `GatedLinearAttention` | `fla 0.6.0` | library | `mixers.py::_FLAMixer` |
| Sliding-window causal attention + RoPE | `flash_attn` `window_size=(W,-1)` | adapted | `attention.py::WindowedAttention`, `attention_flex.py` |
| Standard optimization / stats | AdamW (`β=(0.9,0.95), wd=0.1`), STE, Wilson CI, ridge probe | faithful / library | `train_v5.py`, `curriculum.py`, `probe_loop_reads.py` |

## 2. Dynamic Chunking vs. H-Net Reference

- **Verbatim H-Net equations** verified (`20/20` checks, `max|diff| <= 1.19e-7`) in [`hnet.py`](../experiments/train/hnet.py) and [`verify_paper_equations.py`](../experiments/train/verify_paper_equations.py):
  - `p_t = 0.5 * (1 - cos(q_t, k_{t-1}))`, `p_1 = 1`, `b_t = 1[p_t >= 0.5]` (fixed `cos = 0` threshold, no learnable offset).
  - `z_bar_t = P_t * z_hat_t + (1 - P_t) * z_bar_{t-1}`, `c_t = p_t if b_t else 1 - p_t`, `out_t = STE(c_t) * z_tilde_t`.
  - Ratio loss Eq. (10): `N/(N-1) * ((N-1)*F*G + (1-F)*(1-G))`.
  - **Key implementation traps:** `P_t` differs from `p_t` at position 0; `cumsum(b)` indexes from `0`; gradients for `b_t` flow *only* through ratio/rate losses (STE is only on `c_t`).
- **Our additions (not from paper):** explicit `chunk_rate_weight` anchor (prevents `keep0 → 0`), custom `aux_loss_weight` (`0.02–0.03`), untied Stage-0 router (`router_tie_outer=False`), `E1-Stage0` `ByteEngram`, `per_pass` MoE + `ZeroCenteredRMSNorm`, and `GA` / `GGGA` mixer substitutions (cannot be quoted as a like-for-like H-Net comparison).

## 3. Loop, Mixers & Attention Substitutions

- **GLM-5.4 & SenseNova-Loop-9B:** Concept-only inspiration for looped blocks (`--inner-loops`) and per-token `[loops, d_model]` gates (`hnet_v5.py`). GLM-5.4 joint-training retrofit was retracted from "impossible" to "feasible with joint encoder training" ([findings.md](findings.md) §8), but remains unused. Neither exact SenseNova nor GLM gating formulas were transcribed from upstream code.
- **Inkling-2-Mini (`num_hidden_layers=24, d=2304, core 6..18, passes=3, gate_rank=64`):** Inspired optional `--inner-pre-blocks` / `--inner-post-blocks` (note: earlier docs mislabelled 1-block `GGGA` framing as full GGGA; `inner_block_kinds("GGGA", "gdn", 1)` returns `['gdn']`). `v14-iso` superseded framing with `pre=0, post=0`.
- **`fla` 0.6.0 & `WindowedAttention`:** Replaced Mamba-2 initially due to `sm_121a` build issues (`S0-GDN-Hyb` `GA` later beat `S0-M2-Hyb` in `v16` Stage 2 ablation). `fla` kernels require BF16 activations (hence BF16 autocast). `WindowedAttention` / `FlexWindowedAttention` explicitly mask left-causal windows `(W, -1)`; outer stages stay local (`window=16` in `v12`–`v17`), inner loop uses global + local KV-shared window.
- **Per-stage LR multipliers (`resolved 2026-12-01`):** Pre-`2026-12-01` runs mistakenly compounded `lr_multiplier_for` (`3.0×` Stage 0, `5.1×` Stage 1, `4.59×` inner). Fixed to match arXiv:2507.07955 Appendix C directly (verified in `verify_paper_equations.py`).
