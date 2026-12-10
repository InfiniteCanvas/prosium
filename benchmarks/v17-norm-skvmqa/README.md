# `v17` Stage 1 — Zero-Centered RMSNorm, QK-Norm Weight Decay & MSA2 Shared-KV MQA

Completed **2026-12-10** on ASUS Ascent GX10 (`NVIDIA GB10`, `sm_121a`, `15,000` steps / `492 MB` FineWeb behind `E1-Stage0`, `0` NaNs, `0` alarms). Modules: [`experiments/train/norms.py`](../../experiments/train/norms.py) and [`experiments/train/attention_msa2.py`](../../experiments/train/attention_msa2.py).

## 1. Main Comparison (`ckpt_0015000.pt`, FineWeb Eval)

All `past_uniform_floor` flags are `false` (`5.5452`-nat floor; `512 KB` = first `256` windows of `fineweb_11500mb.eval.npy`).

| Arm | Inner KV Ratio | Params | Med KB/s | Trainer `fw_bpb` | 64 KB `full_bpb` | 512 KB `bpb ± SEM` | `resample` (nats) | `n6 − n1` (nats) | `gshare` | `step_rms` | `recall500` | `reemit` (`fam/inv/nons`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| **`E1-Stage0`** | `1.0×` | `14.04M` | `190.4` | `1.3602` | `1.3649` | `1.3572 ± 0.0107` | `−0.2238 ± 0.0123` | `−0.5063 ± 0.0101` | `38.79%` | `1.011..1.035` | `+1.723` | `11 / 16 / 14` |
| **`1A-norm`** (`ZeroCentered + QK-Norm WD`) | `1.0×` | `14.04M` | `~176` | **`1.3277`** | `1.3713` | `1.3638 ± 0.0108` | **`−0.2482 ± 0.0135`** | `−0.4690 ± 0.0084` | `39.59%` | `0.993..1.050` | **`+1.759`** | `13 / 14 / 10` |
| **`1B-skvmqa`** (`1A + kv_heads=1, r32/n96`) | **`6.0×` less** | `14.01M` | `~170` | `1.3300` | `1.3755` | `1.3665 ± 0.0108` | `−0.2393 ± 0.0125` | `−0.2250 ± 0.0046` | **`40.29%`** | `0.981..1.094` | `+0.702` | **`16 / 17 / 11`** |

- Sample panel (`bal_minp`, `400 B`): `1A` greedy `d2/rep3 = 0.491 / 1.000`, sampled `0.788 / 0.417`; `1B` greedy `0.500 / 1.000`, sampled `0.752 / 0.667` ([`samples_bal_minp.md`](../samples/v17-norm-skvmqa/samples_bal_minp.md)).
- Note on `sm_121a` Triton SRAM ceiling: `d_qk = 256, d_v = 192` in `FlexAttention` backward exceeded GB10's `101,376 B` SM shared memory (`114,688 B` required); capping `d_qk = 32 + 96 = 128` passes full forward+backward under `torch.compile`.

## 2. Gate Verdict & Decision for Stage 2

1. **`1A-norm` (`--zero-centered-norm --qk-norm --qk-norm-wd`) → CARRY INTO STAGE 2:** Within noise (`0.6 SEM`, `+0.0066` bpb on 512 KB) of `E1-Stage0`, beat `E1-Stage0` on trainer `heldout_fineweb_bpb` (`1.3277` vs `1.3602`), strengthened `resample` (`−0.2482`), lifted `gshare` (`39.59%`), improved `recall500` (`+1.7588`) and `inv m1→m5` (`2.772 → 0.009`, `308×`), and provides M4's weight-decay-anchored norm/QK stability for MoE in Stage 2.
2. **`1B-skvmqa` (`kv_heads=1`) → HOLD FOR STAGE 3 (`MSA2`):** Cut inner KV cache `6.0×` within `+0.0027` bpb of `1A` on 512 KB and achieved `17/18` (`94.4%`) invented re-emission, while lifting `R=1` base bpb (`2.0478 → 1.7002`). However, compressing all 6 heads into 1 KV head at `d_inner=384` reduced `n6 − n1` to `−0.2250` (missing `<= −0.45`) and dropped `recall500` from `+1.759 → +0.702`. Keep full MHA in Stage 2 so MoE routing is not confounded by KV-head bottlenecks, and test `SharedKVMQAAttention` + sparse indexing in Stage 3 (`2K → 8K`).

Sources: [`1a_probe_abl_64k.json`](./1a_probe_abl_64k.json), [`1a_probe_pass_norms.json`](./1a_probe_pass_norms.json), [`1a_pass_curve_64k.json`](./1a_pass_curve_64k.json), [`1a_entity_handling.json`](./1a_entity_handling.json), [`1b_probe_abl_64k.json`](./1b_probe_abl_64k.json), [`1b_probe_pass_norms.json`](./1b_probe_pass_norms.json), [`1b_pass_curve_64k.json`](./1b_pass_curve_64k.json), [`1b_entity_handling.json`](./1b_entity_handling.json), [`samples_bal_minp.html`](../samples/v17-norm-skvmqa/samples_bal_minp.html).
