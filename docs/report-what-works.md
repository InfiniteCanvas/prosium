# What Works, and Why Combining Them Has Been Hard

**Date:** 2026-12-21  
**Scope:** `v1`–`v17-mopd-20k` and `flat-pointer` ([findings.md](findings.md), [versions/](../versions/README.md), [benchmarks/](../benchmarks/README.md))  
**Sign convention:** For loss-ablation deltas (`abl`, `gate_zero`, `compute`, `resample`, `n_R − n_1`), **negative means the path/extra pass helps**; the uniform byte floor is `5.5452` nats (`log(256)`). Values past `5.5452` indicate a broken decoder, not removed computation.

---

## Executive Summary

Dynamic chunking (H-Net) and looped layers each work independently. Combining them failed across `v1`–`v11` because Stage 0's byte residual or Stage 1's GDN stack bypassed the looped inner trunk. Dropping Stage 1 (`--n-stages 1`, `v12`) made the loop load-bearing on prose (`gate_zero = −1.158..−1.766`, `resample = −0.098..−0.265` nats). Subsequent single-variable ablations (`v13`–`v17-mopd-20k`) scaled the recipe to `229.42M` total / `51.34M` active params (`1.1127` FineWeb bpb, `1.0317` `4K..8K` bpb, `89.63%` unified RPG strict, `405–480 B/s` CUDA-graph decode).

| component / milestone | status | key evidence | source |
| --- | --- | --- | --- |
| **Dynamic chunking alone (H-Net)** | **Works** | 2-stage entity split `1.3%` (vs `21.4%` words), ~4× training speed, `20/20` eq checks; 1-stage `21–22M` beats 50M `v10-a` (`1.638` vs `1.751` bpb) | [findings.md](findings.md) §5c, §5d, §18, §23 |
| **Looped layers alone (`flat-pointer`)** | **Works (5 seeds)** | `acc(k=1)`: `0.167–0.199` (`R=1`) → `0.993–1.000` (`R ≥ 2`) in all 5 seeds; `start_at_end`: `acc(4, R=4) = 0.99` (`n=4,000`) | [versions/flat-pointer/](../versions/flat-pointer/README.md) |
| **2-stage H-Net + loop (`v1`–`v9`)** | **Bypassed** | Deleting upper hierarchy costs `0.2%` accuracy (`v8`); loop-input `seed R² = 0.025` linear / `0.001` MLP vs `0.984` byte embed | [findings.md](findings.md) §13, §19 |
| **2-stage, demoted Stage 0 (`v10-a`, `v11`)** | **Stage 1 absorbs work** | Path load-bearing (`abl = −0.20..−0.25`), but Stage 1 absorbs ~86–92%; `R=3` gates stall at `1.2%` and tie controls within `0.0020/0.0046` noise | [v10](../versions/archive/v10-bypass-removed/README.md), [v11](../versions/archive/v11-extra-passes/README.md) |
| **1-stage H-Net + loop (`v12`)** | **Superseded** | Clears T9.3 (`gate_zero −1.766`, `resample −0.098..−0.265`), **but** `R∈1..6` spikes Pass 1 (`14.67` vs `1.26`), losing `0.067` bpb to `R=1` | [v12](../versions/v12-1stage-loop/README.md) |
| **1-stage + fixed-`R` + `--inner-write-norm` (`v13`–`v15a-cm`)** | **Works** | `v13` `2.93M` `L=1,R=6`: `−0.0422` trainer / `−0.0381` 64 KB bpb (`58.6%` depth gap, `3.77×` fewer params); `v15a-cm` `48.66M`: `n4−n1 = −1.033` FW, `1.1990/1.1748/0.7802/1.1229` bpb | [v13](../versions/v13-write-norm-loop/README.md), [v14](../versions/v14-inner-topology/README.md), [v15a-cm](../benchmarks/v15a-cm/README.md) |
| **`v16` (`S0-GDN-Hyb + E1-Stage0`, `66.11M`)** | **Superseded by `v17`** | `72k` WSD: `1.1416/1.1211/0.7020/1.0189` bpb, `gshare=46.84%`, invented `re_emit 15/18` FW (`Vaelthorn 4/6`), `561–1,153 B/s` decode | [benchmarks/v16/](../benchmarks/v16/README.md), [findings.md](findings.md) §29–§35 |
| **`v17` (`ZeroNorm + per_pass MoE + 1M E1`, `229.42M` / `51.34M` act)** | **Best overall** | Pretrain `1.1127` FW / `1.0867` EPUB / `1.1539` GB / `0.6387` Code / `0.9645` Math (`0/20` dead slots); `8K` `4K..8K=1.0317`, recall `@4k=+1.307`; `405–480 B/s` decode; `v17-mopd-20k` `89.63%` RPG / `1.8864` judge / `1.1325` FW | [v17](../benchmarks/v17/README.md), [v17-mopd](../benchmarks/v17-mopd/README.md), [v17-mopd-20k](../benchmarks/v17-mopd-20k/README.md), [findings.md](findings.md) §37–§46 |

---

## 1. What Works Alone: Dynamic Chunking (H-Net)

[hnet.py](../experiments/train/hnet.py) / [hnet_v5.py](../experiments/train/hnet_v5.py) match Eqs. (4)–(10) and Appendix C of `arXiv:2507.07955` across `20/20` checks in [verify_paper_equations.py](../experiments/train/verify_paper_equations.py) (`max|diff| <= 1.19e-7`).

- **Entity chunking (2-stage, ~37 B/chunk, `findings.md` §5c):** Novel proper nouns sit in 1 chunk from first mention (`1.3%` internal split vs `21.4%` capitalised words). Loss on unseen `Vaelthorn` drops `2.76 → 0.03` nats (`m1→m5`, `4/6` re-emissions) vs `5.13 → 0.67` on `Kvrnnthq`. In `v1` (`156.6M`), `500`/`1,000`-B entity recall hit `0.906` / `0.372` (`keep1 0.11–0.15`, `p1 std 0.22–0.31`, `s1cos 0.62–0.81`).
- **Throughput (`~4×`, `findings.md` §5d):** 75M 2-stage H-Net trains at `~74–80 KB/s` vs `~17–20 KB/s` for 94M byte-level dense.
- **1-stage codec (`--n-stages 1`, `v12`):** `2+2 w=16` Stage 0 (`d_outer=160`) with an **untied** router (`router_tie_outer=False`, `keep0 = 0.221–0.234` vs `1/4.57 = 0.219`) beats 50M `v10-a` at `21–22M` (`1.6376` vs `1.7509` bpb) with `resample = −0.2646` / `−0.2426` nats (`23–29%` `gshare`).
- **Required invariants:** Untied router avoids double-splitting delimiters (`ent_split = 0.430` when tied); `chunk_rate_weight` is needed alongside Eq. (10) to prevent `keep0 → 0`; at Stage-0 (~4.57 B/chunk), 9-B words/names split at subword resolution (`word_stage0=1.0`, `name_stage0=0.946–1.000`).

---

## 2. What Works Alone: Looped Layers (`flat-pointer`)

No chunkers, no residual skip around the trunk (`0.96M` / `961,542` params, `d=256`, 4 heads, 1 block × `R∈1..6` via `x + gate[r] * block(norm(x))` on `k∈1..4`-hop permutation pointer chasing; `n=4,000` held-out docs, `findings.md` §20):

- **5-seed `standard` layout (`200k` steps, seeds `1337–1341`):** For `k=1`, `acc` jumps from **`0.167–0.199` (`R=1`) → `0.993–1.000` (`R ≥ 2`) in all 5 seeds**. Matching `R = k+1` achieves `0.99±0.01` (`k=2`), `0.98±0.04` (`k=3`), `0.96±0.07` (`k=4`), vs `0.34±0.16`, `0.61±0.05`, `0.73±0.13` at `R=k`.
- **`start_at_end` layout (`40k`, seed `1337`):** Removing the 1-byte operand-fetch offset lifted `acc(4, R=4)` from `0.83 → 0.99` (`1.00/1.00/1.00/0.99` at `R=k`, `0.12/0.54/0.58` at `R=k−1`).
- **Caveats:** Synthetic `0.96M` task (not prose); `acc(4, R=4) >= 0.85` held on `3/5` seeds (`0.55–0.85` spread, so pass-count compilation is *not established*); gate magnitudes vary across seeds and predict accuracy; `R=1` errors (`0.17–0.20`) mostly echo the neighbor (`1/16 = 0.0625` chance).

---

## 3. Why Combining Them Failed (`v1`–`v12`): Six Failure Modes

| mode | versions | measured signature | status |
| --- | --- | --- | --- |
| **1. Stage-0 bypass & operand starvation** | `v1`–`v9`, `v10-b` | Deleting upper stack costs `0.0%` chain / `0.2%` direct (`v8`); `seed R² = 0.025` linear / `0.001` MLP vs `0.984` byte embed; Stage-1 boundaries 29 B stale; recon (`v7-recon`: `0.000`), lookback (`v7-lookback`: `+0.014`), and next-head (`v10-b`: `resample −0.0005`) all failed | Fixed (`v10-a` / `v12`) |
| **2. Stage-1 GDN absorption** | `v10-a`, `v11` | `abl = −0.20..−0.25`, but 9 Stage-1 GDN layers absorb ~86–92%: `gate_zero = −0.0368`, `resample = −0.0211`; `v11-r3` gates open to `1.2%` and tie controls (`0.0024/0.0082` vs `0.0020/0.0046` noise) | Fixed (`v12` `--n-stages 1`) |
| **3. Free-skip halting collapse** | `v5-act`, `v6-scalar-stop` | Halting collapses to `1.00` pass (`std=0`) in ~200 steps; ponder cost `0.01`→11 passes, `0.20`→1; price conditioning inert | Dropped halting |
| **4. Cold-start `residual_proj` saddle & tied router** | `v12` Step 1, `v13` Step 3 | Tied router double-splits delimiters (`ent_split=0.430`); even with oracle delimiters, `residual_proj` (`s0_res=1.874`) hits 12-entity floor (`ans_ce=0.437`, `acc~0.13–0.19`) before inner net learns retrieval (`resample=+0.0001`) | Untied router fixed; synthetic lookup open (prose recall solved `v15a`–`v17`) |
| **5. `R∈1..6` Pass-1 spike & non-depth-starved prose** | `v12` Step 2 (`2B`) | `2A` (`L=2,R=1`, `1.6376`) tied `2C` (`L=12,R=1`, `1.6384`); `2B` (`1.7045`) spiked Pass 1 (`|step|=14.67` vs `1.05..1.26`), giving only `n6−n1 = −0.00138` nats (`3.9σ`) | Fixed (`v13` fixed-`R` + `--inner-write-norm`) |
| **6. Post-update `RMSNorm` attractor** | `v12` Step 2 (`2B-norm`) | `--inner-proj --inner-state-norm` collapsed into `cos_prev = 0.99990` (`rel_move = 0.0139`); FineWeb `1.7511`, `resample = −0.0165`, passes hurt (`+0.00096` nats) | Left disabled |

*(Note: `v1`'s early `−4.12` nat compute-ablation exceeded `5.5452` and broke the decoder; by step `5,000` clean `gate_zero` was `−0.0005`, `0.1–0.2%` `gshare`.)*

---

## 4. What Made the Combination Work (`v13`–`v17-mopd-20k`)

Every milestone below passed single-variable controlled gates (`64 KB` `probe_abl.py` / `probe_v13_diag.py` on held-out slices; negative deltas = helps; `recall500` in nats/B; invented `re_emit` out of `18` prompts on `fineweb_11500mb.eval.npy`):

| Milestone | Params (`active + Engram`) | FineWeb bpb | LN-EPUB bpb | Code bpb | Math bpb | `resample` FW | `n_R − n_1` FW | `gshare` | Notes / Entity Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v12` `2A` (`L=2,R=1`, `5k`)** | `21.0M` | `1.6885` | — | — | — | `−0.2646` | — | `28.97%` | Clears T9.3 |
| **`v13` Arm D (`L=1,R=6,wnorm`, `15k`)** | `2.93M` | `1.5988` | — | — | — | `−0.3476` | `−0.5859` | `39.72%` | `−0.0422` trainer vs `R=1`, `58.6%` depth gap vs `11M L=6` |
| **`v14-iso` (`L=3,R=2,kv8`, `15k`)** | `6.18M` | `1.5342` | — | — | — | `−0.6427` | — | — | Beats `v14-pcc` by `−0.0461` bpb |
| **`v15a-60k` (`L=5,R=4`, prose)** | `48.66M` | `1.2083` | `1.1524` | `1.6489` | `1.6563` | `−1.0182` | `−0.8806` | — | `re_emit 8/18`, `recall500 +2.562` |
| **`v15a-cm-72k` (`L=5,R=4`, `c+m`)** | `48.66M` | `1.1990` | `1.1748` | `0.7802` | `1.1229` | — | `−1.0334` | `46.82%` | `re_emit 7/18`, `recall500 +2.192` |
| **`v16-72k` (`S0-GDN-Hyb+E1`)** | `49.33M + 16.78M` | `1.1416` | `1.1211` | `0.7020` | `1.0189` | `−0.9023` | `−0.6925` | **`46.84%`** | **`re_emit 15/18` (`Vaelthorn 4/6`)**, `recall500 +2.825` |
| **`v17-cool-72k` (`MoE+1M E1`)** | `51.34M + 33.57M` (`229.42M`) | **`1.1127`** | **`1.0867`** | **`0.6387`** | **`0.9645`** | **`−0.9866`** | `−0.2910` (`z=−46.4`) | `44.39%` | `Gutenberg 1.1539`, `0/20` dead slots, `recall500 +3.192` |
| **`v17-8k` (`+2k` Dense `8K`)** | `51.34M + 33.57M` (`229.42M`) | `1.1143` (`8K: 1.0349`) | **`1.0859`** | `0.6279` *(eval)* | `0.9745` *(eval)* | `−0.9845` | `−0.2942` (`z=−49.5`) | `44.46%` | `4K..8K = 1.0317`, `recall 500/2k/4k = +3.215/+2.355/+1.307` |

### Locked Recipe

1. **1-stage `S0-GDN-Hyb` (`GA`, `findings.md` §23, §29):** `1× GatedDeltaNet + 1× Attn(w=16)` per encoder/decoder with untied router cut 64 KB FineWeb by `−0.1414` bpb at `5.51M` (`1.3970` vs `1.5384`) and lifted `recall500` (`+1.473`, `15/18` `re_emit`).
2. **Stage-0 exit `ByteEngram` (`E1-Stage0`, `findings.md` §30):** Causal byte n-grams `(2,3,4,6)` (`2` heads, `d_head=32`, zero-wd, zero-init `conv1d(k=4)` after `stage0.enc[0]`) cut another `−0.0321` bpb at `14.0M` (`1.3649`), cut name split (`0.967 → 0.758`), and hit `16/18` invented / `14/18` nonsense re-emission.
3. **Fixed-`R=4` loop + `--inner-write-norm` + KV sharing (`findings.md` §24–§25):** Normalizing loop deltas (`rms_norm(delta)`) keeps `step_rms` bounded (`1.04..1.30` in `v13`, `0.416..1.775` in `v16-72k`). `v14` locked `R=4` (`−0.0169..−0.0216` bpb vs `R=6`), `--loop-kv-sharing --loop-local-window 8` (`~1.1×` decode KV cache), and `pre=0, post=0` uniform looping (`−0.0461` vs `v14-pcc`).
4. **WSD `code+math` schedule + SFT replay (`findings.md` §25, §27–§28, §33):** `code+math` mid-training + linear cooldown improved all domains without regression. Mixing `15%` raw FineWeb into SFT (`--replay-frac 0.15`) cut forgetting by `92%` (`3.0443 → 1.7154`) and improved `bark_bpb` (`1.1151 → 1.0361`).
5. **GB10 compiler/memory stack (`findings.md` §26, §32, §37–§41, §46):** `smooth_triton` + trash-slot `chunk_fast`, `--no-residual-fp32`, `--flex-kv-sharing --chunk-bucket 128`, `--compile-scope inner` (`cache_size_limit = 64`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and flushing UMA `buff/cache` when `cudaMemGetInfo` is starved.
6. **`v17` M4-Yoink + Post-Training (`findings.md` §37–§45):** `--zero-centered-norm --qk-norm --qk-norm-wd` + `per_pass` 16-expert `FineGrainedMoEFFN` (`−0.0276` bpb, `min_load=0.018..0.037` at `15k`, `torch._grouped_mm` BF16 autocast fix, `--moe-bias-lr 5e-3→1e-3→5e-4` clearing step-10k limit cycle by 20k) + `+2k` Dense `2K→8K` (`3×` faster than unfused gather) + MoE `StaticV16Decoder` (`405–480 B/s`, `64/64` parity). Scaling Ambient post-training to 7-teacher `19.8k`-scene (`51,649`-row) 1-epoch SFT + `364`-pair DPO + `2,400`-step Mini-MOPD (`v17-mopd-20k`) cut `eval_gold` SFT NLL by `−0.0972` bpb (`1.2863 → 1.1891`), lifted blind `qwen4-max` coherence to `1.8864` (`30W/3T/11L`), lifted RPG strict to `89.63% / 89.44%`, and removed `"Twenty-one"` price priors (with DPO `ambient_scene` compression `4.29→3.00` lines and MOPD `T_amb` gold-NLL dilution `+0.091` bpb noted).

### Controlled Rejects (Do Not Re-Propose)

| rejected idea | version | measured failure | source |
| --- | --- | --- | --- |
| Unnormalized `R=6` (`C`) & `--inner-input-mix` (`E`) | `v13` | Pass 5–6 `step_rms` explosion (`4.98 / 5.33`), negative late gates (`−0.53..−0.73`), `20.6%` / `7.3%` gap closed | [§24](findings.md#24-v13-1-stage-local-codec--fixed-r-loop-with---inner-write-norm-delivers-the-first-confound-free-prose-looping-win) |
| `--inner-proj` (`v14-proj`), `v14-pcc` | `v14` | `v14-proj` missed `0.005` FW gate (`−0.0047`) & `−2.8 pp` RPG strict; `v14-pcc` lost `+0.0461` FW bpb | [§25](findings.md) |
| `v15a-wide`, `torchao` FP8, MXFP8 | `v15` | `v15a-wide` `−11.9%` slower at `bs=64`; FP8 `−20.3%` slower; MXFP8 unsupported on `sm_121a` | [§26](findings.md) |
| Pure recurrent `S0-GDN` / `S0-M2` & `S0-M2-Hyb` | `v16` S2 | Pure mixers failed `resample` gate (`−0.107 / −0.154`); `S0-M2-Hyb` `−0.0115` bpb & `0/18` recall | [§29](findings.md) |
| Chunk-boundary Engram (`E2-Inner`) | `v16` S3a | Only `−0.0050` bpb (`1.3921`), regressed recall (`+0.808` vs `+1.723`, `9/18` vs `16/18`) | [§30](findings.md) |
| 4-branch mHC (`HC4-mHC`) | `v16` S3b | Regressed FW by `+0.0254` bpb (`1.3903`), halved `n6−n1` (`−0.243`), cut recall (`+0.614`) | [§31](findings.md) |
| `SharedKVMQAAttention` (`kv_heads=1`) | `v17` S1 | Cut `recall500` (`+1.759 → +0.702`), halved `n6−n1` (`−0.225`), bypassed Flash SDPA (`77.1` vs `18.6 ms` @ `16k`) | [§37, §39](findings.md) |
| Shared router on looped MoE (`2A-moe-shared`) | `v17` S2 | Single `expert_bias` collapsed Pass 0 (`min_load=0.0`, `load_cv=1.68` Pass 5), halved `resample` (`−0.124`), zero bpb gain | [§38](findings.md) |
| Unfused gathered `MSA2` `< 100 KB` (`3B`) | `v17` S3 | PyTorch gather ran `3×` slower end-to-end (`52.3` vs `157.7 KB/s`); needs fused Triton kernel | [§39](findings.md) |
| Aggressive DPO (`400`st, `lr=2e-5, beta=2.0`) | `v16` S4 | Overfit `117` pairs by step `100` (`eval_gen 1.07 → 2.73`, `ambient_scene 0%`, `−0.273` coherence) | [§40](findings.md) |

---

## 5. Open Problems

1. **Active capacity ceiling (`51.34M` active):** With `~20k` 7-teacher scenes eliminating memorized price priors and fixing titled cast formatting, remaining multi-turn morphological/logic slips in [`v17-mopd-20k` samples](../benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md) require scaling active FLOPs (`80–150M+` active) and/or donor distillation/retrofit (`§45`).
2. **DPO length preservation & MOPD weighting:** Length-normalized `120`-step DPO compresses `ambient_scene` outputs toward `3` lines (`4.29 → 3.00`), and `0.45 T_amb` MOPD dilutes `eval_gold` NLL by `+0.091` bpb (`1.2516 → 1.3429`).
3. **`>100 KB` sparse context:** [`sparse_msa2.py`](../experiments/train/sparse_msa2.py) requires a fused Triton block-sparse kernel to beat Dense attention latency beyond `8K` (`§39`).
