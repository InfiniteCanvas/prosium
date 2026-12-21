# Architecture versions

Milestone snapshots (older `v1`–`v11` live in [`archive/`](archive/); shared model code stays in [`../experiments/train/hnet_v5.py`](../experiments/train/hnet_v5.py); `v15`–`v17` scale-up benchmarks live under [`../benchmarks/`](../benchmarks/README.md)).

## Active & Milestone Versions

| version | what changes | status | headline |
| --- | --- | --- | --- |
| [v14](v14-inner-topology/) | inner topology sweep (`R=4`, `--loop-kv-sharing --loop-local-window 8`, `pre=0 post=0`, `smooth_triton`, `FlexWindowedAttention`, `--replay-frac 0.15`) | **locked `v15` recipe (2026-12-04)** | `v14-R4` `1.5772` bpb (`−0.0216` vs `D`); `v14-iso` (`L=3, R=2`) `1.5342` (`−0.0461` vs `v14-pcc`); `2.85×` GB10 speedup; replay cuts SFT forgetting `92%` (`3.044 → 1.715`) |
| [v13](v13-write-norm-loop/) | width-matched 1-stage (`d_inner=384`, 15k steps): fixed `R=6` + `--inner-write-norm` (`D`) vs `R=1` (`A`, `A-wn`), `L=6` (`B`), raw `R=6` (`C`), `input_mix` (`E`) | **first prose loop win (2026-12-04)** | Closes `58.6%` of `A-wn→B` depth gap at `2.93M` vs `11.05M` (`1.5451` vs `1.5873` / `1.5153`; `83%` from pure looping `−0.0422` trainer); `resample −0.3476`, bounded `step_rms=1.04..1.30`; `C`/`E` blow up pass 5–6 (`4.98/5.33`) |
| [v12](v12-1stage-loop/) | `--n-stages 1`, `2+2` `w=16` Stage 0, untied router + global inner (`L=2, R∈1..6` vs `R=1` vs `L=12`) | **T9.3 cleared (2026-12-02)** | `gate_zero −1.77/−1.73/−1.16`, `resample −0.098..−0.265`, beats 50M `v10-a` (`1.638` vs `1.751`); `2B-norm` collapses (`cos=0.9999`) |
| [flat-pointer](flat-pointer/) | no chunkers, no bypass: 1 shared block × `R` on k-hop pointer chasing | **positive loop proof (5 seeds)** | `acc(k=1)` jumps `0.167–0.199` (`R=1`) → `0.993–1.000` (`R≥2`) in all 5 seeds (`200k`); `start_at_end` `acc(4, R=4) = 0.99` (`n=4,000`) |

## Archived Versions (`versions/archive/`)

| version | summary | status |
| --- | --- | --- |
| [v11](archive/v11-extra-passes/) | `v10-a` `R=1→3`, zero-init gates | Decisive negative: gates stall at `1.2%`; ties `R=1` controls (`0.0024/0.0082` vs `0.0020/0.0046` noise) |
| [v10](archive/v10-bypass-removed/) | `--middle-residual-off` + Stage-0 `attn` (`v10-a`) / aux head (`v10-b`) | `v10-a` holds `abl −0.20`, but Stage 1 absorbs ~86–92%; `v10-b` aux head decorative (`+0.015–0.031`) |
| [v9](archive/v9-prog/) | prime-modulus written program task | `0.4%` (`3/800`), sits on uncomputing `0.407` floor (`0.412` vs `0.293`) at `2 B/param` |
| [v8](archive/v8-ladder/) | compositional depth ladder (`GATE_SPLIT_SEED=778899`) | 1-step `99.5%`, 2-chain `100%`, 2-direct `97.1%` (slips); earlier "0.2% transfer" retracted |
| [v7-lookback](archive/v7-lookback/) / [v7-recon](archive/v7-recon/) | byte lookback / byte reconstruction on chunk state | Lookback `seed R² = +0.014`; recon `0.000` (anchored) or collapses router |
| [v6-cot](archive/v6-cot/) / [v6-scalar-stop](archive/v6-scalar-stop/) | chain vs direct (`1%` vs `95%`) / monotone stop counters | Scalar halting collapsed or plateaued flat at `156.6M` |
| [v5](archive/v5-act/) / [v4](archive/v4-shallow-loop/) | ACT ponder halting / `4×12` shallow loop | ACT collapsed to `1.00` (`std=0`); `4×12` flattened by step `749` |
| [v3](archive/v3-code-math/) / [v2](archive/v2-latent-loop/) / [v1](archive/v1-two-stage-pass-through/) | code+math / empty latent loop / 2-stage `GGGA` baseline | Early loop `−4.12` invalid (`>5.5452` floor), `0.000` by step `5k`; entity chunking `1.3%` split works |

## Reporting Contract (`probe_abl.py`, `64 KB` fixed buffer, negative = helps)

Every milestone reports held-out `full_bpb`, all 4 ablations (`abl`, `gate_zero`, `compute`, `resample` checked `< 5.5452` nats), `n_R − n_1` pass curve + `probe_pass_norms` when `R > 1`, `gshare`, and router health (`keep0`, `p0_std`; plus `keep1`, `p1_std`, `s1cos` if 2-stage).
