# Architecture versions

One folder per architecture attempt, so versions can be compared directly. Each folder
holds the hypothesis, the exact configuration, the measured results, and a verdict.

The point of the numbering is that these are *different models*, not hyperparameter
variants of one: changing where the loop's state comes from or whether a stage bypass
exists changes what the network can learn.

---

## Active & Milestone Versions

| version | what changes | status | headline |
| --- | --- | --- | --- |
| [v13](v13-write-norm-loop/) | **width-matched 1-stage** (`d_inner=384`, 15k steps, 492 MB FineWeb): fixed `R=6` + `--inner-write-norm` (`D`) vs `L=1,R=1` (`A`), `L=1,R=1+wn` (`A-wn`), `L=6,R=1` (`B`), fixed `R=6` (`C`), `--inner-input-mix` (`E`) | **first joint prose loop win (2026-12-04)** | **closes 58.6% of `A-wn → B` (`63.0%` of `A → B`) depth gap at `2.93M` vs `11.05M` params** (`1.5451` vs `1.5873` `A-wn` / `1.5959` `A` / `1.5153` `B` bpb; `83%` of gain is pure `R=1→R=6` looping: `−0.0422` trainer / `−0.0381` 64 KB bpb); `resample = −0.3476` nats (stronger than 11M `B`), `p0_std = 0.312` (`thr = 0.033`), bounded `step_rms = 1.04..1.30`; raw fixed `R=6` (`1.5793`) & `input_mix` (`1.5901`) blow up pass 5–6 norms (`4.98 / 5.33`) |
| [v12](v12-1stage-loop/) | **1-stage** local byte codec (`n_stages=1`, stage-0 `2+2` window-16 attn, untied Eq. 4 router) + shallow global-attn inner core (`L=2, R∈{1,6}` vs `L=2, R=1` vs `L=12, R=1`, `21–22M` params) | **T9.3 cleared; pass delta small (2026-12-02)** | **clears T9 Item 3 by 2–5×** (`gate_zero −1.77 / −1.73 / −1.16`, `resample −0.098 / −0.265 / −0.243` nats) and beats 50M `v10-a` (`1.638–1.705` vs `1.751` bpb); `n6−n1 = −0.00138 ± 0.00035` nats (`3.9σ`) due to pass-1 norm spike (`14.67` vs `1.26`); `--inner-proj --inner-state-norm` creates a `cos=0.9999` attractor (`+0.00096` nats); cold-start synthetic pointer chasing stalls at `0.437` (`residual_proj` saddle) |
| [flat-pointer](flat-pointer/) | no chunkers and no bypass: the only trunk is one shared block applied R times. k-hop pointer chasing, `R` drawn per batch | **first positive loop result (5 seeds)** | `acc(k=1)` jumps `0.167–0.199` at `R=1` → `0.993–1.000` at `R >= 2` across all **5 seeds** (200k steps); `acc(4, R=4) = 0.99` with `--prompt-format start_at_end` (`n = 4,000`), showing the 40k ceiling was a one-byte layout offset |

---

## Archived Historical Versions (`versions/archive/`)

| version | what changes | status | headline |
| --- | --- | --- | --- |
| [v11](archive/v11-extra-passes/) | v10-a extended from R=1 to R=3 (`extend_passes.py`), gates zero-initialised (exact no-op), pass count drawn 1..3 per micro-batch | **negative, decisive** (2026-12-01) | new gates open to **1.2%** of pass 1 and stop; R=3 vs R=1 differ by 0.0024 bpb mean / 0.0082 max against a measured two-control noise bar of 0.0020 / 0.0046 — a measured tie at 50M params on prose |
| [v10](archive/v10-bypass-removed/) | three arms testing whether the 2-stage chunked path can be made load-bearing: control, forward next-8-bytes aux head, stage 0 demoted to local codec | **measured, 5,000 steps ×3** | 51.54M / 51.58M / 50.00M params. Demoting stage 0 (`v10-a`) holds `abl` at −0.20 nats on 64 KB buffer while being 1.53M smaller, though `gate_zero` (−0.022) and `resample` (−0.016) remain small because stage 1 absorbs most work. `v10-b` aux head beats OOS marginal by 0.015–0.031 nats (decoration) |
| [v9](archive/v9-prog/) | complete written program prompt (`f(x)=x*5+32`, prime moduli near 100/1000/10000) | **run 0 measured** | 3/800 = 0.4% exact; loss (0.412 bpb) sits on the "cannot compute" floor (0.407) vs computing floor (0.293) — learned format, not yet solving |
| [v8](archive/v8-ladder/) | mastery ladder over compositional depth, gated on held-out `GATE_SPLIT_SEED = 778899` operands | **stalled at stage 2** (2026-12-01) | 1-step direct 99.5% and 2-step **chain** 100% clear; 2-step **direct** stalls at 97.5% / 97.1% on arithmetic slips (293/300 exact). Prior "no transfer" result retracted as invalid test |
| [v7-lookback](archive/v7-lookback/) | learned summary of the W bytes before each chunk boundary, added to the loop's input | **closed partial** | moves seed R² only slightly from −0.004 to **+0.014** (`n=2,000`); insufficient to make a bypassed 2-stage loop compute |
| [v7-recon](archive/v7-recon/) | byte-reconstruction auxiliary loss on stage-1 chunk | **negative, closed** | four variants; with router held healthy by 1.0 anchor, seed R² stays 0.000 at step 1,000 (`archive/v7-plan.md` superseded) |
| [v6-cot](archive/v6-cot/) | chain (`⇝`) vs direct (`⇛`) recurrence evaluation on matched prefix | **diagnostic milestone** | direct 1% vs chain 95% over depths 2..8 (`n=100`); depth in tokens works where depth in unpressured 2-stage weights does not |
| [v6-scalar-stop](archive/v6-scalar-stop/) | monotone scalar stop counter riding the loop (4 poolings, ramped floor, convergence/correctness halting) | **closed** | every gating scheme reproduced the same flat pass curve at 156.6M |
| [v5](archive/v5-act/) | adaptive computation time: per-position halting with ponder cost | **dead end, decisive** | collapsed to 1.00 passes (`std 0.00`); price conditioning across 5 orders of magnitude was inert to 4 decimal places |
| [v4](archive/v4-shallow-loop/) | 4 layers × 12 passes instead of 12 × 4, at equal 48 layer-applications | **dead end** | larger early pass gap (0.344 vs 0.002 nats) that still flattened by step 749 |
| [v3](archive/v3-code-math/) | code and maths added to corpus; curriculum synth first then mixed | **partly run** | stage 1 trained to step 916 (synth bpb 0.41); loop still flattened by step 499 |
| [v2](archive/v2-latent-loop/) | empty latent loop state with input projected into every pass | **rejected** (2026-12-01) | loop takes 2× gradient share (5.8% vs 2.9%) at 1/3 the ablation cost (−0.34 vs −1.13 nats); pass curve flat |
| [v1](archive/v1-two-stage-pass-through/) | 2-stage dynamic chunking on GGGA + 12-layer loop (R=4), initial mechanical fixes | **retired** (2026-12-01) | chunking works (entity margin 0.004 → 0.37, bpb 2.37 → 1.41); early −4.12 nats ablation exceeded uniform floor (invalid), 0.000 by step 5,000 |

---

## Current Synthesis (2026-12-04)

Four findings replace the older v6–v7 conclusion:

1. **Unbypassable loops work (`flat-pointer`):** When the shared block is the only trunk (no chunkers, no residual bypass) on k-hop pointer chasing, `acc(k=1)` jumps from `0.167–0.199` at `R=1` to `0.993–1.000` at `R >= 2` across all five seeds (`runs/flat-pointer-ext/seed-*/`). Depth in weights works when the architecture cannot escape it.
2. **In 2-stage H-Net (`v10-a` / `v11`), stage 1 absorbs the sequence work:** Demoting stage 0 to a `window=16` local codec stops stage-0 bypass (`abl = −0.20..−0.25` nats), **but** stage 1's 9 GDN layers take ~86–92% of the path's value (`gate_zero = −0.037`, `resample = −0.021`), so adding passes to the inner net buys nothing (`v11`: `R=3` vs `R=1` ties within the `0.0020` bpb seed noise bar).
3. **In 1-stage local codec (`v12`), the inner net is genuinely load-bearing on prose (`T9 Item 3` cleared):** Dropping stage 1 (`--n-stages 1`, `2+2` `window=16` stage 0, untied Eq. 4 router) lifts `gate_zero` to `−1.158..−1.766` nats and `resample` to `−0.098..−0.265` nats at 21–22M params while beating 50M `v10-a` (`1.638–1.705` vs `1.751` bpb).
4. **In width-matched 1-stage (`v13`), fixed `R=6` + `--inner-write-norm` delivers the first confound-free prose looping win:** Removing `R=1` readout pressure, matching width (`d_inner=384`) at `L=1` over 15k steps, and normalizing only the increment (`--inner-write-norm`) closes **58.6%** of the `A-wn → B` (`63.0%` of `A → B`) depth gap (`1.5451` vs `1.5873` `A-wn` / `1.5959` `A` / `1.5153` 11M `B` bpb), with **83%** of the gain attributable to `R=1 → R=6` looping (`−0.0422` trainer bpb), bounded pass norms (`step_rms = 1.04..1.30`), and `resample = −0.3476` nats (`docs/archive/goals/v13-depth-loop-goal.md`).

---

## What every version must report

The same 64 KB buffer instruments (`experiments/train/probe_abl.py`, paired deltas + SEM, **negative = path helps**), so versions are comparable:

- **held-out bpb** (`heldout_fineweb_bpb` / `full_bpb` on the fixed 64 KB FineWeb buffer; state Gutenberg if evaluated)
- **all four inner/chunk ablations** on the 64 KB buffer, each checked against the **5.5452 nat** uniform floor:
  - `abl` (`inner_ablation_bpb_delta`, zeroing inner output)
  - `gate_zero` (zeroing per-pass gates — preserves path shape/scale)
  - `compute` (replacing inner output with `0` before norm/out, or path replacement)
  - `resample` (permuting inner output across sequences in batch `>= 2` — measures sequence-specific information carried by the path)
- **64 KB pass curve** (`n_R − n_1` with SEM) and **per-pass residual norms** when `R > 1`
- **the gradient share** (`experiments/train/diagnose_inner.py`): inner net gradient norm against stage 0
- **router health:** `keep0`, `p0_std` for `--n-stages 1` (and `keep1`, `p1_std`, `s1cos` when `--n-stages 2` is active)

---

## Layout

```
versions/
  v13-write-norm-loop/  current milestone (first joint prose loop win)
  v12-1stage-loop/      1-stage T9.3 milestone
  flat-pointer/         unbypassable loop reference
  archive/vN-name/    closed/retired historical versions (v1..v11)
    README.md         hypothesis, architecture, results table, verdict
    args.txt / *.sh   exact model config and trainer arguments (optional)
runs/                 gitignored training outputs & probe_*.json artifacts
```

Model code stays shared in [`../experiments/train/hnet_v5.py`](../experiments/train/hnet_v5.py); a version is defined by the configuration flags plus any code change recorded in its README.
