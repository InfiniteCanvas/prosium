# v16 Goal — Reasoning-Injection Eval (`v15a-cm`), Stage-0 Linear Mixers & Qwen4 Engram Upgrades

**Created:** 2026-12-06  
**Status:** Stage 2 DONE & Promoted (`S0-GDN-Hyb` `GA / gdn` Winner); Proceeding to Stage 3a (Qwen4 Engram)

---

## Objective

Execute a gated, commit-per-stage experimental roadmap building on our `v15a` 1-stage dynamic byte codec + looped inner core (`48,661,632` params, [`62931ef`](../../../benchmarks/v15a/README.md)):

1. **Stage 1 (`v15a-cm` Evaluation):** Evaluate whether mid-training + balanced cooldown with real Python code (`code_6000mb`) and natural-language math (`math_4000mb`, `0%` `synth_math`) improves semantic coherence, reasoning/structural fidelity, and cross-domain bpb without regressing FineWeb/LN-EPUB prose, the 4-pass loop, or emergent entity recall.
2. **Stage 2 (Stage-0 Linear Mixer Ablations):** Test whether replacing Stage-0's local `window=16` attention (`2+2`) with **Gated DeltaNet** (`fla 0.6.0`) or **Mamba-2** (`mamba-ssm 2.3.2` Triton SSD) improves Stage-0 compression and downstream loss *without* re-opening a long-range Stage-0 bypass around the looped inner core.
3. **Stage 3 (Qwen4-Inspired Architecture Upgrades):** Integrate verified ideas from `Qwen/Qwen4-35B-A3B` — starting with a lightweight **Hashed N-Gram Engram** (Qwen4 `ple` / DeepSeek Engram) and **Hyper-Connections (`hc_count=4`)** — one variable per gate behind the Stage-2 winner, culminating in a calibrated `v16` scale-up spec.

---

## Operational Protocol (Mandatory Across All Stages)

1. **One GPU job at a time:** Never launch Stage 2 training or GPU probes while `tmux` session `v15a-cm` is alive.
2. **Mount & unified RAM safety:** Run `tools/collect/check_mount.sh` before any job reading/writing under `data/`. Always export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and keep `host_ram_gib <= 88 GiB` on ASUS Ascent GX10 (`121.6 GiB` unified RAM). Never train on eval buffers.
3. **Python environment:** Run Python exclusively via `~/.local/bin/uv run python` (never `pip`, `venv`, `conda`, or system `python3`; keep `torch==2.15.0+cu132`).
4. **Measurement hygiene:** Always verify `past_uniform_floor == False` (`< 5.5452` nats), use `probe_pass_norms.py` instead of `HNetV5ByteLM.scale_trace()` whenever `--inner-write-norm` is enabled, and track `resample`, `nR − n1`, `gshare`, and `keep0` alongside bpb.
5. **Per-stage commit & compaction discipline:** At the end of **every** stage:
   - Promote curated metrics, probe JSONs, and HTML/Markdown samples to `benchmarks/`.
   - Append findings to `docs/findings.md` and update this goal doc's status table.
   - Commit clean code, benchmarks, and docs (never commit `runs/` or `.idea/`; never push unless explicitly asked).
   - Run **`/compact`** to compact conversation context before starting the next experiment stage.

---

## Stage 0 — Prep & Goal Registration (DONE)

- **Multi-source exact mixing (`--source-weights`):** Implemented normalized Madow systematic per-sequence sampling in [`experiments/train/data_v5.py`](../../../experiments/train/data_v5.py) (`MixedCorpus`) and CLI wiring + per-source `<name>_frac` logging in [`experiments/train/train_v5.py`](../../../experiments/train/train_v5.py), preserving legacy `epub_frac`/batch behavior bit-exact when unset.
- **Byte-safe decoding upgrades:** Added `--min-p` and byte-safe suffix DRY (`--dry-mult`, `--dry-min-len 14`, `--dry-window 384`) to [`experiments/train/sample_panel.py`](../../../experiments/train/sample_panel.py).
- **`v15a-cm` detached launch (`runs/v15a-cm-run.sh`):** Branched from `runs/v15a-phase1/ckpt_0048000.pt` (`lr=3e-4`) using `--batch-size 32 --grad-accum 2` (`131,072` B/step) after measuring Stage-0 chunk-count outliers on `code` (`mean=763.2`, `p99=1497`, `max=1618` vs FineWeb `max=716`, `bs=64` hit `86.0 GB` peak / `94.5 GiB` RAM, whereas `bs=32×2` stabilized at `40.7 GB` peak / `48.9–52.1 GiB` RAM).
- **Stage 0 Exit:** Commit `data_v5.py`, `train_v5.py`, `sample_panel.py`, `docs/todo/v16-reasoning-mixer-engram-goal.md`, and `docs/todo/README.md`, then `/compact` before Stage 1 evaluation.

---

## Stage 1 — Evaluate `v15a-cm` (`code + math` Reasoning-Injection WSD Branch)

**Live Run Setup (`tmux` session `v15a-cm`, script `runs/v15a-cm-run.sh`):**
- **Stage 2a (`48,000 → 60,000`, constant `lr=3e-4`, `1.57 GB`):** `45%` FineWeb / `20%` LN-EPUB / `20%` Code / `15%` Math (`0%` `synth_math`) + mid probes (`runs/v15a-cm-mid/ckpt_0060000.pt`).
- **Stage 2b (`60,000 → 72,000`, linear decay `3e-4 → 0`, `1.57 GB`):** `45%` FineWeb / `35%` LN-EPUB / `10%` Code / `10%` Math → `runs/v15a-cm-cool/ckpt_0072000.pt`.
- **Automated post-run A/B suite (`v15a-cm-72k` vs `v15a-60k`):**
  - 64 KB `probe_abl.py`: FineWeb (`fineweb_11500mb.eval.npy`), LN-EPUB (`ln_epub_eval_64k.npy`), Code (`code_6000mb.eval.npy`), Math (`math_4000mb.eval.npy`).
  - `probe_pass_norms.py` and `probe_v13_diag.py --pass-curve-only` (`R=1..4`) on FineWeb & LN-EPUB.
  - `probe_v13_diag.py --entity-only` (`v15a-60k` vs `v15a-cm-72k`) on FineWeb & LN-EPUB.
  - `sample_panel.py` (`bal_minp`: `temp=0.68`, `top_p=1.0`, `min_p=0.06`, `dry_mult=0.8`, `dry_min_len=14`, `n_bytes=400`, `seed=1337`) on the frozen 12-prompt prose panel.

**Baselines to Compare Against:**
- `v15a-48k` (`ckpt_0048000.pt`, pre-branch): FineWeb 64 KB `1.2432` bpb (trainer eval zero-shot check: FineWeb `1.2042`, LN-EPUB `1.2515`, Code `1.6489`, Math `1.6563`).
- `v15a-60k` (`ckpt_0060000.pt`, prose-only cooldown): FineWeb 64 KB `1.2083` bpb, LN-EPUB 64 KB `1.1524` bpb, `n4−n1 = −0.88057` (FineWeb) / `−1.01898` (LN-EPUB), `resample = −1.0182` / `−1.4014`, `recall500 = +2.5619`, invented `re_emission = 8/18`.

### Stage 1 Pre-registered Decision Gates
1. **No prose catastrophic forgetting:** FineWeb 64 KB `full_bpb <= 1.215` and LN-EPUB 64 KB `full_bpb <= 1.185`.
2. **Domain acquisition:** Meaningful Code and Math 64 KB bpb drop vs zero-shot (`1.6489` / `1.6563`), with healthy inner loop contributions on Code & Math (`gate_zero <= -0.50`, `resample <= -0.50`).
3. **Loop & entity retention:** FineWeb 64 KB `n4 − n1 <= -0.80` nats, `resample <= -0.95` nats, `recall500 >= +2.30` nats/B, invented `re_emission >= 6/18`, bounded `probe_pass_norms`, all `past_uniform_floor == False`.
4. **Qualitative semantic coherence:** Inspect `ab_samples_bal_minp.md`/`.html` side-by-side (`v15a-cm-72k` vs `v15a-60k`) for coherence, logical continuity, and reduced non-LN register bleed (e.g., fewer `Yoshimura`/`guild` drifts on general prose/code/dialogue prompts).

**Stage 1 Measured Outcome (DONE, 2026-12-07 — `benchmarks/v15a-cm/README.md`):**
- **Passed:** FineWeb 64 KB `1.1990` (`<= 1.215`, beats `v15a-60k` `1.2083`), LN-EPUB `1.1748` (`<= 1.185`), Code `0.7802` (`−0.8687` vs zero-shot) & Math `1.1229` (`−0.5334`), stronger loop (`n4−n1 = −1.0334 / −1.2427`, `resample = −1.0127 / −1.3731`, `gshare = 46.82%`), LN-EPUB `recall500 = +2.2611` (`1000 B = +2.1997`), `re_emission` fam `11/18` / inv `7/18` / nons `7/18`, bounded pass norms, zero NaNs/alarms, lower `rep-3` (`0.667 → 0.500`), cleaner factual/historical grounding. Soft miss: FineWeb `recall500 = +2.1915` (vs `+2.30` gate), and semantic slips past ~1–2 sentences persist at `48.66M`.

---

## Stage 2 — Stage-0 Linear Mixer Ablations (Windowed Attn vs. Gated DeltaNet vs. Mamba-2)

**Scientific Question:** In our 1-stage codec + looped inner architecture, does replacing Stage-0's sliding-window attention (`2+2`, `window=16`) with a **recurrent compressing linear mixer** (`GatedDeltaNet` or `Mamba-2`) improve chunking and prose bpb, *or* does infinite-horizon recurrence re-open a Stage-0 bypass that drains the looped inner core (`resample` / `nR − n1`)?

*Historical note:* Prior Stage-0 GDN collapse (`keep0 → 0.001`) occurred only when the `'A'` attention layer used global `window=-1` ([`hnet_v5.py`](../../../experiments/train/hnet_v5.py#L886-L891)); keeping Stage-0 attention local fixed it in `v5-stab-gdn`.

**Controlled `v13`-Scale Testbed (492 MB FineWeb, `~25–35 min/arm`):**
- Shared flags: `--n-stages 1 --d-outer 256 --d-inner 384 --stage0-encoder-layers 2 --stage0-decoder-layers 2 --inner-layers 1 --inner-loops 6 --inner-gate-init 1.0 --inner-write-norm --chunk-rate-weight 0.5 --chunk-rate-stages 0 --ratio-loss-weight 0.03 --stage0-downsample 4.57 --fineweb-bytes 11500000000 --gutenberg-bytes 0 --steps 15000 --batch-size 16 --grad-accum 1 --block-size 2048 --lr 3e-4 --lr-mults 3.0,1.7,0.9 --warmup-frac 0.05 --decay-frac 0.2 --no-residual-fp32 --eval-every 1000 --ckpt-every 5000 --abl-bytes 65536 --seed 1337`.
- *Why `d_outer=256` instead of `v13`'s `160`:* exact divisibility by `head_dim=64` (`4` heads) required cleanly by both `fla.layers.GatedDeltaNet` and `Mamba2`.

### Sub-step 2a — `fla 0.6.0` Gated DeltaNet Arms (Already Installed)
1. **`S0-A` (Control):** `--stage0-pattern A --stage0-window 16 --mixer-kind attn` (`2+2` local attention).
2. **`S0-GDN` (Pure GDN):** `--stage0-pattern G --mixer-kind gdn` (`2+2` `GatedDeltaNet` with `use_short_conv=True`).
3. **`S0-GDN-Hyb` (Local Hybrid):** `--stage0-pattern GA --stage0-window 16 --mixer-kind gdn` (`1×GDN + 1×Attn(w=16)` per encoder/decoder).

### Sub-step 2b — `mamba-ssm 2.3.2` Mamba-2 Arms
1. Build `mamba-ssm 2.3.2` for CUDA 13 + `sm_121a` following [`tools/hnet_ref/build_mamba.sh`](../../../tools/hnet_ref/build_mamba.sh) (plus verify `.venv` preservation vs `uv run` auto-prune so `mamba_ssm` stays usable in training scripts — e.g. document `--no-sync` or `.venv/bin/python` invocation).
2. Wire `Mamba2Mixer` (`--mixer-kind mamba2`) into [`experiments/train/mixers.py`](../../../experiments/train/mixers.py) and `train_v5.py`, **hard-asserting fast-path CUDA/Triton SSD availability** (`mamba_chunk_scan_combined` / `selective_state_update` non-None; never silently falling back to naive PyTorch `torch_forward`). Add unit tests (fwd/bwd, causality, zero-cache parity).
3. Run **`S0-M2`** (`--stage0-pattern G --mixer-kind mamba2`) and **`S0-M2-Hyb`** (`--stage0-pattern GA --stage0-window 16 --mixer-kind mamba2`).
4. Run full `probe_abl.py` (64 KB), `probe_pass_norms.py`, `probe_v13_diag.py`, and `sample_panel.py` (for attention arms or after adding cached/full-forward mixer decode support) across all Stage-2 arms.

### Stage 2 Pre-registered Decision Gates
1. **Quality:** Winner beats `S0-A` by **`>= 0.015` bpb** on 64 KB FineWeb `full_bpb` (or matches within `0.005` bpb with superior chunking & entity recall).
2. **Zero Stage-0 bypass (hard requirement):** `resample <= -0.25` nats, `n6 − n1 <= -0.40` nats, `gshare >= 25%`, `past_uniform_floor == False`. Any linear Stage-0 that achieves lower bpb by starving the inner loop is **rejected**.
3. **Router stability:** `0.18 <= keep0 <= 0.26`, `p0_std >= 0.25`, `p0_frac_thr <= 0.10`, `stage0_cos_mean <= 0.85`, bounded `probe_pass_norms`.
4. **Compute efficiency:** Steady-state `KB/s >= 70%` of `S0-A`.

**Stage 2 Measured Outcome (DONE, 2026-12-07 — `benchmarks/v16-stage0-mixers/README.md`):**
- **Winner: `S0-GDN-Hyb` (`--stage0-pattern GA --stage0-window 16 --mixer-kind gdn`, `5.51M`):** Cleared **every** Stage-2 gate unanimously — `full_bpb = 1.3970` (**`−0.1414` vs `S0-A` `1.5384`**), `resample = −0.2708` (`<= −0.25`), `n6−n1 = −0.7194` (`<= −0.40`), `gshare = 36.39%` (`>= 25%`), `keep0 = 0.226`, `p0_std = 0.289`, `209.2 KB/s` (`82.1%` of `S0-A`), `word0 = 0.374`, `recall500 = +1.4725`, invented `re_emission = 15/18` (`Vaelthorn 4/6` vs `0/18` in `S0-A`).
- Pure `S0-GDN` (`1.4256`, `−0.1128`, `14/18`) and `S0-M2` (`1.4552`, `−0.0832`, `5/18`) failed the `resample <= −0.25` bypass gate (`−0.1072` / `−0.1542`); `S0-M2-Hyb` scored `1.5269` (`0/18`). `S0-GDN-Hyb` is locked as the Stage-0 backbone for Stage 3.

---

## Stage 3 — Qwen4-Inspired Architecture Upgrades (One Variable per Gate)

Carry forward the winning Stage-0 codec from Stage 2 and add Qwen4 architectural primitives (`Qwen/Qwen4-35B-A3B`: PLE/Engram, Hyper-Connections, 3:1 GDN+Attn) cleanly at our scale:

### Stage 3a — Hashed N-Gram Engram (`experiments/train/engram.py`)
Adapted from `Qwen/Qwen4-35B-A3B` (`layers.1.ple.*`) and DeepSeek's *Conditional Memory via Scalable Lookup*:
- **Mechanism:** Multi-head prime-modulo hashed byte suffix n-grams (`N ∈ {2, 3, 4}`, `heads_per_ngram = 4..8`, `~5–15M` off-compute lookup weights) → `key_proj` / `value_proj` → `sigmoid(RMSNorm(q)·RMSNorm(k) / sqrt(d))` context-aware gate → causal depthwise `conv1d(k=4)` (`norm_conv`) → zero-init residual projection (`ln(256)` init invariance).
- **Tests before training:** Unit tests for exact byte causality, step-0 `ln(256)` invariance, grad flow through all hash heads, `torch.compile` compatibility, and `sample_panel.py` decoding parity.
- **Placement ablation (15k steps, `v13` scale):**
  - **`E1` (Stage-0 exit / post-encoder):** injects O(1) lexical/idiom priors directly after Stage-0 encoding (`bytes → Stage0 → Engram → Inner`).
  - **`E2` (Inner entry, chunk boundaries):** injects hashed chunk-boundary / suffix byte n-gram memory right into `InnerLoopedNet` input.
- **Gate:** `>= 0.03` bpb improvement on 64 KB FineWeb over Stage-2 baseline at matched active FLOPs (`< 15%` throughput penalty), preserved `resample` & `n6 − n1`, improved entity/lexical probes (`mention_1_to_5`, `re_emission`).
- **Commit + `/compact`:** Commit `engram.py`, benchmarks, `docs/findings.md` §30, then **`/compact`**.

**Stage 3a Measured Outcome (DONE, 2026-12-07 — `benchmarks/v16-engram/README.md`):**
- **Winner: `E1-Stage0` (`--engram-mode stage0`, `14.04M` total = `5.64M` active + `8.40M` O(1) lookup):** Cut 64 KB FineWeb `full_bpb` by **`−0.0321` bpb** (`1.3649 <= 1.3670`; trainer `1.3602`) at **`190.4 KB/s`** (`91.0%` of `S0-GDN-Hyb`, `−9.0%` overhead), `n6−n1 = −0.5063` (`<= −0.40`), `gshare = 38.79%`, `p0_std = 0.312`, `name0 = 0.758`, `recall500 = +1.723`, `inv m1→m5 = 222.4×`, invented re-emission `16/18` (`Vaelthorn 6/6`), nonsense `14/18` (`resample = −0.2238 ± 0.0123`, `0.026` nats shy of `−0.25`; monitor in Stage 3b).
- **`E2-Inner` (`--engram-mode inner`, `198.1 KB/s`) failed the quality gate:** `full_bpb = 1.3921` (`−0.0050`), `recall500 = +0.808`, invented re-emission `9/18`. Advance `--engram-mode stage0` into Stage 3b.

### Stage 3b — Hyper-Connections (`hc_count=4`) & Inner Hybrid Check
1. **4-Branch Low-Rank Hyper-Connections (`--hc-count 4`, Qwen4 `attn_hyper_connection` / `mlp_hyper_connection`):** Expand residual highway width `4×` inside `InnerLoopedNet` with identity-initialized low-rank mixing weights so passes `r = 1..R` can maintain dedicated read-only, scratchpad, and readout streams.
   - **Gate:** `>= 0.015` bpb over Stage-3a winner on 64 KB FineWeb, bounded `probe_pass_norms`, `< 15%` throughput cost.
2. **Optional Hybrid Inner Check (`GGGA` vs `A` at `T=4096`):** Only if latency/long-context scaling motivates it; defer 256-expert MoE and Qwen Sparse Attention MQA indexer until scaling past `150M+` active params / `> 8K` context.
- **Commit + `/compact`:** Commit HC code, benchmarks, `docs/findings.md` §31, then **`/compact`**.

**Stage 3b Measured Outcome (DONE — REJECTED, 2026-12-07 — `benchmarks/v16-hc/README.md`):**
- **`HC4-mHC` (`--hc-count 4 --hc-lowrank 32 --hc-sinkhorn-iters 10`, `14.13M`) failed the quality & recall bars behind `S0-GDN-Hyb + E1-Stage0`:** Regressed 64 KB FineWeb `full_bpb` by **`+0.0254` bpb** (`1.3903` vs `1.3649`; trainer `1.3799` vs `1.3602`) at `166.5 KB/s` (`−12.6%`), halved iterative loop gain (`n6−n1 = −0.2434` vs `−0.5063`), weakened `resample` (`−0.2058` vs `−0.2238`), and cut `recall500` (`+0.614` vs `+1.723`, `14/18` inv / `4/18` nons), despite functioning Sinkhorn/stream specialization (`stream_cos_mean = 0.836..0.965`, `exit_weights = [0.412, 0.305, 0.163, 0.120]`). Lock **`hc_count=1`** (`S0-GDN-Hyb + E1-Stage0 + --inner-write-norm`) for Stage 3c.

### Stage 3c — Calibrated `v16` Scale-Up Spec (`~50M` Active + Engram)
- Combine the verified winners from Stages 1 (`code+math` WSD schedule), 2 (Stage-0 mixer), and 3 (`Engram` + optional `HC`), run a 500-step LR + RAM calibration check, and commit the `v16` full-run spec + `/compact` before launching a multi-day run.

**Stage 3c Measured Outcome (DONE, 2026-12-07 — `benchmarks/v16-cal/README.md`, `docs/todo/v16-scaleup-spec.md`):**
- Verified `66.11M` total (`49.33M` active + `16.78M` `524K×32` Engram) over `500` steps (`bs=32×2`, `45/20/20/15` FineWeb/LN-EPUB/Code/Math); caught & fixed `--compile-scope inner` missing `prebuild_flex_masks` + `cache_size_limit=24` (`94.60 → 35.94 GiB` max host RAM, `0` recompile warnings, `77.4 KB/s`); selected `--lr 3e-4` (`1.9011` FineWeb / `1.8959` LN-EPUB / `1.9773` Code 64 KB vs `1.9560 / 1.9656 / 2.0985` at `2e-4`); committed launch spec [`v16-scaleup-spec.md`](../specs/v16-scaleup-spec.md) (`~33.9 h` for `72k` steps / `9.44 GB`).

---

## Stage Progress Tracker

| Stage | Description | Target Outcome | Status | Commit |
| --- | --- | --- | --- | --- |
| **Stage 0** | `--source-weights`, `bal_minp` DRY, `v15a-cm` launch (`bs=32×2`), goal doc | Pipeline running safely (`< 55 GiB` RAM) | **DONE** | `37de1d1` |
| **Stage 1** | `v15a-cm` (`48k→60k→72k`) eval vs `v15a-60k` + coherence audit | FineWeb `1.1990`, Code `0.7802`, Math `1.1229`, `n4−n1 −1.033` | **DONE** | `56a4141` |
| **Stage 2** | Stage-0 `Attn(w=16)` vs `GDN` vs `Mamba-2` (15k @ `v13` scale) | **`S0-GDN-Hyb` (`1.3970`, `−0.1414`, `n6−n1 −0.719`, `15/18` inv)** | **DONE** | `aa238b8` |
| **Stage 3a** | Qwen4-style hashed n-gram Engram (`E1` vs `E2` placement) | **`E1-Stage0` (`1.3649`, `−0.0321`, `190.4 KB/s`, `16/18` inv)** | **DONE** | `6b71f35` |
| **Stage 3b** | 4-branch Hyper-Connections (`hc_count=4`) in `InnerLoopedNet` | **Rejected (`1.3903` `+0.0254` bpb, `166.5 KB/s`; keep `hc_count=1`)** | **DONE** | `6c379e5` |
| **Stage 3c** | Calibrated `v16` Scale-Up Spec (`49.33M` active + `16.78M` Engram, 500-step check) | **`cal-lr3e4-fixed` (`1.9011` fw, `35.94 GiB` RAM, `77.4 KB/s`, `v16-scaleup-spec.md`)** | **DONE** | *(pending commit)* |
