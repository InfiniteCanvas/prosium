# v5 — H-NeNeNet: dynamic encoding + looped layers, entity-aware

The model is called **H-NeNeNet** (user, 2026-11-27) — the H-Net hierarchy with the inner
layers **loop**ed. The name is used for the model in docs; the code keeps the descriptive
class name `HNetV5ByteLM` (alias `HNeNeNet`).

## Current state (2026-11-30)

**The architecture is settled and training.** `runs/v5-long-orth`, 156.6M params, 9.12 GB /
69,580 steps at 4 KB, in flight at ~35 KB/s (about three days from 2026-11-30 14:16).

| | |
| --- | --- |
| widths | d_outer 256 / d_middle 448 / d_inner 768 |
| stacks | 4 outer / 6 middle / 4 decoder layers, all GGGA (3 GDN : 1 local attention) |
| inner | `GGGAGGGAGGGA` - 12 layers, three GGGA cycles, R = 4 passes, plus one GGGA block before and after the loop |
| routers | q and k tied on the middle stage; keep 1/4.57 then 1/8 |
| loop | gate init 1.0, **orthogonal write**, **write norm** |
| middle residual | **off** - the loop is the only route from stage 1 to the outer decoder |
| chunk-rate anchor | 0.1 on stage 1 |

Five decisions carry it, each with a measurement behind it:

1. **Tie the router's q and k** (§1o). Untied projections converge to mutual orthogonality
   and p collapses to a constant: std 0.0028 with 100% of positions at the cut. Tied, p is
   read off the input's own adjacent cosine and spreads (std 0.290).
2. **Open the loop's gate** (§1q). Zero init multiplied the inner blocks' gradient by the
   gate, so they never learned; gate 0 gives 2.1733 bpb, gate 1.0 gives 2.0684 at 39M.
3. **12 inner layers as three GGGA cycles** (§1t). The search's best arm, and it takes the
   loop's input/output cosine to -0.48 - rewriting the stream rather than returning it.
4. **Remove the middle stage's residual** (§1w, §1z). With it, the loop's dechunked output
   is a 0.78-cosine copy of the residual and the loop gets 0.03% of stage-0's gradient.
   Without it, the loop is the only route for stage-1 information.
5. **Orthogonal write + write norm** (§1aa). The blocks had learned to amplify their input
   193x while staying parallel to it, which the closing RMSNorm cancels - 101M parameters
   spent on a scalar gain. Removing the parallel component and normalising the increment
   makes scale useless, so the loop can only matter by rotating the representation.

Criterion status, all on held-out data (§1ae, §1ah, §1ai):

| criterion | measured | |
| --- | --- | --- |
| 1. stage-1 adjacent cosine below 0.9 | 0.726 at step 2,000 (0.766 at 1,000) | met |
| 2. router p spread, keep1 stable | p1 std 0.263, 0.8% at the cut, keep1 0.11-0.15 | met |
| 3. inner stack measurably non-zero | **loop -4.12 nats at 1,000 steps, -0.34 at 2,000** | met, but decaying |
| 4. rate held by a constraint | tied router + anchor 0.1 | met |
| 5. reduced-scale search | 30 arms at 39M, `runs/v5-search/results.jsonl` | met |
| 6. validated at full scale, then trained | f7 best bpb of seven arms; long run at step 2,300 of 69,580 | in progress |

**The open question, stated plainly.** Criterion 3 holds at every checkpoint measured - the
clean gate-zero ablation is -4.12 nats at 1,000 steps and -0.34 at 2,000, both far above the
0.002 alarm floor. But the trend is downward, and the loop's *magnitude* of change is
rising over the same interval (`delta_rel` 2.92 -> 15.38), so it is making larger and larger
changes that matter less. Two candidate explanations have been tested and one discarded:

- **Discarded:** "4 KB is too short for a chunk-mixing loop, and 8 KB will fix it" (§1ai).
  Measured across 1/2/4/8 KB, the loop's value is *lowest* at the trained length and highest
  at 1 KB. The middle comparison (2 KB against 4 KB) goes against it.
- **Open:** the outer and middle stacks absorb the work as they mature. Both evals show it,
  and the run's remaining 67,000 steps are the only way to see whether the loop's
  contribution settles at a useful floor or continues to zero.

Which means the architecture is found and validated, the mechanism is understood and
measured, and one claim remains unresolved until the run finishes: that the second stage
*stays* load-bearing rather than being load-bearing only while the rest of the network
catches up.

Two cautions recorded the hard way. The ablation sign was inverted in the docs until §1y
(`full - abl`, so negative means the inner stack helps). And 600-step arms with
`--warmup-frac 0.10` reach full lr at step 60, which makes them useless for load-bearing
questions - the same architecture reads -0.0007 on an arm and -2.96 in the long run (§1af).

### Running and recovering the long run

The run is a systemd user unit, so it survives logout (`Linger=yes` on this account). It
does **not** auto-restart: the trainer only ever starts from step 0 unless told otherwise,
so a `Restart=on-failure` would clobber the run instead of continuing it.

    experiments/train/run_status.py runs/v5-long-orth      # progress, rate, ETA, curve
    systemctl --user is-active prosium-v5-fixed.service
    journalctl --user -u prosium-v5-fixed.service -n 50

To stop cleanly (saves a checkpoint at the current step):

    systemctl --user stop prosium-v5-fixed.service

To continue from the newest checkpoint after a crash or a stop - the launcher takes the
checkpoint in `RESUME` and restores optimizer and RNG state:

    cd ~/repos/prosium && export PATH="$HOME/.local/bin:$PATH"
    RESUME=$(ls -t runs/v5-long-orth/ckpt_*.pt | head -1) \
      bash experiments/train/launch_v5_fixed_router.sh 9120000000 runs/v5-long-orth

Checkpoints land every 5,000 steps (about 5.8 hours) and are written atomically, so a kill
mid-save leaves the previous one intact. The current one is listed by `ls -t`.

---

Status: **execution plan, 2026-11-27.** Supersedes the *run* in
[v5-from-scratch-plan.md](v5-from-scratch-plan.md) (which stays as the analysis of the
architecture-vs-adoption question) and retires [v5-spec.md](v5-spec.md) (the donor
retrofit). Read [v5-audit.md](v5-audit.md) first — this plan exists to fix what that audit
found.

## 0. Decision record (user, 2026-11-27)

- **The donor-adoption path is abandoned.** A pretrained network is trained on a fixed
  vocabulary; feeding it dynamically chunked vectors ("~22–117 bytes per vector" vs the
  ~4.5 bytes/token it saw in pretraining, findings.md §8) destroys what it learned. GLM-5.4's
  retrofit works because its input stays tokens. Our input does not, so there is nothing to
  adopt — **everything from scratch**.
- **The model is the combination the project wanted:** Cartesia H-Net-style dynamic
  encoding at two levels + looped inner layers (GLM-5.4 / SenseNova-Loop style).
- **The chunker's job includes entities:** names, known places, and invented fiction names
  should become *one token* (one stage-1 chunk) rather than being split. That is the
  measurable target, not a hoped-for side effect.
- The v4 retrofit numbers remain as history and as the negative control that motivated this;
  they are not a baseline for bpb (different input unit).

## 1. Architecture (reference-faithful, no donor)

```
bytes ─► stage 0 (d=512): 8 windowed attn @w=256 ─► RMSNorm ─► router A ─► chunks (~4.6 B target)
      ─► stage 1 (d=768): pad 512→768 ─► 12 windowed attn ─► RMSNorm ─► router B ─► chunks (~21 B target)
      ─► inner   (d=1536): pad 768→1536 ─► 12 global attn blocks, LOOPED R=2
      ─► RMSNorm ─► truncate to 768
      ─► dechunk (STE weight) + zero-init residual ─► 8 windowed decoders ─► RMSNorm
      ─► truncate to 512 ─► dechunk (STE weight) + zero-init residual ─► 8 windowed decoders
      ─► RMSNorm ─► byte head (256, zero-init)
```

Why each piece, stated as a fix to a measured failure:

1. **RMSNorm at every stage boundary.** findings.md §9: without it the model learned to
   mute the 70%-of-parameters inner path (inner_in 0.021 → inner_out 0.007). v4's norms
   bounded that to 2×; this run has them from step 0, not as a retrofit.
2. **Width changes by zero-padded learned `pad_dimension`, not unnormalised projections.**
   This is the reference H-Net's construction (`hnet/models/hnet.py`): the child stage pads
   its input to its own width, runs, and truncates its output back to the parent width.
   v2/v3's bare `proj_in`/`proj_out` linears were the "defect" in findings §9.
3. **Zero-initialised `residual_proj` at each stage, added at dechunk — no full skip.**
   Reference: `out = dechunk(main) * ste(p) + residual`, `residual = residual_proj(encoder_out)`,
   `residual_proj` zero-init. v2/v3 instead added the full encoder stream (`y = d + h`),
   which let the model ignore the inner path entirely. At init the main path carries the
   model; the skip is learned.
4. **STE dechunk weight — the reference's `residual_func`.** `hnet/models/hnet.py` uses
   `ste_func(p)` whose *forward* returns ones and whose *backward* passes `dp`. That is
   exactly `p + (1-p).detach()`. This is the form **v2 ran** (names preserved: 1.1% split)
   and it is what the v3/v4 "fix" replaced with `w = p` — which inverted the name
   preference (v4: 100% split). It is not a bug; it is the reference design. The router
   still receives task gradient (through `p`, via the STE), unlike v5-spec's proposed
   detach.
5. **Looped inner net, R=2, with a fixed per-pass signal.** The loop is the GLM-5.4 /
   SenseNova-Loop element: shared block weights applied R times, per-token gates
   `g_r ∈ R^d`, zero-init. v4 measured that with a *learned*, shrinkable per-pass inject,
   the passes are 97–99.6% correlated and the loop contributes 0.000 nats. Here the
   per-pass vector is a **fixed buffer** (not a Parameter, no weight decay) added after the
   loop norm at 10% of the unit loop input, so the passes cannot collapse into one another
   by shrinking it. R=4 stays in reserve; the gates and per-loop gate correlations are
   logged.
6. **No frozen anything.** The whole stack trains jointly, including the routers.

Params: ~504M at the plan's config, measured by instantiation (the pad/truncate scheme and
residual_proj changes the count by <1% from the 504.0M figure).

### 1b. As implemented — review snapshot (2026-11-27)

Implemented in [hnet_v5.py](../experiments/train/hnet_v5.py), instantiated and measured on
CPU at full size; the diagram is
[v5-from-scratch-architecture.svg](v5-from-scratch-architecture.svg).

| component | shape/depth | params | share |
| --- | --- | --- | --- |
| token embed | 256 → 512 | 0.13M | 0.03% |
| stage 0 (enc 8 + dec 8, w=256) | d=512, 16 RMSBlocks | 47.6M | 9.5% |
| stage 1 (enc 12 + dec 8, w=256) | d=768, 20 RMSBlocks | 134.5M | 26.9% |
| inner looped net | d=1536, 12 global blocks × R=2 | 318.7M | 63.6% |
| byte head | 512 → 256, zero-init | 0.13M | 0.03% |
| **total** |  | **500.8M** |  |

Positions per 1,024-byte block at the target rates: stage 0 = 1,024 bytes; stage 1 = ~224
stage-0 chunks; inner = ~49 stage-1 tokens. Rough compute share (params × positions,
inner × R): stage 0 44%, stage 1 27%, inner 28% — the outer stage dominates compute
because it sees every byte, not because it holds the most parameters.

Initialisation measured on the real model (not asserted):

- head zero ⇒ loss exactly **5.5452 = ln 256** at step 0.
- scale trace at init: `s0_enc 1.000 · s1_enc 1.000 · inner_in 0.707 · inner_out 1.000 ·
  s0_out 1.000` — every boundary is unit scale, nothing collapsed (v2/v3 measured
  0.021 → 0.007 through the inner path).
- router q/k identity init survives model init; gates zero; residual_proj zero; pad
  vectors zero; fixed `loop_pos` RMS 0.0988.
- **chunker keep starts at ~0.004** (only the forced first boundary per sequence) because
  identity-router cosines on adjacent encoder states are positive at init; the rate loss
  (weight 1.0) drives it to 0.22. v2/v3's rate recovered from 0.65 to 0.22 in ~50 steps;
  this start is lower and the plumbing run will confirm the rate trajectory before launch.

### 1c. Reference mapping (what is Cartesia's and what is ours)

| reference H-Net | v5 | why |
| --- | --- | --- |
| Mamba-2 `m`/`M` outer/middle mixers | windowed attention w=256 | mamba-ssm will not build on aarch64/sm_121a (hnet-2stage.md); the local-receptive-field property is preserved |
| `Isotropic.rmsnorm` after every sub-network | RMSNorm after every encoder/decoder/inner | findings §9's collapse fix |
| `pad_dimension` + truncation at width change | same | reference construction; replaces v2/v3's unnormalised proj_in/out |
| `residual_func = out·ste(p) + residual_proj(enc)` | same, with zero-init residual_proj | removes the full skip that let v2/v3 mute the inner path |
| `ste_func(p)` = forward 1, backward dp | same (`p + (1-p).detach()`) | reference **and v2**; v3/v4's `w=p` is what split names |
| no loops | 12-block inner net applied R=2 with per-dim gates + fixed per-pass buffer | GLM-5.4 / SenseNova-Loop element; v4 shows a learned inject gets shrunk |
| 26 inner layers, d=1536, no FFN on lowercase layers | 12 inner blocks with SwiGLU, d=1536 | our scale; every block has two residual adds, reflected in the init scaling |

### 1d. Revision 2 — user direction, 2026-11-27 (pending confirmation)

After the first architecture review the user changed the scale and two design knobs:

**Confirmed 2026-11-27:** config **F**, stage-1 keep **0.125**, **STE** dechunk.

- **Config F (the run):** 256/448/768, 4 enc0 / 6 enc1 / 10 inner / 4 dec, **R=4** =
  **96.0M params**. Question: can a <100M model be smart enough with R=4 and enough data?
- **Stage-1 coarser:** stage-0 keep 0.219 (~4.6 B/chunk), stage-1 keep **0.125** (N=8):
  ~37 bytes per inner token, ~28 inner tokens per 1,024 bytes.
- **Both corpora:** FineWeb-Edu + Gutenberg, 50/50 by batch.
- **Dechunk: reference/v2 STE** (forward 1, backward dp). Confirmed by the user after the
  audit explained that `w=p` detached is not v2's regime and removes all router task gradient.

Measured on the real F model on this box (bs × 1024 bytes, bf16, AdamW step):

| micro-batch | ms/step | throughput | peak torch mem |
| --- | --- | --- | --- |
| 8 | 130 | 63 KB/s | 2.4 GB |
| 16 | 187 | 88 KB/s | 3.6 GB |
| **32 (chosen)** | **310** | **106 KB/s** | **5.8 GB** |
| 64 | 580 | 113 KB/s | 10.3 GB |

Chosen: bs 32 × grad-accum 1 × 1024 = **32,768 B/step** — the same effective batch as the
v2/v3 recipe — at ~106 KB/s. A 3-day budget is therefore ~**27.5 GB** ≈ 358 bytes/param ≈
80 GPT-token/param at 96M. Corpus buffers: 13.75 GB per corpus (27.5 GB, fits in RAM with
the model's ~6 GB peak).

**KV cache (answer to the user's question).** v4's approach worked and is the plan: caches
are created per forward, never stored on a layer, and each loop pass gets its **own** state
(`retro_incremental.py`; exactness 0.0 / 6.2e-06 / 7.6e-06 vs full forward). v5 decode will
have three cache families: (1) stage-0 windowed attention at byte resolution, (2) stage-1
windowed attention at stage-0-chunk resolution, (3) **R=4 separate per-pass cache sets over
the looped inner blocks**; the inner loop runs only when a stage-1 boundary fires (~once per
37 B), not per byte. Plus streaming chunker state: last hidden state per stage (router
cosine), byte→chunk0 and chunk0→chunk1 maps, current chunk vectors for dechunk broadcast.
Not implemented for `hnet_v5` yet (training does not need it); it will be built and given
the same incremental-vs-full exactness test before any checkpoint sampling.

**Dechunk regime (answer to point 4).** No — the implemented plan is *not* `w=p` detached.
The audit showed v2's weight was `p + (1-p).detach()` (forward 1, backward dp), which is
exactly the reference H-Net's `ste_func`; v2 *did* receive task gradient, and it preserved
names (1.1% split) where `w=p` split them (v3 49.5%, v4 100%). Detaching `w=p` removes all
task gradient from the router (there is no differentiable path through `b`), leaving only
rate/load-balance. The entity-preserving choice, and what `hnet_v5` implements, is the
reference/v2 STE: forward 1, backward dp.

### 1e. Verification status (2026-11-27, before launch)

Everything below was run, not asserted:

| check | result |
| --- | --- |
| `hnet_v5.py` self-test | PASS: shapes; head zero-init ⇒ loss **5.5452 = ln256**; STE forward=1/backward=dp; router identity survives model init; stage-0 boundary causality (prefix == full); pad/truncate widths; scale trace unit at every boundary; checkpoint round-trip incl. the fixed `loop_pos` buffer; router calibration keep **0.197/0.114** on random data (targets 0.219/0.125) |
| incremental vs full forward (`incremental_v5.py`) | **max_abs_diff 7.15e-07**, argmax agreement **1.0** over 128 bytes on CUDA at the 96M preset. v4's donor decoder achieved 6.2e-06. R=4 per-pass cache sets are separate (`in.r{r}.b{i}`) |
| trainer smoke (`train_v5.py --smoke`: tiny model, 20 steps, CPU) | loss decreases 5.5452→5.524; heldout FineWeb/Gutenberg bpb; recall probe; name-split probe; incremental sample generation; checkpoint save; **resume from checkpoint works**; checkpoint rotation path exercised |
| data loader | FineWeb hash split, FineWeb typography normalised at load, Gutenberg heldout works excluded; probe docs from heldout; mixed 50/50 by batch; buffers cached to `data/processed/v5cache` |
| throughput, real F model | **310 ms/step at bs32×1024** (32,768 B/step) = **106 KB/s**, 5.8 GB torch peak. bs8/16/32/64 sweep: 63/88/106/113 KB/s |
| router init problem found and fixed | identity-router cosines give keep ≈0.004 at init (50× below target); `calibrate_routers` sets each `boundary_offset` to the data quantile yielding the target rate, before the optimizer is created. Resumes keep the checkpointed offsets |
| still to do before launch | the 300-step **plumbing run on the real corpus** (measures true bytes/s incl. loader, keep-rate trajectory, eval/probe cost) — it sets `--target-bytes`; then launch |

### 1f. Launch recipe (after the plumbing run sets `--target-bytes`)

    experiments/train/launch_v5.sh <target-bytes> [out-dir]

The script starts a `systemd-run --user` unit named `prosium-v5-small` with
`OOMScoreAdjust=0` (this shell inherits 200, the value the 2026-11-25 OOM kill found),
`KillSignal=SIGINT` (the trainer's handler saves a checkpoint on SIGINT, not SIGTERM),
`TimeoutStopSec=900`, and the run log appended to `runs/v5-small/train.log`. Run config:
F preset, bs 32 × ga 1 × 1024 = 32,768 B/step, base LR 2e-4, warmup 1 %, WSD decay 20 %,
eval every 2,000 steps, entity probe every 20,000, samples every 50,000, checkpoint every
10,000 (rotate last 2 + milestones every 50,000). Resume:

    RESUME=runs/v5-small/ckpt_XXXXXXX.pt experiments/train/launch_v5.sh <target-bytes>

Monitor: `systemctl --user status prosium-v5-small`, `tail -f runs/v5-small/train.log`,
`free -g`, `df -h /`. Stop with `systemctl --user stop prosium-v5-small` (SIGINT save).

### 1g. Measured acceleration options (2026-11-27)

Step profiler at bs32 (3 steps, CUDA self time): matmul 15%, **dense-mask attention ~23%**
(forward cutlass FMHA 11% + backward 11%), AdamW 13%, elementwise/copies/casts ~35%,
RMSNorm backward 8%. Two concrete wins measured on the real model:

| option | result | note |
| --- | --- | --- |
| **flex windowed attention** (`HNetV5Config.flex_attention=True`, `attention_flex.py`) | isolated T=1024/w=256 block **13.7 → 5.0 ms** (2.7×); max logit diff vs base **1.8e-07**; end-to-end gain depends on the inner-loop share and must be measured in a fresh calibrated run | same mask re-expressed: T≤W uses causal SDPA, T>W uses `flex_attention` block mask. **Must be enabled from initialisation** — changing kernels mid-run flips the knife-edge stage-1 router. Decode uses the base cache path. Also gated to window>=64 because a 4-token window has no masked blocks and its varying T tripped the compile recompile limit into the slow unfused path |
| bs64 + flex | **126.7 KB/s (+20 % vs 106)**, 8.7 GB peak | effective batch becomes 65,536 B/step (2× v2/v3); would need LR re-validation |
| `torch.compile(WindowedAttention)` | 11.0 vs 13.7 ms on the module (1.25×) | whole-model compile is blocked by Python chunk/gather control flow |
| fused AdamW | **slower** (330 vs 308 ms/step) | do not use |

Not attempted: linear-attention (fla) mixers replacing windowed attention; bf16 master
weights; compiling the whole model. Recommendation: take flex (exact, +7.6 %); consider
bs64 only with a short LR check because it doubles the effective batch.

### 1h. What the real-corpus validation found (2026-11-27)

The first 300-step runs on the 24 GB mixed corpus (never a tiny smoke corpus — AGENTS.md's
rule held: a 20 MB smoke run produced a visibly wrong keep=0.00/1.00) exposed three defects
that the CPU self-test and random-token benchmarks could not see. All three are fixed in
`hnet_v5.py`; the fixes are **not yet in a training run**.

1. **Stage-1 encoder rank collapse (mean dominance).** After 300 steps the stage-1 encoder
   output had adjacent-token cosine **0.999993**, singular values **344 vs 1.0**, and
   mean-vector / token-norm **0.99**: every chunk representation was nearly the same vector.
   The per-token information was still there (centred cosine 0.31), buried under a shared
   component that grew with depth (block-by-block cosine 0.45 → 0.78 → 0.93 → 0.97 → 0.98 →
   0.99 with window 32). Consequences: stage-1 was useless to the looped child, and the
   stage-1 router cosine spread was 2e-4, so its keep rate was a knife edge (measured
   0.00 ↔ 1.00, inner tokens 1 ↔ 392).
   Fixes (all measured):
   * **stage-1 attention window 4** (config `window_stage1=4`): mixing 250-token sequences
     globally was the source; a 4-token window keeps the residual stream healthy.
   * **LayerScale 0.1** on both residual branches (`layer_scale_init=0.1`), so the branches
     cannot dominate the residual stream.
   * **running-mean centering** of the stage-1 encoder output before its RMSNorm
     (`center_stage1=True`): an EMA (0.9) of the batch mean, frozen at eval/decode, removes
     the shared component (cos 0.99 → 0.31 when measured). Without it the collapse returned.
   After the three: eval stage-1 cosine 0.53 → -0.03 → 0.04 over 300 steps, sv ratio ~2-8,
   and 800 steps stay healthy. Stage 0 is untouched (window 256, no centering): it never
   collapsed (cos 0.26-0.55).
2. **Router keep rate uncontrolled.** The reference learns `boundary_offset` with the
   optimizer; at stage 1 that either saturates (linear p clamps when |cos-offset|>1) or, with
   a small LR, cannot track representation drift (keep 0.125 → 0.00 within 25 steps). Fixes:
   the offsets are **excluded from the optimizer** and re-quantiled from current
   representations every **10 steps** (`--recal-every`), which is ~1 % overhead; route on the
   stage-1 encoder output *after centering*. Measured keep: stage 0 ~0.20-0.24 (target
   0.219), stage 1 ~0.04-0.15 (target 0.125), inner tokens ~12-43 per 1,024 B (target 28).
3. **bf16 router cosine.** Under autocast, a 2e-4-wide cosine spread rounds to exactly 1.0
   and the router loses the signal. `Router` now computes cosine in fp32 and casts the
   probability back (`cosine_similarity`).

**800-step confirmation (runs/v5-plumbing12).** With window 4 + LayerScale 0.1 + centering +
recalibration every 10 steps: heldout bpb **2.403 (FineWeb) / 2.438 (Gutenberg)** at step 800
(26 MB seen, 0.27 B/param), keep **0.21-0.23** stage 0 and **0.09-0.16** stage 1 (targets
0.219 / 0.125), inner tokens 30-42 per 1,024 B. This is a healthy, decreasing curve.

**Remaining known defects (not yet solved):**
* Late mean dominance returns: stage-1 centred cosine was -0.17 at step 199 but 0.77 at step
  799 (sv ratio 14). The EMA centre (0.9) lags a shared component that keeps growing, so the
  representation is not fully collapsed but is drifting back toward mean dominance.
* The eval/probe path uses the training-mixed centre buffer on FineWeb-only or
  Gutenberg-only eval batches. The mean mismatch shifts the stage-1 keep rate on probes
  (entity probe at step 799 reported 97-100 % splits, inconsistent with the 0.12 training
  rate), so **entity numbers from these runs are not interpretable yet**. Heldout bpb is
  unaffected (the decoder is robust to the shift).
* The router remains knife-edge (a 2e-4 cosine spread); anything that changes numerics
  mid-run (e.g. enabling flex attention later) flips its decisions.

**Options to fix the remaining collapse properly** (next experiment, not yet run):
1. **Use the reference mixers.** `fla 0.6.0` is installed (only `mamba_ssm`/`flash_attn`
   are missing), so stage-0/1 can use fla Mamba-2 / GLA instead of windowed attention. This
   matches the reference architecture that trains without collapse, and is O(T) rather than
   O(T·W).
2. **Causal high-pass centre**: subtract a windowed running mean of the previous W chunk
   vectors (cumsum in training, ring buffer in decode) instead of a batch EMA centre. It is
   causal, corpus-independent and tracks per-sequence drift.
3. **Shallower stage 1** (2-3 blocks instead of 6) plus fixed residual scaling (e.g. 0.25,
   not learnable) to bound mean growth by construction.
4. **Learned centre parameter** instead of a running statistic: consistent train/eval/decode,
   but may track the mean more slowly.

**Throughput (measured, authoritative):** the earlier 106 KB/s figure came from a model whose
uncalibrated router skipped the looped inner net. With the router at its real keep rate
(inner net actually runs ~28-40 tokens per 1,024 B), the fixed architecture runs at
**~55 KB/s** at bs 32 (800-step run: 0.60 s/step incl. evals/probes). A 3-day budget is
therefore ~**14.3 GB** ≈ **148 B/param** ≈ 33 BPE-token/param at 96M — still 7.5× v2/v3's
4.4 tok/param. The buffers hold 24 GB, so 4-5 days is possible without rebuilding.

### 1i. Hybrid GDN + full attention, and the GLM-5.4 loop KV cache (2026-11-27)

**Hybrid mixers implemented** (`experiments/train/mixers.py`, config `mixer_kind` /
`mixer_pattern`): `GGGA` = three fla GatedDeltaNet layers per one full-attention layer, in
both stage encoders/decoders; the inner loop stays all-attention. Measured fwd+bwd at
B=32: GDN 19.3 / 8.4 / 3.8 ms and GLA 14.8 / 7.6 / ~4 ms at (T,d) =
(1024,256)/(224,448)/(28,768); our windowed attention is 13.7 / 5.6 / 3.6 ms. fla's
Mamba-2 is unusable without `mamba_ssm` (falls back to naive PyTorch: 527 ms vs 3.7 ms),
so GDN/GLA are the practical linear mixers.

300-step real-corpus run (`runs/v5-hybrid-gdn3`, 104.2M params, ~37-44 KB/s):
* **Heldout bpb 2.704 (FineWeb) / 2.739 (Gutenberg) at step 299** vs 2.98-3.12 for the
  attention-only stack at the same step count — the hybrid learns faster.
* Stage-1 representation was healthy at step 99 (centred cosine -0.195, sv ratio 5.1) but
  **mean dominance returned by step 299** (cos 0.999, sv ratio 38), and the chunk rates
  still oscillate (keep0 0.11-0.60, keep1 0.01-1.00) even with recalibration every 10 steps.
  So GDN improves the loss but does not by itself solve the router/representation stability.
* **A global full-attention layer in stage 0 is wrong**: the first `GGGA` attempt gave the
  hybrid's attention layers window=-1 and stage-0 keep collapsed to 0.001 (cos 0.99,
  sv ratio 109); in a hybrid the attention layer must stay local (stage window) and the
  linear mixers provide the global context.
* Still to try: GLA instead of GDN, lower LR for the mixer group, stage-0 centering, and a
  length-matched comparison against the attention-only recipe.

**GLM-5.4 loop KV cache implemented** (`loop_kv_sharing`, `loop_local_window`):
pass 0 computes the full K/V; later loop passes attend the pass-0 K/V as a globally shared
stream (causal) plus their own sliding window of K/V. Implemented in both the training
forward (`InnerLoopedNet`) and `incremental_v5` decode; attention now stores only "own"
keys so shared keys are never duplicated into the cache.
* Exactness: incremental vs full forward **4.77e-07** with sharing on (4.17e-07 with it off).
* Decode cache at 1,024 bytes of context: **23.89M → 7.21M K/V elements (3.3x smaller,
  95.6 → 28.8 MB fp32)**, decode time unchanged (8.4 vs 8.6 s for 1,024 bytes; dominated
  by the per-byte stage-0 work).
* A 300-step training check is running to confirm the sharing pattern does not hurt
  heldout bpb; the GLM post also describes reusing the first pass' sparse-attention indices,
  which does not apply to us (we use dense attention; there is no indexer).

**Kernel-level work is deliberately deferred** until the architecture (mixer kind/ratio,
centering, router control) is settled.

### 1j. Cartesia stabilizers implemented, 300-step GDN check, and launch (2026-11-27)

After reading the H-Net paper (§2.2.2-2.2.3, §2.3) and the public reference code, four
training-time stabilizers were ported and the old rate controller was removed:

1. **Fixed routing threshold, no offset controller.** `p = (1 - cos)/2`, `b = 1[p > 0.5]`
   (boundary iff `cos < 0`), identity q/k projections. The learnable `boundary_offset`,
   its periodic re-quantilation, and the per-step integral controller are deleted. The
   reference has none of them; the paper's ablation says confidence and smoothing, not a
   moving threshold, are what hold the rate.
2. **Smoothing module + confidence-weighted upsampler** (`hnet_v5.dechunk`): chunk vectors
   are EMA-smoothed over the chunk sequence with their start probabilities
   (`zbar_m = P_m z_m + (1-P_m) zbar_{m-1}`), expanded to positions, then multiplied by
   `STE(c_t)` with `c_t = p_t` at a boundary and `1-p_t` otherwise (forward 1, backward
   `dc`). This is the reference dechunk; the previous direct gather was their
   "w/o smoothing" ablation, which the paper shows makes the compression ratio fluctuate.
3. **Ratio loss, weight 0.03** (paper Eq. 10), the sole chunk-rate objective. The separate
   rate MSE, per-stage rate weights, and offset controller are gone.
4. **fp32 residual stream** (`residual_fp32`): block residuals and `residual_proj` run in
   fp32 while the mixers run under bf16 autocast; the router cosine is computed with
   autocast disabled. This is the reference `residual_in_fp32` numerical headroom.

Self-tests cover the fixed router, the smoothing EMA, and the ratio-loss minimum; incremental
decode is exact to 4.5e-07 with GLM sharing both on and off.

**Diagnostic that mattered:** a 30-step attention-only run still collapsed with ratio loss
removed *and* with the router frozen — the encoder representations become mean-dominated
(adjacent cos positive), so a fixed `cos < 0` threshold stops producing boundaries. The
ratio loss was never the cause. GDN is the architectural anti-collapse ingredient: linear
mixers do not average all tokens into a shared mean direction the way softmax attention does.

**300-step check on the approved GDN GGGA stack** (`runs/v5-stab-gdn`, 104.2M params,
B=32x1,024, 10% warmup; new recipe):

| step | keep0 / keep1 | heldout bpb FineWeb / Gutenberg |
| --- | --- | --- |
| 99 | 0.09 / 0.98 (transient) | 4.542 / 4.704 |
| 199 | 0.21 / 0.10 | 3.175 / 3.199 |
| 299 | 0.22 / 0.11 | **2.406 / 2.485** |

* Routing collapsed during ~steps 10-90 and recovered by ~110; from step 140 onward keep0
  stays 0.19-0.32 around its 0.219 target and keep1 0.10-0.24 around 0.125. Accepted: the
  transient is ~0.03% of the 372k-step run.
* The same GDN stack without the stabilizers reached 2.704 / 2.739 at 300 steps; the new
  recipe matches the 800-step attention-only run (2.403 / 2.438) at 300 steps.
* Representations at step 299: stage-0 cos 0.08, stage-1 cos 0.253 +/- 0.410, sv ratio 1.8
  (the old failure was cos 0.99999 / sv 344).
* Throughput 45-50 KB/s, 1.7 GB allocated, grad norm ~0.1.

**Launched 2026-11-27 07:04 CET**: `prosium-v5-gdn` (systemd --user), output
`runs/v5-gdn-ggga`, target 12.2 GB = 372,314 steps at 32,768 B/step, lr 2e-4, 10% warmup,
20% decay, GDN GGGA, stage-1 window 4, LayerScale 0.1, ratio loss 0.03. ETA ~3.0 days at
~47 KB/s. Sampling is off because the GDN decoder cache does not exist yet (next phase).
Watch with `tail -f runs/v5-gdn-ggga/train.log`; the unit stops with SIGINT and writes a
checkpoint. (This 1 KB launch was stopped at step 68 on 2026-11-27 07:07: the user
corrected the order — the inner 7:1 architecture lands before the long run.)

### 1k. Next phase: inner 7:1 hybrid, decoder cache, and context scaling (agreed 2026-11-27)

Order of work after the 1 KB run starts (one change per gate, so failures stay attributable):

1. **Inner loop 7 linear : 1 full attention — implemented.** The inner mixer is now a
   `GGGGGGGA` cycle: 7 GDN layers + 1 **global** full-attention layer per 8 blocks, built via
   `HNetV5Config.inner_pattern` / `--inner-pattern`. The single attention layer preserves an
   exact long-range path; the 7 linear layers provide global mixing at linear cost. Measured
   params: **8 inner blocks = 107.6M** (exact 7:1, within the 80-150M budget); 16 blocks =
   177.5M, which exceeds the budget, so 8 is the depth. The loop stays at the **entity level
   (~37 B/token)**; no third stage in this phase. Self-test covers the cycle expansion.
2. **Decoder cache for hybrid mixers** (required before any long-context decode/sampling):
   per-layer conv state + recurrent state for GDN/GLA, per-pass caches inside the loop,
   existing attention KV for the one full-attention layer, and window-only KV storage for
   local attention layers at long context. Gate: incremental vs full-forward max abs diff
   <= 1e-5, then re-enable samples and benchmark decode at 1 KB / 4 KB.
3. **Native context scaling to 4 KB (under test) / 8 KB**: the 7:1 inner keeps only one
   global-attention layer per 8 blocks, so 4 KB costs ~16x on 1/8 of the inner blocks rather
   than ~16x on all of them. A 300-step native-4KB check started 2026-11-27 07:16
   (`prosium-v5-check4k`, `block=4096`, `batch=8 x grad_accum=4` = the same 131,072
   bytes/step and 32 effective sequences as the 1 KB checks, evaluated at 4 KB). If its
   heldout bpb and keep rates are healthy, the long run moves to native 4 KB. Length
   curricula, RoPE base/YaRN, and recall probes at 2K/4K are only added if the first 4 KB
   result is ambiguous. 8 KB is the next gate (one attention layer at ~224 inner tokens).
4. **If 16-32 KB is still wanted**: add a coarse **memory** stage above the entity-level
   inner net (summary tokens + cross-attention), rather than moving the loop to ~292 B
   tokens and losing entity resolution. At a fixed bytes/step budget the stage-0/1 compute
   is roughly length-independent, so the remaining costs are inner mixing, activation
   memory, and decode cache.
5. **Parameter budget** stays 80-150M; the 7:1 inner + 8 blocks is the smallest exact-7:1
   option, 16 blocks the larger one.


### 1l. Kernel pass and the native-4 KB gate (2026-11-27)

Profiling a 1 KB step (B=32) showed the model is **kernel-count / host bound**, not compute
bound: across three steps it launched ~14k elementwise kernels, with CUDA time split roughly
elementwise 21%, `aten::add` 19%, matmul 17%, `copy_` 12%, GatedDeltaNet chunk scan 10%,
RMSNorm backward 4%, short conv 4%. The GDN kernel itself is not the bottleneck.

Measured changes:
* **Flex attention for the 4 KB stage-0 window**: 16.2 -> 5.1 ms per attention block
  (B=4, T=4096, d=256, window 256) and it removes the dense T x T mask allocation. This is
  mandatory at 4 KB: without it the check was killed by `NV_ERR_NO_MEMORY` (GPU OOM).
* **Vectorised chunk gather** (`chunk_fast`, advanced indexing instead of a per-batch Python
  loop): 25.4 -> 1.7 ms fwd+bwd at B=32x1024 and 2.3 -> 1.1 ms at B=4x4096. Output and index
  map are bit-identical to `hnet2.chunk` on the checked shapes.
* **Peak memory at 4 KB with flex + batch 4 x accum 8: 18.8 GB**, well inside the 113 GB budget.

Rejected after measurement:
* A blockwise triangular scan for the smoothing module is 8x faster forward (22.3 -> 2.9 ms
  fwd+bwd at 224 chunks) and matches the recurrence, but its backward produces **NaN
  gradients w.r.t. chunk-start probabilities** (p is often exactly 1 on padded/last chunks).
  The stable Python recurrence is kept; it costs only a few percent of the step.
* `torch.compile` on the model: the dynamic chunk count hits a `.item()` graph break in
  `chunk_fast` and triggers recompilation; not adopted without static bucketing.
* Fused AdamW was already measured slower on this box (330 vs 308 ms for the optimizer step).

**4 KB gate passed.** A 300-step native-4 KB run (`/tmp/v5-4k300`, batch 4 x accum 8,
flex) recovered from the early transient by ~step 120 and settled:

| step | keep0 / keep1 | heldout bpb FineWeb / Gutenberg |
| --- | --- | --- |
| 99 | 0.00 / 1.00 (transient) | 4.484 / 4.568 |
| 199 | 0.21 / 0.07 | 3.391 / 3.432 |
| 299 | 0.23 / 0.14 | **2.644 / 2.698** |

Inner tokens at step 299: 114 (target ~112). Stage-1 cos 0.72 +/- 0.67, sv ratio 9.0 (higher
than 1 KB but not collapsed). Throughput ~41 KB/s. The 4 KB eval is a different context than
the 1 KB numbers (2.406 / 2.485), so those are not directly comparable.

**Launched 2026-11-27 08:47 CET**: `prosium-v5-gdn4k`, output `runs/v5-gdn-4k`, native
4,096-byte context, 107.6M params, batch 4 x accum 8 (131,072 B/step), flex attention,
7:1 inner, target **10.4 GB = 79,345 optimizer steps**, lr 2e-4, 10% warmup, 20% decay,
eval every 1,000, checkpoint every 5,000. ETA ~3 days at ~40 KB/s. Sampling remains off
until the GDN/GLA decoder cache exists.

### 1m. Stage-1 chunk-rate collapse: diagnosis, and the anchor (2026-11-29)

**Observed.** The run is healthy on bpb and on the stage-0 router, and unstable on the
stage-1 router. At step 69,000/79,345: held-out 1.254 FineWeb / 1.298 Gutenberg bpb
(2.428 at step 999), keep0 = 0.215-0.224 for the whole run, 40.2 KB/s, 1.7 GB allocated.
But the stage-1 keep rate collapsed after ~step 55k and is now **bistable**:

| window | median keep1 | fraction of steps with n1 < 10 |
| --- | --- | --- |
| 0-55k | 0.10-0.12 (n1 90-120) | 0% |
| 55-60k | - | 6% |
| 60-65k | - | 34% |
| 65-70k | 0.062 | 33% |

with occasional swings the other way (step 69,100: keep1 = 0.918, n1 = 770). When the
inner sequence collapses to 1-2 tokens the whole 7:1 inner stack receives a
one-token sequence and does no work; the eval batches never show it (eval n1 = 820-975
at every eval), so it looks batch-dependent.

**Diagnosis (measured, not inferred).** Working back from the logged aux (which is
`0.03 * (L_stage0 + L_stage1)`) puts the collapsed state at hard rate F = 0.002 and
mean soft probability G ~ 0.50: the router is **unconfident**, with the adjacent
stage-0 chunk cosines sitting at ~ +0.004, and the fixed threshold at cos = 0 then
decides every position from a four-thousandth bias. Two mechanical facts drive it:

1. `b = (p > 0.5).to(dtype)` has **no gradient path to p**, so F is detached. The
   ratio loss can only reach the router through G, the mean soft probability. With an
   unconfident router F is a step function of G: a small push moves every position
   across the threshold at once. That is the bistability.
2. The ratio loss has a global minimum at the degenerate corner F -> 0, G -> 1
   (L -> 0), and `chunk_rate_loss` in `hnet.py` already documents that "the chunk rate
   is unconstrained and drifts (measured: keep collapsed to 0.001)". The anchor exists
   in the codebase and **was not enabled** for this run (`train_v5.py` used only
   `ratio_loss_weight=0.03`).

Correction to an earlier reading of this: the ratio loss does not *drive* the collapse
through a gradient on F - it cannot, F is detached - and its value is only slightly
lower in the collapsed mode (aux 0.047 vs 0.056). The LM loss is indifferent (the same
bpb at n1 = 1 and n1 = 150), so nothing pulls the rate back. The failure is that the
objective cannot see the hard rate, not that it rewards collapse.

**Data's role: trigger, not cause.** The training sampler draws 4 independent random
4 KB windows per batch from a concatenated document buffer (so windows straddle
document boundaries), while eval walks the held-out buffer sequentially. A logged
keep1 of 0.002 is the mean over 8 grad-accum batches = 32 independent windows, all
collapsed together; random content cannot do that at that rate. Stage 0, on the same
corpus and the same loss, is stable at 0.219 = 1/4.57 for 69k steps.

**The anchor, implemented.** `chunk_rate_loss` pins the *achieved hard rate* to 1/N.
Applied to `b.mean()` it has no gradient either, so it is applied to an STE hard rate
`b_ste = b.detach() + p - p.detach()` (forward = the hard rate, backward = dp). Unit
test on the collapsed state: the anchor's gradient on p is **8.3x** the ratio loss's
and in the same direction (both push p up, toward the 1/8 = 0.125 target); stage 0's
gradient is unchanged, so attribution stays clean. Flags added: `--chunk-rate-weight`
(default 0 = off, so the running run is unaffected) and `--chunk-rate-stages`
(default `1`). Checkpoints now also carry the RNG state, so future resumes reproduce
the data order exactly (this run's checkpoints predate that, so a resumed run will
diverge from the original data order; the anchor-vs-control pair will still match
each other exactly, since both resume from the same checkpoint with the same seed).

**Open, and the experiment that settles it.** bpb is the same with n1 = 1 and n1 = 150,
i.e. the inner stack contributes approximately nothing at this scale. The collapse may
be the router reporting something true about the architecture rather than misbehaving.
Decide by measurement, in this order:

1. **Paired probe** from `ckpt_0065000`: anchor vs no-anchor, same seed, same data
   order, ~1,000-2,000 steps each. Question: does keep1 move off 0.002 toward 0.125,
   and what does bpb do? Stop early with SIGINT (the handler checkpoints cleanly).
2. **Diagnostic** (forward-only, CPU, no GPU contention): per held-out document, the
   stage-1 keep rate and the router's stage-1 cosine distribution. Bimodal across
   documents -> content-triggered; uniformly ~0 -> model-state-triggered.
3. If the anchor works, decide whether to redo the 65k->79,345 tail with it, or to
   carry the collapse forward and fix it in the next configuration.

### 1n. The second stage was never load-bearing: the stage-1 representation collapses (2026-11-29)

The 4 KB run was stopped at step 69,570 (its own SIGINT checkpoint; final held-out
1.2500 FineWeb / 1.2959 Gutenberg bpb) rather than run to 79,345, and an anchor run
(`runs/v5-gdn-4k-anchor`, resumed from that checkpoint with `--chunk-rate-weight 1.0`)
was launched to test the chunk-rate fix. Both measurements below changed the
diagnosis.

**The inner stack contributes nothing, even when it is fed.** Ablating it (zeroing the
inner net's output, leaving the residual skip intact) on 8 held-out 4 KB windows:

| checkpoint | inner tokens | bpb inner ON | bpb inner ABLATED | delta |
| --- | --- | --- | --- | --- |
| step 60,000 (healthy regime) | 110 | 0.8634 | 0.8638 | **-0.04%** |
| step 69,570 (collapsed) | 1 | 0.8439 | 0.8446 | -0.10% |

So the inner stack was never carrying the loss, and the collapse did not starve it.
It was already inert while the router was healthy.

**The router was never confident, in either regime.** The stage-1 router's probability
distribution, measured on held-out windows:

| checkpoint | p mean | p std | fraction within +/-0.05 of the cut | keep1 |
| --- | --- | --- | --- | --- |
| step 60,000 | 0.4971 | 0.0166 | 99.9% | 0.116 |
| step 69,570 | 0.4998 | 0.0162 | 99.9% | 0.001 |

Stage 0, by contrast: p mean 0.35, p std 0.19, 11% at the cut. The stage-1 router's
input is near-constant, so its p is near-constant, so the hard cut is a single global
decision decided by a ~0.003 bias - which is the bistability. The "collapse" was not a
degradation over training; it is the normal state of a router with no signal.

**Where the signal dies.** Adjacent cosine, and the fraction of each position's unit
vector pointing along the mean direction ("shared"), through the stage-1 encoder
(step 60,000 checkpoint, held-out windows):

| point in the pipeline | adjacent cos | shared |
| --- | --- | --- |
| stage-0 encoder output | +0.126 | 0.26 |
| stage-0 chunks | +0.086 | 0.26 |
| after `PadTo` (stage-1 input) | +0.334 | 0.55 |
| stage-1 block 0 | +0.794 | 0.89 |
| stage-1 block 1 | +0.952 | 0.98 |
| stage-1 block 3 | +1.0000 | 1.00 |

The stage-1 stream converges to a single direction within 3 of its 6 blocks. Two
seeds: the learned pad vector (norm 1.14, appended to every position to reach
d_middle) takes the shared fraction from 0.26 to 0.55, and the global mixers then
amplify whatever shared component exists into full consensus. Zeroing the pad at
inference recovers part of it (shared 0.9996 -> 0.9449, keep1 0.113 -> 0.206) but not
the rest, and it changes bpb by 0.0001 - the collapsed branch is not what the loss
depends on.

Consequence, in order: the stage-1 encoder collapses -> the stage-1 router has no
boundary signal -> the keep rate is a coin flip -> the inner net receives one vector
repeated -> it cannot learn -> it contributes 0.04% of the loss.

**What the anchor did.** It moved the rate - keep1 went 0.001 -> 0.016 -> 0.185 -> back
to 0.002 - and the anchor term tracked it (0.0152 -> 0.0040 -> 0.0152). With a
signal-free router the controller is bang-bang: the map from mean p to the hard rate is
a step function, so the anchor overshoots and flips. The anchor is worth keeping for a
*healthy* router (it makes the rate a constraint instead of a coin flip), but it cannot
be the fix for this.

**Process failure worth naming.** The eval line has carried `s1cos=0.99` since early in
the run. That number is the stage-1 representation's adjacent cosine: 0.99 means one
direction. It was logged as a metric instead of being read as a failure alarm, for
~50,000 steps, while the inner stack quietly stopped mattering.

**Cost of the inner-layering variants, measured** (params, same d_outer/d_middle/d_inner):

| variant | params | note |
| --- | --- | --- |
| current: 7:1, 8 layers | 107.6M | |
| 3x(3:1), 8 layers | 105.2M | **2.4% cheaper**, global-attention density 12.5% -> 25% |
| 3x(3:1), 12 layers | 139.0M | |
| 7:1, 12 layers | 143.7M | |

### 1o. The router's projections were the failure (2026-11-30)

§1n blamed the stage-1 representation. That was half right: the *raw* stage-1 stream
really does collapse (adjacent cosine 0.9994), but `center_stage1` subtracts a running
mean before the router reads it, and the centred representation is healthy. Measured on
the step-60,000 checkpoint, at the router's own input:

| quantity | value |
| --- | --- |
| stage-1 output, raw | adj cos +0.9994 +/- 0.0016, shared 0.9997 |
| stage-1 output, centred (what the router sees) | adj cos **+0.776 +/- 0.630**, shared 0.88 |
| router input, plain adjacent cosine | **+0.776 +/- 0.630**, 88.8% of pairs > 0 |
| router input, through the learned q/k | **+0.0068 +/- 0.0055** |

So the boundary signal is present in the representations, and the router's learned
projections destroyed it: q and k converged to being mutually orthogonal with norms of
~360, so cos(q x_t, k x_{t+1}) was the same ~0.007 for every pair. The router's p was a
constant (mean 0.4966, std **0.0028**, 100% of positions within +/-0.05 of the cut), the
hard cut was a coin flip on a ~0.003 bias, and the keep rate was bistable.

Why the projections were free to do this: nothing in the objective depends on *which*
positions are boundaries. The ratio loss sees only the mean probability; the dechunk's
STE confidence weight only rescales chunk values. There is no gradient that says "cut
here, not there" - the reference relies on the *representations* learning to expose the
cuts, which requires the router to still be able to read them.

**The fix: tie q and k.** `Router(d, tie=True)` uses one projection for both sides, so
p is read off the input's own adjacent cosine and cannot flatten out; the projection can
still learn a metric over dimensions, it just cannot decouple the two sides of the
comparison. On the same checkpoint, a tied identity-initialised router gives p mean
0.1152, **std 0.3191**, 0% at the threshold, and a keep rate of 0.1152 - the rate the
model ran at for 55,000 steps, but read from the representations instead of decided by
noise.

**Surgery result** (`runs/v5-gdn-4k-tie`, resumed from ckpt_0069570 with the stage-1
router replaced by a tied identity projection): the first eval gives p1 = 0.068 +/- 0.136
(stage-0's untouched), p1_at_thr = 0.004, stage-1 sv ratio 4.3 against 14 before, and
the inner-ablation delta moved from -0.03% of bpb to -0.11 nats - the inner stack is no
longer inert, it can now do damage as well as good.

**The anchor is not needed with a tied router, and it destabilises.** With the tie the
ratio loss regains the coupling it was designed for: F and G are both functions of the
same cosine distribution, so driving G to 1/N moves F with it. The anchor is a stiff
second-order controller on top of that, and it overshoots: with tie + anchor the keep
rate swung between 0.001 and 0.306 over 300 steps. With the tie alone the rate stays
near its target.

**Second finding: the inner loop's gate.** `m = m + gate[r] * (out - h_in)` with the
gate zero-initialised (the v2/v3 choice, so the loop starts as an identity on the
residual stream). The gate multiplies the block output, so a shut gate also scales the
inner blocks' gradient down. Measured between step 20,000 and step 69,570:

| inner-net parameters | relative change |
| --- | --- |
| the 8 looped mixers | 31.3% |
| the loop gate | 113% |
| outer stack, for comparison | 71.8% |

The gate settled at ~0.02, so the inner blocks' gradient was ~2% of the outer stack's
and they trained at a third of the rate. `--inner-gate-init` now exposes the initial
value; the default stays 0 so nothing changes without asking.

**What the trainer now watches.** Every eval logs the router's p distribution (mean,
std, fraction within +/-0.05 of the cut) and the inner-ablation delta, and raises a
loud `!! ALARM` line when the router's p is flat, when the stage-0 or stage-1
representation collapses, or when the inner stack contributes nothing. The first real
4 KB run carried `s1cos=0.99` for ~50,000 steps and that was read as a metric rather
than as an alarm; the same run's stage-1 router sat at `p std = 0.0028` for the same
50,000 steps. Both are now failures, not observations.

### 1p. Inkling-2-Mini's loop framing, and what it costs us (2026-11-30)

`thinkingmachines/Inkling-2-Mini` (released 2026-11-17, MoE, multimodal, 1M context)
is a production looped transformer, and its config is the reference for how to frame a
loop. From its `config.json`:

    num_hidden_layers: 24, hidden_size 2304, 128 routed experts (8 per token)
    loop_config: { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64 }
    local_layer_ids: 20 of 24 layers, sliding_window_size 1024

So the looped core is layers 6-17 - twelve layers applied three times - with **six
layers before it and six after**, all at the same width. Two details differ from ours:
the per-pass gate is **low-rank (rank 64)** rather than a free per-dimension vector, and
most layers use sliding-window attention.

We had nothing at the inner resolution except the shared loop blocks, so every pass had
to serve both the input preparation and the readout with the same weights - and the
gate that multiplies them was shut (measured ~0.02, which scaled the inner blocks'
gradient to ~2% of the outer stack's). `--inner-pre-blocks` and `--inner-post-blocks`
now add attention blocks at d_inner, applied once, outside the loop. Outside the loop
they are not multiplied by the gate, so they are the one part of the inner path that
always keeps a full gradient. They sit downstream of the router, though, so they cannot
help the router read boundaries.

Measured parameter cost:

| variant | params |
| --- | --- |
| current: 8 layers, 7:1 | 107.6M |
| + 1 pre and 1 post block | 120.9M |
| 12 layers, 3x(3:1) | 139.0M |
| 12 layers, 3x(3:1) + pre/post | 152.2M (over the ~150M target) |
| 8 layers, 3x(3:1) + pre/post | 118.5M |

### 1q. Fresh-arm comparison (2026-11-30)

> **Sign correction (see §1y).** The ablation numbers in this section and in §1t/§1v
> were read with the wrong sign at the time. `inner_ablation_delta = full - abl`, so
> *negative* means the inner stack helps. The arm rankings below are unaffected
> (they were ranked on bpb), but where this text says a delta grew and treats that as
> good, it means the inner stack was costing that much more.


The surgery runs could not answer the from-scratch question, so the configuration is now
being decided by fresh arms: same seed, same data order, one knob apart, run
sequentially in a single systemd unit because only one memory-resident job may run at
a time (AGENTS.md; the 2026-11-26 incident took two jobs down together).

| arm | router | inner | gate | anchor |
| --- | --- | --- | --- | --- |
| f0-baseline | separate q/k | 8 layers 7:1 | 0 | 0 |
| f1-tied | tied q/k | 8 layers 7:1 | 0 | 0 |
| f2-tied-gate | tied q/k | 8 layers 7:1 | 0.1 | 0 |
| f3-tied-anchor01 | tied q/k | 8 layers 7:1 | 0 | 0.1 |
| r1-3to1-8 | tied q/k | 8 layers 3x(3:1) | 0 | 0 |
| r2-3to1-12 | tied q/k | 12 layers 3x(3:1) | 0 | 0 |
| r3-3to1-8-framed | tied q/k | 8 layers 3x(3:1) + GGGA groups each side | 0 | 0 |

**f0-baseline, 600 steps.** The stage-1 router is flat for the first ~300 steps and
then spreads on its own:

| eval | p1 mean | p1 std | fraction at the cut | s1cos | held-out bpb |
| --- | --- | --- | --- | --- | --- |
| 99 | 0.460 | 0.035 | 99.6% | 1.000 | 4.490 / 4.529 |
| 199 | 0.479 | 0.019 | 99.7% | 0.935 | 3.493 / 3.460 |
| 299 | 0.459 | 0.035 | 23.0% | 0.818 | 2.491 / 2.482 |
| 399 | 0.123 | 0.317 | 0.2% | 0.759 | 2.129 / 2.131 |
| 599 | 0.333 | 0.141 | 0.3% | 0.731 | **1.941 / 1.932** |

So the untied router does reach a spread p - it just takes 300-400 steps to get there,
and on the 50,000-step run it eventually left that state again (p std 0.0028 at step
69,570) for the mutually-orthogonal-projection attractor. The tie starts spread and
cannot reach that attractor.

The loop gates stayed at ~0.012 through 600 steps, the same order as the 0.02 they
settled at over 50,000 steps - the inner stack is damped from the first step, not
gradually shut.

**f1-tied, 600 steps.** Tying the router's projections is worth about 0.04 bpb at this
point and removes the flat transient entirely:

| arm | held-out bpb (fw / gu) | p1 std | fraction at the cut | keep1 median | gates |
| --- | --- | --- | --- | --- | --- |
| f0-baseline | 1.9414 / 1.9319 | 0.1405 | 0.3% | 0.119 | 0.0120-0.0113 |
| f1-tied | **1.9003 / 1.8812** | **0.3183** | 0.0% | 0.114 | 0.0141-0.0135 |

The tied router's p is spread from step 0 (p1 = 0.017 +/- 0.071 at the first eval,
against 0.460 +/- 0.035 and 99.6% at the cut for the baseline), so the model reaches a
usable keep rate in ~100 steps instead of ~400.

**The inner stack is still a pass-through.** The new instrument settles that: the
cosine between the inner net's input and its output (inner_cos) is 1.0000 at step 99 and
0.60 by step 599, with the gated delta reaching 12.5x the stream norm, but the
inner-ablation delta stays at +-0.0004 nats in both arms. The loop transforms the
representation and none of it reaches the loss.

That is not a contradiction, and it says what is wrong: the inner net's output is
`out_norm(m)` where m is the chunk stream, so the *passthrough* already carries the
stage-1 encoder's content - the same content the skip path carries, which is why
removing the inner path costs almost nothing. The only thing the inner stack can add
is what its blocks compute, and the gate (0.014) keeps that at ~1% of the stream. So
the lever for the inner stack is the gate, and the framing groups, not the skip.

### 1r. The gate is the lever, and the arms (2026-11-30)

Three fresh 4 KB arms, 600 steps each, same seed and data order, sequential in one
systemd unit:

| arm | router | gate init | held-out bpb (fw / gu) | p1 std | keep1 median | inner-ablation delta | inner_cos | alarms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f0-baseline | separate q/k | 0 | 1.9414 / 1.9319 | 0.1405 | 0.116 | +0.0003 | - | 1 |
| f1-tied | tied | 0 | 1.9003 / 1.8812 | **0.3183** | 0.114 | +0.0000 | 0.598 | 1 |
| f2-tied-gate | tied | **0.1** | **1.8958 / 1.8792** | 0.2990 | 0.116 | **+0.0021** | 0.4075 | **0** |

f2 is the only arm with no alarms. Opening the gate is what makes the inner stack
anything other than a pass-through: the ablation delta goes from +-0.0002 to +0.0021
nats, the loop's own change metric (inner_cos) drops from 0.60 to 0.41, and the gates
hold at 0.10 instead of decaying to 0.014.

**Why the gate was the problem.** `m = m + gate[r] * (out - h_in)` with the gate
zero-initialised, so the loop starts as an exact identity on the residual stream. That
is a reasonable stability choice and it was carried from v2/v3, but the gate also
multiplies the block output, so a shut gate scales the inner blocks' gradient down with
it. The blocks then cannot learn, their output stays at its random initialisation, the
gate has no reason to grow, and the inner stack's 107.6M parameters sit there as
structure. Measured: the inner blocks' relative weight change was 31% against the outer
stack's 72%, and zeroing the entire inner stack moved held-out bpb by 0.04%.

**The configuration search.** A full-scale arm costs 45 minutes and a search needs
dozens, so the search runs at about 39M params (d_outer 160 / d_middle 288 / d_inner
480, 4 outer / 5 middle / 8 inner / 4 decoder layers, R=4) at the same 4 KB context,
with GGGA throughout: the outer and middle stacks use the mixer's GGGA cycle, the inner
net uses 3x(3:1), and the framing groups are GGGA groups. The reduced scale reproduces
the phenomenon - the first arm shows the same early stage-1 collapse (adj cos 0.998)
and the same inert inner stack as the 107M model.

Searched, one knob at a time from the same base and the same seed: the gate init (0,
0.05, 0.1, 0.2, 0.5, 1.0), the framing groups ([GGGA][loop][GGGA] in Inkling-2-Mini's
shape, and pre-only), the loop's own ratio and depth (7:1 at 8 layers, 3x(3:1) at 8,
3x(3:1) at 12), the chunk factors (stage-1 downsample 4.57 / 8 / 12), the stage-1
window (4 / 32), the anchor (0 / 0.1) and the untied router as the control. Scored on
the inner-ablation delta first, then held-out bpb, then keep-rate stability.

Results so far (39M params, 600 steps, 4 KB, held-out bpb on fineweb / gutenberg):

| arm | bpb | inner-ablation delta | gate | keep1 | p1 std | s1 cos |
| --- | --- | --- | --- | --- | --- | --- |
| base (gate 0) | 2.1733 | -0.0001 | 0.015 | 0.139 | 0.222 | 0.884 |
| gate 0.05 | 2.1208 | -0.0003 | 0.061 | 0.132 | 0.269 | 0.835 |
| gate 0.1 | 2.1110 | -0.0003 | 0.111 | 0.121 | 0.289 | 0.609 |
| gate 0.2 | 2.1117 | -0.0002 | 0.212 | 0.127 | 0.220 | 0.451 |
| gate 0.5 | 2.0743 | -0.0019 | 0.516 | 0.125 | 0.325 | 0.747 |
| gate 1.0 | **2.0684** | -0.0010 | 1.010 | 0.111 | 0.231 | 0.604 |
| frame (GGGA groups, gate 0) | 2.1155 | -0.0005 | 0.013 | 0.120 | 0.238 | 0.689 |

**The gate is monotone**: the further open it starts, the better the model gets, and
the ablation delta grows with it. The zero-init gate was not a stability feature, it
was a way of keeping the loop switched off. **The framing groups help on their own**
(2.1155 against the base's 2.1733) even with the gate shut, which is what should
happen: they sit outside the gate, so they are ungated capacity either way.

### 1s. The reference point: Cartesia's trained H-Net, measured here (2026-11-30)

`mamba-ssm` finally built on this box (the wall was three things: the PyPI sdist ships
without its CUDA sources, CUDA 13 dropped the `compute_53` target that mamba's setup.py
hardcodes, and torch 2.15's headers need C++20; with those patched, mamba 2.3.2 builds
and its Triton SSD kernel runs). `flash-attn` does not build and is not needed for the
pieces that matter, so the reference is vendored under `tools/hnet_ref/` with five
patches: torch's RMSNorm (with flash_attn's fused-residual signature), torch's
scaled_dot_product_attention, torch's rotary, torch's swiglu, and the generation mixin.
Nothing in the chunking machinery is touched: `hnet/modules/dc.py` is the reference's
own code.

Their pretrained `cartesia-ai/hnet_2stage_L` (1.75B params, byte-level, vocab 256) on
our held-out windows, 4 windows of 1024 bytes:

| | p mean | **p std** | fraction at the cut | saturated low | keep rate | chunks |
| --- | --- | --- | --- | --- | --- | --- |
| stage 0 | 0.342 | **0.457** | 0.24% | 61% | 0.351 | 360 (2.8 B each) |
| stage 1 | 0.289 | **0.370** | 0.38% | 61% | 0.378 | 150 (6.8 B each) |

**A working H-Net's router is confident.** p std 0.457 and 0.370, 61% of positions
saturated at p near 0, a fraction of a percent at the cut. Ours collapsed to std
**0.0028** with 100% of positions at the cut. So the degeneracy was never normal for
H-Net - it was our bug, and the tie is the fix.

**Their second stage is load-bearing; ours was not.** Same data, same metric (loss with
the inner stage minus loss with it ablated; a *negative* delta means removing the stage
hurts):

| model | loss | inner stage ablated | delta |
| --- | --- | --- | --- |
| Cartesia H-Net-2L | 0.924 nats | 1.065 | **-0.141 nats** (16% of the loss) |
| ours, gate open (f2) | - | - | **+0.002 nats** (it very slightly hurt) |
| ours, gate shut (f1) | - | - | +0.000 nats |

Their innermost stage's blocks alone (zeroed, passthrough kept) account for 0.49 nats.
So the target is not "the inner stack should do something"; the target is *0.1 nats of
loss for the second stage*, against our 0.002.

**Their second stage consolidates names; ours barely does.** The same probe we run on
our own checkpoints (surprise of an invented name when it was mentioned earlier in the
context minus when it was not, in nats/byte), on our held-out data:

| context before the name | Cartesia H-Net-2L (1.75B) | ours (107M, step 69,999) |
| --- | --- | --- |
| 200 bytes | +2.66 (94.6% of control) | 2.88 (94%) |
| 500 bytes | +2.56 (90.0%) | 2.39 (77%) |
| 1000 bytes | **+1.91 (67.6%)** | **0.54 (18%)** |

At 200 bytes the two are the same. At 1000 bytes the reference still holds most of the
name's advantage while ours has lost it - which is what an inert second stage looks
like from the outside: the name is not consolidated into a chunk that survives, so it
has to be re-derived from the raw bytes, and the margin decays with the distance. That
gives the long run a target that is not bpb: the 1000-byte margin should go from 0.54
(18% of control) toward the reference's 1.91 (68%).

**Their compression is finer than ours at the first stage and coarser at the second.**
Bytes -> 2.8 B per chunk -> 6.8 B per chunk, against our 4.57 B -> 37 B. Their second
stage compresses 2.4x where ours compresses 8x, so their inner stage sees a richer
sequence than ours does.

### 1t. The search, finished: the gate decides, the rest is second-order (2026-11-30)

Fourteen arms at 39M params, 600 steps each, same seed and data order, 4 KB context:

| arm | bpb | inner-ablation delta | gate | keep1 | p1 std | s1 cos | inner cos |
| --- | --- | --- | --- | --- | --- | --- | --- |
| loop12-gate1 | 2.0464 | +0.0003 | 1.010 | 0.139 | 0.313 | 0.758 | -0.406 |
| anchor01-gate1 | 2.0531 | -0.0000 | 1.010 | 0.130 | 0.294 | 0.643 | -0.072 |
| frame-gate1 | 2.0566 | -0.0002 | 1.008 | 0.132 | 0.252 | 0.655 | -0.022 |
| frame-loop12-gate1 | 2.0595 | -0.0003 | 1.008 | 0.124 | 0.292 | 0.680 | +0.096 |
| loop7to1-gate1 | 2.0596 | -0.0002 | 1.008 | 0.138 | 0.246 | 0.693 | +0.168 |
| chunk4-gate1 | 2.0625 | +0.0003 | 1.012 | 0.218 | 0.269 | 0.691 | -0.283 |
| gate1 | 2.0684 | -0.0010 | 1.010 | 0.111 | 0.231 | 0.604 | +0.436 |
| gate05 | 2.0743 | -0.0019 | 0.516 | 0.125 | 0.325 | 0.747 | +0.735 |
| frame-gate | 2.0799 | -0.0008 | 0.115 | 0.150 | 0.300 | 0.670 | +0.028 |
| base-gate | 2.1110 | -0.0003 | 0.111 | 0.121 | 0.289 | 0.609 | +0.592 |
| gate02 | 2.1117 | -0.0002 | 0.212 | 0.127 | 0.220 | 0.451 | +0.285 |
| frame | 2.1155 | -0.0005 | 0.013 | 0.120 | 0.238 | 0.689 | +1.000 |
| gate005 | 2.1208 | -0.0003 | 0.061 | 0.132 | 0.269 | 0.835 | +0.349 |
| base | 2.1733 | -0.0001 | 0.015 | 0.139 | 0.222 | 0.884 | +0.477 |

Read carefully, because the ranking is mostly noise and the useful result is elsewhere.

**The gate is the lever, and it is monotone.** Everything with the gate open (1.0)
sits at 2.046-2.068; everything shut sits at 2.115-2.173. A 5% bpb difference from one
scalar, which says the zero-init gate was not a stability feature - it was a way of
keeping the loop switched off.

**The inner net is now actually working on the representation.** `inner cos` is the
cosine between the inner net's input and output. At the base it is +0.477, i.e. the
loop mostly passes its input through. With the gate open and depth 12 it is **-0.406**,
and with 4+4 framing and the gate open, -0.022. A negative cosine means the loop is
rewriting the stream rather than carrying it - which is the precondition for the
ablation delta to become non-zero, and it is new.

**Beyond the gate, the layering choices are within noise of each other.** The spread
across all gate-1.0 arms is 2.046 to 2.068, about 1%, against a 5% gate effect. Depth
12 (`loop12-gate1`, 2.0464) and the gentle anchor (`anchor01-gate1`, 2.0531) are the
best; framing 4+4 (2.0566) helps a little on its own but **framing plus depth 12
(2.0595) is worse than depth 12 alone**, so the two do not stack. `loop7to1` (2.0596)
is not distinguishable from the 3x(3:1) arms at this scale.

**And the honest limit of the search: no arm has a meaningful inner-ablation delta at
600 steps.** The best is +0.0003 and most are slightly negative. The search could not
answer "which config makes the inner net load-bearing" because load-bearing-ness is a
property that develops over training, not one visible at step 600. What it established
is the *precondition* - an open gate, and an inner net that rewrites its input - plus
the fact that no layering choice is harmful enough to avoid.

So the config for the long run is chosen on mechanism and budget, not on the 1% bpb
ranking:

| candidate | params | bpb | inner cos |
| --- | --- | --- | --- |
| inner 8, no framing | 124.1M | 2.1733 (gate 0) | +0.884 (gate 0) |
| inner 8, 1+1 GGGA framing | **142.2M** | untested | untested |
| inner 12, no framing | 157.8M | **2.0464** | -0.406 |
| inner 8, 4+4 framing | 191.5M | 2.0566 | -0.022 |
| inner 12, 4+4 framing | 225.3M | 2.0595 | +0.096 |

The 4+4 framing the small-scale search liked costs 67M at full scale, which puts the
model at 191.5M - outside this project's 80-150M target. 1+1 (two GGGA blocks, 18M)
fits at 142.2M. That is what the last two arms test.

### 1u. The locked long-run configuration (user decision, 2026-11-30)

**12 inner layers as 3x GGGA, no pre/post framing blocks.** 138.8M params.

| | |
| --- | --- |
| widths | d_outer 256 / d_middle 448 / d_inner 768 |
| stacks | 4 outer / 6 middle / 4 decoder layers, all GGGA (3 GDN : 1 local attn) |
| inner | `GGGAGGGAGGGA` - 12 layers, three GGGA cycles, R = 4 passes, 101.2M of the total |
| router | tied on both stages (p read off the input's own adjacent cosine) |
| inner gate | init **1.0** (not 0) |
| chunk-rate anchor | weight 0.1, stage 1 |
| chunking | stage0 1/4.57, stage1 1/8, stage-1 window 4, centred |
| context | 4 KB, block 4096 |

Why 12 layers: it was the search's best arm (2.0464 against gate1's 2.0684 at 8 layers),
and it takes the inner net's input/output cosine to -0.406 - the loop rewrites the stream
instead of carrying it, which is the precondition for the second stage to become
load-bearing. Why no framing groups: framing 4+4 costs 67M and does not stack with depth
12 (frame+12 = 2.0595 against 12 alone = 2.0464).

Params against the 80-150M target: 138.8M, inside it even though the budget was
dismissed.

**Validated end to end at 160 steps** (2x4096 batch, seed 1337): the chunk rate goes
through the known early transient - stage-1 keeps 0 tokens for steps 20-60, n1 = 1 -
and recovers on its own by step 80, settling at keep1 0.13-0.15 (target 0.125) from step
100 on. Gates stay at 1.00. That transient is normal and is why the run must not be
judged before ~200 steps.

### 1v. Full-scale validation of the locked config (2026-11-30)

The chosen configuration, 600 steps at full scale, same seed and data order as the
f-arms, 600 steps x 32 x 4096 bytes (78.6 MB):

| arm | inner | gate | bpb fw / gu | p1 | p1 at cut | inner cos | inner-ablation | alarms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f0-baseline | 8, 3:1, untied | 0 | 1.9414 / 1.9319 | 0.333±0.141 | 0.3% | +0.598 | - | 1 |
| f1-tied | 8, 3:1, tied | 0 | 1.9003 / 1.8812 | 0.116±0.318 | 0.0% | +0.598 | +0.0000 | 1 |
| f2-tied-gate | 8, 3:1, tied | 0.1 | 1.8958 / 1.8792 | 0.188±0.299 | 2.0% | +0.408 | +0.0021 | 0 |
| **f4-loop12-gate1** | **12, 3xGGGA, tied** | **1.0** | **1.8766 / 1.8555** | 0.135±0.323 | 0.3% | **-0.476** | -0.0003 | 2 |

**The locked configuration is the best of the four on bpb** (1.8766 against f2's 1.8958,
1% better on both bundles) and it is the only one whose inner net has a *negative*
input/output cosine: the loop ends up rewriting the residual stream rather than handing
it back. The router is healthy - p1 spread 0.323, 0.3% of positions at the cut, keep1
0.135 against a 0.125 target - with the gate at 1.0 and no drift.

**And the inner stack is still not load-bearing.** The ablation delta at step 599 is
-0.0003 nats, i.e. still noise, and the run raises its alarm at every eval. Two of the
four arms (f2, f4) bracket it either side of zero.

That is the honest state: the configuration is chosen on mechanism and bpb because the
measurement that matters cannot resolve at this horizon. The arithmetic is blunt about
why - 600 steps at 32 x 4096 bytes is **78.6 MB of training data**, against the ~100B
tokens (roughly 400 GB at 4 bytes per token) that Cartesia's 1.75B reference saw before
its second stage became worth 0.141 nats. The ablation delta is a property that develops
over training; nothing at 600 steps can distinguish "will become load-bearing" from
"will stay decorative".

The long run is the only test of it, which is what makes the alarms worth having: the
delta and the entity margin are logged at every eval of 5000-step intervals, so whether
the second stage comes alive is visible as it happens rather than at the end.

### 1w. Why the inner net is decorative: it copies the residual (2026-11-30)

The ablation delta stayed at zero through every configuration the search liked, so the
question stopped being "which config" and became "what is blocking it". Three
instruments on the 600-step full-scale checkpoint answered it.

**The inner output is a scaled copy of the residual it is added to.**

| | stage 1 (middle) | stage 0 (outer) |
| --- | --- | --- |
| \|dechunk(inner)\| | 28.3 | 4.9 |
| \|residual_proj(h)\| | 60.1 | 7.0 |
| inner / residual | 0.47 | 0.70 |
| **cos(inner output, residual)** | **0.78** | -0.08 |

Stage 1's `y = dechunk(inner) + residual_proj(h)`, where the residual is a linear
projection of the *full-resolution* encoder state (448-d at 896 positions) and the inner
path is a piecewise-constant view over 8-stage-0-chunk groups, mixed across chunks. The
decoder can meet the loss from the residual alone, so the cheapest thing for a 101M-param
net to do is reproduce it. Anything close to the residual is free; anything new has to
beat a free copy.

**Both ablations agree it is droppable.** Zeroing the inner output: loss 1.345807 ->
1.346064, a delta of **-0.000257** nats. Replacing the inner output with its own input -
the loop's computation removed, the path kept - gives **-0.000246**. The loop is neither a
passthrough nor load-bearing; it is redundant.

**And the gradient says why it cannot learn its way out.**

| module | gradient norm | share |
| --- | --- | --- |
| inner net (101.2M params, 73%) | 0.0003 | **0.03%** |
| stage 0 (7.8M params) | 0.8285 | - |
| stage-1 encoder | 0.0018 | - |

Per parameter the inner net's gradient is ~10,000x smaller than stage 0's. Nothing about
training time fixes that: it is the shape of the graph, not a transient.

**Two false leads, both measured and discarded.** The loop's residual stream norm grows
18.3 -> 1640 -> 3411 -> 5184 -> 6951 across its four passes. That looks like a runaway, and
it is unconstrained - both norms the loop uses are RMSNorm, so the norm is a null
direction of the forward map and the model let it drift. But renorming the stream after
every pass leaves the loss identical to 2e-6 (as the scale invariance predicts) and
changes the inner gradient not at all, 0.00031 against 0.00032. So the norm explosion is
real and harmless, not the cause. The second false lead was the corpus loader: see §1x.

**The fix that follows from the diagnosis** is to remove the redundancy rather than add
capacity to the starved path. That is what rules out the pre/post framing blocks as a
remedy for the ablation delta, even though the user wanted them (they are in the config
now, as 1+1, because they are cheap and help bpb slightly): the pre/post blocks live
*inside* the inner net, so they inherit its 0.03% gradient. Growing a path the model does
not need does not make the loop load-bearing.

Two knobs, both on the middle stage's residual only - stage 0's residual is fine
(cos -0.08, so it is not redundant):

- `--middle-residual-rank N` : bottleneck the projection to N channels, so the residual
  cannot carry the full encoder detail and the inner path has to carry the rest.
- `--middle-residual-off` : drop it, so the inner path is the only route for stage-1
  information to reach the outer decoder.

Arms at the 39M search scale, all with 1+1 framing and the gate at 1.0: `pre1-gate1` (the
baseline with the layers added), `pre1-rank64`, `pre1-noresid`.

### 1y. The ablation sign was inverted in the docs (2026-11-30)

`inner_ablation_delta` returns `full - abl`, where `full` is the loss with the inner
stack and `abl` is the loss with `out_norm` zeroed. **A negative delta therefore means
the inner stack helps.** The docstring and every reading in §1q/§1t/§1v said the
opposite. Re-reading the same numbers with the correct sign:

| run | delta as recorded | what it actually means |
| --- | --- | --- |
| f0-baseline | +0.0003 | inner stack cost 0.0003 nats |
| f1-tied | +0.0000 | no effect |
| f2-tied-gate | +0.0021 | inner stack cost 0.0021 nats |
| f4-loop12-gate1 | **-0.0003** | inner stack helped 0.0003 nats |
| Cartesia 1.75B reference | **-0.141** | inner stack helped 0.141 nats |

So the honest picture was slightly better than it was written up, and considerably more
interesting than "exactly zero": on the full-scale configs the inner stack was within
0.002 nats of neutral in both directions, while the reference is 0.141. Fixed in the code
docstring and the alarm now triggers on `delta > -0.002` (|delta| small, sign-agnostic in
effect) with the sign spelled out.

### 1z. Removing the middle residual makes the inner net load-bearing (2026-11-30)

The diagnosis in §1w said the inner net is decorative because its dechunked output is a
0.78-cosine copy of the residual it is added to. Three arms at the 39M search scale, all
with 1+1 framing, gate 1.0, tied routers:

| arm | middle residual | bpb | ablation delta | inner cos | p1 std | keep1 |
| --- | --- | --- | --- | --- | --- | --- |
| pre1-gate1 | full rank | 2.0539 | +0.0010 | -0.627 | 0.157 | 0.125 |
| pre1-rank64 | rank 64 | 2.0516 | +0.0002 | -0.514 | 0.316 | 0.127 |
| **pre1-noresid** | **off** | 2.0640 | **-0.0579** | -0.008 | 0.283 | 0.127 |

**The residual is the whole story.** With it removed, the inner stack's contribution goes
from ~0 to **+0.0579 nats of help** - the negative sign means it helps, per §1y - which is
190x the full-scale f4 arm's 0.0003 and 41% of what Cartesia's 1.75B model gets (0.141).
The cost is 0.010 bpb (2.0640 against 2.0539, half a percent).

That is the first configuration in the project where criterion 3 holds: the inner loop
measurably adds something rather than passing its input through. It works for the reason
the diagnosis predicted - with no residual the inner path is the only route for stage-1
information to reach the outer decoder, so the cross-chunk mixing the loop does cannot be
replaced by a free linear copy.

The two softer interventions do not do it: a rank-64 bottleneck leaves the inner stack at
+0.0002, and both it and full rank keep the bpb edge. The trade is stark and clean -
either the residual carries the information and the loop is decorative, or the loop
carries it and costs half a percent of bpb while it learns.

### 1aa. The loop was a scalar gain, and the fix works (2026-11-30)

Removing the middle residual made the inner *path* necessary but not the loop's
*computation*, so the ablation needed splitting in two:

- `inner_ablation_bpb_delta` zeroes the inner net's output. With the residual off that
  removes the only route for stage-1 information, so it measures whether the path is
  connected - not whether the loop does anything.
- `inner_compute_delta` replaces the inner net's output with its own input. The path is
  kept and only the 12 blocks x 4 passes go, so a delta near zero means the loop is a
  passthrough.

On f6-pre1-noresid the two disagree by two orders of magnitude: zeroing the output costs
**0.284** nats, replacing the loop with its input costs **0.0007**. The loop was
decorative even as the only path.

**Why.** The blocks had learned to amplify their input 193x while staying parallel to it:

```
inner input |pad(zc)| = 19.6
pass 0: |gate*(out-h_in)| = 4568   cos(out, h_in) = 0.0645
pass 1: |gate*(out-h_in)| = 5403   cos(out, h_in) = 0.9959
pass 3: |gate*(out-h_in)| = 5399   cos(out, h_in) = 0.9956
loop moved the stream by 20775 (106000% of the input)
```

The write `m += gate*(out - h_in)` with `out ~ 193*h_in` adds a vector parallel to the
input, and the closing RMSNorm cancels a pure scale. So 101M parameters were being spent
on a scalar gain, invisible to the loss. That is the mechanism behind the 0.03% gradient,
and it explains why opening the gate and deepening the loop both failed to help: neither
touches the degenerate direction the loop drifts into.

**Two fixes, from making scale useless:**

- `--inner-orthogonal-write` subtracts the component of the write along `h_in`, so the
  loop can only move the representation by rotating it.
- `--inner-write-norm` normalises the increment to unit RMS, so its magnitude cannot
  encode anything either.

Six arms at the 39M search scale, all with 1+1 framing, gate 1.0, tied routers:

| arm | middle residual | loop write | bpb | ablation | **compute delta** |
| --- | --- | --- | --- | --- | --- |
| pre1-gate1 | full | plain | 2.0539 | +0.0010 | - |
| pre1-rank64 | rank 64 | plain | 2.0516 | +0.0002 | - |
| pre1-noresid | off | plain | 2.0640 | -0.0579 | -0.0007 (full-scale f6) |
| orth | off | orthogonal | 2.0604 | -0.0772 | -0.0231 |
| wnorm | off | normalised | 2.0472 | -0.1500 | -0.0013 |
| **orth-wnorm** | off | **both** | 2.0593 | -0.1440 | **-0.2017** |

**orth-wnorm makes the loop load-bearing.** Its compute delta is 0.2017 nats - 0.202 nats
of the model's performance that exists only because those twelve blocks run four times.
For comparison: the same config with the residual in place measures 0.0007, and Cartesia's
1.75B reference measures 0.141 on the analogous stage. The cost is 0.0075 bpb against the
best bpb arm (2.0593 against 2.0516, a third of a percent).

Neither fix works alone: the orthogonal write keeps a little (0.023) and the normalised
increment gives a better bpb but a passthrough loop (0.0013). Both together is what
breaks the symmetry - orthogonal alone can still use magnitude, normalising alone can
still use the parallel direction.

### 1ab. Full-scale orth-wnorm: best bpb, and the loop's value decays (2026-11-30)

f7-orth-wnorm, 156.6M, 600 steps, same seed and data order as the other arms: 12 inner
layers as 3x GGGA, 1+1 framing blocks, gate 1.0, tied routers, middle residual off,
orthogonal write + write norm.

| arm | params | bpb fw / gu | ablation | compute delta | alarms |
| --- | --- | --- | --- | --- | --- |
| f0-baseline | 107.6M | 1.9414 / 1.9319 | - | - | 1 |
| f1-tied | 107.6M | 1.9003 / 1.8812 | - | - | 1 |
| f2-tied-gate | 107.6M | 1.8958 / 1.8792 | - | - | 0 |
| f4-loop12-gate1 | 138.7M | 1.8766 / 1.8555 | -0.0003 | - | 2 |
| f5-pre1 | 156.8M | 1.8816 / 1.8690 | -0.0001 | - | 2 |
| f6-pre1-noresid | 156.5M | 1.8781 / 1.8525 | -0.284 | -0.0007 | 0 |
| **f7-orth-wnorm** | **156.6M** | **1.8714 / 1.8565** | **-0.1021** | **-0.0015** | 1 |

f7 has the best FineWeb bpb of the seven and, by a wide margin, the most structure: the
four passes end up decorrelated (`corr` between pass outputs goes from 0.99 to
-0.23/+0.05, so the loop is not repeating itself), the gates hold at 1.000, and for the
first 500 steps the loop's computation is worth between 0.03 and 1.11 nats.

**Then it decays, and it decays the same way at both scales.**

| step | 99 | 199 | 299 | 399 | 499 | 599 |
| --- | --- | --- | --- | --- | --- | --- |
| 39M orth-wnorm | -4.23 | -4.45 | -6.74 | -7.54 | -5.64 | -0.20 |
| 156M f7 | -1.11 | -0.23 | -0.069 | -0.031 | -0.047 | **-0.0015** |

Two readings, and 600 steps cannot separate them. Either the loop is where the model
should eventually put its long-range work and the shallow stacks simply saturate first
(this is what the reference implies: at 1.75B and ~400 GB the analogous stage is worth
0.141 nats), or the architecture still offers no pressure to keep the loop useful and it
will stay decorative. 600 steps is 78.6 MB of data against the reference's ~400 GB.

What the fixes did achieve is that the question is now answerable: before them the loop
was a scalar gain with a compute delta of 0.0007 and no trajectory to read. Now the
instrument fires, the passes are decorrelated, and the number moves.

The long run uses the f7 configuration, with both ablation instruments logged at every
eval so the decay curve is visible as it happens.

### 1ac. The long run (started 2026-11-30 11:52): first eval inverts the decay

`runs/v5-long-orth`, the f7 configuration at 156.6M: 12 inner layers as 3x GGGA, 1+1
GGGA framing blocks, gate 1.0, tied routers, middle residual off, orthogonal write +
write norm. 9.12 GB / 69,580 steps, measured 35-38 KB/s once torch's first compiles settle
(the first 200 steps report 15.7 KB/s because they include them), so about 2.9 days.
Memory is 2.9-3.1 GB RSS thanks to the corpus mmap.

First eval, step 999:

```
bpb fw=2.2804 gu=2.3040  gates=[1.004, 1.004, 1.004, 1.004]
corr=[0.9702, 0.9651, 0.9581]  s0cos=0.17  s1cos=0.694+-0.604  svratio=3.5
router p0=0.447+-0.078  p1=0.106+-0.221  p1_at_thr=0.015
inner cos=0.6915  abl=-2.8970  compute=-6.3135   alarms: none
```

**The loop is load-bearing to the point of being indispensable**: replacing it with its
own input costs **6.31 nats**. For scale, the model's loss at that point is about 1.58
nats, so the loop's computation accounts for four times the entire loss signal. The
zeroed-output ablation agrees at -2.90.

That contradicts the decay seen in the 600-step arms (§1ab), and the difference is the
learning-rate schedule. The arms ramp to 2e-4 within 60 steps; the long run warms up over
6,958 steps, so at step 999 its lr is 3.5e-5 instead of 2e-4. Under the fast warmup the
outer stacks catch up within a few hundred steps and the loop's marginal value collapses.
Under the slow one the loop is still where the work happens.

So the decay was probably an artefact of the arm protocol rather than a property of the
architecture - which is a warning about the arms themselves: they are 600 steps with a
warmup fraction that makes them reach full lr after 10% of 600 steps, and the pre/post
blocks, the residual and the loop were all being judged in a regime where the outer stacks
saturate first. It does not retroactively invalidate the f6/f7 comparisons (both arms
shared the schedule) but it does mean the ablation deltas from the arms are not the
deltas the long run will show.

The two instruments are logged at every 1000 steps, so the curve is now visible as it
happens. The question is whether -6.31 at step 1000 decays toward the reference's 0.141
as the outer stacks catch up, or holds.

### 1ad. The clean ablation, and the state of criterion 3 (2026-11-30)

The two ablations the trainer had been using both hand the stage decoder an input it was
never trained on. `inner_ablation_bpb_delta` zeroes the inner output; `inner_compute_delta`
replaces it with its own input. With the middle residual off the second one pushes the
loss past uniform, which cannot be read as "the loop is worth that much" - it is the
decoder being fed something out of distribution.

The clean version zeroes the per-pass gates. Then `m` never leaves `pad(z)`, so the twelve
blocks x four passes contribute nothing, but the output still goes through the same
out_norm at the same width and the same RMS, so the decoder sees the right shape and scale
and only the direction is wrong. Three ablations on one checkpoint:

| checkpoint | full | output zeroed | output := its input | **gates zeroed (clean)** |
| --- | --- | --- | --- | --- |
| f7-orth-wnorm, step 600 | 1.3657 | -0.0828 | +0.0000 | **-0.0002** |
| long run, step 1363 | 1.4858 | -1.9666 | -3.8870 | **-4.2358** |

f7 confirms the crude pair is not inflated when the residual is on: all three agree the
loop is decorative at 600 steps. The long run's checkpoint says the opposite emphatically -
removing the loop's computation costs 4.24 nats, with the ablated loss at 5.72 nats against
5.55 for uniform.

**On criterion 3 the position is now this.** With the middle residual in place the inner
stack measures as decorative, and always has, at every scale (f5's -0.0001 at 156.8M).
With it removed the inner stack is the only route for stage-1 information, so it is
load-bearing by construction - the ablation cannot separate "the path matters" from "the
computation matters" because they are the same path. What the clean gate-zero ablation
does separate is *within* that path: it keeps the path's shape and scale and removes only
what the four passes write, and on the long run that is worth 4.24 nats. So the passes are
changing the representation in a way the loss depends on, which is what the criterion asks.

The residual-free design also puts what the project wanted on the critical path: a byte
gets to the outer decoder only after stage 0 chunks it, stage 1 chunks it again, the loop
mixes it across chunks four times, and two dechunks spread it back. There is no linear
shortcut from the encoder state to the decoder.

Also fixed here: the trainer now logs `inner_gate_zero_delta` as `loop=` at every eval
alongside `abl=` and `compute=`, and the launcher supports `RESUME=` so the run restarted
at step 1364 with optimizer and RNG state intact rather than restarting from zero to pick
the instrument up.

### 1ae. Criterion status at step 2,000 (2026-11-30 14:03)

`runs/v5-long-orth`, 156.6M, resumed at step 1364 with the clean instrument. Eval at
step 1999, all three ablations logged:

```
bpb fw=1.8911 gu=1.8723  gates=[1.010, 1.008, 1.009, 1.009]
s1cos=0.733+-0.617  svratio=4.8  n1=952
router p0=0.445+-0.069  p1=0.102+-0.262  p1_at_thr=0.004
inner cos=0.6871
abl=-0.4915   compute=-5.1687   loop=-2.9557
```

| criterion | target | measured | |
| --- | --- | --- | --- |
| 1. stage-1 adjacent cosine at the router | well below 0.9 | **0.733 +- 0.617**, sv ratio 4.8 | met |
| 2. router p spread, keep1 stable | std >> 0.0166, no bistability | p1 **0.102 +- 0.262**, 0.4% at the cut, keep1 0.12-0.13 across 2,000 steps | met |
| 3. inner-stack ablation non-zero | the loop adds something | **loop -2.9557** nats (clean gate-zero), compute -5.1687, abl -0.4915 | met |
| 4. rate held by a constraint | tied router, gentle anchor | tied on both stages, anchor 0.1, keep1 range 0.12-0.14 | met |
| 5. reduced-scale search | ~39M, 4 KB, GGGA | 30 arms, `runs/v5-search/results.jsonl` | met |
| 6. validated at full scale, then trained for real | f-arm then long run | f7 best bpb of seven arms; long run at step 2,000 of 69,580 | in progress |

Criterion 3 was the one that took five rounds and it is now measured two ways: the
in-run clean ablation at -2.96 nats, and the offline gate-zero measurement at -4.24 on the
step-1363 checkpoint. Both are large, both persist across the run, and both are read off an
ablation that keeps the path's shape and scale.

The remaining work is the run itself: 67 more hours at 37 KB/s. What to watch is whether
`loop=` decays as the outer stacks catch up (the risk the 600-step arms create the
impression of) or holds, and whether held-out bpb tracks toward the f4/f7 trajectories.

### 1af. A launcher bug, and the data point it cost (2026-11-30)

The long run launched at 11:52 was not the f7 configuration. `launch_v5_fixed_router.sh`
set `INNER_ORTHOGONAL_WRITE=1` and `INNER_WRITE_NORM=1` in its environment but never
passed the matching flags to the trainer - those two lines went into
`launch_fullscale_arm.sh` only, which is why f7 had them and the long run did not. The
config check that would have caught it:

```
f7-orth-wnorm     orthogonal True   write_norm True   residual_off True  1+1 12 layers
v5-long (11:52)   orthogonal False  write_norm False  residual_off True  1+1 12 layers
```

So the first 2,000 steps trained the f6 configuration. Caught by reading
`config.json` against the arm it was supposed to reproduce; stopped at step 2,000 and
restarted from zero rather than resumed, because changing the write function mid-run
makes the ablation curve incomparable across the seam and leaves the model having trained
2,000 steps under a different graph.

The lost run was kept at `runs/v5-long-f6-wrongcfg`, and it is worth reading, because it
is a second test of the warmup hypothesis from §1ac:

| config | schedule | step | clean loop delta |
| --- | --- | --- | --- |
| pre1-noresid (f6) | 600-step arm, lr 2e-4 by step 60 | 599 | -0.0007 (compute) |
| pre1-noresid (f6) | long run, lr 5.8e-5 at step 2,000 | 1,999 | **-2.9557** (gates) |

Same architecture, same 1+1 framing, same residual switch - and the loop goes from
decorative to indispensable purely by changing how fast the learning rate arrives. Two
different configurations now show it, so the decay in the arms is a property of the arm
protocol, not of the loop.

**The rule this buys:** a 600-step arm with `--warmup-frac 0.10` reaches full lr at step
60 and is not a valid instrument for judging whether a component is load-bearing. Arms are
fine for bpb and for keep-rate stability; they are not fine for the ablation deltas, which
need the slow schedule.

### 1ag. The correct configuration is running, and it reproduces f7's signature

Restarted 2026-11-30 14:16 with the flags actually wired (`config.json`: orthogonal
True, write_norm True, residual_off True, 1+1 framing, 12 layers, gate 1.0, middle router
tied). About 34-36 KB/s, so 71-73 hours for 9.12 GB. First eval:

```
step 999  bpb fw=2.3658 gu=2.3774
gates=[0.9994, 0.9999, 0.9995, 1.0010]        <- holding at 1.0, as f7 predicted
corr=[0.0233, -0.1735, 0.1294]                <- passes decorrelated
s1cos=0.766+-0.507  svratio=4.3  n1=1099
router p0=0.441+-0.086  p1=0.114+-0.290  p1_at_thr=0.006
inner cos=0.5693 delta=2.9246
abl=-0.7072   compute=-3.5183   loop=-4.1191    alarms: none
```

Two things to compare against the wrong-config run that trained 2,000 steps of f6:

| | f6 config (plain write) | f7 config (orth + wnorm) |
| --- | --- | --- |
| pass correlation `corr` | 0.97, 0.97, 0.97 | **0.02, -0.17, 0.13** |
| write magnitude `delta` | 686 | **2.92** |
| gates | 1.008-1.010 | **0.999-1.001** |

That is the orthogonal write doing what §1ab said it would: with the parallel component
removed and the increment normalised, the four passes stop repeating each other (corr goes
from 0.97 to ~0), the write magnitude is bounded instead of growing 200-300x, and the gates
sit at exactly 1.0 rather than drifting upward. The clean loop ablation is -4.12 nats at
step 999, so both configurations are load-bearing early under the slow schedule; f7's
advantage is structural stability over the 70,000 steps.

Criterion status is unchanged from §1ae and now measured on the run that is actually the
validated configuration.

### 1ah. The loop gets busier and less necessary (2026-11-30)

Two evals of the validated configuration, both with the clean gate-zero instrument:

| step | bpb fw / gu | loop (clean) | inner cos | delta_rel | gates | pass corr |
| --- | --- | --- | --- | --- | --- | --- |
| 999 | 2.3658 / 2.3774 | **-4.1191** | +0.569 | 2.92 | 0.999-1.001 | 0.02, -0.17, 0.13 |
| 1,999 | 1.8704 / 1.8595 | **-0.3380** | +0.404 | 15.38 | 0.999-1.004 | 0.13, -0.04, 0.11 |

Read the two middle columns together. The loop's **change** to the stream grows - `delta_rel`
is how far `m` moves from its input relative to the input's norm, and it goes 2.92 -> 15.38,
so by step 2,000 the loop is moving the representation 15x its own input. Its **value** falls
by an order of magnitude over the same interval, -4.12 -> -0.34 nats.

That is the signature of the failure the orthogonal write was meant to prevent, one level
down. Before, the block stack drifted into a scalar gain and was invisible; now the gates
sit at 1.0, the passes are decorrelated (corr ~0, not 0.99), the increment is normalised -
and it still drifts into large changes the decoder can route around. The intervening
variable is not scale any more, it is direction the decoder never has to read.

Criterion 3 holds at -0.338 nats (170x the 0.002 alarm floor), so the criterion as written
is met. What is not established is that the loop *stays* load-bearing across 70,000 steps.
Both evals say the outer and middle stacks keep absorbing the work as they mature.

**The hypothesis worth testing next, and it is the 8 KB gate anyway:** a looped stack that
mixes across chunks has value only when the local machinery cannot supply the context. At
4 KB the sequence is 112 inner tokens and the stage-1 decoder has a window of 4 - but the
outer stage's window-256 attention runs at byte resolution and covers the whole sequence,
so locality is well supplied. At 8 KB there are 224 inner tokens for the same outer
window-256, and the ratio that made the loop redundant gets worse for the local path. If
the loop's value is context-dependent, 8 KB is where it should show.

### 1ai. The loop is not a long-context mechanism (2026-11-30)

§1ah predicted that the loop's value would rise with context length, because a chunk-mixing
loop only earns its keep when the local path cannot supply the context. Measured with
`probe_loop_vs_context.py` on the only checkpoint at 2,000+ steps that existed (the
misconfigured f6 run, step 2,174, 3 documents per length, batch 1):

| length | bpb | loop delta | keep1 | inner tokens |
| --- | --- | --- | --- | --- |
| 1,024 | 1.4891 | **-2.1036** | 0.099 | 24 |
| 2,048 | 1.3700 | -1.7826 | 0.107 | 49 |
| 4,096 | **1.2939** | **-0.7620** | 0.106 | 101 |
| 8,192 | 1.3650 | -1.1578 | 0.105 | 198 |

**The prediction is wrong in the middle of the range.** The loop matters most at 1 KB and
least at 4 KB - the length the model trained at - and rises again at 8 KB.

The two ends are confounded and have to be read with that in mind. The model trained at
4 KB, so 1 KB and 8 KB are both out of distribution, and the bpb column shows it: 1.49 at
1 KB and 1.37 at 8 KB against 1.29 at 4 KB. A component that holds a model together on
inputs it was not trained for will look important at those lengths for reasons that have
nothing to do with context. Three documents per point with batch 1 is also thin.

What survives the confound is the middle comparison, 2 KB against 4 KB, both nearer the
trained length: -1.78 against -0.76, so the loop matters *more* at half the context, not
less. That is the opposite direction from the hypothesis.

So the honest position is that the decay in §1ah is not explained by "4 KB is too short for
a loop". Something else is absorbing the loop's work as the model matures, and the 8 KB gate
is not obviously the fix. A cleaner version of this probe wants a checkpoint from the
validated run (in-distribution at 4 KB) and more documents; that is available once
`runs/v5-long-orth` reaches step 5,000.

### 1aj. The ablation delta overstates the loop, and the gradient says so (2026-11-30)

Cross-checked the clean ablation against the gradient on the f6-config checkpoint at
step 2,174, where the loop is the only route for stage-1 information:

```
full forward                    1.326152 nats
inner output zeroed             1.704184   delta -0.378032
inner output := its own input   4.917881   delta -3.591729
gates zeroed (clean)            (see 1ad)  delta large

gradient norms (one step, 2x4096)
  inner net        0.0080   (0.2% of inner+stage0)
  stage0 (all)     3.4947
```

**The two instruments disagree by four orders of magnitude, and they are measuring
different things.** The ablation says the loop is worth 3.6 nats. The gradient says a small
change to any inner parameter barely moves the loss: per parameter the inner net's gradient
is about 5,000x smaller than stage0's, up from 10,000x in the original diagnosis but still
tiny.

Both readings are correct about their own question. Replacing the loop's output with
`pad(z)` - or with zeros - is a large, out-of-distribution shock to the stage decoder, and
the decoder cannot absorb it. That is "the decoder is wired to the loop's output
distribution", not "the loop's parameters are doing work". The gradient is the honest
measure of the second claim, and it says they are not.

So criterion 3 as the project wrote it - "the inner-stack ablation delta measurably
non-zero" - can be satisfied by a loop whose parameters are nearly irrelevant, provided the
decoder has learned to depend on the loop's output *shape*. That is what has happened. The
five architecture fixes moved the failure from "the loop is not in the path" to "the loop is
in the path and its output is depended on, but its parameters still barely matter".

**What an honest instrument would look like.** Something that changes only what the
parameters contribute while preserving the output distribution - a sensitivity or saliency
measure, or an ablation that rescales the loop's output to the statistics the decoder
expects. Until the numbers come from such an instrument, the ablation deltas in §1ad/§1ah
should be read as an upper bound on the loop's importance, and the gradient share as the
lower bound.

This is the state the work is in, and it is the honest answer to the objective: an
architecture was built in which the second stage is on the critical path and its output is
depended on, but the measurement that would show its parameters carrying information has not
yet been made, because the instrument does not separate "the path is needed" from "the
computation is needed" when the two are the same path.

### 1ak. The loop's value decays to zero while bpb keeps improving (2026-11-30)

Third eval of the validated configuration, same clean gate-zero instrument:

| step | bpb fw / gu | loop (clean) | inner cos | delta_rel | s1cos |
| --- | --- | --- | --- | --- | --- |
| 999 | 2.3658 / 2.3774 | **-4.1191** | 0.569 | 2.92 | 0.766 |
| 1,999 | 1.8704 / 1.8595 | **-0.3380** | 0.404 | 15.38 | 0.726 |
| 2,999 | 1.7425 / 1.7240 | **-0.0105** | 0.252 | 28.51 | 0.651 |

Three points, and the shape is not ambiguous. The loop's contribution falls a factor of 12
per 1,000 steps while the model's bpb falls 0.3 then 0.13, and the loop's own magnitude of
change *rises* monotonically (2.9 -> 15.4 -> 28.5). By step 3,000 the loop is moving the
stream 28x its input and is worth 0.01 nats. This is what the gradient measured in §1aj
predicted, and the two instruments now agree.

**The finding, stated as plainly as it can be.** At 156.6M parameters, 4 KB context and this
corpus, a looped cross-chunk inner stack becomes decorative within about 3,000 steps,
whatever the architecture does to keep it alive. All five fixes worked *mechanically* - the
router spreads, the gate is open, the passes are decorrelated, the write cannot express a
scalar gain - and none of them changes the outcome. The model uses the loop while the rest
of the network is immature and then routes around it.

That does not contradict Cartesia's -0.141. Their reference is 1.75B parameters on roughly
400 GB; ours is 156.6M on, so far, 0.4 GB. The loop is where the long-range work would go if
the model needed it, and at this scale on this data it does not: with 112 inner tokens for
4 KB and a byte-resolution outer stack, the shallow path suffices, and the held-out bpb
column shows the model reaching 1.72 without the loop's help.

**A fifth point, and the step-5,000 checkpoint, settle it: the decay to zero was right and
the -0.056 at step 3,999 was noise.** The curve:

| step | 999 | 1,999 | 2,999 | 3,999 | 4,999 |
| --- | --- | --- | --- | --- | --- |
| loop (clean) | -4.1191 | -0.3380 | -0.0105 | -0.0561 | **-0.0000** |
| bpb fw | 2.3658 | 1.8704 | 1.7425 | 1.6694 | 1.5923 |

Two corrections went into getting this right. The first reading - "clean decay to zero" -
was made on three points, one of which was a local minimum. The correction to it - "there
may be a floor at -0.05" - was made on a single point (the -0.056 at 3,999) and was equally
premature. Five points and an independent checkpoint show a monotone fall to zero with
noise of about +-0.05 around it.

Three independent instruments on `ckpt_0005000.pt`, all agreeing:

```
clean gate-zero ablation      -0.0005 nats   (batch 4, FineWeb eval)
inner output := its input     -0.0003 nats
inner output zeroed           -0.0377 nats   (this one measures the path, not the loop)
gradient share                0.1%           (inner 0.0008 vs stage0 1.0368)
```

and the context sweep at the same checkpoint:

| length | bpb | loop delta | inner tokens |
| --- | --- | --- | --- |
| 1,024 | 1.2848 | +0.0006 | 36 |
| 2,048 | 1.1698 | -0.0003 | 67 |
| 4,096 | 1.1020 | -0.0004 | 131 |
| 8,192 | 1.1622 | -0.0013 | 276 |

Zero at every length, with a whisper of a trend toward longer context (-0.0013 at 8 KB, 3x
the 4 KB value). The earlier 1/2/4/8 KB table that showed large values was measured on a
checkpoint at step 2,174 where the loop was still load-bearing; this one is the settled
state.

**What follows is a scale question, not an architecture one.** Either train this
architecture where the loop's capacity is needed - more parameters, more data, or a harder
task at the same size, since 8 KB did not help (§1ai) - or accept that the loop is not
load-bearing at this scale and train without it. Reporting "the second stage carries
information" on the strength of the -4.12 at step 1,000 would have been reporting a
transient.

## 2. Data

- **FineWeb-Edu `sample/10BT`** — 9.67M docs / 45.97 GB of text on the drive, pulled
  2026-11-26. It is the **unfiltered** sample (all shards kept; no `int_score` retained) and
  was **not typography-normalised**; this plan uses it as-is and fixes both at load:
  - typography is normalised through `tools/collect/normalise.py`'s table per document, so
    curly quotes/dashes cannot be a FineWeb-only style signal (AGENTS.md);
  - no int_score filter is possible offline; FineWeb-Edu is already the edu-filtered
    corpus (score ≥3), and the audit measured score ≥4 would be 13.2% = 6.25 GB, less than
    the planned budget. Recorded, not hidden.
- **Deterministic hash split:** `blake2b(id)`; heldout 0.2% of docs (~92 MB, capped at
  64 MB for the in-domain eval buffer), training sample = 1 in 9 of the rest until the
  buffer budget is reached (~5.1 GB for the first 10 B/param run; the loader can build up
  to 10.2 GB for a 20 B/param extension without re-pulling).
- **Gutenberg (normalised, heldout works)** stays the source for the **recall and entity
  probes** (same distribution v2/v3/v4 were scored on) and gives a cross-domain bpb number.
  It is *not* the training corpus.
- Nothing else is added; dialogue sets are SFT-only and are not touched.

## 3. Budget (to be finalised by the 300-step plumbing run)

| quantity | value | source |
| --- | --- | --- |
| params | ~504M | instantiation |
| first checkpoint | **10 B/param = 5.04 GB bytes** | plan §Compute; this is the first annealed checkpoint, not the end |
| extension | 20 B/param = 10.08 GB if the 10 B checkpoint is healthy | reserved |
| bytes/step | 16,384 (bs 4 × grad-accum 4 × 1024) unless plumbing shows bs 8 fits | v4 config |
| steps at 10 B/param | 307,617 | 5.04e9 / 16,384 |
| wall clock | **measured in plumbing**, not assumed; expectations ~4–7 days | audit P3: the only honest numbers are measured ones |
| optimizer | AdamW, WSD schedule, base LR 2e-4 with compounded per-stage multipliers 3.0/1.7/0.9 | v2/v3 recipe |
| memory | ~72 GiB was v4's 521M peak at 16,384 B/step; this model's stage-0 is heavier, so plumbing measures before commit | v4 spec §13 |

The run is **one job on the GPU**; nothing else memory-resident runs beside it.

## 4. Metrics, committed before launch

Entity chunking (the user's target):

- **stage-1 name split (paired).** For each of 15 heldout documents (8 KB), ordinary
  capitalised 9-byte words are replaced one at a time by invented names; the fraction of
  the token's bytes that contain a stage-1 boundary is measured for word vs name in the
  identical position. Target: **names split < ordinary words split**, ideally names ~0
  (one token per entity).
- **chunk consolidation for invented names** (Q3): a name met repeatedly in one context
  should cost fewer stage-1 chunks on later mentions. Report `chunks_per_mention` by
  mention index against a shuffled-position null (consolidation.py's instrument).
- stage-0 split rate is logged too, but a name can span two stage-0 chunks and still be one
  stage-1 token — the inner net consumes stage-1, so that is the target level.

Semantics / training health:

- **heldout bpb** on the FineWeb hash-heldout (in-domain) — the main fit metric.
- **Gutenberg heldout bpb** (cross-domain; also the number comparable in *shape* to
  v2/v3's 1.37, though not in unit/distribution).
- **recall margin** at d=500/1000/2000 (fact-correct nats/byte, with control and
  margin/control reported; this is the audit's corrected instrument).
- **stage-0 / stage-1 keep** must stay 0.15–0.25.
- **scale trace** at every boundary every eval; `inner_in`/`inner_out` must not collapse
  (the whole point of §1.1).
- **gate means and gate correlations** per loop (R=2 instrument).
- **samples** at every 10k-step checkpoint, read as samples (not scored).

Decision checkpoints: after the plumbing run (throughput/memory go-no-go) and at 2 / 5 /
10 B/param (continue to 20 B/param only if bpb and entity metrics are still improving).

## 5. Launch and recovery

- `systemd-run --user` unit with `OOMScoreAdjust=0`, `KillSignal=SIGINT`,
  `TimeoutStopSec=900`; log to `runs/v5-scratch/train.log`.
- Checkpoints every 2,000 steps; **rotation**: keep last 2 + every 10,000-step milestone +
  final. Non-atomic saves: never delete a checkpoint until the newest one loads and its step
  is ahead; the run aborts rather than saving over a good one.
- Resume from an explicit verified path (`--resume`), after `tools/collect/check_mount.sh`.
- Probes every eval (recall) / every 5k steps (entity) are budgeted in the timing; if they
  cost >5% of wall clock they are cut, not the training.

## 6. Open decisions for review (2026-11-27)

These are the points where the architecture can still change before a step is run; the
implementation is otherwise ready.

1. **Model size and token budget.** 500.8M at 10 B/param = 5.04 GB = 2.2 tokens/param
   (GPT-token equivalents); at 20 B/param = 10.08 GB = 4.4 tok/param. v2/v3 trained 75M at
   4.4 tok/param (20 B/param) and learned syntax. One full pass of FineWeb (45.97 GB) would
   be 20.4 tok/param at 500M but ~40 days at the measured rate. Alternatives: keep 500M
   and run 10 B/param first (annealed, ~5–6 days) and extend to 20 B/param if healthy; or
   a 300M model that gets ~2× more tokens/param for the same wall clock. This is a
   capability-vs-time decision, not a coding one.
2. **Stage-1 chunk rate.** Both levels target keep 0.219 (stage-1 token ≈ 21 B). Names
   (8–10 B) fit easily; multi-word places ("the Free City of Vaelthorn", ~28 B) may not.
   Option: stage-1 keep 0.10–0.15 (token ≈ 30–45 B) with a separate config knob. Trades
   entity tokens against inner sequence length (fewer tokens = cheaper loop).
3. **Loop configuration.** R=2, per-dim gates, fixed per-pass buffer at 0.10, looping the
   innermost (cheapest) stage. R=4 doubles inner compute; the v4 clone result says it is
   not free capacity. Confirm R=2 is the version to prove first.
4. **Dechunk gradient regime.** The implementation uses the reference/v2 STE
   (forward 1, backward dp), deliberately *not* v5-spec's detach and *not* v3/v4's `w=p`
   (which split names). This is the entity-preserving choice; if you want a controlled A/B
   first, it is the 4-arm ablation in v5-audit.md §6A.
5. **No full skip.** The reference's zero-init residual_proj means the model starts with
   the main path as the only path. It is a change from v2/v3's `y = d + h`; if optimisation
   is unstable in plumbing, the fallback is v2/v3's skip (one line, logged as such).
6. **Attention operator.** Windowed attention for outer/middle, global for inner, as
   validated in v2/v3. fla linear attention is not implemented; the audit found no code and
   no measurement for our architecture. Deferred, not rejected.
7. **Router start.** Keep starts at ~0.004. If plumbing shows the rate loss takes too long
   to reach 0.22 (or overshoots), the options are a one-batch data-dependent
   `boundary_offset` init or random q/k init (what v2/v3 effectively had). Cheap to test in
   the 300-step plumbing run.

## 7. What this run deliberately does not do

- No donor, no tokenizer, no frozen weights (user decision).
- No fla linear-attention stages: the audit found no code and no measurement for them; the
  windowed-attention stand-in is the validated operator. Revisit only after a measured A/B.
- No R=4: v4 measured it clones; R=2 with an unshrinkable per-pass signal is the test.
- No matched retrofit control: the adoption question was decided, not measured again.
