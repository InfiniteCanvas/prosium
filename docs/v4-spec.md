# prosium v4 — specification

Status: **spec, not started.** Written 2026-11-25 after the v2/v3 goal closed and the donor
evaluation (findings.md §8, §10–§12). Decisions marked **[user]** were taken by the user;
everything else is a proposal with its reasoning stated.

## 0. The one-paragraph version

Take **Qwen3.5-0.8B** as the donor. Replace its tokenizer and embedding with our
**byte-level 2-stage dynamic chunker**. **Loop four passes** over a complete attention
period of its text layers with per-token zero-init gates. Put an **RMSNorm at every boundary
we introduce**. Continue-train the whole thing jointly on our corpus. Measure it by
**long-range recall and samples**, with a **token-first twin** as the control, and by bpb
only as a regression check. Then repeat on **Gemma-4-E2B** once the recipe is proven.

## 1. Decisions and what each one controls

| decision | choice | controls | the cost to accept |
| --- | --- | --- | --- |
| donor (first rung) | **Qwen3.5-0.8B** | cost of a failed experiment | ~hours per B/param; proven to run here |
| donor (second rung) | **Gemma-4-E2B** | architectural fit | 6 days exclusive at 0.5 B/param, bs4×1024, no headroom |
| input | **byte-first** **[user]** | attribution; reuses nothing from the donor's embedding | a failure can't be blamed on chunker vs loop → mitigated by the twin |
| loop count | **R = 4** **[user]** | serial depth at fixed weights; decode and train compute | 4× the looped layers' compute |
| chunker | **2-stage** **[user]** | multi-word grouping (Cartesia: 1-stage collapses to whitespace) | +~15M params; the level-1 router is where every rate problem has lived |
| norm at boundaries | **RMSNorm everywhere we cut** | whether the signal survives the hierarchy | none — it is a bug fix (findings.md §9) |
| metric | **recall + samples**, bpb as regression check | what "works" means | none |

## 2. Why these, stated honestly

### Byte-first

Throws away the donor's tokenizer and embedding table — the two things that make a
pretrained model pretrained. The looped layers then receive our chunk vectors from a chunker
that starts random, at ~22 bytes per vector against the ~4.5 they were trained on
(findings.md §8). That is a 5× coarser input distribution. It is the right *destination*; the
risk is attribution. **Mitigation: the token-first twin (§5).** Not a stage — a cheap
control run in parallel.

### R = 4

GLM-5.4 shipped **R = 2** at 750B after "extensive experimentation". Four passes is a real
claim that more depth pays at our scale, and it doubles the looped compute again (4× vs 2×).
The gates are the instrument: per-token, zero-init, one vector per loop. **If the mean
|gate| on loops 3 and 4 stays near zero, the model is paying 4× for two passes** and that is
the finding. Logged from step one (§6).

### Two stages

Cheapest decision. The one interaction with known bugs: a level-1 router that drifts to 5%
keep (as v3's did) would feed the donor layers even fewer, coarser vectors. Boundary norms
are the mitigation and are not optional.

## 3. Architecture

```
bytes ──► stage 0 (byte-level, 1D windowed, d=256, router A) ──► chunks
       ──► stage 1 (chunk-level, 1D windowed, d=384, router B) ──► chunks
       ──► RMSNorm ──► proj_in → d_donor ──► RMSNorm
       ──► donor layers [0 .. a)            (unique entry, frozen layout, trainable)
       ──► LOOP r = 0..3 over donor layers [a .. b)   ← per-token gate g_r, zero-init
       ──► donor layers [b .. L)            (unique exit)
       ──► RMSNorm ──► proj_out → d=384 ──► dechunk ×2 ──► byte head (256-way)
```

- **The donor's embedding and LM head are discarded.** The head is ours (256-way, byte-level).
- **Everything trains.** Nothing is frozen — that is the point (findings.md §8).
- **The loop wraps a complete attention period**, never a single layer type. For Qwen3.5-0.8B
  the period is 4 layers (3 linear + 1 full); looping only the full-attention layers would
  break the 3:1 rhythm the donor was trained with.
- **RMSNorm at every boundary we introduce:** stage 0→1, 1→donor, donor→dechunk, and on
  `h_in` inside each loop so each pass starts from a known scale (GLM-5.4's "gated progressive
  updates" finding; our own 20–40× collapse in findings.md §9).

### Donor structure, verified 2026-11-25 (`transformers 5.24.1`)

`Qwen3.5-0.8B` text tower: **24 layers, pattern `LLLF` × 6** — full attention at layers
3, 7, 11, 15, 19, 23. `d=1024`, 8 q-heads / 2 kv-heads, ffn 3584, vocab 248,320, RMSNorm
eps 1e-6.

| layer type | modules | params |
| --- | --- | --- |
| linear (`Qwen3_5GatedDeltaNet`) | `conv1d` (kernel 4), `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj` | 10.54M |
| full (`Qwen3_5Attention`) | `q_proj`, `k_proj`, `v_proj`, `o_proj` (GQA) | 7.34M |
| mlp (both) | SwiGLU `gate_proj` / `up_proj` / `down_proj` | 11.01M |

A 4-layer period is therefore **~83M params** (3 × 21.5M + 1 × 18.4M). The donor's 24
layers are 6 periods. Looping **4 periods at R=4** gives **16 effective periods from 4
unique** — the looped block is ~332M unique params executed 4× (~1.33B effective), inside
a 0.75B donor, with one period each kept as a unique entry and exit.

(Corrected in the same session: a first draft said 177M per period / 708M looped, which
double-counted the MLP. Stated with the arithmetic so it can be checked.)

**The looped-state problem, and its answer.** `Qwen3_5GatedDeltaNet.forward` keeps a
`conv_state` and a `recurrent_state` in a cache **keyed on `self.layer_idx`**
(`cache.get_conv_state(self.layer_idx, …)`). Four passes over the same physical layers
would collide on one state. Two consequences:

- **Training** (full-sequence, no cache): the state is computed fresh per call, so looping
  is just four calls in sequence — no collision. v4 training is unaffected.
- **Decoding** (incremental): each pass needs its **own** conv and recurrent state. The
  incremental decoder must key state by `(layer_idx, loop_pass)`, not `layer_idx`. This is
  the hardest piece of v4's decode path and is called out in §8.

The `conv1d` (kernel 4) inside each linear layer is a short causal convolution. It is
positional, so it is correct to run per pass; but it means the linear layers are **not**
purely state-less functions of the current token, which is exactly why per-pass state
matters.

### Loop mechanics

```
m = z
for r in range(4):
    h_in = RMSNorm(m + inject[r])
    out = donor_period(h_in)              # shared weights, all four passes
    m = m + g_r[token] * (out − h_in)     # g_r zero-init → identity at start
```

Per-token gates `g_r ∈ R^{d_donor}`, zero-initialised, so the model starts as an exact
identity on the residual stream and R can be raised without damaging the init.

## 4. Donor conversion — what transfers and what does not

| donor component | fate |
| --- | --- |
| text layers (attention, MLP, their pre-norms) | **kept**, weights loaded, trainable |
| embedding table | **discarded** (vocab mismatch; we have no vocab) |
| LM head | **discarded**, replaced by our 256-way head |
| final norm | kept |
| vision / audio towers | **not used in v4** — untouched on disk; v4.1 or v5 |
| tokenizer | **discarded** in byte-first; used only by the twin |

Faithful stand-in property: every Qwen3.5/3.6/3.8 text model shares the same 3:1
linear/full pattern and 248k vocab, so a recipe proven on 0.8B carries to the 27B
(findings.md §10).

## 5. The control: a token-first twin

Same donor, same loop, same R=4, same steps, same seed — **but the stock tokenizer and
embedding**, and no chunker. It isolates looping from chunking.

| outcome | reading |
| --- | --- |
| byte-first ≈ token-first | the chunker is working; it costs nothing vs a fixed tokenizer |
| byte-first ≪ token-first | the chunker is the problem; debug it, not the loop |
| token-first ≪ stock donor | looping itself is hurting at this scale; R=4 is too aggressive |

Cost: a fraction of the byte-first run, because there is no chunker to train. **Not
optional** — without it a v4 failure is unattributable (§2).

## 6. What gets measured, and the decision rules — committed in advance

| metric | role | rule |
| --- | --- | --- |
| **long-range recall vs distance** (`recall_eval.py`) | primary | compare against the twin at d ∈ {1,2,4,8,16} kB |
| **samples, judged as samples** | primary | at 0.8B they may be coherent; read them, don't score them |
| heldout bpb | regression check only | must not regress vs the twin by > 0.02 |
| `scale_trace` (residual RMS at every boundary) | health | inner_in must be within 3× of stage-0 out; if it collapses, stop |
| per-loop gate means, `|g_r|` | **the R=4 instrument** | if loops 3–4 stay < 1e-3, R=4 is not earning its compute |
| stage-1 keep rate | health | must hold ≥ 0.15 on documents; v3's 5% is the failure mode |
| name splitting (paired) | the entity result | carry forward; v2 never split, v3 split 45% |

**Pre-committed decision rule for v4:** byte-first is a success only if it (a) matches the
twin on recall, (b) does not regress bpb by more than 0.02, and (c) `scale_trace` shows no
collapse. If (a) fails, the next run fixes the chunker, not the loop. If the gates on loops
3–4 are shut, the next run drops to R=2 before anything else changes.

## 7. Order of work

1. **Conversion + exactness test.** Load Qwen3.5-0.8B's text layers into our stack with
   R=1 and gates at zero; the output must match the stock model's hidden states to float32
   epsilon **on the stock tokenizer**. This is the same discipline that found both dechunk
   bugs. Do not proceed until it passes.
2. **Token-first twin** — stock tokenizer, R=4, short run. Confirms the loop mechanics and
   gives the control before the chunker exists.
3. **Byte-first with the 2-stage chunker**, norms at every boundary, `scale_trace` and gate
   means in the log from step 0.
4. **Run §6.** Report whichever way it goes.
5. **Only then:** Gemma-4-E2B, same recipe, 6-layer looped period (5 sliding + 1 full), as a
   6-day exclusive run.

## 8. Known risks, each with its tripwire

| risk | tripwire | response |
| --- | --- | --- |
| chunker's 5× coarser input silences the donor layers | `scale_trace` inner_in collapses; gate means ≈ 0 | stop; the twin tells you it is the chunker |
| R=4 pays 4× for two passes | gates 3–4 < 1e-3 | drop to R=2 |
| level-1 router drifts (v3's 5%) | stage-1 keep < 0.15 on docs | boundary norm first; rate-loss damping second |
| GB10 OOM (GPU memory is host memory) | kernel oom-kill | nothing else on the box during training; bs4×1024 ceiling at E2B |
| looped linear layers collide on cache state at decode | wrong tokens after the first generated byte | key conv/recurrent state by `(layer_idx, loop_pass)`; verify incremental == full forward, as for v3 |
| a 0.8B donor is too small to show an effect | samples are noise, recall flat at all distances | that is the result; move to E2B rather than tune |

## 9. What v4 deliberately does not do

- No vision (v4.1+; the donors are multimodal and the plan is in `vision-plan.md`).
- No LoRA — it freezes the inner net, which is the frozen-boundaries design (findings.md §10).
- No new tokenizer. Byte-level is the project's correctness requirement (`design.md`).
- No claim that R=4 is better than R=2 until the gate measurement says so.

---

## 10. Audit, 2026-11-25 — three scale boundaries the spec got wrong or omitted

Audited against the donor's actual code and weights (`transformers 5.24.1`), not from
memory. Three defects found; all are cheap to fix now and expensive to discover mid-run.

### AUDIT-1 — "RMSNorm at the donor boundary" would have been wrong by 50×

The spec said to RMSNorm our chunk vectors to unit scale before `proj_in`. Measured the
donor's tolerance to input scale (its own embeddings, rescaled; output compared to native by
cosine):

| input × native | 0.10 | 0.5 | **1.0** | 2.0 | 3.0 | 5.0 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cos vs native | 0.951 | 0.988 | **1.000** | 0.956 | 0.833 | 0.421 | 0.144 |

**The donor tolerates ~0.5–2× on its input and decorrelates past 3×.** Its embedding rows
have RMS **0.0196**. A unit-scale norm would feed it 50× native — far off the cliff, and the
model would have produced fluent-looking garbage that looked like a training failure.

Why it isn't scale-invariant despite pre-norm: the residual is `x + attn(norm(x))`. The norm
fixes the *branch* input, not `x` itself, so the ratio of `x` to the branch output changes
with the scale of `x`.

**Fix:** the boundary norm must be a **learnable-gain RMSNorm initialised to the donor's
native scale**, i.e. `y = g ⊙ rmsnorm(x)` with `g` initialised so that `rms(y) ≈ 0.02`. Then
the first steps see native scale and the gain can adapt. **Never unit-scale into the donor.**

### AUDIT-2 — the output side was unspecified, and it is also mismatched

Traced the residual stream through the donor (64 real tokens):

| point | RMS |
| --- | --- |
| embedding | 0.020 |
| after layer 0 | 0.049 |
| after layer 11 | 0.075 |
| after layer 23 | **0.457** |
| after the donor's final norm | **3.70** (norm weight mean **3.31**) |
| after `lm_head` | 2.21, max logit 16.7 |

The stream **grows 23× through the layers**, and the donor's final norm applies a further
**3.3× gain**. The spec's `dechunk → 256-way head` path said nothing about this. Our head
would receive vectors at whatever scale `proj_out` produces, with no reference point.

**Fix:** keep the donor's **final norm** (do not discard it — its 3.3× gain is part of what
the layers learned to produce), apply `proj_out` after it, and give our byte head its own
**learnable-gain norm initialised so the head input matches the donor's native 3.7**. The
`scale_trace` must print `donor_out` and `head_in` alongside the existing points.

### AUDIT-3 — two API facts the decode path must honour, found by reading the code

1. **The donor uses mrope.** `position_ids` is **`[3, B, T]`**, not `[B, T]`; for pure text
   all three rows are identical. The layers *additionally* take `position_ids` of shape
   `[B, T]` for the linear layers' causal convolution. `incremental.py` must produce both.
2. **`DecoderLayer.forward` returns the hidden states directly**, not a tuple. Indexing
   `[0]` on its return silently takes a hidden-dimension slice instead of the tensor — it
   "works" for one layer and produces a 2-D tensor that crashes the next. (This cost an
   hour of the audit and is exactly the kind of silent error the exactness test exists to
   catch.)

### Also confirmed

- The donor **accepts `inputs_embeds` directly** (text model line 34) — we do not need to
  touch the embedding lookup to feed our chunk vectors.
- The **LM head is tied to the embedding** (`_tied_weights_keys`). Discarding the embedding
  therefore discards the head; the spec already replaces both, now for the right reason.
- `Qwen3_5RMSNorm`: eps 1e-6, weight initialised to 1, standard `x·rsqrt(mean x²+eps)·w`.
- The `GatedDeltaNet` layers L2-normalise q and k internally (`use_qk_l2norm_in_kernel`), so
  they are insensitive to the *direction* scale of their input but not to the residual
  magnitude — consistent with AUDIT-1's curve.

### Updated §3 diagram

```
bytes → stage0 → stage1 → RMSNorm(g≈0.02) → proj_in → d=1024
      → donor layers [0..a)           (unique entry)
      → LOOP r=0..3: h_in = RMSNorm(m+inject[r]) → donor period → m += g_r[token]·(out−h_in)
      → donor layers [b..L)           (unique exit)
      → donor.final_norm  (KEEP — 3.3× gain)  → proj_out → d=384
      → RMSNorm(g≈3.7) → dechunk ×2 → byte head
```

Every boundary now has a norm with an **initialised, not unit, gain**, and every one of
those gains appears in `scale_trace`.

---

## 11. Step 1 — exactness test: PASS (2026-11-25)

`experiments/train/retro.py::exactness_test` on `Qwen/Qwen3.5-0.8B`, 64 tokens, fp32:

| check | max abs diff |
| --- | --- |
| rotary embeddings (ours vs stock) | **0.0** |
| every transferred layer, layer by layer | **0.0** |
| final norm + tied head → logits | **0.0** |
| full stack (R=1, zero gates) vs stock with its looped period removed | **0.0** |

Bit-exact. The converter is correct: weights, mrope plumbing, the `[B,T]` conv positions,
the kept final norm, and the tied head all transfer. With `n_loops=1` and zero gates,
`m + 0·(out − h_in) = m`, so the loop is an exact skip — which is the intended identity-at-init
and is what the last row verifies.

### A finding from the run: the linear-attention kernels are falling back

```
`causal_conv1d_fn` is falling back to its reference PyTorch implementation because
`causal_conv1d` is not installed. This is correct but much slower.
`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation because
`flash-linear-attention` is not installed. This is correct but much slower.
```

**Correct, but slow** — and this is the same family of kernels (`causal_conv1d`) that would
not build for Mamba-ssm.

**Resolved: both install and run natively on the GB10.** `flash-linear-attention 0.6.0` is
Triton-based (no CUDA compile), and `causal-conv1d 1.7.0` ships an aarch64 wheel. Both
verified on `sm_121a` in bf16: `chunk_gated_delta_rule` and `causal_conv1d_fn` run. Now
default dependencies in `pyproject.toml`.

| Qwen3.5-0.8B, bs4×1024, bf16 + AdamW | Ktok/s |
| --- | --- |
| reference PyTorch fallback | 1.48 |
| **native Triton kernels** | **3.50 — 2.4× faster** |

Consequences: (1) v4's cost basis is 3.5 Ktok/s, not 1.5. (2) **The E2B measurement in
findings.md §12 (1.1 Ktok/s) was taken with the fallback** and is therefore pessimistic by an
unknown factor — re-measure before quoting a 6-day budget. (3) The Mamba-ssm build problem
that forced windowed-attention as a stand-in for the reference H-Net's outer stages was a
*packaging* problem, not an architectural one: the same kernels exist as Triton and install
cleanly. (The distribution imports as `fla`, not `flash_linear_attention` — note for future
checks.)

---

## 12. Step 2 — byte-first stack built; four defects caught by the smoke test

`experiments/train/retro.py` byte mode: **521M params**, R=4 over four 4-layer periods.
Runs on CUDA; forward, `scale_trace`, gradients all verified.

### What the smoke test caught (each would have cost a training run)

1. **Stage 0 received raw byte ids.** `self.stage0(idx, …)` fed integer ids into the encoder
   as floats; an `emb=` kwarg was accepted and never used. Fixed: the stage receives
   `self.tok_emb(idx)`.
2. **One exit norm at two widths.** `out_norm` was used both inside `_inner` (closes at
   `d_middle` = 384) and at the byte head (top of hierarchy, `d_outer` = 256). Caught as a
   256-vs-384 mismatch that *flipped direction* when I "fixed" it once. Split into
   `out_norm` (384) and `head_norm` (256).
3. **A freshly-initialised head on 3.7-scale inputs starts the run at loss 7.6** — logits
   of RMS 2.1, confidently wrong. The donor's own head is effectively zero at init. Fixed:
   `nn.init.zeros_(head.weight)` → exactly uniform (ln 256 = 5.545).
4. **Zero-init head means step 0 is a dead step for everything upstream.** The loss is
   exactly uniform, so its gradient w.r.t. the head's *input* is zero. Measured: step 0 only
   the head has gradient; from step 1 the routers and gates are live and loss moves
   (5.55 → 5.06). This is the expected, benign consequence of (3), recorded so a "no
   gradient at step 0" reading in a future log is not mistaken for a disconnection.

### Scale trace at init — the boundary norms do what the audit designed

| boundary | RMS | target |
| --- | --- | --- |
| `inner_in` (after `GainNorm`) | **0.020** | donor native 0.0196 |
| `donor_out` (after kept `final_norm`) | **3.66** | donor native 3.70 |
| `inner_out`, `head_in` | **3.70** | donor native |
| gate means (R=4) | all 0.0 | identity at init |

### A note on CPU

The fast `causal_conv1d` kernel asserts `x.is_cuda()`. The first "mixed dtype" error was the
CPU fallback path, not a model bug. **Smoke-test the stack on CUDA**, which is where training
runs anyway. The fp32 exactness test (§11) still runs on CPU because it bypasses the kernels
via the reference path — which is why it passed there.

---

## 13. Measured cost of the two arms — and a change to what the twin is for

At the spec configuration (R=4 over 4 periods, `loop=[8,24)`, 16,384 tokens/step):

| arm | step time | torch peak | host | 2,000 steps |
| --- | --- | --- | --- | --- |
| **byte-first** | **4.7 s** (1.18 s × 4 accum) | 72 GiB | 25 GiB | **2.6 h** |
| **token twin** | **23.6 s** | 72 GiB | **83 GiB** | **13 h** |

> **Correction, 2026-11-27.** The 4.7 s/step row is not the cost the v4-byte run actually
> paid. `runs/v4-byte/log.jsonl` measures 9.21–9.49 KB/s at 16,384 B/step = **1.76 s/step**
> (2,000 steps in 59.7 min, config mtime 00:40:11 → last ckpt 01:39:54). The 4.7 s figure
> is 2.7× stale, it propagated into v5-spec's 9–13 h estimate, and it should not be used
> for budgeting. The twin's 23.6 s is ~19% above its measured 19.9 s/step — closer, but
> also not the run. See [v5-audit.md](v5-audit.md) S4.

Smaller micro-batches fit in memory (bs1×ga16 → 31 GiB host) but do not help: ~22 s/step is
compute, not memory. With only 2 looped periods the twin is still 16 s — the loop is most
of the cost.

**Why the twin is 5× slower than the thing it controls:** the byte arm runs the donor stack
over ~50 compressed chunks per 1024 bytes; the twin runs it over the full 1024 tokens, four
times. This is the H-Net compute argument (findings.md §"4× faster") appearing *inside the
control arm*. The twin is paying full price for a fixed tokenizer; the byte arm is not.

### Also: `loop=[8,24)` leaves no unique exit

0.8B has only 6 periods. `loop_start=8` + 4 periods consumes all 16 remaining layers, so
the spec's "one period each as a unique entry and exit" is not satisfiable at this scale with
R=4 over 4 periods. Options: loop 3 periods (12 layers) and keep periods 5–6 as the exit, or
accept no exit at R=4. **Chosen: loop 3 periods, keep one as the exit** — it matches the
spec's design and costs 25% less.

### The twin's role, restated

The spec said the twin is "a cheap control run in parallel". At 13 h for 2,000 steps it is
not cheap, and at 83 GiB host it cannot run in parallel with anything. So:

- the twin runs **after** the byte arm, not alongside it;
- it runs at **fewer steps** (500) — enough to answer the spec's §5 question ("does the
  chunker cost anything vs a fixed tokenizer?") because that question is about the *gap*
  at matched steps, not the end of a long run;
- the byte arm is the primary run and the one that gets the full 2,000 steps.

This does not weaken the control. The pre-committed rule compares the arms **at matched
steps on recall**, and 500 matched steps is enough to see a chunker that is broken.

---

## 14. FINDING — at init, R=4 is exactly R=1: the loop has an unbroken symmetry

Observed in `runs/v4-byte`: the four per-loop gate means are **identical to 6 decimal
places for the first ~300 steps**, then diverge by 2% by step 525 — driven by fp noise.

| step | gate means (loops 0–3) | spread |
| --- | --- | --- |
| 25 | 0.000112 ×4 | 0.00% |
| 225 | 0.000662 ×4 | 0.00% |
| 325 | 0.000779, 0.000778, 0.000778, 0.000777 | 0.26% |
| 525 | 0.001428, 0.001420, 0.001418, 0.001398 | 2.10% |

### Why — it is structural, not a bug

With `inject[r] = 0` and `gate[r] = 0` at init, every pass computes the **same** `h_in =
loop_norm(m)` and the **same** `out = period(h_in)` (the period weights are shared). So
`(out − h_in)` is identical on every pass, and so is the gradient into `gate[r]`:

```
d L / d gate[r]  =  d L / d m  ·  (out − h_in)      — the same for every r
d L / d inject[r] = (d L / d h_in) · …             — the same for every r
```

Measured directly: at step 1 the gate gradients are `[0.00046926] ×4` exactly. The gates
therefore move in lockstep, `inject` stays zero, and the symmetry is self-perpetuating. It
only breaks through accumulated floating-point non-associativity, which is why the spread
grows from 0% to 2% over 500 steps rather than immediately.

**Consequence: for the first several hundred steps the model pays 4× the looped compute to
run four identical passes.** The "division of labour" GLM-5.4 describes (pass 1 writes
conservatively, pass 2 opens up) cannot emerge from this init, because nothing
distinguishes pass 1 from pass 3.

### The fix — break the symmetry at init, deliberately

`inject[r]` must be **non-zero and distinct per pass** at init, so each pass sees a
different input and receives a different gradient. Options, cheapest first:

1. **Small random `inject[r]`, scaled to the donor's input RMS** (e.g.
   `inject ~ N(0, 0.02²/d)`): each pass gets its own perturbation; gates remain zero-init
   so the stack is still identity-at-init *per pass* in the gate sense, but the passes are
   no longer clones.
2. **A learned per-pass scalar bias on `gate[r]`**, init `r/(R−1) · ε`: pass order is
   encoded from step 0.
3. **Loop-position embedding** added to `h_in`, as in Universal Transformer.

**Chosen for the next run: option 1**, with `inject` scaled to the donor's native 0.02 so
it does not disturb the input-scale contract (AUDIT-1). It is one line, keeps the
identity-at-init property the exactness test relies on for `gate`, and makes the four
passes distinguishable from the first step.

### What this does to the R=4 question

The spec's R=4 instrument was "do gates 3–4 open?". This run cannot answer it: gates 3–4
are **clones** of gate 1 for the first several hundred steps, so "they open" only means
"gate 1 opened, four times". The R=4 question needs the symmetry broken first. **The
current run is still informative** — it tests the chunker, the boundary norms, and recall
at R≈1-effective — but it is not a test of R=4, and must not be reported as one.

---

## 15. Step 4, byte arm — RESULTS (2,000 steps, R=4 over 3 periods, `runs/v4-byte`)

| | |
| --- | --- |
| heldout bpb | **1.789** (2.77 @250 → 2.28 @500 → 2.09 @750 → 2.00 @1000 → 1.94 @1250 → 1.89 @1500 → 1.79 @2000) |
| stage-1 keep, per 400-step window | 0.217, 0.210, 0.193, 0.204, **0.193** — on target throughout |
| stage-0 keep | 0.188–0.205 |
| `donor_out` RMS | **4.41 → 4.44** — flat |
| `inner_in` RMS | 0.019 → 0.022 (steps 250–1250) → **0.011** at 2000 |

### The level-1 router held — the boundary norms did their job

v3's level-1 router drifted to **5%** keep. Here it held **19–22%** across every window,
with no trend. The `GainNorm` at every boundary is the only structural difference, and the
`donor_out` trace is flat. **This is the first run in the project where the second chunking
stage kept its rate under training.**

### The R=4 question, answered: the four loops are one job done four times

Gates after 2,000 steps:

| loop | \|mean\| | dim-correlation with loop 0 |
| --- | --- | --- |
| 0 | 0.002126 | — |
| 1 | 0.002130 | 0.97+ |
| 2 | 0.002130 | 0.97+ |
| 3 | 0.002164 | **0.9741** |

The gates opened — 58% of dimensions above 1e-3, max 0.023 — but **they opened together**.
Across 1,024 dimensions the four gate vectors are 97.4% correlated. The symmetry-breaking
`inject` made the passes *numerically* distinct (§14); it did not make them *functionally*
distinct. And the model then **shrank `inject` from RMS 0.02 to 0.0017** — it actively
suppressed the only thing that told the passes apart.

> **Correction, 2026-11-27.** This is a units error and the direction is reversed. The
> formula gives elementwise RMS 6.25e-4 at d=1024 (per-row L2 0.02). The checkpoints measure
> elementwise **1.445e-3 at step 500** and **1.743e-3 at step 2,000** — it **grew 2.8×**.
> "0.02 → 0.0017" compares the intended per-row 0.02 with the measured elementwise 0.0017.
> The passes were clones because the perturbation was ~0.1% of `m` (1.4e-3 vs
> `after_entry` 1.27–1.96), not because it was learned down. This matters because
> v5-spec's loop-position embedding is motivated by this sentence. See
> [v5-audit.md](v5-audit.md) S1.

**So at this scale, R=4 is not earning its compute.** It is paying 4× the looped layer cost
to apply one gate four times. GLM-5.4's "first pass writes conservatively, second opens up"
did not emerge, and the measurement says why: nothing in the architecture *forces* the
passes to differ, and the optimizer's easiest direction is to make them the same.

**Per the pre-committed rule (§6): the next run drops to R=2.** That is not a tuning
preference; it is the rule firing on the instrument.

### A mild version of the old collapse, and a difference that matters

`inner_in` was stable at 0.019–0.022 for 1,250 steps, then the model pulled `in_norm.gain`
from 0.02 to 0.011 over the last 750 — **halving the signal into the donor**. This is the
same *direction* as the v2/v3 collapse (findings.md §9) but **2× instead of 40×**, and it
happened late and slowly rather than from step 0. The norm did not prevent it — a learnable
gain can be learned down — but it bounded it, and `scale_trace` made it visible while it
happened.

### What the run did and did not establish

**Established:** the byte-first retrofit trains; both routers hold their rate; the donor
stack is not destabilised (`donor_out` flat); heldout bpb falls smoothly to 1.79; the
boundary norms keep the hierarchy's scales in contract for 1,250 of 2,000 steps.

**Not established:** anything about R=4 (answered negatively above); anything vs the token
twin (not yet run — §13); anything on long-range recall (next). bpb of 1.79 is *not*
comparable to the v2/v3 1.37 — different tokenizer, different eval unit, 2,000 steps not
46,000.

### Order from here

1. **Token twin, 500 steps** (§13) — the control the spec requires before any claim.
2. **Long-range recall on both** (`recall_eval.py`, adapted to the new head).
3. **R=2 run** with the pre-committed rule's verdict already in hand.

### Recall on the byte arm: the instrument works, the model is under-trained

`recall_retro.py` (full-forward; the incremental decoder is not built yet):

| distance | seen | control | margin |
| --- | --- | --- | --- |
| 50 B | 2.400 | 2.443 | **+0.043** |
| 200 B | 2.427 | 2.443 | +0.015 |
| 500 B | 2.375 | 2.374 | −0.000 |
| 2000 B | 2.459 | 2.458 | −0.001 |

For reference, the v3 75M model gave **+2.3 at d=50** on the same instrument. This model
gives +0.04. **Isolating why:**

| probe | result |
| --- | --- |
| bare repetition `Vaelthorn ×4`, 1st → 4th occurrence | 3.99 → **2.90** nats — in-context learning is present but weak |
| explicit "Remember this name" cue | helps by **0.08** nats |
| **loop active vs loop forced to identity** | **1.553 vs 1.553 nats/byte — contributes exactly 0.000** |

Two conclusions:

1. **Recall is near zero because the model is under-trained, not because the instrument is
   broken.** The v2/v3 models needed 46,000 steps to show entity behaviour; this one has had
   2,000 — 4%. The weak context effect (1.1 nats on repetition) is what 2,000 steps buys.
2. **The loop contributes nothing to the loss — confirmed from a second angle.** §15 found
   the four gates 97% correlated; here, zeroing them changes bpb by 0.000. R=4 is not merely
   redundant across passes; at this training budget the looped block as a whole is not yet
   doing measurable work. **Either the loop needs far more steps to matter, or it is the
   wrong instrument at this scale** — and 2,000 steps cannot distinguish those.

**Honest status:** the byte arm has demonstrated the *plumbing* (routers hold, scales in
contract, donor stable, loss falls) and has demonstrated that **R=4 is not earning its
compute at this budget**. It has not demonstrated recall, and at 2,000 steps it could not
have. The next byte run should be **R=2 and ≥10,000 steps**, which is **~4.9 h at the
measured 1.76 s/step** (R=2 ≈ 3 h) — corrected 2026-11-27; the "13 h at 4.7 s/step" this
line carried was based on the stale figure in §13.

---

## 16. Incremental decoding with per-pass state — built, exact, and a correction

`experiments/train/retro_incremental.py`. The fix is structural: the donor's `DynamicCache`
is created per forward and passed in, never stored on a layer, so the decoder keeps **R
separate caches** and hands each pass its own. Donor weights untouched.

| check | result |
| --- | --- |
| random init, R=2, 120 bytes | **0.000e+00**, 100% argmax |
| trained R=4 checkpoint, 200 bytes | **6.2e-06**, 100% argmax |
| trained R=4, 512 bytes, loop invoked **22×** | **7.6e-06**, 100% argmax |

### The trained model's compression, measured on real text (512 bytes)

| | |
| --- | --- |
| stage-0 chunks | 78 → **6.6 bytes per stage-0 chunk** |
| stage-1 chunks | 22 → **23.3 bytes per stage-1 chunk** |
| stage-1 keep | **0.282** |
| loop invocations | 22 (once per stage-1 chunk) |

The donor stack runs over a stream ~22× shorter than the byte stream. That is the H-Net
compute property, measured on the v4 model.

### CORRECTION: the state collision is latent, not live

I predicted (§8) that a shared cache would produce "wrong tokens after the first byte".
Tested it: **one cache shared across all 22 loop invocations gives 3.4e-05, 100% argmax** —
indistinguishable from per-pass caches. The prediction was wrong, and the reason is the §15
finding: gates are **0.002**, so each pass contributes ~0.2% of the residual, and state
bleeding between passes moves the output by less than fp32 epsilon.

So per-pass state is a **correctness requirement that is currently latent**. It would become
a live bug the moment the gates opened — which is exactly what a successful R>1 run would
do. Keep it; do not "simplify" it away because the test passes without it. (The test
passing without it is itself evidence that the loop is not yet doing work.)

### Why the first demonstration showed nothing

An earlier "shared cache" demo over 160 bytes at init showed no error because the loop
ran **once** — only one stage-1 chunk was produced. A collision needs ≥2 invocations. The
demonstration has to be long enough to exercise the loop repeatedly, which is why the
512-byte run (22 invocations) is the one that counts.

---

## 17. Name splitting across v2 / v3 / v4 — paired design, 15 docs, 8 KB each

| model | words split | **names split** | names ÷ words | steps |
| --- | --- | --- | --- | --- |
| **v2** (`w=1`) | 22.0% | **1.1%** | 0.05× | 46,000 |
| **v3** (`w=p`) | 81.3% | **49.5%** | 0.61× | 46,000 |
| **v4** (`w=p` + boundary norms) | 70.3% | **100.0%** | **1.42×** | 2,000 |

The user's recollection was right: v2 left invented names as one token. What changed is one
line — the dechunk weight `w = p + (1−p).detach()` (≡ 1.0) became `w = p` (§"What we do to
the chunker", training-harness). The forward/backward inconsistency was a real bug and the
fix was correct, but it gave the router a **second lever**: with `w = p`, lowering `p` mutes
a chunk, so the router can influence the loss *without* changing which positions it selects.
That is the pressure that had been making it find name boundaries.

**v4 is the worst of the three for names, and the preference has inverted.** In v3 names
were still split less than words (0.61×); in v4 they are split **more** (1.42×). The
boundary norms fixed the *rate* drift (keep 0.19–0.22 all run) but did not restore the
selection pressure. Fixing the rate and fixing the entity behaviour are different problems.

### Caveats, stated

- v4 has trained **4%** of v2/v3's steps. Some of the 100% is under-training.
- v4's chunker feeds a different inner net (the Qwen donor), so this is not a clean
  isolation of the chunker alone.
- 15 documents, 8 KB each (the windowed attention mask is T×T, so full 316 KB documents
  OOM — the first version of this test crashed three times on exactly that before the
  cause was found).

### What this suggests — and a retraction of my own retraction

The v2 behaviour was produced by the router being forced to act **only through selection**.
The principled version: keep `w = p` in the forward pass but **detach it from the task
gradient**, so forward and backward agree (the bug stays fixed) *and* the router is shaped
only by selection pressure plus the rate loss.

> **Correction, 2026-11-27 — the premise of the paragraph above is wrong.** v2's weight was
> `p + (1-p).detach()`: forward **1.0**, backward **dp**. So v2 *did* receive task gradient
> through the dechunk weight (inconsistently with its forward); it was not "selection only".
> And there is no task gradient through the selection `b` — `b` is used only as bool/long
> indices, and the straight-through `b = b_hard + (p-p.detach())` is consumed only by the
> aux losses. Detaching `w` therefore removes **all** task gradient to the router (measured:
> `w=p` → router grads 0.0041/0.00038/0.00033; `w=p.detach()` → None), leaving it shaped by
> the rate/load-balance losses alone. That is a third regime, neither v2's nor v4's; v5-spec
> was built on this error. See [v5-audit.md](v5-audit.md) S2 and §6A (the 2×2 that tests the
> forward-weight and gradient-path effects separately).

I proposed exactly this once, then **retracted it** on the grounds that it "assumed v2's
rate was the target". That retraction was itself wrong: the target was never v2's *rate*,
it was v2's *entity behaviour*, and this measurement is the evidence for pursuing it. The
proposal stands restored, with a measurable target: **names split < words split**.

### A process note

This test ran three times before it produced a number, and two of those failures were mine:
I ran it concurrently with a 53 GiB training job on a box where GPU memory is host memory
(AGENTS.md now forbids this), and I fed it untruncated 316 KB documents. "One thing at a
time" was the correct instruction.

---

## 18. Step 3–4 — the control comparison, and the v4 VERDICT

The token twin completed 500 steps (4 checkpoints, heldout bpb 5.34). Both arms measured on
`recall_retro.py`, converted to a like-for-like unit (4.01 bytes/token measured on this
corpus for the donor's tokenizer).

### Recall margin, nats per byte — control minus seen

| distance | byte arm (2,000 steps) | **token twin (500 steps)** |
| --- | --- | --- |
| 500 | **+0.001** | **+2.13** |
| 1000 | −0.001 | +2.27 |
| 2000 | −0.001 | +2.08 |

**The twin remembers at every distance with no decay. The byte-first model does not
remember at all.** The twin achieved this in a *quarter* of the byte arm's steps.

### Gate structure — R=4 is the same job in both arms

| | byte arm | token twin |
| --- | --- | --- |
| gate \|mean\| | 0.002 | **0.024 — 10× larger** |
| corr(loop 0, loop 1) | 0.974 | **0.994** |
| corr(loop 0, loop 3) | 0.974 | 0.956 |

The twin's gates opened 10× wider than the byte arm's — and stayed just as correlated. So the
loop cloning is **not** a byte-arm artefact and **not** under-training: even with the gates
fully open, R=4 passes do the same job. R=4 is settled for both arms.

### VERDICT, by the pre-committed rule (§6)

The rule: byte-first succeeds only if it (a) matches the twin on recall, (b) does not regress
bpb by > 0.02, and (c) shows no scale collapse.

- **(a) FAILS decisively.** Margin +0.001 vs +2.13 at d=500. This is not a near miss.
- (b) holds (the twin's bpb is far higher at 5.34, but the units differ — token bpb vs byte
  bpb — so this clause is not meaningfully evaluable; recorded, not claimed).
- **(c) holds** — `inner_in` drifted 0.019 → 0.011, a 2× late drift, no collapse.

**v4 byte-first is a negative result.** The chunker destroys the information the donor needs
to recall a name even 500 bytes later, while the same donor with its own tokenizer recalls it
effortlessly. The failure is in the chunker, not the loop and not the donor — the twin
isolates that cleanly, which is exactly what it was for.

### What this does and does not mean

**Does mean:** at 2,000 steps, a byte-first chunker feeding a 0.8B donor does not produce a
model that can use context at distance. The fixed tokenizer does. The chunker is the problem.

**Does not mean:** that byte-first cannot work. The byte arm is at 2,000 steps vs the twin's
500 — but the twin's result at 500 is already complete, so "more steps" is not an automatic
answer; the byte arm would need to *catch up* to a bar the twin cleared early. v5's
detached-gradient change and 10,000 steps are the right next test, and they are now motivated
by a control, not a hunch.

### A measurement note

The token scorer needed two fixes: the tokenizer takes `str` not `bytes`, and an invented
name tokenises differently in context than alone (the preceding space merges into the first
token), so standalone-id matching never found it. Locating the fact in bytes and mapping
through the tokenizer's offset mapping is the correct method. The first two attempts reported
"fact not found" — which would have read as "the twin also fails" and been exactly wrong.
