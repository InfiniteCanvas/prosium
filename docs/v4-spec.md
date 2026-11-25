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
