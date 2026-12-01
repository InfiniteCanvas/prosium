# prosium — findings

Small prose-specialised LM for roleplay (SillyTavern). One GB10 box (ASUS Ascent GX10).

This file records verified facts, with sources. `design.md` holds the arguments built on them.

---

## 1. Hardware (official)

Source: NVIDIA DGX Spark User Guide, Hardware Overview.
<https://docs.nvidia.com/dgx/dgx-spark/hardware.html>

| Spec | Value |
| --- | --- |
| GPU | Blackwell, 5th-gen Tensor Cores, 6,144 CUDA cores |
| CPU | 20-core Arm (10 × Cortex-X925 + 10 × Cortex-A725) |
| Memory | 128 GB LPDDR5X unified, 256-bit, **273 GB/s** |
| Memory channels | 16 ch, LPDDR5X 8533 |
| Compute | ~1,000 TOPS inference; ~1 PFLOP FP4 (with sparsity) |
| TDP | 140 W (GB10); 240 W supply |

Corollary: at batch 1 the device is **weight-fetch bound**, not compute bound.
Compute headroom is ~3 orders of magnitude larger than bandwidth needs for small models.

### Measured on our unit

- **Identity: ASUS Ascent GX10, not NVIDIA DGX Spark Founders Edition.** Read from
  `/opt/nvidia/dgx-oobe-customizations/customize.json` (`company: "ASUS"`,
  `deviceType: "Ascent GX10"`) via the NVIDIA `dgx-spark-skills` identification helper.
  It is a partner GB10 system; treat "DGX Spark" in these docs as shorthand for
  "GB10-class box", not as the NVIDIA SKU. This matters because partner OEMs publish
  **firmware independently of NVIDIA**, so DGX-Dashboard-based update instructions and
  Founders-Edition firmware guidance do not transfer. Use ASUS guidance for firmware.
- **Memory is 130,593,828,864 B = 121.6 GiB, not 128 GiB as usable memory.** The official
  figure (128 GB) is decimal: 128e9 B = 119.2 GiB allocated to the system, and the
  observed 130.6e9 B / 121.6 GiB is consistent with that pool minus firmware carve-out.
  The two numbers are not in conflict — but `free -g` reporting "121" is correct and
  must not be read as a fault or as missing RAM. Two consequences for planning:
  model+optimiser+activations must fit under **~113 GiB available**, and
  `torch.cuda.mem_get_info()` on the unified pool will report *less* than 128, not 128.
- 20 logical cores, aarch64 — matches the documented 10 × Cortex-X925 + 10 × Cortex-A725.
- CPU-side streaming bandwidth: ~35 GB/s read, ~52 GB/s (2r+1w), ~41 GB/s copy.
  This is the CPU's view and understates the GPU path; use 273 GB/s for planning.
- ~~Host CUDA userspace is currently broken: `cuInit` returns **error 304**.~~
  **Resolved as of 2026-11-25 — host CUDA works.** Verified with the project's pinned
  env (`uv sync`, `torch 2.15.0+cu132`): `cuda_available=True`, device capability
  **`(12, 1)`**, and a bf16 matmul runs on `NVIDIA GB10` directly on the host, no
  container. The earlier fault was `cuInit` → error 304 with
  `nvCheckOkFailedNoLog ... NV_ERR_NO_MEMORY` in the kernel log; it is no longer
  reproducible. **Training runs on the host.** Keep the docker `--gpus all` path as a
  fallback, not as the default.

  Caveat worth stating: we do not know *why* it started working, so we cannot promise it
  stays fixed. If `cuInit` fails again, first try `uv run python -c "import torch;
  print(torch.cuda.is_available())"` before reaching for docker.

### Software stack (correct pins)

PyPI's default aarch64 wheel is the cu130 build. The only build carrying a native
**sm_121a** cubin is `torch 2.15.0+cu132`, available only on download.pytorch.org.
Without `--index-strategy unsafe-best-match` uv silently picks PyPI's cu130 build and
the whole box gets slower with no error.

    UV_INDEX_STRATEGY=unsafe-best-match
    UV_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu132 https://download.pytorch.org/whl/cpu"

Verified: `torch 2.15.0+cu132`, `triton 3.9.0` for cp312/aarch64.

**Cross-check against NVIDIA's current guidance (2026-11-24):** the `dgx-spark-skills`
collection states CUDA Toolkit **13.0 is the current minimum supported version**, and
that GB10 targets compute capability **12.1** (`121-real` for CMake). The `+cu132`
wheel satisfies that floor. It also warns that for NGC containers you must verify the
exact arm64 tag against the DGX Spark support matrix rather than inferring compatibility
from the CUDA version alone — relevant if any sweep runs containerised.

`torch.float4_e2m1fn_x2` and `torch._scaled_mm` are present (verified in `+cu132`).

---

## 2. Decode budget

`tok/s ≈ 273e9 × efficiency / (params × bytes_per_param)`. Table uses 60% efficiency.

| Params | FP16 | FP8 | NVFP4 | NVFP4+CSF |
| --- | --- | --- | --- | --- |
| 100M | 0.20 GB, 819 | 0.10 GB, 1638 | 0.056 GB, 2912 | 0.053 GB, 3066 |
| 200M | 0.40 GB, 410 | 0.20 GB, 819 | 0.113 GB, 1456 | 0.107 GB, 1533 |
| 400M | 0.80 GB, 205 | 0.40 GB, 410 | 0.225 GB, 728 | 0.214 GB, 767 |
| 1B | 2.00 GB, 82 | 1.00 GB, 164 | 0.563 GB, 291 | 0.534 GB, 307 |

Latency is **not** a constraint for this project. The binding resource is weight bytes.

---

## 3. NVFP4 — corrected understanding

NVFP4 is a two-level scale scheme: `x = x_e2m1 × s_block × s_global`.
- **E2M1** weights: 4 bits, magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}
- **E4M3** block scale: 8 bits, shared by **16** consecutive weights
- **FP32** global scale: one per tensor, `amax / (448 × 6)` = `amax / 2688`

Plain NVFP4 therefore costs **0.5625 bytes/param**, not 0.5 — half a byte per weight and
half a byte per weight of scale. Scale overhead is 11.1% of stored bytes.

**CSF (Compressed Scale Format)** re-encodes the block-scale matrix *losslessly*:
one base byte per row (≤240), a 4-bit delta per scale packed two-per-byte, plus a sparse
exception list of uint32 (24-bit position + 8-bit replacement) for the ~1% that do not fit.
Weights and the global scale are untouched and byte-identical.

Measured on one real tensor (`layers.0.mlp.experts.0.gate_proj`, 640×2560 = 1,638,400 values):

| Component | Bytes |
| --- | --- |
| weights (nibble-packed) | 819,200 |
| plain NVFP4 scales (640×160) | 102,400 |
| CSF bases + deltas | 51,840 |
| CSF exceptions (1,045 × 4 B) | 4,180 |
| **bytes/param, plain → CSF** | **0.5625 → 0.5342** |

So CSF is a **5.0%** size win, not 2×. The 4× win is FP4 itself vs FP16.

Caveats for our case:
- CSF in shipping checkpoints is applied to **routed MoE experts only**. A dense <1B model
  has no experts, so the CSF path may not apply at all. Verify before counting on it.
- The compressed-scales-resident path is B12X + NVFP4 *activations*, TP-only, no expert
  parallelism, and weight reload raises `NotImplementedError` (CUDA graphs capture the
  first load's storage). Escape hatch: `{"b12x_moe_uncompressed_scales": true}`.
- 4-bit hurts small models more than large ones. FP8 is the safer default for the <1B
  architecture study; NVFP4/QAD is a later track.

---

## 4. Dynamic chunking / H-Nets

Paper: Hwang, Wang, Gu, *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*,
arXiv:2507.07955. Blog: Cartesia, *From Tokens to Bytes I / II* (Oct 2026).

Architecture: `Encoder → Chunk → MainNetwork → Dechunk → Decoder`, with a residual
`Linear(encoder_out)` added at dechunk. The main network may itself be an H-Net (recursion).

Dynamic chunking, eqs. (4)–(9):
- Router: `q_t = W_q x_t`, `k_t = W_k x_t`,
  `p_t = ½(1 − cos(q_t, k_{t−1})) ∈ [0,1]`, `b_t = 1[p_t ≥ 0.5]`, `p_1 = 1`.
- Downsample: keep positions where `b_t = 1`.
- Smoothing (EMA): `z̄_t = P_t ẑ_t + (1 − P_t) z̄_{t−1}`.
- Upsample: `c_t = p_t` if `b_t` else `1 − p_t`; `STE(c) = c + stopgrad(1 − c)`;
  `z̃_t = z̄_{cumsum(b)_t}`; `out_t = STE(c_t) · z̃_t`.
- Ratio loss (eq. 10): `L = N/(N−1) · ((N−1)FG + (1−F)(1−G))`, `F = mean(b)`, `G = mean(p)`.

Reported results (must be read with the scale caveats below):
- 1.28× compute on val bpb vs BPE; 1.61× loss-to-loss; ~2.06× compute→OLMES.
- Byte H-Net matches the byte-level *ceiling* on downstream transfer while keeping
  BPE-like compute efficiency — the "best of both worlds" claim.
- End-to-end matters, not just dynamic: H-Net proxy boundaries beat entropy-heuristic
  boundaries (0.7504 vs 0.7623 bpb @1e19.5); end-to-end beats frozen H-Net boundaries
  (0.7488 vs 0.7504), and that comparison is *generous* to the proxy (proxy FLOPs uncounted).
- 2-stage overtakes a strong tokenized Transformer after ~30B bytes.
- 2-stage matched SmolLM3's final average after ~1T tokens vs ~11T.

### Critical caveats

- **1-stage H-Net collapses to whitespace boundaries** (§3.1, Fig. 4a) — it rediscovers
  *words*, i.e. roughly what BPE already does. Only the 2-stage model found multi-word
  groups ("the backbone", "such as", "(ii)"). Any phrase/entity-level claim needs 2 stages.
- The router is a **local adjacent-difference detector**. It has no notion of entity
  identity or persistence. "Semantic chunking" is a fair description of its *output*;
  it is not entity-aware by construction.
- All multipliers are fit on the **compute-optimal frontier at 1e18–1e21 FLOPs** on a
  diverse data mix. We will train ~4 orders of magnitude below that on a narrow corpus.
  Scaling multipliers do not transfer across regimes; they usually compress at small scale.
- The paper's outer networks are **Mamba-2**. Transformers in the encoder did not help on
  text. `mamba-ssm` / `causal-conv1d` on aarch64 + CUDA 13 + sm_121a is a build risk.
- Cartesia's own Data Controls note: BPE and H-Nets compress subdomains in *opposite*
  directions, so it is impossible to both data- and compute-match. Comparisons are subtle.

### In-context tokenization (most relevant to our use case)

Qualitative, from the blog: an H-Net encountering an unfamiliar word splits it into several
chunks, and **as it re-encounters the same word it progressively groups it into fewer
chunks**. This is exactly the SillyTavern case (invented names). It is a qualitative
sideline in a scaling paper, illustrated on made-up words in a figure. Unmeasured:
- does it hold for invented *proper nouns*?
- at small scale?
- against a tokenized baseline?
- with what consolidation rate / time-to-stable?

---

## 5. Looped layers

`TODO` — Geiping et al. 2502.05171 (recurrent depth) and Universal Transformers still need
a careful read; the earlier research pass was cut short. What is established locally:

- At batch 1 looping is **bytes-neutral**: dense `D` params read once = `L` unique params
  read `R` times when `D = L·R`. So loops do not save decode bandwidth; they buy **depth at
  equal weight bytes**, i.e. more serial reasoning steps at constant decode cost.
- Most published looped-layer wins are at fixed **parameters**, not fixed FLOPs. Any
  comparison must be FLOP-matched or it will reproduce a paper headline and prove nothing.
- Looping adds serial kernel launches; irrelevant here since latency is not a constraint.

---

## 6. Prose quality — the open problem

This is the project's actual objective and the least supported by the literature.
Everything in §4 is measured in bpb, which is **indifferent to whether prose is interesting**.
A model can improve bpb by becoming maximally safe and predictable — precisely the
failure mode we want to avoid.

The literature read is incomplete: FGEW, WriterBench/LitBench, EQ-Bench Creative Writing,
and judge-free richness measures need a proper pass before we commit to an eval.

Candidate judge-free measures (all need validation before trust):
- held-out bpb on a *matched* literary vs non-literary corpus (relative, not absolute)
- distinct-n / type-token ratio — catches lexical collapse, trivially gamed by temperature
- rep-n / self-BLEU — catches mode collapse
- word-level entropy rate — interesting as a richness proxy, unvalidated

**Open design question:** name a metric that penalises blandness specifically. bpb will not.

---

## 7. Data — the binding constraint

Public-domain literary prose is *small* relative to parameter count.

| Corpus | Text | ~Tokens (BPE ≈4.5 B/tok) |
| --- | --- | --- |
| Project Gutenberg (~70k books) | ~15 GB | ~3.3B |
| + Standard Ebooks and misc | ~25 GB | ~5.6B |
| + web-novel / fanfic dumps | ~100 GB | ~22B |

Tokens-per-param against a Chinchilla-like ≥20× target:

| Corpus | 200M | 400M | 700M | 1B |
| --- | --- | --- | --- | --- |
| ~15 GB | 16.7× | 8.3× | 4.8× | 3.3× |
| ~25 GB | 27.8× | 13.9× | 7.9× | 5.6× |

Read: at literary-only data volume, **anything above ~200–300M params is badly undertrained**.
A 1B model on 3–5B tokens has ~3–6 tokens/param — it would memorise rather than generalise.
This is the strongest argument for the architecture study being small, and the strongest
argument *against* "literature only, nothing else".

Corpus licence/quality caveat: Gutenberg is public-domain but noisy (metadata headers,
OCR errors, archaic and translated text, heavy US-centrism). Web-novel and fanfic sources
match the *roleplay register* far better but have unclear licensing.

---

## 8. Environment

- Project at `~/repos/prosium`, git-initialised.
- Scratch venv/caches from the exploration pass were removed; nothing was installed system-wide.
- `uv` 0.11.3 at `~/.local/bin/uv`. Host python is PEP-668 externally managed; use venvs.
### Thermal / power throttling (recurring, 2026-11-25)

This box has been observed running at **~80% of max SM clock** (idle 2398 MHz vs 3003 MHz
max), with a **power cycle clearing it**. The user reports this has happened before.
Treat a sudden ~20% throughput drop as environmental, not as a regression in our code.

Check before concluding anything about performance:

    nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active --format=csv

`nvidia-smi` works directly on the host (see the cuInit note above). Note that on this
board the throttle-reason field reported `0x0` (no reasons) even when clocks were capped,
so the important number is **`clocks.sm` vs `clocks.max.sm`**, not the throttle flags.

Measured throughput for reference, so a slowdown is detectable:

| Workload | Throughput |
| --- | --- |
| bf16 8192³ matmul (raw GPU ceiling) | ~96 TFLOP/s |
| 94M looped model, eager, depth 24 | ~7.6 TFLOP/s, 606 ms/step |
| same, `torch.compile` | ~12.1 TFLOP/s, 381 ms/step (1.6×) |
| same, dense depth 24 (no loop reuse), eager | 714 ms/step, 19.3 TFLOP/s |

The large gap between 96 and 12 TFLOP/s is **per-op dispatch overhead**, not arithmetic:
eager training issues many small matmuls. `torch.compile` recovers part of it. If you
measure well below these numbers and `clocks.sm < clocks.max.sm`, power-cycle.

---

## 4b. Cartesia posts I/II (Oct 2026) — corrections and additions

Read 2026-11-25. Sources:
<https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1> and
<https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2>.

Several things in §4 above are now out of date or were never right. The most important
one invalidates an experiment we actually ran and reported.

### RETRACTED (again): the router is NOT lookahead, and we did not build the "wrong" model

I claimed our causal `cos(qₜ, kₜ₋₁)` router was the criticised LH-Net and that the official
H-Net differs. Reading the released code (`goombalab/hnet`, `hnet/modules/dc.py`) shows
that is **false**:

- Training: `cos_sim = cos(q(h[:, :-1]), k(h[:, 1:]))` — an *alignment shift*, not lookahead.
- Inference: `step()` compares `q(last_hidden_state) · k(hidden_states)` — i.e. boundary at
  position i is decided from `cos(h_{i-1}, h_i)`, **strictly causal**, only past context.

So the published router is exactly the causal adjacent-difference detector we implemented.
Our boundary rule was right. What was actually wrong was peripheral to the router:
the loss formula, the normalisation we bolted on, and the detach.

Separately, our earlier §4 claim that "1-stage H-Net collapses to whitespace boundaries"
does still describe the 2025 *paper* result; the posts say the current in-house version
improves on it. That part stands.

### CORRECTION: "1-stage H-Net collapses to whitespace boundaries" is about the OLD model

§4 records, from the 2025 paper, that 1-stage H-Net rediscovers words. These posts
introduce a **substantially improved in-house H-Net**, and explicitly contrast it with the
old one, which they now call **LH-Net** ("lazy"/"lookahead"):

- LH-Net decides a boundary only after seeing the start of the next chunk (lookahead).
  This hurts next-byte prediction and multi-stage hierarchy.
- The current H-Net does not do this, and its boundaries are **"context-based, not
  pattern-based"**. Their stage-0 chunks align with stems (`track|ers`, `wonder|ed`,
  `near|by`) where LH-Net produced `r|hino`, `mas|s`, `e|thical`.

We built a 1-stage H-Net with a pure causal `k_{t-1}` comparison — that is the **LH-Net**
style, i.e. the model the paper criticises. Our negative consolidation result therefore
says nothing about the current architecture. **This is a real correction to §4, not a
nicety.**

### MISSED: the compression ratio is set by a "strong auxiliary loss"

§4 records the ratio loss (eq. 10) and we implemented exactly that. The posts are clearer:
the chunking loss is an **auxiliary loss** whose job is to hit a **target compression
ratio**, and in their controlled sweep it is *strong* — the H-Net compression ratio is
**matched to BPE's 4.57 bytes/chunk** via that loss.

We used `ratio_loss_weight=0.001` and a separate anchor at 1.0, after measuring that
Eq. (10) alone drags the rate to zero. Their framing suggests our weights are the problem,
not the loss: Eq. (10) is meant to be the constraint, weighted strongly enough to hold
~4.5 bytes/chunk, and the *anchor* is what we added because our implementation of (10) has
no minimum at the target. Worth reconciling against the actual released code before
trusting our formula.

### MISSED: target compression is ~4.5 bytes/chunk for language

We set `chunk_ratio=0.25` (4 bytes/chunk) for the first run and 0.5 for the second, as a
resolution hack. The reference point is **BPE-matched, 4.57 bytes/token** for their mix,
and ~8 bytes/unit for the big 2-stage run (which trained to ~7.x). So ~0.22 keep rate is
the natural target for prose, and our 0.5 run was not a realistic operating point.

### MISSED: the 2-stage architecture is concrete, and it is not Mamba-only

Their large 2-stage H-Net:

- outer (byte) stage: **4 Mamba-2 layers in the encoder, 4 in the decoder**
- next stage: a **sliding-window attention block + 4 more Mamba-2 layers on each side**
- main network: 40-layer Transformer, global attention in every layer
- compression targets: **4× then 2×** through the two outer encoder stages

That sliding-window attention block is the bit we did not know about, and it is the
likely reason multi-word groups are found: local attention + SSM gives phrase-level
context that a pure causal router cannot see.

### MISSED: exact optimisation recipe for the large run

- AdamW (0.9, 0.95), weight decay 0.1, grad clip 1.0
- **peak LR 2e-4**
- WSD schedule, **warmup of 5B token-equivalents**, cooldown over the last 15%
- hyperparameters transferred from the baseline **without extra tuning**

Our peak LR was 1e-3 — 5× theirs — and warmup was 2% of steps. Worth trying their value.

### IMPORTANT: loss-to-loss, not loss-to-compute, is the metric that matters

Part II's central claim: at **equal validation bpb**, byte-level and H-Net models have far
better **OLMES bpb** than BPE (1.61× for H-Net vs BPE), and BPE-without-pretokenization is
worse still. The conclusion they draw is that compute-to-loss laws alone can mislead:
**tokenization quality shows up in how well pretraining transfers, not in validation loss.**

This changes what we should measure. Our entire harness tracks bpb; the argument in these
posts is that bpb is the *wrong* axis for judging the encoding. For prose the analogue of
OLMES would be held-out downstream-style measures — plausibly our consolidation metric is
closer to that spirit than bpb is.

### MISSED: end-to-end beats frozen boundaries, decisively and cheaply measured

Table 2 of Part II is the experiment we should copy. Same architecture, same compression
ratio, three boundary sources at three FLOP budgets:

| FLOPs | entropy proxy | H-Net proxy (frozen) | end-to-end |
| --- | --- | --- | --- |
| 1e19 | 0.8160 | 0.8139 | **0.8001** |
| 1e19.5 | 0.7623 | 0.7504 | **0.7488** |
| 1e20 | 0.7138 | 0.7057 | **0.7027** |

End-to-end wins at every budget, and the proxy comparisons are *generous* to the proxies
(proxy training and inference FLOPs are not counted). This confirms the user's correction:
the router must train jointly. Our detached-router runs are the "frozen H-Net proxy" row,
which is the worst non-heuristic option.

### MISSED: pretokenization matters more than the tokenizer choice

Part II quantifies a hidden prior. The regex pretokenizers in GPT-2/cl100k/o200k split text
into words *before* BPE sees it. Removing it (BPE-NP) makes compression better (6.03 vs
4.57 bytes/token) but **compute-to-loss worse by 1.48× and loss-to-loss worse by 1.26×**.
Net: pretokenization is worth ~1.9× when translating compute into downstream performance.

Relevance: our byte-level model has no such prior, which is exactly the "bitter lesson"
position they advocate. Good for us — but it means we should expect to pay compute that BPE
does not, and their headline is that H-Net is the only no-prior method that still beats BPE.

### MISSED: in-context tokenization is described qualitatively, and our test is the right idea

Part I, Figure 11: a new concept is split into several chunks, and *"as it encounters the
same word multiple times, it progressively learns to group the word into fewer chunks."*
They also describe two other behaviours we never tested:

- **Repeated formats** — repeated phrases get *very large* chunks to conserve compute.
- **Recurring motifs** — repeated letter/digit blocks (`LURD`, `2526`) get grouped.

So consolidation is not just about names; repeated *structure* compresses more, which
would be easier to measure (longer spans, more signal) than a 9-byte invented name at low
keep rates.

### MISSED: their qualitative claim is unquantified — our metric is still novel

Consolidation in the posts is a figure caption, no numbers, no rate, no comparison to a
tokenized baseline. So the Q3 experiment remains genuinely open even in their own
write-up. Our instinct to measure it is right; the execution needs to follow their
(improved, non-LH) architecture.

### What to change in our plan, concretely

1. **Do not treat the negative consolidation result as informative.** It tested the LH-Net
   boundary. Rebuild the router without lookahead and re-test.
2. **Train the router end-to-end.** Remove the detach; this is now supported by Table 2,
   not just by intuition.
3. **Target ~4.5 bytes/chunk** (keep ≈ 0.22) with a strong auxiliary ratio loss, rather
   than tuning chunk_ratio for metric convenience.
4. **Add the sliding-window attention block in the middle stage** when we go 2-stage.
5. **Use peak LR 2e-4** and a much longer warmup; our 1e-3 was 5× higher with a 2% warmup.
6. **Report loss-to-loss, not just loss-to-compute.** Pick a downstream-style held-out
   measure for prose and plot (validation bpb → that measure).
7. **Test consolidation on repeated structure too**, not only invented proper nouns.

---

## 5b. GLM-5.4 Loop Transformer (Zhipu, 2026-11-23) — what it means for us

Source: <https://z.ai/blog/glm-5.4>. Read 2026-11-25.

Their first flagship on a looped architecture: 28 layers of a 750B base model executed
twice. Directly relevant because looping is the other half of our architecture.

### CONTRADICTION with our plan: from-scratch looping loses

> "while weight sharing improves parameter efficiency, **looped models trained from scratch
> still lag behind unshared models under the same pre-training compute budget**. Instead of
> pre-training from scratch, we adapted an already pre-trained base model into a Loop
> Transformer through continued training."

`docs/design.md` argues for looping on the grounds that it buys depth "at equal weight
bytes", which is free because we are bandwidth-bound. That argument is still valid *for
decode*. But it does **not** support the claim that a looped model trained from scratch is
the better way to spend pretraining compute — and Zhipu, who shipped this, say it is not.

**Consequence for us:** our design justification should say plainly that we are choosing
loop-from-scratch for the *deployment* constraint (273 GB/s, small model, must keep depth),
accepting a likely pretraining-compute penalty. Not that from-scratch looping is compute-
efficient. It is an explicit trade, not a free win.

Their retrofit path (pretrain dense, then convert middle layers to loops via continued
training) is also open to us later and would be the cheaper experiment if looping ever
needs validating at our scale.

### VALIDATES our loop gating — and suggests improving it

> "directly overwriting hidden states causes activation norms to blow up across iterations"

They add **independent per-token gates per iteration**; after training, pass 1 writes
conservatively (small gates) to keep scales stable, pass 2 opens the gates for refinement.
Gates also adapt step size to token difficulty.

We already have **zero-initialised per-loop gates**, which is the same idea — but ours are a
single scalar per loop (`inner_gate` of shape `[n_loops]`). Theirs are per-token. Making
ours per-token (shape `[n_loops, d_model]`) is a small change and matches their evidence that
gate behaviour is token-dependent.

### MISSED: their ablation design is the honest comparison

At 30B they ran an **iso-parameter** comparison — same parameter count, looped vs unlooped,
**~10% more training compute** for the looped version. Findings:

- largest gains on math, scientific reasoning, and long-context;
- **10–14% fewer output tokens** on most benchmarks, because reasoning shifts from explicit
  output into implicit loop depth.

**Our comparison is not iso-parameter.** The byte-level baseline is 94M and the 2-stage
H-Net is 75M. Any bpb difference between them confounds architecture with size. A proper
test would train a 75M dense against our 75M looped, or a 94M looped against the 94M dense.

### MISSED: decode cost is dominated by KV cache, not weights

> "A naive implementation keeps a full KV cache for every loop iteration, multiplying memory
> usage with the loop count."

They need a **hybrid KV cache** (global sharing across loops + an independent per-loop
sliding window) to keep the extra loop's cost to one sliding window rather than a full
context cache. We have not implemented per-loop KV at all — our loops re-run attention over
the full sequence. At inference that means R× the KV memory and R× the attention FLOPs.

This matters for our stated decode budget (`findings.md` §2), which counts **weight bytes
only**. For a looped model the KV cache is part of the picture and our accounting omits it.

### One observation that supports our design choice

They find loops help most on **long reasoning chains** and less elsewhere. Roleplay is not
long-chain reasoning — it is local coherence over a long context. So the expected benefit of
looping for our use case is *weaker* than for theirs. Worth stating honestly; it does not
invalidate loops, but the argument for them rests on the bandwidth constraint, not on the
kind of gain Zhipu measured.

### Their limitation, which we can probably ignore

> "it tends to get caught in overly long 'marathon thinking' loops"

A generation-control issue at their scale, not something a 75M prose model exhibits.

## 5c. Q3 answered: entity handling works, but not via consolidation

The open question in `docs/architecture-sweep.md` Block C was "does the model consolidate
invented names in context?". **Answered, with a control, and the answer is no — but the
requirement behind the question is met by a different mechanism.**

Full tables in `training-harness.md`, section "BLOCK C — CONSOLIDATION METRIC, FINAL RESULT".

**The negative result.** Against a positional null control, the finished 2-stage H-Net shows
no tier where consolidation exceeds the null and differs from the `real_name` control. The
byte-level dense baseline returns excess = exactly 0.000 on all five tiers, which validates
the metric: a model that cannot chunk cannot consolidate, and the null catches that.

**The mechanism.** The router never splits invented names (1.3% of occurrences have an
internal boundary, vs 21.4% for ordinary capitalised words). A name is already one chunk at
first mention, so the compression-over-time that the metric measures has no headroom.

**What the model does instead** — and this is what actually matters for the use case:

| | first mention | fifth mention | re-emitted in continuation |
| --- | --- | --- | --- |
| familiar `Elizabeth` | 0.41 nats | 0.01 nats | 5/6 samples |
| invented `Vaelthorn` | 2.76 nats | 0.03 nats | **4/6 samples** |
| nonsense `Kvrnnthq` | 5.13 nats | 0.67 nats | — |

It learns an unseen name from context with no dictionary and no `<unk>`, and keeps emitting
it. The `Kvrnnthq` row is the important control: the model memorises *any* byte string but
can only *predict* one with plausible structure.

**Consequence for the design.** The no-dictionary byte-level requirement is satisfied, and
satisfied for a stronger reason than "consolidation over time": a novel proper noun is
treated as one unit from the start. For the SillyTavern use case this is the behaviour we
wanted. It is not, however, what the metric was built to detect — and the metric correctly
reports nothing.

## 5d. What we implemented from GLM-5.4, and the two bugs it surfaced

Three changes adopted (see `hnet-2stage.md` for the table): per-token loop gates, the
from-scratch-looping caveat, and the **hybrid KV cache**.

### Hybrid KV: implemented, correct, and currently pointless at our scale

GLM-5.4's mechanism, implemented as specified and verified exact (incremental hybrid vs
hybrid full forward: 8.9e-08). Measured inner-stage KV saving: 33% at a sliding window of
4, 20% at 8, **0% at the default 64** — because our byte-level context is capped at 1024
bytes, which yields only ~15 inner chunks, shorter than the window. GLM-5.4's hybrid pays
off at 1M context; ours cannot reach that yet. The code is correct and waiting for a
longer context.

### The valuable part was not the hybrid KV — it was the incremental decoder

Building it required exact KV caching and exposed two real bugs:

1. **`dechunk`'s straight-through weight evaluates to 1.0 in the forward pass.** The
   expression `p_sel + (1.0 - p_sel).detach()` is `1.0` as a value; only the gradient
   behaves as intended. The confidence-weighted dechunk has therefore **never been active**
   in any of our training runs. Full analysis in `training-harness.md`; the expression is
   now factored into `dechunk_weight()` so the training path and the decode path cannot
   drift apart again. **Retraining is required to actually use it — open decision.**

2. **The router is a two-position operator.** `p_t = f(cos(q(h_{t-1}), k(h_t)))`; calling it
   with a single byte returns `p = 1` and marks every byte a boundary. Any incremental
   implementation has to feed it two positions.

Neither bug would have been found by reading the code carefully. Both were found by
*requiring two independent implementations to agree to float32 epsilon* — which is the
argument for having the incremental decoder at all, even though the hybrid KV itself buys
nothing yet.

### Also found: the byte-level context is capped at 1024 bytes

The RoPE cache is sized to the training block size. Byte-level attention is windowed to
256, but positions beyond 1024 cannot be represented at all. For roleplay (~250 tokens of
byte-level receptive field) this is the binding limitation, and it is a *training* limit,
not a decode-time one — RoPE positions past 1024 were never seen.

### The 1024-byte cap also explains the training-speed difference

The inner stage — which holds most of the parameters (d=768, 8 blocks x R=2, global
attention) — runs over **48 chunk positions instead of 1024 bytes**, a ~455x reduction in
attention FLOPs. That is why the H-Net trains at ~74 KB/s while the 94M dense baseline
runs at ~17 KB/s on the same box. Chunking is what makes the expensive stage affordable.

## 5e. Two dechunk bugs that masked each other

Both were found by requiring the incremental decoder to match the full forward to float32
epsilon, not by reading the code. Full detail in `training-harness.md`.

1. **The straight-through weight evaluated to 1.0.** `p_sel + (1.0 - p_sel).detach()` is
   `1.0` as a value — `.detach()` stops the gradient, it does not change the value. The
   confidence-weighted dechunk had therefore **never been active** in any run.

2. **The confidence was gathered at the wrong index.** `p` is indexed by byte
   (length T) but was gathered with `cumsum(b) - 1`, a *chunk* index. It read the
   confidence of an arbitrary early byte rather than of the chunk the byte belonged to.

Bug 1 masked bug 2 completely: with a weight of 1, the wrong value did not matter. Fixing
only bug 1 exposed bug 2 immediately (4e-1 disagreement between the two decode paths).

**The reference does neither.** `goombalab/hnet`'s `DeChunkLayer` runs an EMA
deaggregator through a Mamba-2 chunk scan rather than weighting a gather at all, so there
was no reference line to match. Our `dechunk` was always our own construction, and it was
wrong twice.

**What this means for everything measured so far.** The trained checkpoint
(`runs/hnet2-v2`) is a coherent model — it was trained and evaluated with the same forward
pass — so its heldout bpb, its chunk rates, and its entity behaviour remain valid
measurements of *that* model. What is not true of it is the design intent: the router's
confidence was never modulating the forward pass, so `p` was shaped only by the auxiliary
and rate losses. That is a plausible reason the router's rate control was the weakest part
of the model.

A retrain with both fixed is running as `runs/hnet2-v3`.

## 5f. The byte-level context limit was an artefact of the RoPE cache, not of the model

The 1024-byte cap came from precomputing the RoPE table to the training block size. But
RoPE attention scores depend only on the **relative** distance (`q_m · k_n = qᵀ R(m−n) k`),
and the byte-level attention is windowed to 256, so a longer context never presents an
unseen relative distance.

Verified empirically: extending the table past 1024 leaves the first 900 bytes'
logits **bit-identical** (max diff 0.000e+00). 6,000 bytes now decode cleanly.

Global layers (the inner stage) are still capped at their trained range, because there
extending *would* be extrapolation on a quantity the model saw the whole of.

---

## 6. Image input: feasibility and what dynamic chunking can and cannot exploit

Investigated 2026-11-25 while the v3 run trained. Nothing about vision had been decided in
the docs; this is the first measurement.

### Feasibility: a pretrained vision tower runs on this box

| | |
| --- | --- |
| model | `google/siglip2-so400m-patch16-512` |
| image tower | **428.8M params**, loaded from the hub, runs on aarch64 + sm_121a |
| pooled features | `[1, 1152]` |
| patch grid | **`[1, 1024, 1152]`** — 32×32 patches of 16 px, the sequence a chunker would consume |
| encode time | **144 ms/image** fp32, with the GPU shared with training |

So "use any VL backbone?" has a partial answer: **the encoder half runs**. What is untested
is the full VLM (the language side of SigLIP2/Qwen-VL and their processors), and whether a
sm_121a-native wheel exists for any of them. `transformers 5.24.1` + `pillow` were added as
the `vision` extra for this test.

### Can dynamic chunking exploit images? Measured on a frozen tower

The hypothesis (user's): *"images might benefit even more from dynamic encoding, since we
can chunk regions of pixels."* Tested directly, by asking how much of the patch feature
energy a partition explains. **Unexplained energy**: 1.0 = the groups explain nothing,
0.0 = perfect compression.

| partition | groups | unexplained |
| --- | --- | --- |
| global mean | 1 | 0.604 |
| random | 2 | 0.603 |
| random | 8 | 0.599 |
| random | 32 | 0.584 |
| random | 128 | 0.530 |
| spatial blocks (128 px) | 16 | 0.531 |
| spatial blocks (64 px) | 64 | 0.449 |
| **spatial blocks (32 px)** | **256** | **0.281** |
| sky vs rest (a semantic region) | 2 | 0.570 |

**Three findings:**

1. **Spatial locality is what makes images compressible, and it is real.** 16 spatial
   blocks (0.531) match 128 *random* groups — eight times fewer groups for the same gain.
2. **The gain is at the neighbourhood scale, not the region scale.** Large gains only
   appear at 32 px blocks (0.281). "Regions of an image" — sky, ground, object — are the
   *worst* useful partition measured: sky-vs-rest barely beats the global mean.
3. **A contrast-trained tower is the wrong source for region chunking.** SigLIP is trained
   to be invariant to the local variation a chunker would exploit. Its patch features are
   *less* redundant inside a smooth region than raw pixels would be.

### What this means for the plan

- **Dynamic chunking on images is plausible but at a different scale than for text.** For
  bytes the chunker finds words (~5 bytes). For patches it would find local neighbourhoods
  (~32 px), not semantic regions. That is still a large win — 1024 patches → ~64 chunks is
  a 16× reduction — but it is "spatial pooling that adapts to content", not "object
  segmentation".
- **The router would have to learn the spatial structure itself.** The frozen tower's
  features do not hand it region boundaries. Our router already does this for bytes: it
  discovers word boundaries from a cosine-similarity signal. The same mechanism on the
  patch sequence is the thing to test.
- **Do not train the tower from scratch.** It is 428.8M params against an 80–150M budget,
  pretrained on 4B image-text pairs, and we have zero images. Freezing it and training only
  the router + LM tests the hypothesis we actually care about.

### Caveats on this measurement

- One synthetic image (gradient sky, textured ground, a sharp ellipse). The numbers are
  a sanity check, not a benchmark.
- Patch features were taken from the final layer. Intermediate layers may carry more
  spatial redundancy; not tested.
- A stronger test is to train a tiny router on the patch sequence and see whether it
  discovers 32 px blocks unprompted. That is the experiment, and it has not been run.

### RETRACTION: the data sources in the first draft of the vision plan

I cited "DCDC / CommonPool (SaFMIR-style)" and "DataComp (12M)" from memory. Checked
against the hub with `huggingface_hub`: **neither DCDC nor any SaFMIR dataset exists under
those names**, and `apple/mmc4` is not there either. What does exist and is open:
`mlfoundations/datacomp_small` (cc-by-4.0), `silk-road/MMC4-130k-image-english` (odc-by,
interleaved), `HuggingFaceM4/OBELICS` (cc-by-4.0), `pixparse/cc12m-wds`. The plan now
cites only verified sources. The lesson is the one AGENTS.md already states: verify before
you claim, and a dataset name is a claim.

---

## 7. Scaling up: what a semantically-sound model costs, from measured rates

Decision (user, 2026-11-25): before the long-range-recall-vs-keep-rate experiment can mean
anything, we need a **larger corpus and a larger model**, so the output is semantically sound
rather than fluent noise.

### Correction to the data budget I had been quoting

`AGENTS.md` says "bytes seen = (target_tokens_per_param / 4.5) × params". Applying that
backwards to the corpus: 14.86 GB of bytes is 3.30 B tokens, which at 20 tokens/param
supports **165M params** in a single pass. But the number that matters is **bytes per
parameter**, because the model is byte-level:

    14.86 GB / 20 B/param = **743M params** in one pass

I had been quoting ~165M as the corpus's ceiling. That was the BPE-token arithmetic applied
to a byte-level model and it understated the budget 4.5×. The corpus is *not* the constraint.

### The constraint is training time

Measured on this box: the 75M 2-stage H-Net trains at **~80 KB/s**; the 94M dense baseline
at **~20 KB/s** (4× slower per byte — the H-Net's global-attention stage runs over ~48
compressed positions instead of 1024). Throughput scales roughly as 1/params. Projected:

| params | bytes seen | B/param | **H-Net** | dense |
| --- | --- | --- | --- | --- |
| 150M | 3.0 GB | 20 | **21 h** | 67 h |
| 150M | 6.0 GB | 40 | **42 h** | 133 h |
| 300M | 6.0 GB | 20 | **83 h** | 266 h |
| 300M | 12.0 GB | 40 | **167 h** | 532 h |
| 740M | 14.8 GB | 20 | **507 h** | 1,618 h |

**740M is three weeks of continuous running. 300M is three and a half days.** Neither is a
"next run"; both are campaigns. This is the real budget, and it was not visible until the
throughput was measured.

### The corpus is big enough; the question is how many times to see it

| passes | bytes seen | 20 B/param | 40 B/param |
| --- | --- | --- | --- |
| 1× | 14.9 GB | 743M | 372M |
| 2× | 29.7 GB | 1,486M | 743M |
| 4× | 59.4 GB | 2,972M | 1,486M |

For a model at 150–300M, the corpus carries 2–4 passes without repetition being a concern
(repetition is normal at small scale). **FineWeb-Edu is not needed for a 300M model.** It
would be needed to go beyond ~750M, which the time budget does not allow anyway.

### A staged path, each stage answering a question

| stage | model | bytes seen | H-Net time | what it answers |
| --- | --- | --- | --- | --- |
| **S1** | 150M | 6.0 GB (40 B/param) | **~42 h** | does 2× params fix semantic coherence? |
| **S2** | 300M | 12 GB (40 B/param) | **~167 h** | does the scaling trend hold? |
| S3 | 740M | 14.8 GB (20 B/param) | ~507 h | only if S1→S2 shows a clear trend |

**Recommendation: S1 (150M, 6 GB, ~2 days).** It is the smallest step that can plausibly
produce semantic coherence, it fits in a weekend, and it gives the first real data point for
the scaling curve. S2 should only be committed to if S1's samples are qualitatively better
than v3's — which is a judgement on *samples*, not on bpb.

### What must be fixed BEFORE a multi-day run

A 42-hour run is a lot to lose to a bug found at hour 40. Two things are known-broken and
one is unknown:

1. **The level-1 router drifts to 5% keep in v3** (§5e, measured). Either control it or
   decide deliberately to allow it — but do not let a 2-day run pick the rate by drift.
2. **`generate.py` and `eval_model.py` are not in the training loop.** A checkpoint every
   2,000 steps is fine, but the *sample quality* should be inspected mid-run, not after.
3. **Unknown: whether 1024-byte blocks are the right training length** for a model meant to
   use 22–119 kB of context. Longer blocks cost ~4× attention; the benefit is unmeasured.

### Also a budget item: the dense baseline

Every H-Net at scale needs its control. At 150M that is **67 h** for the dense arm alone
(3× the H-Net). A cheaper control is the **FLOP-matched** one from the pre-committed rule:
run the dense arm for 1/1.25 of the bytes, ~53 h. Still a campaign. Budget for it or accept
that the comparison at scale is against the *v3-era* dense run, which is not size-matched.

---

## 8. Retrofitting a pretrained base into the looped inner net (GLM-5.4's path)

Proposed (user, 2026-11-25): do what Zhipu did — convert a pretrained dense model into a
looped one and continue training the whole thing, so the dynamic encoder is still trained
jointly but starts from a much better inner net.

### RETRACTION: I said this path was closed to us. It is not.

`hnet-2stage.md` says a retrofit is "impossible" because the encoder must train jointly.
That overstated it. Zhipu's recipe is **continued training of the whole model after
conversion**, which is joint training — it just starts from pretrained weights instead of
random ones. The joint requirement rules out *freezing* the chunker, not *warm-starting*
the inner net. Retracted.

### Why it is attractive here specifically

Our 75M model, by component:

| component | params | share |
| --- | --- | --- |
| inner looped net (8 blocks × 2 passes) | **53.1M** | **70.5%** |
| stage 1 (enc + dec + router + proj) | 15.6M | 20.8% |
| stage 0 | 6.4M | 8.5% |
| tok_emb / head / norm_f | 0.1M | 0.2% |

**70% of the parameters are the looped inner net** — exactly the part a pretrained base
supplies. And at scale that share grows: at 150M the inner net is where almost all of the
time goes. A good init there is the single largest lever on the 42-hour budget in §7.

### Candidate donors (all ungated, verified on the hub)

| model | d | layers | heads | ffn | params | fit |
| --- | --- | --- | --- | --- | --- | --- |
| **Pythia-160M** | **768** | 12 | 12 | 3072 | 162M | **exact width match** |
| Pythia-410M | 1024 | 24 | 16 | 4096 | 405M | needs a 768→1024 proj or a wider inner net |
| SmolLM2-135M | 576 | 30 | 9 | 1536 | 135M | narrower; 30 layers → 4 passes of 8 |
| SmolLM2-360M | 960 | 32 | 15 | 2560 | 362M | |

**Pythia-160M is the natural donor**: `d_model = 768` is exactly our inner width, 12
layers fit an 8-block looped stack with 4 to spare, and it uses rotary embeddings like us.

### Mechanical differences to handle (none are blockers)

| | Pythia | ours | conversion |
| --- | --- | --- | --- |
| attention | fused `query_key_value` [2304, 768] + bias | split `qkv` [2304, 768], no bias | split rows; fold bias into a zero-init or drop |
| MLP | GELU, `dense_h_to_4h` / `dense_4h_to_h` | SwiGLU, 3 matrices | **not transferable** — keep Pythia's GELU MLP in the inner net, or re-init the MLP |
| norm | LayerNorm with bias | LayerNorm | direct |
| RoPE | rotary, head_dim 64 | rotary, head_dim 64 | direct |
| embedding / head | 50,304-token vocab | none (byte-level, head is ours) | **discard** |

### The honest limitation — this is a *weaker* form of what Zhipu did

Zhipu loops the middle of a model whose **input is unchanged**: it still sees tokens. Our
inner net's input **changes**, because the chunker is being trained:

| | bytes per vector at the inner net |
| --- | --- |
| Pythia's training input (BPE) | ~4.5 |
| ours, v2 | ~22 |
| ours, v3 | ~117 |

So the pretrained layers receive a **5–25× coarser** input distribution than they were
trained on, produced by a chunker that starts out random. What transfers is the *generic*
ability to process a sequence of 768-wide vectors with residual attention — not the
token-specific tuning. Expect the first few hundred steps to **lose** the donor's advantage
before the chunker produces inputs the blocks can use.

**This is a hypothesis, not a plan with a known payoff.** It could be a large win (the
attention/MLP weights are a sane init for any sequence model) or it could wash out (the
input-distribution shift dominates at our scale). It is testable in ~2 hours at 75M.

### The experiment, with its control

| arm | inner-net init | everything else |
| --- | --- | --- |
| **R** | Pythia-160M layers 0–7 (attention + GELU MLP) | identical to v3 |
| **C** | random (v3) | identical to v3 |

Same seed, same data, same LR schedule, same 2,000-step budget for the first look.
Decision rule, committed in advance:

- **R beats C at 2k / 5k / 10k steps on heldout bpb** → the init transfers; adopt it and
  size the 150M run around a Pythia donor.
- **R and C converge to the same curve** → the input shift washes out the advantage; report
  it, and do not spend a 42-hour run on the retrofit.
- **R is worse** → the donor's scale (trained on 50k-token inputs) is actively harmful
  through our chunk inputs; report and abandon.

What must NOT happen: concluding from bpb alone that the retrofit "worked" without the
samples, because a pretrained init can produce fluent-looking output for thousands of steps
on the strength of its prior alone, before the chunker has learned anything.

### Also unblocked by this: the dense baseline

If the inner net comes from Pythia, the **dense control** for the same experiment is
"Pythia-160M continued on our data with its own tokenizer removed and byte-level input
added" — which is itself a retrofit. That comparison is cleaner than the v3-era one and
costs the same as the looped arm.

---

## 9. Normalization: we have none between stages, and the residual stream collapses

Raised by the user ("how are we normalizing, actually?"). The honest answer was: not
deliberately. Measured on both finished checkpoints.

### What the code does

| location | norm | status |
| --- | --- | --- |
| inside every block | pre-LayerNorm on attn and on FFN | correct, standard |
| **`proj_in` / `proj_out` between stages** | **none** — bare `nn.Linear` | **the defect** |
| `chunk()` / `dechunk()` | none | — |
| router input | none (reference design: identity init, no input norm) | — |
| before the head | LayerNorm | correct |

The in-block norms are fine. The problem is **between** stages: nothing renormalizes the
stream when it changes width, so each projection is free to rescale it, and the model used
that freedom to shrink it.

### The measurement — residual-stream RMS norm at each point (1024 bytes, real text)

| point | v2 (`w=1`) | v3 (`w=p`) |
| --- | --- | --- |
| token embedding | 0.06 | 0.06 |
| after stage-0 encoder (d=256) | **1.25** | **1.18** |
| stage-0 chunk | 1.15 | 1.13 |
| → `proj_in` to d=384 | 0.69 | 0.27 |
| after stage-1 encoder | 0.82 | 0.31 |
| → `proj_in` to d=768 (inner net input) | **0.21** | **0.02** |
| after the looped inner net | 0.07 | 0.02 |
| → `proj_out` back to d=384 | **0.06** | **0.03** |

**The signal that returns from the inner net to the byte stream is 20–40× smaller than
the signal that entered stage 0.** v3 is 10× worse than v2 at the inner net's input.

### What the inner net actually contributes (v3)

| | |
| --- | --- |
| input to the inner net, RMS | 0.0220 |
| output, RMS | 0.0218 |
| **what it adds** | **0.0042 — 19% of its own input** |
| per-token gate mean, loop 0 / loop 1 | 0.000288 / 0.000364 |
| per-token gate max | 0.061 / 0.046 |

### Three consequences that re-explain earlier findings

1. **The looped inner net is 70% of the parameters and contributes almost nothing.** The
   gates are ~3e-4, but that is not (only) the gates choosing to be conservative — their
   *input* is already 50× smaller than the byte stream, so even fully open they would write
   a signal the downstream stream would barely register. I earlier described GLM-5.4's
   "first pass writes conservatively" as if our gates had learned the same division of
   labour. **Retracted as an interpretation**: our gates are small because the signal is
   small, which is a defect, not a learned policy.

2. **The level-1 router's 5% keep is plausibly a symptom.** The router's `cos(h[t-1], h[t])`
   is scale-invariant and survives, but it is computed on a representation the model has
   learned to shrink. A router reading a collapsed stream has little to discriminate on.

3. **The `w = p` dechunk fix cut the signal further.** `p ≈ 0.5` halves each chunk's
   contribution versus `w = 1`, which is why v3's stream is smaller than v2's at every
   point. The fix was correct — the forward and backward now agree — but it was made without
   a norm to absorb the scale change, so it traded one inconsistency for a signal loss.

### The fix, and the trap

Add an RMSNorm after every `proj_in` and `proj_out` — the reference H-Net norms at the stage
boundary (`hnet/models/hnet.py`). Also norm the chunk stream entering and leaving the inner
net, so the looped blocks always see a unit-scale input regardless of what the routers do.

**The trap:** inserting a norm into v2 or v3 changes their function — they learned those
scales. So this is a **training-time change for v4**, not a patch. A cheap, informative
first step is to measure *how much* inserting the norm hurts each finished checkpoint; if it
hurts a lot, the models were leaning on the collapse, which is itself a finding.

### Why this was not caught earlier

Every check I ran on these models measured *correctness* — incremental vs full forward,
RoPE relative position, dechunk forward/backward agreement. All of those pass on a model
whose signal is 40× too small. **None of them measured magnitude.** A residual-stream scale
trace costs nothing and would have shown this at step 1,000 of the first run. It belongs in
the training log next to loss.

### The collapse is learned, not inherited

`scale_trace` at step 0 of a fresh run: `s0_enc=4.91, inner_in=6.23, inner_out=6.03` — the
inner net receives **more** signal than stage 0 produces. By step 46,000 it receives 1.5% of
it (0.021 vs 1.34). So the init is sound and training actively shrinks the inner path. That
makes it an optimisation-path problem (the model found it could lower the loss by muting the
inner net) rather than a construction error — which is consistent with the dechunk-weight
history, and is the thing a stage-boundary norm would prevent.

`scale_trace` now runs at every eval and prints `scale[s0=… inner_in=… inner_out=…]`.

---

## 10. The 27B target: what it actually is, and what this box can do

User direction: work toward **Qwen3.8-27B** as the pretrained donor for the final version,
with the caveat that Qwen4-27B may exist by then.

### The donor is not the model we were planning around

Verified from its config (`Qwen/Qwen3.8-27B`, `Qwen3_5ForConditionalGeneration`):

| | |
| --- | --- |
| type | **multimodal** — ships a 27-layer vision tower (d=1152, the SigLIP width already tested in §6) |
| text hidden | d=5120, 64 layers, vocab 248,320 |
| attention | **hybrid**: 48 `linear_attention` (gated DeltaNet) + 16 `full_attention`, pattern 3:1 |
| full attention | every 4th layer, GQA 24 q-heads / 4 kv-heads |
| linear attention | 16 key-heads, 48 value-heads, head dim 128, conv kernel 4 |

It is a **`qwen3_5` architecture**, not `qwen3`. The small bases I had been about to
recommend (`Qwen3-0.6B-Base`, `Qwen3-4B-Base`: dense attention, SwiGLU) are a *different*
architecture and are **not** a faithful small-scale stand-in.

### Why the hybrid is good news for us specifically

H-Net's reference implementation uses **Mamba-2** for its outer stages. We substituted
windowed attention because `mamba-ssm` / `causal-conv1d` would not build on aarch64 +
CUDA 13 + sm_121a (`hnet-2stage.md`, "documented deviation"). Qwen3.8 ships a **working,
pretrained linear-attention implementation** in 48 of its 64 layers. Retrofitting onto it
would, for the first time, give us the reference's *actual* outer-stage family rather than
our stand-in. That removes the biggest "results are not comparable to the paper" caveat
the project has carried.

It also means the loop should wrap a **mix** of linear and full-attention layers — a
4-layer period (3 linear + 1 full) is the natural looped unit, so R passes reuse a complete
attention pattern. Looping only the full-attention layers would break the 3:1 rhythm.

### What this box can and cannot do with 27B

| approach | memory | verdict |
| --- | --- | --- |
| full continued training (what the retrofit needs) | **~432 GiB** | **3.5× the 121.6 GiB box** |
| bf16 + 8-bit Adam, no fp32 master | 162 GiB | does not fit |
| **LoRA on a frozen 27B** | 55 GiB | fits — and is the wrong design |

Time at 27B, extrapolated from the measured 80 KB/s at 75M (throughput ~1/params): 20
B/param is 540 GB ≈ **77 years**. The figure is absurd on purpose: 27B is not a larger
version of our run, it is a different machine.

**The LoRA trap.** It fits, and it would freeze the inner net — so the routers would be the
only thing training and the linear/attention blocks would never adapt to chunk inputs. That
is the "frozen boundaries" design Cartesia measured as worse, and the exact thing the
retrofit was meant to avoid. **Do not take it.**

### The honest ladder

The *recipe* — loop a complete attention period, add routers, norm every stage boundary,
continue-train the whole model — is identical at 75M and 27B. So it should be proven where
it is cheap:

| stage | donor | params | training cost | answers |
| --- | --- | --- | --- | --- |
| **now** | a small **hybrid** base, if one exists at ~0.5–1B | ~0.5–1B | days | does the retrofit transfer, and do linear layers accept chunk inputs? |
| next | the smallest `qwen3_5` family member | 2–4B | weeks | does it hold at scale, on the *same* architecture? |
| final | Qwen3.8-27B (or Qwen4-27B) | 27B | **needs a different machine** | the product |

**Open item:** find the smallest `qwen3_5`-architecture model. `Qwen3.5-4B-Base` exists and
is in the same family; whether a 0.5–1B `qwen3_5` exists is not yet checked. A `qwen3`
small base would answer the *generic* retrofit question but not the hybrid-specific one.

### On "it might not matter because pretrained"

Partly right, and worth being precise. The donor fixes the **inner net's** scale: its blocks
arrive with RMSNorm pre-norm and a learned expectation of a unit-scale residual stream. It
does **not** fix the boundaries around it. The collapse in §9 happens in `proj_in` /
`proj_out` — the projections **we** build to connect our chunker to the inner net. Those
stay ours, stay unnormalized, and will silence a Qwen block expecting unit input just as
effectively as they silenced ours. **The stage-boundary norm stays on the list for every
version; the donor only removes the inner blocks from that list.**

### The stand-in exists: `Qwen3.5-0.8B` is the 27B's architecture at 1/34 the size

Verified across the family — **every** Qwen3.5/3.6/3.8 text model shares the same hybrid
pattern and vocab:

| model | d | layers | full-attention | pattern | vocab |
| --- | --- | --- | --- | --- | --- |
| **Qwen3.5-0.8B** | **1024** | **24** | **6** | 3 linear : 1 full | 248,320 |
| Qwen3.5-2B | 2048 | 24 | 6 | same | 248,320 |
| Qwen3.5-4B | 2560 | 32 | 8 | same | 248,320 |
| Qwen3.8-27B | 5120 | 64 | 16 | same | 248,320 |

So `Qwen3.5-0.8B` is a **faithful** small-scale stand-in for the 27B in a way the dense
`Qwen3-0.6B-Base` is not. It is also multimodal (`vision_config` present), so the vision
plan (§6) and the donor plan converge on one model family. d=1024 at 0.8B → d=5120 at 27B
is a clean 5× in width; 24 → 64 layers means the 4-layer looped unit (3 linear + 1 full)
goes from 6 periods to 16.

And a note for the "Qwen4 might exist by then" remark: `Qwen/Qwen3.8-Flash-Next` is already
`qwen4_exp_text` (d=2560, 48 layers, hybrid). The family is moving; the architecture is
stable enough across it that a recipe proven on 0.8B should carry.

### It runs here

`Qwen3.5-0.8B` loaded in bf16 (**0.75B params**, 152 s) and ran a forward pass on the GB10
(44 ms for 17 tokens). So the `qwen3_5` hybrid — gated DeltaNet linear attention + full
attention — **executes on aarch64 + sm_121a**. This is the capability the project lacked
when `mamba-ssm` / `causal-conv1d` would not build; a pretrained implementation of the
same family now works out of the box.

### Why no Qwen3.8 model is the v4 donor (checked, not assumed)

The entire Qwen3.8 line is three models:

| model | architecture | size | full training | verdict |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B | `qwen3_5` dense, d=5120, 64 L | ~22B text | ~350 GiB vs 121.6 | the **destination**, not the donor |
| Qwen3.8-2.4T-A95B | `qwen3_5_moe`, 512 experts | 2.4T total | — | not a candidate |
| **Qwen3.8-Flash-Next** | **`qwen4_exp`** MoE, d=2560, 48 L, 512 experts / 10 active | small *active*, large *total* | — | wrong tool, see below |

**Flash-Next is the tempting one and the wrong one.** It is a *different architecture*
(`qwen4_exp`, not `qwen3_5`) — so a recipe learned on it does not transfer to the 27B. It is
MoE, and **looping MoE layers is unexplored**: Qwen's expert router would run on every pass,
and whether expert selection should agree across loop passes is an open question. Stacking
that on "does looping work for us" makes a failure unattributable. And training memory
scales with **total** expert parameters, which will not fit. It is a reasonable *product*
comparison point if Qwen4 ships in that shape — a v5+ question, not a v4 one.

**Decision:** v4 donates from `Qwen3.5-0.8B`, the smallest member of the *same* `qwen3_5`
family as the 27B (identical 3:1 linear/full pattern, identical 248k vocab). The retrofit
recipe proven there carries up; a recipe on Flash-Next would not carry to the 27B.

---

## 11. Gemma 4 as a donor family — better fit than Qwen in three ways, with one hard limit

User suggestion. Checked the whole line (all **ungated**, unlike Gemma 2/3 and Qwen 3.8).

| model | d | layers | heads / kv | pattern | params | bf16 | **train (16 B/p)** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Gemma-4-E2B** | 1536 | 35 | 8 / 1 | 5 sliding : 1 full | ~3.9B | 7 GiB | **58 GiB — fits** |
| Gemma-4-E4B | 2560 | 42 | 8 / 2 | same | ~8.2B | 15 GiB | 122 GiB — inference only |
| Gemma-4-12B | 3840 | 48 | 16 / 8 | same | ~13B | 24 GiB | 194 GiB — inference only |
| Gemma-4-26B-A4B | 2816 | 30 | 16 / 8 | same, **MoE** (128 experts) | ~26B | 48 GiB | 387 GiB — inference only |
| Gemma-4-31B | 5376 | 60 | 32 / 16 | same | ~34B | 63 GiB | 507 GiB — inference only |

All five share vocab **262,144**, `head_dim` 256, and the **same 5:1 sliding/full pattern**
— so, like the Qwen3.5 line, a recipe proven on the smallest member carries up.

### Why Gemma 4 fits us better than Qwen

1. **The outer stages already exist.** H-Net's design is *local stages + a global inner
   net*. Gemma 4 is literally that: 5 of every 6 layers are **sliding-window attention**
   (window 512 at E2B, 1024 above), 1 in 6 is full. The natural looped unit is a 6-layer
   period, and a retrofit would loop *the same local/global mix the model was trained with*.
   Our windowed-attention stand-in becomes the donor's own architecture.
2. **E2B is trainable on this box.** 58 GiB for full continued training — the thing the
   retrofit needs and that **no Qwen3.8 model allows**. Qwen3.5-0.8B is the only other
   option, and it is 5× smaller.
3. **Multimodal with a larger vocab.** E2B ships vision + audio towers (262k vocab). The
   vision plan has a tower already present.

### The one hard limit: time, not memory

Extrapolating our measured 80 KB/s at 75M by 1/params gives E2B ≈ 1.5 KB/s → **587 days** at
20 B/param. **This extrapolation is 50× outside its measured range and is almost certainly
far too pessimistic** — a 4B model's throughput is dominated by matmul efficiency, not the
small-model overheads we measured. But I have no measurement at that scale, so the honest
statement is: **E2B fits in memory; its wall-clock is unknown until measured.** That
measurement (a few hundred steps) is the first thing to do before committing to it.

A retrofit needs far less than 20 B/param — continued training, not pretraining — so the
relevant budget is maybe 1–2 B/param. Still unknown until measured.

### The decision this sets up

| | Qwen3.5-0.8B | Gemma-4-E2B |
| --- | --- | --- |
| params | 0.75B | ~3.9B |
| memory for full training | ~12 GiB | **58 GiB — fits** |
| outer stage family | gated DeltaNet (linear) | **sliding-window attention — H-Net's own design** |
| vocab | 248k | 262k |
| same-family 27B+ target | Qwen3.8-27B (`qwen3_5`) | Gemma-4-31B |
| wall-clock on this box | hours (measured) | **unknown** |

**My position:** Gemma-4-E2B is the better *architectural* donor — its sliding/full mix is
what H-Net's hierarchy is made of, and it is 5× larger with room to train. Qwen3.5-0.8B
remains the better *first* donor because its cost is known. **Do 0.8B first to prove the
recipe in hours, then move to E2B once throughput at 4B is measured.** If E2B turns out to
run at even 10 KB/s, a 1 B/param retrofit is ~4 days and it becomes the main line.

### Not suitable

- **26B-A4B** is MoE (128 experts) — same looping-MoE problem as Qwen Flash-Next (§10).
- **E4B / 12B / 31B** do not fit for training. 31B is the scale-up destination, not a donor.

---

## 12. Gemma-4-E2B on the GB10: measured, and the memory ceiling is real

Downloaded to the drive (9.6 GiB, 747 s) and measured directly. Every number below is from
this box, not extrapolated.

### Throughput — my extrapolation was 3× too pessimistic

| | measured |
| --- | --- |
| params | **5.10B** (text + vision + audio towers) |
| load (bf16, from the USB4 drive) | 67 s |
| bf16 weights | 9.5 GiB |
| **train step, bs4 × 1024 tokens, bf16 + AdamW** | **3,698 ms → 1.1 Ktok/s ≈ 5 KB/s of text** |
| PyTorch-reported training memory | 67.6 GiB |

The 1/params extrapolation from our 75M run predicted 1.54 KB/s; the box delivers 5 KB/s.
So the extrapolation was **3× too pessimistic**, and the earlier "77 years" figures for
27B in §10 should be read as ~3× too pessimistic too — still far beyond this box, but the
number was wrong by 3× and I should not have quoted it as if it were a measurement.

(I first wrote "10× better" on seeing 1.1 Ktok/s; that mixed tokens with bytes. 1.1 Ktok/s
× 4.5 bytes/token = 5 KB/s, a 3× correction. Recorded because I nearly reported it.)

### The memory ceiling is lower than PyTorch says

A batch-size sweep at bs8×1024, bs16×1024, bs8×2048, bs4×4096 was **OOM-killed by the
kernel** at the first configuration before printing anything:

```
kernel: oom-kill ... task=python3 pid=3528646
NVRM: Out of memory [NV_ERR_NO_MEMORY] ... _memdescAllocInternal
```

**On the GB10, GPU memory is host memory.** PyTorch's 67.6 GiB was *its* allocation; the
AdamW step plus the larger batch pushed total system allocation past the 121 GiB the box
has, and both the kernel and the NVIDIA driver refused. The practical ceiling for full
continued training of E2B is therefore **bs4 × 1024 with no headroom for a bigger batch**,
and anything else running on the box at the same time (a dense baseline, a consolidation
eval) will OOM it. The AGENTS.md figure of "~113 GiB free" is the right budget and it is
tight.

### What a continued-training budget actually costs

At the measured 1.1 Ktok/s:

| budget | tokens | wall-clock |
| --- | --- | --- |
| 0.5 B/param | 0.6 B tok | **6.0 days** |
| 1 B/param | 1.1 B tok | **11.9 days** |
| 2 B/param | 2.3 B tok | 23.8 days |

**Even the most minimal retrofit is a week of exclusive GPU time.** That is the honest
number, and it is 3× better than I feared and 10× worse than "a long weekend".

### Decision, updated

The two-step ladder in §11 stands, now with measured costs on both rungs:

| | Qwen3.5-0.8B | Gemma-4-E2B |
| --- | --- | --- |
| full training step | not yet measured (expected ~hours per B/param) | **3.7 s/step at bs4×1024** |
| minimal retrofit (0.5 B/param) | likely < 1 day | **6 days, exclusive** |
| memory | ~12 GiB | **67.6 GiB — no headroom** |
| architecture | linear + full 3:1 | sliding + full 5:1 — H-Net's own |

**0.8B first, unambiguously.** The recipe has to be proven where a failure costs hours,
not a week, and the E2B memory ceiling means nothing else can run alongside it. E2B is the
second rung, and it is a 6-day commitment that should only be made once the retrofit has
been shown to work at 0.8B.

### Storage: HF cache moved to the drive

`~/.cache/huggingface` → symlink to `/media/chaana/Data/prosium/hf/`. Done 2026-11-25 with
`rsync` + byte verification; 74 GB freed on the SSD (381 → 448 GB free). Two root-owned
944-byte metadata files in two 27B finetunes (not ours, created by a root-run process on
Nov 17) could not be read or copied and are the only difference; 6.9 GB of root-owned
leftovers remain in `~/.cache/huggingface.ssd.bak/` and need `sudo rm -rf` to remove.

**Drive is 91% full (94 GB free)** after the move. Both donors now live there:
E2B 9.6 GB, Qwen3.5-0.8B 1.7 GB. A 27B in bf16 (~55 GB) would not fit alongside them.

### Correction to §12: the E2B throughput was measured on fallback kernels

§12's 1.1 Ktok/s for Gemma-4-E2B was measured while `causal_conv1d` and
`flash-linear-attention` were **not installed** and transformers was using its reference
PyTorch implementations ("correct but much slower"). On the 0.8B donor the native Triton
kernels are **2.4× faster** (1.48 → 3.50 Ktok/s). The E2B number is therefore pessimistic by
an unknown factor and the "6 days at 0.5 B/param" budget must be re-measured, not quoted.
This is the second time a throughput figure for this box was wrong in the pessimistic
direction; the lesson is the same as AGENTS.md states — measure, then claim.

## 13. The looped inner net: why it idles, and what the loop was never given

Six versions (v1–v6) measured the same curve: a looped inner net is load-bearing while the
outer stack is immature and is compiled away within a few hundred steps. Ten stopping rules
did not change that. This section records what the last two sessions found when the question
moved from *how to stop the loop* to *what the loop was reading*. Every number is from this
box; the instruments are named.

### Depth in tokens works where depth in weights does not

`probe_cot_pair.py`, one checkpoint (`runs/v6-scalar-stop/ramp/ckpt_0002400.pt`, 32.8M, both
formats in training), one prefix from the `answer_pair` generator, two operators. Exact match
over 100 problems, 25 each at depths 2, 4, 6, 8:

| form | depth 2 | 4 | 6 | 8 | overall |
| --- | --- | --- | --- | --- | --- |
| direct `⇛ 447` | 0% | 4% | 0% | 0% | **1%** |
| chain `⇝ 13→27→…→447` | 96% | 92% | 100% | 92% | **95%** |

Trained on direct answers **only** — no worked chain anywhere in the corpus, 2,400 steps,
LM bpb 0.520 — exact match is **0% at every depth**, depth 2 included. The model emits
well-formed three-digit numbers that are wrong: `want 181 got '973'`, `want 934 got '236'`.

Error taxonomy on that checkpoint (`probe_direct_errors.py`, n=60 per depth): at depth 2,
2 right, 0 echoes of the seed, 0 one-step-instead-of-two, 0 off-by-one, 12 within ±9, 46
"other". The errors have no structure. The model has learned the marginal statistics of
answers — first digit 1 or 9 in 23 of 40, against ~8 uniform — and not the mapping.

A caveat on depth 1: the generator samples `k` from 2 to 10, so `n 01` is out of distribution
for both forms — the chain collapses to 2% there. Depth 2 is the in-distribution baseline.

### The objective already asks for correctness

The first attempt to explain the above said the answer was 7.6% of the loss and the model
had learned the format instead. That was a measurement bug — the mask was indexed by character
while `⇛` is three bytes. Byte-accurate, on the direct-only checkpoint:

| | measured |
| --- | --- |
| answer digits | 180 of 2177 bytes (8.3%) |
| bpb on the answer digits | **2.223** (uniform over digits = 3.32) |
| bpb everywhere else | 0.616 |
| share of total loss from the answer digits | **24.6%** |

The answer carries 3.6× the per-byte loss of the rest and a quarter of the total. The model
wants to be right and cannot. That is a circuit-finding problem, not an incentive problem,
and it is why upweighting the answer and RLVR-from-zero are the wrong levers: at 0% accuracy
every sample in every group earns reward 0 and the advantage is 0.

### The chunk state does not carry the bytes

`probe_loop_reads.py`: for each short direct-form sequence, trace the seed's byte position
through both chunkings to the loop's chunk index, then fit a ridge probe on the loop's
*input* state at that chunk to recover the seed value. 400 sequences, 80/20 split.

| where the probe reads | seed R² |
| --- | --- |
| byte embedding, first seed digit (sanity check) | **0.984** |
| loop chunk input, linear | **0.025** |
| loop chunk input, MLP | **0.001** |
| loop input at the rule → rule id | 11% (chance 10%) |
| loop *output* at the answer → answer | R² −0.034 |

**The seed never reaches the loop.** Not linearly, not nonlinearly. The method works (0.984
where it should), so the chunk state genuinely lacks the operand.

Why: `chunk_fast` makes a chunk's state the encoder's hidden *at the boundary byte*; the
encoder is causal, so the state has seen the bytes behind the boundary and nothing ahead. The
byte head is fed by stage 0's byte-level residual path, which sees raw bytes, so next-byte
prediction never needed the chunked path to carry digit identity — only format and long-range
structure. The chunk learned exactly the semantic compression it was asked for. That is the
same mechanism that makes entity chunking work: entities *want* surface form abstracted away,
arithmetic *needs* it, and the loop is on the wrong side of that line.

This explains every earlier finding at once. The loop is load-bearing early (the byte path is
weak, the chunk path carries structure) and idles later. The chain works because each step is
written in bytes and read back through the byte path. Direct fails at depth 2 because the
answer needs a seed that is not in the chunk state. The pass curve is flat because more passes
on a state without the operand cannot compute anything.

### Reconstruction does not fix it

Four attempts to make the chunk carry its bytes with an auxiliary loss, each killed by a
measurement (`versions/v7-recon/`):

| variant | outcome | killed by |
| --- | --- | --- |
| forward: chunk start → bytes after it | recon 3.4 nats, above the 2.894 byte-marginal floor | causally impossible |
| backward, all bytes → next boundary | recon 0.86 but router collapsed to one chunk | format + collapse satisfies it |
| backward, digits only | recon 2.31 = digit floor; router collapsed | the same cheat |
| digits only, anchor 1.0, recon 0.2 | router healthy (keep 0.23/0.22, n1=111); **seed R² 0.000** at step 1,000 | the probe |

The clean run held the router and the loss sat at the digit floor: the boundary state was not
made to carry the digits. The target is too demanding — decode the digit `k` bytes back for
every `k` up to the span — for a 0.2-weight auxiliary loss to impose against an LM loss that
has no reason to want it. And the router's boundary is a hard threshold, so reconstruction
cannot shape *where* chunks go; it can only perturb the encoder, and the perturbation
collapses the router unless the anchor holds it.

**Reconstruction is the wrong tool for this bottleneck.** Recorded so it is not proposed again.

### What follows

The loop reads only what the chunk *means*. It needs what the chunk *says*. The untested fix
is architectural: a **byte lookback** — a learned summary of the W bytes before each boundary,
handed to the loop alongside the chunk state — so the loop has both. Then re-probe for the
seed, and only then re-measure the pass curve: only once the loop can read does a flat curve
mean anything about the loop.
