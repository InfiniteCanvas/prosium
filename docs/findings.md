# prosium — findings

Small prose-specialised LM for roleplay (SillyTavern). One GB10 box (ASUS Ascent GX10).

This file records verified facts, with sources. `design.md` holds the arguments built on them.

> **Note on section numbers.** This file grew over weeks and three numbers are used twice:
> **§6** is both "Prose quality" and "Image input"; **§7** is both "Data — the binding
> constraint" and "Scaling up"; **§8** is both "Environment" and "Retrofitting a pretrained
> base". §1–§5 and §9–§41 are unique. Where another document cites §6/§7/§8, read the title in
> context — `AGENTS.md`'s "§7" means the data budget, while `v4-spec.md`'s "§8" means the
> retrofit. Renumbering was rejected because it would silently repoint existing citations.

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

### The data drive's mountpoint name moves (2026-12-01 -> 02)

`data/raw` and `data/processed` are symlinks to **`/media/chaana/Data/prosium/data/`**. On
2026-12-02 00:02 the drive came back mounted at **`/media/chaana/Data1`** instead (udisks2
automount; `sda1`, NTFS, the same volume). `/media/chaana/Data` was then a root-owned, near-empty
directory *on the SSD*, so every corpus path resolved to a nonexistent file and every job died
with a bare `FileNotFoundError: data/processed/fineweb_edu.jsonl`. `tools/collect/check_mount.sh`
detected it correctly (exit 1); nothing was written to the SSD.

Repaired by the user at ~05:48, mounting `sda1` back at `/media/chaana/Data`. Verified: guard
exits 0 (`ok: drive mounted, 60G free`), `data/processed/v5cache/` shows 21 buffers, and a real
mmap read of `fineweb_400mb.eval.npy` returns `(3156544,) uint8` of valid prose.

**Two code fixes came out of it, both worth keeping:**

- `data_v5.data_path()` / `cache_path()` fall back to `/media/chaana/Data1/prosium/data/processed`
  when the primary path is absent, so a renamed mount degrades to a working read instead of a
  confusing error. With the mount correct, root[0] wins and the fallback is dormant (verified:
  every corpus path now realpaths into `/media/chaana/Data/...`). The mount guard still governs
  anything that *writes* under `data/`.
- **`MixedCorpus._cache_write` had `d.mkdir()` outside its `try`**, so with a broken symlink it
  raised `FileExistsError` on the dangling link and **killed the run**, despite the comment that
  the cache is "optional, never fatal". Moved inside the `try`. This is the same class as the
  bare-`except` lesson in `AGENTS.md`: a best-effort path must not be able to abort the job.

Still open: the mount is held by udisks2 (`uhelper=udisks2`), so the placement may not survive
the next unplug/reboot. An fstab entry by UUID would make it persistent (the drive is `sda1`;
its UUID was not recorded here).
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

The loop reads only what the chunk *means*. It needs what the chunk *says*. The architectural
fix is a **byte lookback** — a learned summary of the W bytes before each boundary, handed to
the loop alongside the chunk state — so the loop has both.

**It has now been tested (`versions/v7-lookback/`, closed 2026-12-01) and it moves the needle
but not enough.** A ridge probe at n=2,000 reads the seed at R² **−0.004** (baseline) and
**+0.014** with the lookback: a real, reproducible improvement that is still three orders of
magnitude below the R² = 0.984 the same probe reaches from the byte embedding. The all-attention
control in that run was ill-conditioned (−0.487) and should not be quoted.

So the lookback is not the answer either, but it is the only intervention to date that moved the
reading in the right direction. The remaining untested step is the one that matters: re-measure
the pass curve once the loop can read — a flat curve only means something about the loop when
the loop has the operands.

---

## 14. The mastery ladder: stage 0 clears, once the gate stops measuring a distribution shift

Added 2026-12-01. `versions/v8-ladder/` has the full run log; this is the finding.

### The result

Stage 0 of the curriculum — apply one rule once to a three-digit seed, emit the answer only —
**passes its gate** at 32.8M parameters, 65 MB of curriculum data, 2,000 steps:

| checkpoint | exact, 800 held-out problems | Wilson 95% | invariance | verdict |
| --- | --- | --- | --- | --- |
| step 1,000 | 782/800 = 97.75% | 96.5–98.6% | 100% (n=247) | below the 99% bar |
| step 2,000 | **796/800 = 99.5%** | 98.7–99.8% | **99.6%** | **passed** |

`runs/ladder2/gate_stage0_step1000.json`, `.../gate_stage0_step2000.json`,
checkpoint `runs/ladder2/stage0-a0/ckpt_0002000.pt`.

The byte path can read three-digit operands out of a prompt and compute a one-step modular
arithmetic rule, on operands it has never seen. That is the first positive capability
measurement in this line of work, and it is the prerequisite every later rung needs.

### It took three splits to measure, and the first two were silent

The gate's whole job is to distinguish computing from remembering. Both early splits made that
distinction impossible while still returning a plausible number.

| split | what it removed from training | gate read | how it actually showed |
| --- | --- | --- | --- |
| contiguous 000–799 / 800–999 | hundreds digit 8–9 | 21.0% (CI 15.9–27.2) | 72% of errors correct on the last two digits, wrong only on the hundreds; every sampled error on an input with hundreds digit 8 |
| `seed % 5` | units digit 0 and 5 (`s % 5 == 0` *is* the units digit) | 2.6% (CI 1.7–4.0) and 5.4% (CI 4.0–7.2) | 58% of answers ended in 0 against 15% of targets; 40% were the correct answer rounded to the nearest ten |
| frozen random 20% | nothing structural | **99.5%** | — |

The second split was itself a fix for the first, which is the part worth remembering: the
correction reproduced the error one digit over, and read *more* convincing than the original
because its wrongness was smaller. A held-out accuracy between chance and the pass bar is not
evidence of learning until the held-out distribution has been shown to be the same
distribution.

Evidence files: `runs/ladder/probe_stage0_a0_errors.json`,
`runs/ladder/probe_stage0_a1_gate_errors.json`, `runs/ladder/probe_stage0_a1_train_errors.json`
(n=300 each, partitioned gate/train, per-example rows).

### Memorisation and generalisation are both real here

On the invalid split's checkpoint, the training partition read **300/300 exact** while the gate
read 5.4%. That pair is what a lookup table looks like — and it was also what a mis-split gate
looks like, so it could not be interpreted until the split was fixed. With the split fixed, the
same architecture reads 99.5% on held-out operands. Both statements hold: the model has
memorised the 8,000 training prompts *and* it computes on prompts it has not seen. Only the
second one is a capability, and only a correctly split gate can see it.

### The invariance test had the same problem, in the other direction

It compared `x+a n k` with `x+(a*k) n 01` — equal by construction, but at a depth-1 rung the
second form is a depth-3 chain that was never trained. Stage 0 read inv 0% for a structural
reason and would have failed the gate at 99.5% accuracy. The pair was changed to the same depth
and form as the rung trains (`x+7 seed S n k` vs `x+13 seed S-6k n k`), which is the right
instrument.

**That replacement shipped with a bug that invalidated every invariance number taken with it.**
The second prompt was composed as `... n 02⇛ ` instead of `... n 02 ⇛ ` — one missing
space — so the model was shown a format it had never seen. The readings were 99.6% at stage 0,
97% at stage 1 and 53% at stage 2, and none of them measured what they claimed: the first is
tolerance of a typo, the last two are that tolerance varying by rung. No valid invariance
measurement exists for v8 yet; the check is fixed and asserts its own format, and every
checkpoint has to be re-gated.

Both instrument defects — the split and the invariance pair — were found by printing raw
prompts and asking whether the prompt was in distribution, not by reading the accuracy number.

---

## 15. The v8 ladder: direct depth-2 composition reaches 97%, and does not transfer from chains

Added 2026-12-01. Raw record: `runs/ladder2/ladder.json`; consolidated:
`runs/ladder2/verdict.json`. Every number below is a gate at n=800 on the frozen-random
20% held-out seed split (`GATE_SPLIT_SEED = 778899`), with the invariance check on a
shifted-operand pair at the rung's own depth and form.

### The result

| rung | task | accuracy (Wilson 95%) | invariance | verdict |
| --- | --- | --- | --- | --- |
| 0 | one-step direct | 796/800 = **99.5%** (98.7–99.8) | 100% | passed |
| 1 | two-step **chain** | 800/800 = **100.0%** (99.5–100.0) | 100% | passed |
| 2 | two-step **direct** | 780/800 = 97.5% (96.2–98.4), retry 777/800 = **97.1%** (95.7–98.1) | 100% | **failed twice** |

Stalled at stage 2 after two attempts, which stops the ladder by its own rule. Rungs 3 and 4
never ran.

### What the failure is made of

Error taxonomy at the failing rung, 300 held-out depth-2 problems
(`runs/ladder2/probe_stage2a1_gate_errors.json`):

| category | count |
| --- | --- |
| exact | **293** |
| near miss (within ±9) | 4 |
| other | 3 |
| echoed the seed | 0 |
| applied the rule once instead of twice | 0 |

So the four hundred or so failures per thousand are arithmetic slips on a computation the model
is otherwise performing. This is not the failure the ladder was built to detect — it is not
"cannot compose two steps in one pass".

### The transfer test, and why it does not say what it was read as saying

**RETRACTED 2026-12-01, after an external review.** The numbers are real but the test is
invalid, and it is invalid in a way this project had already catalogued.

The checkpoint was asked `n 02 ⇛` — depth 2 in the *direct* form. It had never seen that
combination: stage 1 trains on `n 02 ⇝` (chain) plus 15% rehearsal of stage 0, which is
`n 01 ⇛`. Counted directly in the stage-1 training stream: **`n 02 ⇛` occurs 0 times**,
`n 02 ⇝` 7,727 times, `n 01 ⇛` 1,362 times. So `⇛` in this checkpoint's experience means
"apply the rule once", and it answered exactly that:

| prompt | model | one step | two steps |
| --- | --- | --- | --- |
| `x*4+1 seed 035 n 02` | 141 | **141** | 565 |
| `x+13 seed 807 n 02` | 820 | **820** | 833 |
| `x*3 seed 495 n 02` | 485 | **485** | 455 |
| `x+37 seed 187 n 02` | 224 | **224** | 261 |
| `x+13 seed 007 n 02` | 21 | 20 | 33 |

Four of five are the exact one-step answer. The model is not failing to transfer; it is
answering the question that operator meant in its training data. This is the defect class in
`AGENTS.md` — *a probe whose prompt never appeared in training* — and it removes the support for
"the two are separate circuits".

**Zero-shot transfer cannot be tested this way.** The fair version is a savings curve: how many
direct examples a chain-pretrained model needs to reach a given accuracy, against a model that
never saw chains. That has not been run.

What survives: trained *directly*, depth-2 composition reaches 97.1% (§15 table). Nothing in
this section establishes what chains do or do not give it.

### What this revises

Finding 7 reported **direct 1%, chain 95%** and was read as a capacity statement. The direct arm
there had never been trained on, and its prompts came from seeds the model had seen. With
pressure aimed at it, and a correctly split gate, the direct arm reaches **97.1%**, with perfect
invariance. So:

- **The direct form is not unable to compose two steps.** It reaches 97% and misses a 99%
  mastery bar on arithmetic precision.
- **But the capability does not transfer.** Training on chains produces a chain executor that
  scores 0.2% in direct form. The two are separate circuits, and only one of them was ever
  cheap to learn.

The pair of facts together is the interesting result: direct composition is *learnable but not
free*. It has to be trained for specifically, and it lands just short of mastery at this scale
and budget.

### Instrument corrections applied during this run

Three defects, all in the measurement rather than the model, all documented in `AGENTS.md`:

1. the seed split was contiguous, which removed the hundreds digit 8–9 from training (gate read
   21.0%);
2. the "fix" used `seed % 5`, which is a partition of the units digit (gate read 2.6% / 5.4%);
3. the invariance prompt was composed without a space before the operator, so every invariance
   reading on it measured tolerance of a malformed prompt (99.6% / 97% / 53%).

After all three were fixed: 99.5%, 100%, 97.1%, all with 100% invariance. The invariance column
in particular inverted twice — it read 0% for a structural reason at stage 0 under the old pair,
and 53% for a formatting reason at stage 2 under the new one — and both times it would have
supported the wrong conclusion.

### What the ladder cannot settle, and what to build next

The task family is affine, so depth-k composition has a closed form
(`f^k(s) = a^k·s + b·(a^k−1)/(a−1)`): a direct pass at depth k may be computing the closed form
rather than iterating, and the ladder cannot tell those apart. And the prompt never states the
function or the modulus — both must be induced — so the rule table remains memorisable and the
task is not a program-execution test.

Both are addressed by `versions/v9-prog/`: the prompt writes out the recurrence, the modulus and
every step (`n1=f(n0)%1000`), and the modulus is a prime near 100, 1000 or 10000 chosen per
document, so base-ten structure cannot be exploited and no two problems repeat.

---

## 16. v9 program task: 0.4% at 2,000 steps, and the failure is not about depth

Added 2026-12-01. Run `runs/v9-prog/run0` (2,000 steps, 65.5 MB, 32.8 M params, mixed
distribution over `a∈2..9, b∈0..99`, prime `M` from 9 values near 100 / 1000 / 10000, `n0<M`,
`k∈1..8`, direct form, fixed sampler). Gate file `runs/v9-prog/gate_step2000.json`.

### The result

**3/800 = 0.4%** exact on freshly drawn programs (Wilson 95% 0.1–1.1%). Per modulus band:
0.011 at `M≈100`, 0.000 at `M≈1000` and `M≈10000`. Per depth: 0.000 at k=1, 2, 3, 6, 7; 0.011
at k=4 and k=5; 0.009 at k=8 — all of which are three or fewer hits and therefore noise.

The important cell is **k=1 at 0.0%**. With one step there is no composition to fail, so the
shortfall is in reading the program and evaluating `a*x+b mod M` once. This is not a depth
finding.

Taxonomy over the 800 draws:

| class | count |
| --- | --- |
| other | 745 |
| near miss (within `a`) | 25 |
| echoed an intermediate value | 15 |
| consistent with using a different modulus | 12 |
| exact | 3 |

So the model emits numbers of the right shape and almost never the right number. The
`wrong_modulus` count of 12 is the only weak signal of structure: those are cases where the
emitted value is exactly what the right recurrence would produce under a different modulus,
which is a plausibility artefact at this accuracy rather than evidence of reading the modulus.

### The bpb floor says exactly where the model is

The exact-match number is nearly uninformative at 0.4%. The loss is much sharper, because the
document's entropy decomposes cleanly. For the generator's own distributions:

| component | bits/document |
| --- | --- |
| `a ∈ 2..9` | 3.00 |
| `b ∈ 0..99` | 6.64 |
| `M` (9 primes, average `log2 M`) | 13.30 |
| `n0 < M` | included above |
| `k ∈ 1..8` | 3.00 |
| **inputs only** | **25.78** |
| **final residue** (the only thing a computing model would have to work out) | **9.97** |

Mean document length is 87.9 bytes, so:

| | bpb |
| --- | --- |
| floor if the model **computes** the answer (inputs only) | **0.293** |
| floor if the model **cannot** compute (inputs + answer) | **0.407** |
| measured at step 2,000 | **0.412** |

The model is sitting on the "cannot compute" floor to within 0.005 bpb. It has modelled the
document perfectly — every random input byte at its entropy — and recovered **none** of the
answer's 9.97 bits. The 0.4% exact matches are noise around that: three hits in 800.

This is the useful instrument to carry forward. Exact match only becomes informative above a
few percent; bpb against a 0.293 floor moves continuously and tells you the moment the model
starts solving rather than formatting.

### Why this is still not a verdict on the task

2,000 steps at 65.5 MB is 2 bytes/parameter. The gap between 0.412 and 0.293 is large enough
that a longer run would either close it or fail to, and either answer is decisive. Concluding
"the model cannot execute a written program" from a run that has not yet started solving would
repeat the error this project keeps making in the other direction: reading a training-budget
artefact as a capacity statement.

### The loop, on a task where the operands are in the prompt

Ablation deltas (nats, negative = the path helps) and the inner stack's gradient share, from
the evaluation steps of this run:

| step | `abl` (delete everything above stage 0) | `compute` (loop → input) | `loop` (gate-zero, the clean one) | gradient share |
| --- | --- | --- | --- | --- |
| 199 | −0.0192 | −2.487 | −0.0011 | 3.03% |
| 399 | −0.0002 | −0.976 | −0.0005 | 1.49% |
| 599 | −0.0000 | −3.131 | −0.0070 | 1.06% |
| 799 | −0.0010 | −0.167 | +0.0001 | 0.45% |
| 999 | −0.0005 | −0.020 | +0.0000 | 0.28% |
| 1,399 | −0.0003 | −0.001 | −0.0000 | 0.24% |
| 1,799 | +0.0003 | −0.007 | +0.0000 | 0.26% |
| 1,999 | +0.0007 | −0.003 | −0.0001 | 0.24% |

Same shape as every previous loop result: load-bearing for the first few hundred steps
(`compute` = −2.49 nats at step 199, i.e. replacing the loop with its own input was expensive
then), then a passthrough by step ~1,000 and flat to the end. Gradient share falls 3.03% →
0.24%.

This is the first task in the project where the loop's input *does* contain the operands — they
are written in the prompt — and it still idles.

**This section originally read the `compute` = −2.49 at step 199 as "load-bearing early". That
was wrong, and an external review caught it.** The three logged deltas are:

| label | what it actually does | in-distribution? |
| --- | --- | --- |
| `abl` | zero the inner output — with the middle residual off, this deletes stage 1 *and* the loop | no, the decoder sees zeros |
| `compute` | replace the inner output with its raw input `z` | no |
| `loop` | zero the per-pass gates, output still passes through `out_norm` at the trained scale | **yes** |

So `compute` = −2.49 against `abl` = −0.019 and gate-zero = −0.001 does not mean the loop was
worth two and a half nats. It means handing the stage-1 decoder raw `z` is 130× worse than
handing it zeros — an out-of-distribution intervention measured, not lost computation. On this
run the loop was never load-bearing at any logged step: the gate-zero column moves −0.0011 →
−0.0001 over the whole run.

The `abl` column is the more important one. It is ~0 from step 399 onward and *positive* by the
end (+0.0007 at step 1,999): **the entire capped hierarchy — stage 1 and all twelve loop passes —
can be deleted for free.** That is the project's real open problem, and it is upstream of every
loop question. §15's headline is the same fact seen from another angle.

### What it does establish

- The task, the sampler fix and the gate all work end to end, with no held-out split needed
  (the support is ~10⁹; 400 draws gave 400 distinct problems).
- Nothing above stage 0 is in use by the end: `abl` is +0.0007 at step 1,999 (deleting stage 1
  and the loop *lowers* the loss slightly), against −0.0192 at step 199. The inner loop
  specifically never was: gate-zero moves −0.0011 → −0.0001.
- The program task gives the loop visible operands and it still does not use them. But see the
  section above for why this is not yet interpretable: the model has not learned the task
  either, so the loop was never given a working task to help with.

---

## 17. External review: nothing above stage 0 is in use, and the loop findings were measuring a discarded path

Added 2026-12-01, after a read-only review of the package (`docs/external-review.md`,
`docs/provenance.md`, `measurements/`). The reviewer had no GPU and no checkpoints; every claim
below was re-verified here against the code and the logs before being accepted.

### The defect the review found first

**The three logged ablation columns were mislabelled in this document and in
`docs/external-review.md` §5.** The code (`train_v5.py:962-964`) maps them:

| printed | JSON key | actually does | in-distribution? |
| --- | --- | --- | --- |
| `abl` | `inner_ablation_bpb_delta` | zero the inner output — with the middle residual off this deletes stage 1 *and* the loop | no |
| `compute` | `inner_compute_delta` | replace the inner output with its raw input `z` | no |
| `loop` | `inner_gate_zero_delta` | zero the per-pass gates; output still goes through `out_norm` at the trained scale | **yes** |

The two were swapped in the write-ups. That is not cosmetic: `abl` is *delete everything above
stage 0*, while `loop` is *the clean loop ablation*. Read correctly, the logs say something much
stronger than "the loop idles".

### What the corrected reading shows

v9 run0, the same numbers previously read as "load-bearing early":

| step | `abl` (delete above stage 0) | `compute` | `loop` (gate-zero) |
| --- | --- | --- | --- |
| 199 | −0.0192 | −2.487 | −0.0011 |
| 399 | −0.0002 | −0.976 | −0.0005 |
| 999 | −0.0005 | −0.020 | +0.0000 |
| 1,999 | **+0.0007** | −0.003 | −0.0001 |

Two things follow. First, the loop was **never** load-bearing here: the gate-zero delta is
−0.0011 at its best, and the pass curve is flat to four decimals from the first eval. Second,
by step 400 the *entire capped hierarchy* can be deleted for free, and by the end deleting it
slightly lowers the loss. `abl` ≈ 0 from step 399 onward is the same in the ladder run.

The `compute` = −2.49 at step 199 was previously read as "load-bearing early". It is 130× worse
than handing the decoder zeros, which is the signature of an out-of-distribution intervention,
not of lost computation. `abl` at that same step is −0.019: the loop cannot have been worth 2.5
nats when removing everything above stage 0 costs 0.019.

**So the project's central narrative — "load-bearing early, compiled away later" — was never
measured.** The early large numbers are damage from a broken decoder. What is measured is that a
path which is never listened to stops mattering, which is not the same claim.

### The v1 headline is invalid by the project's own rule

`versions/v1-two-stage-pass-through/README.md` reports **−4.1191** nats at step 999 with held-out
bpb 2.3658. The ablated loss is therefore 1.640 + 4.119 = **5.759 nats**, above the uniform floor
of ln(256) = **5.5452**. `versions/README.md` states the rule: a reading past the uniform floor
means the decoder broke, not that compute was removed. The first row of the loop-finding table is
that class of reading. The v1 run directories no longer exist, so it cannot be re-derived — it
can only be marked invalid.

### Three more code defects the review found, all confirmed

1. **The chain→direct "transfer" test is a prompt artifact.** The stage-1 checkpoint was asked
   `n 02 ⇛`; its training stream contains `n 02 ⇛` **zero** times, `n 02 ⇝` 7,727 and `n 01 ⇛`
   1,362. It answered the one-step value in four of five sampled prompts (141/565, 820/833,
   485/455, 224/261). This is `AGENTS.md`'s "probe whose prompt never appeared in training", and
   the claim it supported is retracted in §15.
2. **The pre/post framing blocks are one GDN layer each, not GGGA.**
   `inner_block_kinds("GGGA", "gdn", 1)` returns `["gdn"]`. They also miss the depth-scaled init.
3. **Per-stage LR multipliers were compounded.** `m *= lr_multipliers[i]` turns
   `(3.0, 1.7, 0.9)` into 3.0 / 5.1 / 4.59, inverting the intended ordering so the inner net
   trained at 4.59× base while the outer stack trained at 3.0×. The reference's `λ^s` is a
   stage label, not an exponent. **Fixed 2026-12-01**; every run before that date used the
   compounded version.

### Two further corrections, from the review's §5

**The pass curve cannot be flat-by-construction and evidence at the same time.** The loop's write
is renormalised to unit RMS (`write_norm`), so the size of each pass's increment is fixed by
construction — it cannot shrink. A convergence criterion built on "the increment stopped
shrinking" is therefore measuring a normalisation constant, and the pass-curve flatness reported
in §13 was read as evidence of convergence while `abl` was already ≈ 0. Once the model ignores the
inner stage, the pass curve says nothing about the loop. Every v3/v4/v5/v6 pass curve postdates
`abl` ≈ 0 and inherits that problem.

**The ablation instrument tests either computation or connectivity, never both.** Zeroing the
inner output removes the *path*, not the loop's arithmetic; replacing the output with its input
removes the arithmetic but hands the decoder something out of distribution. There is no single
ablation of this shape that isolates "what the loop computes". A resample ablation — permute the
inner outputs across positions, which keeps the distribution and destroys the correspondence —
is the missing instrument and has **not** been implemented.

### What follows

The loop is not the problem to solve first. **Everything above stage 0 is optional to this model**,
and each loop experiment was a modification to a component whose output the decoder had already
stopped using. The next version's success criterion should be `abl` moving away from zero on
prose at R = 1 — with no loop at all — before any further loop work.

The review's proposed remedy list is recorded in the review document itself; the first three
things to run are (a) re-report `abl` correctly on a ≥64 KB eval buffer, (b) the boundary-timing
audit (does a stage-1 boundary ever fall between the last operand and the first answer byte?), and
(c) zero the inner output and re-run the v8 gates, which would confirm that the 97.1% depth-2
result and the 0.4% v9 result are statements about an eight-block byte transformer.

---

## 18. Paper audit: the chunking maths is faithful; the window and LR claims were not

Added 2026-12-01 after an external review pointed out that our transcriptions had been checked
against the *repository* by eye rather than against the *paper*.

`experiments/train/verify_paper_equations.py` now re-implements every equation from
arXiv:2507.07955v2 independently and diffs it against our code. Current state: **13/13 checks
exact to floating-point tolerance.**

| paper | our code | status |
| --- | --- | --- |
| Eq. 4 `p_t = ½(1 − cos(q_t, k_{t−1}))`, `p_1 = 1`, `b_t = 1[p ≥ 0.5]` | `hnet.Router` | **was wrong**, now exact — see below |
| Eq. 5 smoothing EMA | `hnet_v5.smooth_chunks` | exact |
| Eq. 6 `c_t = p_t` if boundary else `1 − p_t` | `dechunk` | exact |
| Eq. 7 `STE(c) = c + stopgrad(1−c)` → forward 1 | `ste_weight` | exact |
| Eq. 8 `z̃_t = z̄_{Σ b}` | `chunk_fast` index | exact |
| Eq. 9 confidence-weighted upsampler | `dechunk` | exact |
| Eq. 10 ratio loss | `load_balancing_loss` | exact |
| Appendix C `λ^s` multiplies the base rate directly | `lr_multiplier_for` | **was compounded**, fixed |
| §2.1.2 `D^s → D^{s+1}` = append one shared trainable vector | `PadTo` | correct (single parameter) |
| §2.3 RMSNorm at the end of each component | `enc_norm`/`dec_norm`/`out_norm` | correct |

### Three deviations the eye missed

1. **Eq. 4's time index.** The paper compares the *current* query with the *previous* key:
   `cos(q_t, k_{t−1})`. Ours computed `cos(q_{t−1}, k_t)`. Under tied projections — every
   shipped run — this is invisible, because cosine is symmetric and `W_q = W_k`. It is wrong for
   any untied router, and it is exactly the kind of error that stays invisible because the
   configuration hides it. Fixed.
2. **Appendix C's `λ^s`.** The superscript is a stage label, not an exponent:
   `λ^0 = 2.0, λ^1 = 1.5, λ^2 = 1.0`, outer highest. We compounded the multipliers, getting
   3.0 / 5.1 / 4.59 — **inner highest**, the ordering inverted, so the inner net trained at
   4.59× base while the outer stack trained at 3.0×. Fixed; every run before 2026-12-01 used
   the compounded version.
3. **The aux-loss weight is published.** Section 2.2.3: "We fixed α = 0.03 in all experiments."
   Our weight matches; a code comment claimed the reference published none.

### And one claim that was wrong about both models

The docs asserted that the outer and middle stages "see only a local window, which is what makes
their chunking a genuinely local judgement". That is false twice:

- in the **reference**, `window_size` applies only to the `t`/`T` attention layers; the outer
  stages are mostly Mamba-2, whose state is unbounded;
- in **ours**, three of every four layers in a GGGA block are gated DeltaNet, also unbounded.

The window is a property of one layer type, not of a stage. Nothing in the code needed to
change — the *claim* about what the window buys was simply wrong, and it was load-bearing in the
argument that outer-stage chunking is local.

### The lesson

Three of these were invisible to a code review and one was invisible to a paper skim: the first
because the configuration masked it, the second because `λ^s` reads as an exponent, the third
because the code comment asserted the opposite of the paper, and the fourth because it was a
plausible-sounding consequence of a real config value. The runnable diff is the guard: it fails
loudly if any equation drifts again.

---

## 19. The hierarchy is not merely unused — it is architecturally unable to contribute

Added 2026-12-01, implementing the two free checks from the external review (§4 A2 and A3).

### A2: deleting everything above stage 0 costs 0.2% accuracy

The gate was re-run with the inner net's output replaced by zeros. With `middle_residual_off`,
that removes every route for stage-1 information to reach the stage-0 decoder, so what remains is
stage 0 alone. Same n, same prompts, same instrument that produced the headline numbers.

| rung | checkpoint | full model | stage 0 alone | lost |
| --- | --- | --- | --- | --- |
| 1 two-step **chain** | `stage1-a0/ckpt_0002000` | 399/400 = **99.8%** | 399/400 = **99.8%** | **0.000** |
| 2 two-step **direct** | `stage2-a1/ckpt_0002000` | 392/400 = 98.0% | 391/400 = 97.8% | **0.002** |

`runs/ladder2/gate_stage1_no_hierarchy.json`, `.../gate_stage2_no_hierarchy.json` (n=400 each;
the full-model column is the same checkpoint re-gated, and matches the n=800 numbers within
sampling error).

So the loss ablation (`abl` ≈ 0) was telling the truth, and it now holds in accuracy terms: **the
99.8% chain result and the 97.8% direct result are both produced by an eight-block byte
transformer at d=160.** The v8 ladder's headline is not a statement about the H-Net hierarchy.

### A3: and here is why — the loop computes once, before it sees the question

`probe_boundary_timing.py` asks the reviewer's question directly: for gate prompts, does a stage-1
boundary fall between the last operand byte and the position that predicts the first answer digit?

200 gate prompts, stage-2 checkpoint:

| | |
| --- | --- |
| stage-0 boundary in the answer window | **82%** (163/200) |
| **stage-1 boundary in the answer window** | **0%** (0/200) |
| bytes since the last stage-1 boundary at the prediction position | median **29** (the whole prompt) |
| stage-1 boundaries per prompt | median **1** |

A 30-byte prompt becomes **one** stage-1 chunk, whose boundary is at byte 0. The inner net
therefore runs exactly once per prompt — before any operand has been read — and its output serves
the entire prompt. The loop cannot contribute to the answer at *any* training budget on this task,
because by the time the question is complete its computation is 29 bytes stale.

That closes the loop on the last three findings. The decoder ignores the chunked path (`abl` ≈ 0),
deleting the path costs 0.2% (A2), and the reason is structural: nothing asks for a boundary where
the answer begins (A3). The 0.2% is not a training failure that more steps would fix.

### What this means for the project's reports

- The v8 chain/direct comparison is a **byte-transformer** result. It says nothing about H-Net,
  depth in weights, or the loop. Both "depth in tokens works" and "depth in weights partially
  works" must be re-attributed to stage 0 until a configuration exists where the hierarchy is
  load-bearing.
- The v9 program task has the same problem in a stronger form: its documents are 88 bytes, so a
  stage-1 boundary at byte 0 is even further from the answer.
- Every loop experiment in the project ran on a task where the loop's output was computed before
  the operands arrived. The ten "failed" variants were not ten tests of looping; they were ten
  variations tested against a path that could not be used.

The review's ordering is therefore right and now has evidence behind it: make the chunked path
carry loss at R = 1, on a task where a boundary can fall where the answer begins, before any
further loop work.

---

## 20. The loop is load-bearing where it cannot be bypassed: first positive loop result

Added 2026-12-01, implementing the external review's §4B ("test a loop where path and compute
cannot be separated"). Run: `runs/flat-pointer/`, 40,000 steps, 6.7 min, 1.1M params.

### The control model

Every loop result before this one is confounded, because the H-Net's decoder has a residual route
that does not pass through the loop — and §19 shows it takes it. This model removes the bypass
rather than arguing about it:

```
x = embed(tokens) + pos
for r in range(R):  x = x + gate[r] * block(norm(x))     # the only trunk; no chunkers, no skip
logits = head(norm(x))
```

Path and compute are the same thing: delete the block and there is no model. The question is not
"does ablation show the loop matters" (it trivially would) but **does more passes buy accuracy**.

### The task

k-hop pointer chasing over a permutation table written in the prompt, one letter per node:

```
a>k b>o c>f d>g ... p>m
s=j k=2 r=l
```

One hop is one attention lookup, so the sequential depth of the task is exactly `k`. Answer
position is a single letter; `k` is drawn per document, and **the pass count `R` is drawn per
batch**, so the pass curve is measured in distribution rather than by ablation.

### Result: passes needed = hops + 1

Accuracy at the answer position, 400 held-out documents, final checkpoint:

| hops `k` | R=1 | R=2 | R=3 | R=4 | R=5 | R=6 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.16 | **1.00** | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 0.13 | 0.24 | **0.90** | 0.88 | 0.88 | 0.88 |
| 3 | 0.15 | 0.15 | 0.36 | **0.89** | 0.89 | 0.89 |
| 4 | 0.16 | 0.16 | 0.15 | 0.40 | **0.88** | 0.88 |
| **overall** | 0.15 | 0.38 | 0.58 | 0.78 | **0.91** | 0.91 |

*The table above is `n = 400` and is superseded by the `n = 4,000` reading below.*

The staircase is exact: each additional pass buys exactly one hop, and accuracy jumps from chance
(1/16 = 0.06, and 0.15 as the marginal over the four depths) to ~0.9 at the pass count matching
the depth. One pass cannot do even one hop; two are needed for k=1, three for k=2, five for k=4.
Passes above `k+1` buy nothing.

### Correction (review 4): three of the statements above are wrong at `n = 4,000`

Re-evaluating the same 40k checkpoint at `n = 4,000` (the first 400 documents are the original
eval set, same seed) and printing the per-(k, R) cells broke three readings
(`runs/review4-checks/flat_pointer_40k_n4000/final_eval.json`):

| hops `k` | R=1 | R=2 | R=3 | R=4 | R=5 | R=6 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.19 | **1.00** | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 0.10 | 0.19 | **0.95** | 0.95 | 0.95 | 0.95 |
| 3 | 0.12 | 0.15 | 0.40 | **0.89** | 0.89 | 0.89 |
| 4 | 0.18 | 0.18 | 0.39 | 0.83 | **0.83** | 0.83 |
| **overall** | 0.18 | 0.39 | 0.58 | 0.78 | **0.89** | 0.89 |

- **"jumps from chance"** is wrong as written. Chance is 1/16 = 0.0625 for a uniform letter, but
  the model emits `k` (the token that follows the start letter in the prompt) 59–95% of the time
  at R = 1, so the R=1 numbers are an *echo of a neighbouring token*, not a guess between 16
  nodes. The echo rate rises with `k` (0.174 / 0.589 / 0.645 / 0.949 for k = 1..4), so the R=1
  floor is a layout artifact, not chance.
- **"the staircase is exact"** holds only up to k = 2. The one-short diagonal
  `acc(k, R=k)` is 0.19 / 0.40 / 0.39 for k = 2, 3, 4, not the near-chance 0.15 the `n = 400`
  table implies.
- **"~0.9 at the matching pass count"** is not flat: it is 1.00 / 0.95 / 0.89 / 0.83 for
  k = 1..4. The ceiling decays with `k`, and because the revisit share of the R = k+1 errors is
  only 4% / 11% / 20%, "the model revisits a node it has already seen" does not explain it.

### The offset, not the loop, was setting the ceiling — `start_at_end`

The review's diagnosis: the answer position holds `k=` immediately before the letter to predict,
so one attention hop is spent fetching the operand and the arithmetic needs `k+1`. `--prompt-format
start_at_end` ends the document on the start letter itself (`... s=j k=2 j`), removing the lag.
Same model, same 40,000 steps, same seed, same training distribution (both layouts appear in the
corpus):

| hops `k` | R=1 | R=2 | R=3 | R=4 | R=5 | R=6 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 0.12 | **1.00** | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | 0.12 | 0.54 | **1.00** | 1.00 | 1.00 | 1.00 |
| 4 | 0.17 | 0.17 | 0.58 | **0.99** | 0.99 | 0.99 |
| **overall** | 0.35 | 0.68 | 0.90 | **1.00** | 1.00 | 1.00 |

`runs/flat-pointer-ext/start-at-end-s1337/`, `n = 4,000`, 40,000 steps, seed 1337. **`acc(4, R=4) =
0.99`, against 0.83 in the standard layout and against 0.39 one pass short.** The pass staircase is
unchanged — `acc(k, R=k)` is 0.12 / 0.54 / 0.58, so passes still cost one more than the number of
hops — but the *ceiling* is gone: at `R >= k+1` the model is at 99.6–100% for every depth.

That is the pre-registered "passes compiled into fewer" criterion, and it passes in the direction
opposite to the one the section title claims: with the operand one hop nearer, **four hops are
reached in four passes at 99%, not five passes at 88%.** The residual failures at `R >= k+1` are
16/4,000 documents, and 5 of those 16 are on revisit documents (4/8 at k = 4). The `n = 400`
"staircase offset unexplained" caveat is answered: one pass per hop, plus one pass the layout
charged for.

### What this settles

- **"Loops compile away" is not a general fact.** With no bypass, the loop is the mechanism by
  which the model gets sequential depth, and the number of passes required tracks the task's
  sequential depth. The premise of the project — buy depth with passes — holds here.
- **Passes do not compile into fewer passes here.** The review's competing hypothesis — that a
  trained loop would learn to do `k` hops in fewer than `k+1` passes once it had a reason to —
  is not what happened, at either budget. What the layout fixed was the *ceiling*
  (0.83 → 0.99 at `R >= k+1` at 40k), not the *cost*; and at 200k the one-short cells rise to
  0.24 / 0.61 / 0.84 with `R = k+1` at a clean 1.00, so being one short is *cheaper* with training
  and still a real cost. The two claims are distinct and the review's thresholds test them
  separately for exactly this reason. See the 200k addendum below.
- **The problem is located in the hierarchy, not in looping.** In the H-Net the same block was
  applied twelve times to a path the decoder could ignore (§19: 0.2% accuracy cost to delete it).
  Ten failed variants were not ten tests of looping; they were ten variations on a component with
  no consumer.
- This is the first positive loop result in the project and the first clean one in either
  direction. It also validates the review's ordering: build a setting where the loop must be used
  before measuring whether it is.

### Caveats

Single seed, 1.0M params (961,542 — not 1.1M), synthetic task, run register: the `standard`-layout
staircase tops out at 0.83 for k = 4 at `R = k+1`; the `start_at_end` layout reaches 0.99–1.00 at
the same pass count. The `n = 400` table's 0.88 ceiling was the layout, not the model. Nothing here
says anything about prose, or about the H-Net, until item C gives the H-Net's chunked path a
consumer.

**Correction, 2026-12-01 (review 4).** This section originally read "0.88 for k ≥ 2" off a single
`n = 400` cell per k and called the offset unexplained. Per AGENTS.md, five points before a trend:
the per-(k, R) table at `n = 4,000` (above) is the record now, and the offset is measured, not
hypothesised.

### Addendum: 200,000 steps — the one-short cells were undertrained, the offset was not

The `start_at_end` arm was read at 40,000 steps, the same budget as the original run. The
pre-registered 5-seed sweep runs the `standard` layout for **200,000** steps, and at that budget the
one-short cells move:

| cell | `standard` 40k | `start_at_end` 40k | `standard` **200k** |
| --- | --- | --- | --- |
| `acc(2, R=2)` | 0.19 | 1.00 | 0.24 |
| `acc(3, R=3)` | 0.40 | 1.00 | **0.61** |
| `acc(4, R=4)` | 0.39 | 0.99 | **0.84** |
| `acc(k, R=k+1)`, k=2,3,4 | 0.95 / 0.89 / 0.83 | 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 |

(`runs/flat-pointer-ext/seed-1337/`, n = 4,000, seed 1337, 200,000 steps.) Two distinct effects, and
they must not be conflated:

- **The cost of being one short falls with training but is still real.** At 200k the `standard`
  layout reads 0.24 / 0.61 / 0.84 one short. That is not "passes compiled into fewer": 84% is the
  *one-short* cell matching the old *one-past* ceiling, and `R = k+1` is a clean 1.00.
- **The offset was not undertraining.** `start_at_end` is at 1.00 / 1.00 / 0.99 one short at only
  40k, while the `standard` layout at 5× the training is at 0.24 / 0.61 / 0.84. The layout does
  the work; steps do not substitute for it.

**A caution about the gates.** The final pass gates are `[0.048, 0.119, 0.317, 0.762, 1.527, 1.356]`
and a full six-pass forward reads `acc(1, R=6) = 0.998`, against `0.996` at R=2. Repeated passes
on a state that is already solved are **confirmed not to corrupt it**, so the six-pass forward is a
valid inference setting for this model. But the accuracy at `R` mixes "passes used" with "gate
magnitude", so `acc(4, R=4) = 0.84` is a statement about *this gate configuration*, not a law about
four passes.

### The 5-seed sweep (the `standard` layout, 200,000 steps)

The `standard`-layout staircase is now replicated on seeds 1337–1341
(`runs/flat-pointer-ext/seed-*/`, `n = 4,000`, ~34 min per seed). One-short and one-past cells:

| seed | acc(2,2) | acc(3,3) | acc(4,4) | acc(2,3) | acc(3,4) | acc(4,5) |
| --- | --- | --- | --- | --- | --- | --- |
| 1337 | 0.24 | 0.61 | 0.84 | 1.00 | 1.00 | 1.00 |
| 1338 | 0.41 | 0.66 | 0.76 | 1.00 | 1.00 | 1.00 |
| 1339 | 0.58 | 0.61 | 0.63 | 1.00 | 0.99 | 0.97 |
| 1340 | 0.21 | 0.64 | 0.85 | 0.99 | 1.00 | 0.99 |
| 1341 | 0.24 | 0.53 | 0.55 | 0.97 | 0.91 | 0.84 |
| **mean ± sd** | **0.34 ± 0.16** | **0.61 ± 0.05** | **0.73 ± 0.13** | **0.99 ± 0.01** | **0.98 ± 0.04** | **0.96 ± 0.07** |

**The cleanest statement of load-bearing is not in this table, because `k` and `R` are drawn
independently**: `acc(k=1)` as a function of `R` is a pass-count sweep at fixed task depth.

```
seed     k=1, R=1   R=2    R=3    R=4    R=5    R=6
1337       0.199   1.000  1.000  1.000  1.000  1.000
1338       0.192   1.000  1.000  1.000  0.998  0.998
1339       0.196   1.000  1.000  1.000  1.000  1.000
1340       0.182   1.000  1.000  1.000  1.000  1.000
1341       0.167   0.998  0.999  0.993  0.993  0.993
```

**0.167–0.199 at R=1 against 0.993–1.000 at R >= 2, in all five seeds**, with the same
checkpoint, the same documents and the same forward pass count as the only variable. That is the
strongest and least confounded form of the result.

What the sweep **does not** establish, stated because the earlier single-seed text leaned on it:

- **"Passes compile into fewer passes" is not established.** `acc(4, R=4) >= 0.85` holds in 3 of 5
  seeds (0.838 / 0.763 / 0.635 / 0.849 / 0.550), which is exactly the 3/5 the criterion allowed, and
  the spread (0.55–0.85) is larger than the margin. Report it as inconclusive, not as a pass.
- **One short gets *harder* with k**, not easier: 0.34 / 0.61 / 0.73 for k = 2 / 3 / 4. The
  40k reading of 0.19 / 0.40 / 0.39 was undertrained — more training moved the k=4 one-short cell
  from 0.39 to 0.73.
- **The residual ceiling is not cycles.** Revisit documents explain 0–33% of the `R >= k+1`
  errors across seeds, well below the pre-registered 80% bar, so the error taxonomy does not
  explain what the model misses.
- **The gates vary by seed and predict the outcome.** Final gates run from
  `[0.03, 0.08, 0.17, 0.35, 0.69, 0.35]` (seed 1341) to `[0.05, 0.12, 0.32, 0.76, 1.53, 1.36]` (seed
  1337). 1341 has the lowest `R = k+1` cells and is the only seed whose final gate is below its
  fifth. Accuracy at a given `R` therefore measures gate configuration as well as pass count, and
  any pass-count claim must report the gates next to it.

---

## 21. v10: removing the bypass holds the path, and the forward aux head fails its floor

Added 2026-12-01. Three arms, 5,000 steps each, prose (400 MB FineWeb cache), **51.54M / 50.00M /
51.58M params** (160/288/480, 12 inner layers, R=1), ablations on a fixed 64 KB held-out buffer.
`runs/v10-0`, `runs/v10-b`, `runs/v10-a`. (The exact counts are in
`runs/review4-checks/param_counts.json`; this section previously said 42.1M, which was wrong —
recounted from the checkpoints.)

Common configuration: no loop, no write norm, no orthogonal write, `--middle-residual-off`
(which removes *stage 1's* residual — stage 0 keeps its own byte-level residual, so `abl` is
still "what the chunked path adds on top of stage 0"), and a rate anchor on both stages.
Without the anchor stage 0 collapses to keep0 = 0 within a few steps, stage 1 receives a single
vector, and there is no chunked path to measure.

### The three arms

| arm | change | bpb @5k | `abl` @3k | `abl` @5k | verdict |
| --- | --- | --- | --- | --- | --- |
| v10-0 | control | **1.6098** | −0.0515 | −0.0603 | baseline |
| v10-b | forward next-8-bytes head on the stage-1 output | 1.6409 | −0.2605 | −0.2826 | **instrument failed** |
| v10-a | stage 0 demoted to a local codec (attn-only, window 16, 2+2 layers) | 1.7509 | −0.1587 | −0.2024 | passes, still growing |

For reference, the same instrument on v9 read **−0.0002**. Removing stage 1's residual is the
change that took the chunked path's contribution from ~0 to −0.06 / −0.20 / −0.28 across the three
arms, and it holds there instead of decaying to nothing.

**Correction (review 4).** This paragraph previously read "−0.05 — a **300×** change". The 300×
mixed two instruments: v9's −0.0002 was measured on a single 2 × 2,048-byte batch (the noise there
is ±0.003 nats), while the v10 numbers are the 64 KB fixed-buffer means above. −0.0603 ± 0.0018
against −0.06 is not a ratio worth quoting, and −0.0002 against −0.2023 is a ratio between two
different measurements. Read the four 64 KB deltas in the table instead; they are same-instrument
and carry SEMs.

**Correction (review 4), the `compute` / `gate_zero` claim.** The paragraph below ("past the
uniform floor for most of training in all three arms ... only become readable near step 5,000")
was asserted, not measured at step 5,000 for all three. Measured at step 5,000 on the shared 64 KB
buffer:

| arm | `gate_zero` | `compute` |
| --- | --- | --- |
| v10-0 | **−2.8235 ± 0.198** — past the floor | **−1.7733 ± 0.170** — past the floor |
| v10-a | −0.0217 ± 0.0018 | −0.0190 ± 0.0016 |
| v10-b | −0.0101 ± 0.0010 | −0.0079 ± 0.0008 |

So the degradation is **specific to the control arm**: in v10-0 both instruments break the decoder
at step 5,000 (a `gate_zero` reading of −2.8 nats means the gate is no longer doing what the
path's scale requires — the decoder had trained to depend on it), while in v10-a and v10-b they
are readable and small. The earlier sentence hid this by generalising across the three.

### v10-b's aux head cannot see the future from the chunk state

The head was the review's §4C.2 idea: predict the next J = 8 bytes after each chunk boundary
from the vector stage 1 returns for that chunk, weight 0.2, fixed horizon. Its training loss
never moved: **3.09 nats at step 499, 3.06 at step 4,999.**

The review's sanity floor is that the head must beat the offset-conditional byte marginal, or
else the head is broken and `abl` may not be read. It does not:

| offset | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| head CE | 2.655 | 3.124 | 3.006 | 3.009 | 3.036 | 3.024 | 3.022 | 3.027 |
| marginal | 2.529 | 3.002 | 2.888 | 2.888 | 2.929 | 2.915 | 2.919 | 2.930 |

**Correction (review 4).** The table above is the old probe, whose marginal was a *histogram fitted
on the same 400 MB buffer the head was scored on* — so the head need not have lost to it by much
for that reason. The corrected instrument fits the marginal on a disjoint 1 MB slice and scores
both out of sample (`runs/v10-b/probe_next_head_oos.json`, `--align next_chunk`):

| offset | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| head CE | 2.655 | 3.124 | 3.006 | 3.009 | 3.036 | 3.024 | 3.022 | 3.027 |
| marginal (out of sample) | 2.670 | 3.155 | 3.027 | 3.034 | 3.062 | 3.050 | 3.044 | 3.048 |
| gain | +0.015 | +0.031 | +0.021 | +0.024 | +0.026 | +0.025 | +0.022 | +0.021 |

The head now *beats* the out-of-sample marginal at every offset, by 0.015–0.031 nats
(7,178–7,203 positions per offset). **Both readings say the same thing and the verdict does not
change:** gains of two to three hundredths of a nat against a model whose next-byte loss is 1.143
nats are noise-level information. The head is not broken — it is decoration, and the review's rule
stands: `abl` may not be read for v10-b as a measure of the chunked path's value.

The first control attempt was invalid: it fed the *trained* head the byte embedding, a source the
head had never trained on, so its failure said nothing. The decisive test was to fit a fresh
MLP head on the stage-1 output with its own optimiser — 29,005 (state, target) pairs, 80/20
split, 1,500 steps, held-out scored:

```
offset-conditional marginal (best constant predictor): 3.0740 nats
  step 1500   train 3.0556   held-out 3.0868   ABOVE marginal
```

It converges **to** the marginal and never through it. The state genuinely does not contain the
next eight bytes; the head was not undertrained or under-capacity. That is the forward-direction
twin of §16 and of v7-recon's backward failure — asking the chunk state for the future fails the
same way as asking it for the past. The review's hypothesis was that the *direction* was the
problem. It is not.

v10-b's `abl` is therefore unreadable and is not counted as a success anywhere.

### v10-a passes, at a price

Crippling stage 0 — attention-only, window 16, two encoder and two decoder layers, ~64-byte
reach — moves `abl` to −0.20 and it is still growing at step 5,000 (−0.1587 → −0.1757 →
−0.1907 → −0.2024 over the last four evals). It costs 0.14 bpb against the control.

**Confound, stated plainly — corrected and dropped.** This said v10-a is "50.0M parameters against
the control's 42.1M, because attention layers carry more weights than the GDN layers they
replace". Both halves were wrong, and the parameter recount above is what caught it:

- the control is 51,535,790 (51.54M) and v10-a is 50,002,070 (50.00M), so v10-a has **1.53M fewer**
  parameters, not ~7.9M more — the direction was backwards;
- **a GDN layer is the heavier mixer, not the lighter one.** Per layer at d = 160 (v10-0's
  `dec.0`/`enc.0` against v10-a's), GDN is 5 projections (q 20,480 + k 20,480 + v 40,960 + g 40,960
  + o 40,960 = 204,800 weights + norm), while attention is a fused qkv 76,800 + o 25,600. The 1.53M
  saving comes from **4 layers → 2+2 layers per stack** (a quarter of the depth), which is worth
  more than the mixer swap.

So v10-a reaches `abl` −0.20 *smaller* and *shallower* than the control. There is no parameter
confound to explain away; if anything the comparison is unfair in the other direction.

### The instruments degrade in **the control arm**

In v10-0, `compute` and `gate_zero` are past the uniform floor for most of training (−9.6 and
−10.9 at step 1,499) and are still past it at step 5,000 (−1.77, −2.82; table above). Per the rule
in `versions/README.md` those mean the decoder broke, not that computation was removed.

In v10-a and v10-b they are readable at step 5,000 and small (−0.008 to −0.022). So the
degradation is a property of the control, not of the arm design: v10-0's decoder learned to
depend on the inner path's exact output, and deleting it — even keeping shape and scale — breaks
the model. That is consistent with `abl` being small there (−0.06): the path is *cheap to remove
at the margin* but *load-bearing in distribution*. In v10-a, where stage 0 was demoted, the
path is readable on all four instruments.

The limitation is narrower than stated above and worse in a different way: for the control arm,
the instrument that survives is the crude one (`abl`), because the two refined ones are measuring
a broken decoder.

---

## 22. v11: the added passes open, plateau, and buy nothing

Extended v10-a's checkpoint from R = 1 to R = 3 with `extend_passes.py`: `gate[0]` and
`loop_pos[0]` copied, `gate[1:]` zero-initialised, everything else loaded exactly. The review's
assertion holds:

```
loss at R=1 (original checkpoint)   : 1.52745795
loss at R=3 (extended, gates zeroed) : 1.52745795
|difference| = 0.000e+00
```

So the new passes are an exact no-op and can only open if they pay. Trained on with the pass
count drawn uniformly from 1..3 per micro-batch, against a control continuing at R = 1 from the
same checkpoint.

### The gates opened

| step | gate[0] | gate[1] | gate[2] | bpb | `abl` |
| --- | --- | --- | --- | --- | --- |
| 5,499 | 0.986 | 0.0053 | 0.0048 | 1.8106 | −0.1811 |
| 5,999 | 0.984 | 0.0101 | 0.0082 | 1.7950 | −0.1933 |
| 6,499 | 0.980 | 0.0117 | 0.0105 | 1.7799 | −0.1946 |
| 6,999 | 0.979 | 0.0121 | 0.0115 | 1.7488 | −0.2142 |
| 7,499 | 0.979 | 0.0124 | 0.0113 | 1.7200 | −0.2300 |
| 7,999 | 0.979 | — | — | 1.7006 | −0.2439 |

This is the first time an added pass has moved off zero in this project — the mechanism the
review proposed for avoiding the old zero-gate failure (gate 0.02 → 2% gradient) works: while
pass `r` was the only pass it trained freely, and the new ones started at exactly zero.

But they **plateau at ~1.2%** of pass 1's magnitude. They opened over the first 1,500 steps and
then stopped. Whether they contribute anything is the open question, and at 1.2% of the
increment they are small by construction.

### bpb against the control: a tie

Both arms resumed from the same checkpoint at step 5,001 and ran 3,000 steps on the same data.

| step | R=3 (random passes) | R=1 (control) | difference |
| --- | --- | --- | --- |
| 5,499 | 1.8106 | **1.8025** | +0.0081 |
| 5,999 | 1.7950 | **1.7932** | +0.0018 |
| 6,499 | 1.7799 | **1.7794** | +0.0005 |
| 6,999 | **1.7488** | 1.7499 | −0.0011 |
| 7,499 | **1.7200** | 1.7203 | −0.0003 |
| 7,999 | 1.7006 | **1.6983** | +0.0023 |

Final `abl`: R=3 −0.2439 against the control's −0.2546.

**Two extra passes, opened and trainable, buy nothing.** The differences oscillate within
±0.008 bpb and the control wins three of six evals including the last one. The gap is smaller
than the noise between adjacent evals of a single run.

### Why this is the negative the review asked for

Every earlier loop failure was confounded: the path was ignored (§19: deleting it costs 0.002
accuracy), so "the loop idles" could always be answered with "it was never used". Here the inner
stage is load-bearing underneath (`abl` −0.24, against −0.0002 in v9), the new passes started as
an exact no-op and were free to open, and they opened to 1.2% of pass 1 — then stopped, and the
loss did not care.

So the statement is narrow and, this time, attributable: **at 50M parameters on prose, adding
passes to a load-bearing inner stage does not buy held-out performance.** It is not "loops can
never work" — §20 shows a loop carrying sequential depth where it cannot be bypassed. It is that
the extra passes here had nothing left to compute, which is what the flat pass curve says.

**Caveats.** Single seed per arm; 3,000 steps after a resume, with a fresh optimiser (Adam
moments reset, so both arms start the segment at the same disadvantage — it cancels, but the
segment is not a continuation in the strict sense); and the gates plateaued rather than
collapsing, so a longer run could in principle open them further. What is measured is that they
had not opened usefully by step 8,000.

### Correction (review 4): the noise bar, measured with a second control

The paragraph above compared **one** run (R=3) against **one** control (R=1) and read a 0.008 bpb
spread as the noise. One replicate per arm cannot estimate a noise bar. `runs/v11-r1-s2` is the
same configuration as `runs/v11-r1` with `--seed 1338` (script:
`experiments/train/run_v11_r1_s2.sh`; 50,002,070 params, same as v11-r1):

| step | v11-r1 (R=1) | v11-r1-s2 (R=1, seed 1338) | v11-r3 (R∈{1,3}) | diff(r1, r1-s2) | diff(r1, r3) |
| --- | --- | --- | --- | --- | --- |
| 5,499 | 1.8025 | 1.8033 | 1.8106 | 0.0009 | 0.0082 |
| 5,999 | 1.7932 | 1.7954 | 1.7950 | 0.0022 | 0.0018 |
| 6,499 | 1.7794 | 1.7840 | 1.7799 | 0.0046 | 0.0005 |
| 6,999 | 1.7499 | 1.7516 | 1.7488 | 0.0018 | 0.0011 |
| 7,499 | 1.7203 | 1.7211 | 1.7200 | 0.0008 | 0.0003 |
| 7,999 | 1.6983 | 1.7003 | 1.7006 | 0.0020 | 0.0023 |
| **mean / max** | | | | **0.0020 / 0.0046** | **0.0024 / 0.0082** |

The measured run-to-run bar is **0.002 bpb mean, 0.005 max** across the last 3,000 steps. The R=3
arm differs from the control by 0.0024 mean / 0.0082 max — the same size as two controls differ
from each other. **The "tie" above was right, and it is now a measured tie rather than an
assumed one.** No claim in this section should be quoted as a difference smaller than ~0.005 bpb.

`run_v11_r1_s2.sh` also states the resume convention explicitly: `start = ck["step"] + 1` is
deliberately unchanged from v11-r1 so the two runs share resume dynamics. That is a known
asymmetry with a fresh run — both arms carry it, so it cancels in the comparison and does not
cancel in the absolute bpb.


---

## 23. v12: 1-stage local codec clears T9 Item 3 at 22M params, while prose pass gains remain small

Added 2026-12-02 (`versions/v12-1stage-loop/`). Tests whether removing stage 1 (`--n-stages 1`) — so the looped inner net sits directly behind `v10-a`'s `2+2` `window=16` stage-0 local byte codec — connects the working dynamic encoder with the working `flat-pointer` loop mechanism.

### Step 1 — Synthetic chunked pointer chasing (cold-start negative)

Four runs of `experiments/train/chunked_pointer.py` (`~31` min total) isolated three facts:

- **Pad-diluted router anchor (`runs/step1-chunked-pointer`, 1.27M, 25k steps):** Computing ratio/rate loss over trailing `\n` pad bytes made `keep0 = 0.185` on padded tensors correspond to `0.308` on real document bytes (`ent_split = 0.604`, `acc = 0.002`).
- **Tied Stage-0 router symmetry defect (`runs/step1b-chunked-pointer-12ent`, 1.27M, 30k steps):** Fixing the unpadded `doc_mask` aligned train/eval `keep0` (`0.179` / `0.172`) and made the inner net load-bearing (`resample` `+0.549` nats), **but** a tied router (`cos(u_t, u_{t-1}) < 0`) double-fires around single-byte delimiters (`|z|o|ra|>`, `s|aba|:t|ali|`, `ent_split = 0.430`), scrambling rules across chunks (`acc = 0.19` flat across `R=1..6`). Stage 0 must remain untied (`router_tie_outer = False`).
- **Cold-start saddle point (`runs/step1c-oracle-delims`, 1.28M, 20k steps; `runs/step1d-oracle-k2`, 3.36M, 15k steps):** Even with oracle delimiter boundaries (`ent_split = 0.000`, `colon_hit = 1.000`), `d_outer = d_inner = 256`, `prompt_weight = 0.0`, `lr_mults = 1.0,1.0,1.0`, and `max_k = 2`, Stage 0's active `residual_proj` (`s0_res = 1.874`) settles onto the 12-entity uniform guess floor (`ans_ce = 0.437`, `acc = 0.13` flat `R=1..4`) and ignores the loop (`gate_zero = +0.0000`, `resample = +0.0001`).

### Step 2 — 400 MB FineWeb prose (5,000 steps, seed 1337, 64 KB fixed buffer)

All runs use `n_stages=1`, `d_outer=160`, untied stage-0 router (`2+2` `window=16` attn, `chunk_rate_weight=0.5` on stage 0, `keep0 ~ 0.22–0.23`), `inner_pattern=A`, `pre=0, post=0`, `gate_init=1.0`:

| arm | run | params | `d_inner` / `L` / `R` | trainer bpb @4999 | 64 KB `full_bpb` | `abl` (nats) | `gate_zero` (nats) | `resample` (nats) | `n6 − n1` (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **2A** | `runs/step2-1s-L2-R1` | 21.96M | 960 / 2 / 1 | **1.6376** | 1.6885 | `−0.4406 ± 0.0082` | `−1.7312 ± 0.0143` | **`−0.2646 ± 0.0152`** | — |
| **2B** | `runs/step2-1s-L2-R6` | 21.96M | 960 / 2 / 1..6 | 1.7045 | 1.7482 | `−0.3587 ± 0.0045` | **`−1.7661 ± 0.0106`** | **`−0.0976 ± 0.0072`** | `−0.00138 ± 0.00035` |
| **2C** | `runs/step2-1s-L12-R1` | 20.78M | 384 / 12 / 1 | 1.6384 | **1.6818** | `−0.4325 ± 0.0062` | `−1.1583 ± 0.0119` | **`−0.2426 ± 0.0116`** | — |
| **2B-norm** | `runs/step2b-1s-L2-R6-norm` | 22.27M | 960 / 2 / 1..6 (`proj+state_norm`) | 1.7511 | 1.7995 | `−0.5508 ± 0.0056` | `−0.3985 ± 0.0072` | `−0.0165 ± 0.0026` | `+0.00096 ± 0.00028` |

*(No ablation loss exceeds the `5.5452` uniform floor.)*

### What this settles

1. **T9 Item 3 is cleared decisively.** Removing stage 1's 9 GDN layers puts the inner net directly on the critical path: `resample` jumps from `−0.0211` (`v11-r1`) / `−0.0158` (`v10-a`) to **`−0.0976`** (`2B`) and **`−0.2646` / `−0.2426` nats** (`2A` / `2C`), with `gate_zero` at **`−1.766` / `−1.731` / `−1.158` nats** and `18.8–29.0%` gradient share. All three 21–22M baseline models beat 50M `v10-a` (`1.7509` bpb) on FineWeb.
2. **Training with `R ∈ 1..6` (`PadTo`, `L=2`) creates a 12:1 pass-1 norm spike and does not yet beat `R=1` at 5k steps.** In `step2-1s-L2-R6` (`pass_norms.json`), pass 1 explodes from `init_rms = 0.400` to `|step| = 14.67` (`|m| = 14.68`), leaving passes 2..6 with `|step| = 1.05..1.26` (`cos_prev = 0.9966..0.9981`). While `n6 − n1 = −0.00138 ± 0.00035` nats is statistically real (`3.9σ`, monotonic through `n5`), it is ~0.002 bpb, and `step2-1s-L2-R1` (`1.6376`) + `step2-1s-L12-R1` (`1.6384`) beat `step2-1s-L2-R6` (`1.7045`) because `R ∈ 1..6` trains pass 1 under `1/sqrt(32)` init scaling while forcing it to handle `R=1` batches.
3. **Post-update `RMSNorm` (`--inner-proj --inner-state-norm`) creates a fixed-point attractor.** In `step2b-1s-L2-R6-norm`, pass 1 emits `|step| = 14.79` into unit `RMSNorm` and passes 2..6 emit `|step| ≈ 14.0` parallel to it (`cos_prev = 0.99990`, `rel_move = 0.0139`), degrading FineWeb bpb to `1.7511`, dropping `resample` to `−0.0165`, and flipping the pass curve to `+0.00096 ± 0.00028` nats.
4. **Entity chunking in 1-stage:** At stage-0 resolution (`~4.57` B/chunk), `probes_v5.name_split` reports `word_stage0 = 1.0` and `name_stage0 = 0.946–1.000` (subword granularity); coarse single-chunk names (`1.3%` split in §5c) were a property of stage 1 (`~37` B/chunk).


---

## 24. v13: 1-stage local codec + fixed-R loop with `--inner-write-norm` delivers the first confound-free prose looping win

Added 2026-12-04 (`versions/v13-write-norm-loop/`, goal tracker `docs/archive/goals/v13-depth-loop-goal.md`). Eliminates three confounds left open in §23: (1) width-mismatched `2A` vs `2C`, (2) `R=1` readout pressure under `random_passes=1,6`, and (3) `v12 2B-norm`'s post-update `RMSNorm` hypersphere collapse.

### Step 1 — Initial width-matched probe (`d_inner=512`, 400 MB FineWeb, 5,000 steps, seed 1337)

`runs/v13-1s-d512-L1-R1` (`4,226,464` params) and `runs/v13-1s-d512-L6-R1` (`18,813,344` params) both cleared T9 Item 3 (`gate_zero −1.0143` / `−1.2672`, `resample −0.0984` / `−0.1139` nats), **but** 18.8M `1B` saw only `~8.7 B/param` in 5,000 steps and crossed `1A` only at step 3,499 (`1.6840` vs `1.7043` trainer bpb; `1.7252` vs `1.7460` on 64 KB `fineweb_400mb.eval.npy`), leaving a `−0.0203` bpb depth gap below the pre-registered `≥ 0.05` bpb yardstick gate.

### Step 2 & Step 2b — Width-matched 15,000-step suite (`d_inner=384`, 492 MB FineWeb from `fineweb_11500mb`, seed 1337)

All runs use `--n-stages 1 --d-outer 160 --d-inner 384`, untied `2+2` `window=16` Stage-0 attention (`chunk_rate_weight=0.5`, `stage0_downsample=4.57`), `inner_pattern=A`, `pre=0, post=0`, `gate_init=1.0`, `lr=3e-4`, `lr_mults=3.0,1.7,0.9`. Arm B (`L=6, R=1`) and Arms C/D/E (`L=1, R=6` fixed) share the exact same `1/sqrt(20)` init depth scaling in `hnet_v5.py`. Uniform floor `5.5452` nats on `fineweb_11500mb.eval.npy` (64 KB); negative = path helps.

| arm | run | params | `L` / `R` / option | trainer bpb @14999 | 64 KB `full_bpb` | `keep0` / `p0_std` / `p0_thr` | `gshare` | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) | `n6 − n1` (nats) |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **A** | `runs/v13-ov-d384-L1-R1` | 2,931,360 | `1 / 1 / —` | `1.5959` | `1.6445` | `0.217` / `0.187` / `0.194` | 18.85% | `−1.1368 ± 0.0169` | `−0.6013 ± 0.0108` | `−0.1580 ± 0.0098` | — |
| **A-wn** | `runs/v13-ov-d384-L1-R1-wnorm` | 2,931,360 | `1 / 1 / write_norm` | `1.5873` | `1.6369` | `0.207` / `0.247` / `0.157` | 30.15% | `−0.3240 ± 0.0087` | `−0.1781 ± 0.0065` | `−0.2920 ± 0.0117` | — |
| **B** | `runs/v13-ov-d384-L6-R1` | 11,045,280 | `6 / 1 / —` | **`1.5153`** | **`1.5701`** | `0.223` / `0.313` / `0.030` | 30.81% | `−1.2656 ± 0.0155` | `−0.8078 ± 0.0158` | `−0.3288 ± 0.0171` | — |
| **C** | `runs/v13-ov-d384-L1-R6-fixed` | 2,933,280 | `1 / 6 / —` | `1.5793` | `1.6265` | `0.216` / `0.255` / `0.098` | 28.38% | `−1.3828 ± 0.0134` | `−0.9032 ± 0.0107` | `−0.1413 ± 0.0100` | `−0.9102 ± 0.0088` |
| **D** | `runs/v13-ov-d384-L1-R6-wnorm` | 2,933,280 | `1 / 6 / write_norm` | **`1.5451`** | **`1.5988`** | `0.222` / **`0.312`** / **`0.033`** | **39.72%** | **`−1.1321 ± 0.0146`** | **`−0.6563 ± 0.0124`** | **`−0.3476 ± 0.0165`** | `−0.5859 ± 0.0124` |
| **E** | `runs/v13-ov-d384-L1-R6-mix` | 2,933,281 | `1 / 6 / input_mix` | `1.5901` | `1.6408` | `0.212` / `0.241` / `0.110` | 26.89% | `−1.2147 ± 0.0158` | `−0.8115 ± 0.0138` | `−0.1281 ± 0.0100` | `−0.8182 ± 0.0129` |

*(Arm E added scalar `input_mix_logit` learning `α = 0.21468` in `hnet_v5.py`.)*

### Per-Pass Norm Traces (`experiments/train/probe_pass_norms.py` on `ckpt_0015000.pt`)

| arm | `init_rms` | `step_rms` (p1..p6) | `m_rms` (p1 → p6) | `cos_prev` (p1..p6) | `rel_move` (p1 → p6) | `gate_corr_vs_0` |
| --- | ---: | --- | --- | --- | --- | --- |
| **C (`fixed`)** | `0.59069` | `0.98 → 0.59 → 0.66 → 0.88 → 2.56 → 4.98` | `1.11 → 8.49` | `0.62 → 0.94 → 0.80 → 0.92` | `1.66 → 1.22` | `[+0.04, −0.53, −0.69, −0.68, −0.66]` |
| **D (`wnorm`)** | `0.54334` | **`1.04 → 1.03 → 1.08 → 1.15 → 1.25 → 1.30`** | **`1.10 → 5.07`** | `0.30 → 0.65 → 0.88 → 0.96 → 0.98 → 0.99` | `1.92 → 0.33` | **`[+0.48, +0.76, +0.74, +0.73, +0.44]`** |
| **E (`mix`)** | `0.60763` | `0.80 → 0.99 → 1.02 → 1.41 → 2.79 → 5.33` | `0.94 → 9.83` | `0.55 → 0.93 → 0.82 → 0.92` | `1.31 → 1.00` | `[+0.04, −0.54, −0.69, −0.73, −0.73]` |

### What this settles

1. **Confound-free prose looping win (`A → A-wn → D`):**
   - **Yardstick (`A → B`):** 11.05M `L=6, R=1` beats 2.93M `L=1, R=1` by **`−0.0807` bpb** trainer (`−0.0743` bpb 64 KB), clearing `≥ 0.05` bpb.
   - **`--inner-write-norm` alone (`A → A-wn`):** `−0.0086` bpb trainer (`−0.0076` bpb 64 KB), ~17% of `A → D`.
   - **Pure `R=1 → R=6` looping (`A-wn → D`):** **`−0.0422` bpb** trainer (`−0.0381` bpb 64 KB) — **83% of Arm D's win**, clearing `≥ 0.03` bpb and closing **58.6%** of `A-wn → B` (`63.0%` of `A → B`) trainer bpb (**57.1%** / **61.4%** 64 KB) with `1,920` extra parameters (`3.77×` smaller than Arm B, `6×` fewer inner layers).
2. **Looping sharpens both the inner trunk and Stage-0 dynamic router.** Going `A-wn → D` lifts `gate_zero` `3.5×` (`−0.3240 → −1.1321`), `compute` `3.7×` (`−0.1781 → −0.6563`), `resample` to **`−0.3476 ± 0.0165`** nats (above 11M Arm B's `−0.3288`), `gshare` to `39.72%`, and Stage-0 router sharpness from `p0_std = 0.247 / p0_frac_thr = 0.157` to **`0.312 / 0.033`** (matching Arm B's `0.313 / 0.030`).
3. **Normalizing the write increment (`--inner-write-norm`) vs the state (`--inner-state-norm`) vs `--inner-input-mix`:** Without write normalization, both plain fixed `R=6` (`C`) and unnormalized scalar input injection (`E`, `--inner-input-mix`) suffered Pass 5–6 update explosion (`step_rms = 4.98 / 5.33`, anti-correlated late gates `−0.53..−0.73`) and closed only `20.6%` / `7.3%` of the gap. Normalizing `delta` alone (`rms_norm(delta)`) keeps every pass well-scaled (`step_rms = 1.04..1.30`, positive gate correlations `+0.44..+0.76`) while avoiding `v12 2B-norm`'s hypersphere fixed-point collapse.

### Step 3 — Downstream Baselines, Diagnostics & Frozen Harnesses (`runs/v13-step3/`)

1. **Arm D full per-pass curve (`experiments/train/probe_v13_diag.py`, 64 KB `fineweb_11500mb.eval.npy`, `n=32` windows):**
   - `R=1..6` losses (nats / bpb): `1.69413 (2.4441)` → `1.50452 (2.1706)` → `1.23072 (1.7756)` → `1.14296 (1.6489)` → `1.11664 (1.6110)` → `1.10820 (1.5988)`.
   - Adjacent deltas (`n{r} − n{r-1}` ± SEM): `−0.18962 ± 0.00549` (`z=−34.5`), `−0.27380 ± 0.00710` (`z=−38.5`), `−0.08777 ± 0.00306` (`z=−28.7`), `−0.02632 ± 0.00116` (`z=−22.7`), `−0.00844 ± 0.00087` (`z=−9.7`). **94.1%** of the `R1→R6` reduction (`−0.55118 / −0.58594` nats) lands by Pass 4, though Passes 5–6 remain statistically nonzero (caveat: fixed-`R=6` truncation mixes lost compute with readout distribution mismatch).
2. **1-stage novel entity handling (`runs/v13-step3/wp1/entity_handling.json`):**
   - Stage 0 splits 9-byte words and invented names at subword granularity (`word_stage0 / name_stage0` = `0.681 / 0.846` A-wn, `0.901 / 1.000` D, `1.000 / 1.000` B, `n=91`).
   - `recall500` margins are near zero (`+0.0035`, `+0.0058`, `+0.0044` nats/byte); invented mention-1..5 curves stay flat (`2.867→2.887` A-wn, `2.596→2.530` D, `2.659→2.749` B); continuation re-emission is `0/18` across all three arms (`Vaelthorn` `0/6`).
3. **Warm-start `chunked_pointer.py` (`fixed12`, 8,000 steps, seed `1337`, `n=1000` eval):**
   - All three arms stalled at the `0.430` nats/byte `fixed12` uniform+`start`-echo saddle (analytical 12-entity uniform floor `0.4451` nats/byte): overall acc `0.190` [0.167, 0.216] (`A-wn`), `0.188` [0.165, 0.213] (`D`), `0.191` [0.168, 0.217] (`B`); `k=1..4` ≈ `0.07–0.08 / 0.217 / 0.171 / 0.288` matching `start`-echo permutation fixed-point rates.
   - Warm-start preserved load-bearing inner compute (`gate_zero d_ce = −0.4432 / −1.4137 / −2.1893`; `resample d_ce = −1.2655 / −0.1668 / −0.9047`; `gshare = 10.40% / 12.77% / 4.65%`) and clean entity boundaries on `A-wn` (`ent_split = 0.097`, `colon_hit = 0.981`) and `D` (`0.184`, `0.781`) vs `B` (`0.957`, `0.293`), while `s0_res_rms` (`0.975 / 0.892 / 0.840`) captured the floor. A `D` diagnostic with `prompt_weight=0.0, max_k=1, lr=5e-4, lr_mults=0.3,1.0,2.0` (`cp-D-diag-pw0-k1`, 4k steps, `n=500`) collapsed to constant `'kela'` (`acc = 0.082`, `ans_ce = 0.442`, `resample d_ce = +0.0001`).
4. **Frozen RPG NPC bark eval harness & matched SFT (`runs/v13-step3/rpg_data/`, `rpg_eval/`):**
   - Disjoint split (`build_rpg_split.py`, `SPLIT_SEED=778899`, train `1337` `n=9,000`, eval `4242` `n=540`): zero text/prompt/entity/tuple leakage.

| arm | base `bark_bpb` (zero-shot) | SFT `bark_bpb` (`ckpt_best`) | `fact_bpb` | `gz` / `rs` (nats, `<5.5452`) | `gshare` | sampled `fmt` / `grd` / `strict` [95% CI] | greedy `strict` | `slot` / `para` (sampled) | accent (ref `75.0%`) | `d2` / `rep_3` (sampled) | post-SFT FineWeb 64 KB bpb |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| **A-wn** (`2.93M`) | `2.2202` | `1.1964` (`@500`) | `2.0536` | `−0.8714` / `−1.2935` | `33.82%` | `99.1%` / `36.7%` / `36.3%` [32.4, 40.4] | `37.4%` | `34.3%` / `8.1%` | `16.7%` | `0.241` / `0.150` | `2.6450` |
| **D** (`2.93M`) | `2.1788` | `1.1151` (`@750`) | `2.2924` | **`−2.4944`** / `−1.4551` | **`44.71%`** | `97.8%` / **`45.4%`** / **`44.8%`** [40.7, 49.0] | **`46.5%`** | **`46.3%`** / **`18.0%`** | **`35.6%`** | **`0.288`** / **`0.054`** | `3.0443` |
| **B** (`11.05M`) | `2.1617` | **`1.0169`** (`@500`) | **`1.9452`** | `−2.2491` / **`−1.5984`** | `37.92%` | `98.9%` / `43.3%` / `43.3%` [39.2, 47.6] | `45.4%` | `37.0%` / `16.2%` | `27.8%` | `0.280` / `0.193` | `2.4513` |

   - **Key RPG SFT takeaways:** Arm D closes **70.8%** of the zero-shot `A-wn→B` `bark_bpb` gap and **45.3%** post-SFT, while **outperforming 11M Arm B on strict grounding (`44.8%` vs `43.3%` sampled; `46.5%` vs `45.4%` greedy), slot pass (`46.3%` vs `37.0%`), accent fidelity (`35.6%` vs `27.8%`), and repetition (`rep_3 = 5.4%` vs `19.3%`)**. On SFT-D's RPG pass curve (`pass_curve`), Passes 5 and 6 remain helpful (`−0.07675 ± 0.00289` and `−0.01313 ± 0.00157` nats). All three arms scored `0/128` on 3-field unseen `rumor`/`gossip` paraphrase barks, and pure SFT without pretraining replay forgot FineWeb (`+0.88` to `+1.45` bpb).
   - **Sample viewers & training hook:** `experiments/train/sample_panel.py` + `experiments/train/prompts/prose_panel.json` (wired into `train_v5.py` via `sample_full_forward`) and `experiments/train/render_rpg_html.py` write standalone HTML viewers (`benchmarks/samples/v13/v13_prose_samples.html`, `benchmarks/samples/v13/rpg_bark_samples.html`). On the 12-prompt prose panel (`temp=0.8, top_p=0.92`), all three base models produce grammatical English (`distinct-2 = 0.892 / 0.904 / 0.903`, `rep_3 = 0.000`), while greedy decoding loops (`rep_3 = 1.000`, `distinct-2 = 0.254 / 0.377 / 0.328`).


---

## 25. v14: Inner-Net Topology, KV Sharing & Prelude–Core–Coda Sweep

Added 2026-12-04 (`versions/v14-inner-topology/`). Locks the final inner-net topology before `v15` scaling across a 5-arm pretraining (`15k` steps / `492` MB FineWeb, seed `1337`, `--inner-write-norm` ON everywhere) + replay-controlled RPG SFT matrix, accelerated by a zero-math-change GB10 speedup pass (`WP 0.5`).

### Plumbing & GB10 Throughput Pass (`WP 0` + `WP 0.5`)

- **Framing-block depth scaling (`experiments/train/hnet_v5.py` `_init_weights`):** Fixed `n2` to add `+ 2 * (cfg.inner_pre_blocks + cfg.inner_post_blocks)` for `n_stages in (1, 2)`, ensuring `v14-pcc` (`pre=1, L=1, R=4, post=1`) and `v14-iso` (`pre=0, L=3, R=2, post=0`) share identical `n2 = 20` (`std = 0.02 / sqrt(20) = 0.004472`), 100% `WindowedAttention` mixers, and parameter parity (`6,178,080` vs `6,177,312`, `Δ = 768`).
- **Pretraining replay cures looped-SFT forgetting (`experiments/train/sft_rpg.py --replay-frac 0.15`):** Mixing `15%` random `fineweb_11500mb.train.npy` sequences into each RPG SFT step (`loss_lm = 0.85 * loss_rpg + 0.15 * loss_fw`, RNG `np.random.default_rng(seed + 7919)`) on `v13` Arm D (`runs/v14/sft-D-replay15`) cut post-SFT FineWeb 64 KB forgetting by **92%** (`3.0443 → 1.7154` bpb, `+0.1166` vs `+1.4455` bpb) while improving `bark_bpb` (`1.1151 → 1.0361`) and preserving sampled strict grounding (`44.8%`).
- **Zero-math-change GB10 speedup (`348.0 → 122.1 ms/step`, `94.2 → 268.3 KB/s`, `2.85×` benchmark / `~3.5×` wall-clock `89 → 25 min`):**
  1. `experiments/train/smooth_triton.py`: Fused FP32 Triton forward + exact reverse-pass backward for `smooth_chunks` (`max|dx| = 0.00`, `max|dz| <= 4.77e-7`, `rel_err(dp) <= 1.88e-7` across edge cases `p=1.0`/`p=0.0`, zero NaNs).
  2. Trash-slot `chunk_fast` / `chunk_start_probs` in `hnet_v5.py`: Eliminates `keep.nonzero(as_tuple=True)` host-device sync (`max|d_logits| = 0.00`, `max|d_grad| <= 2.68e-9` FP32 fwd+bwd on `v14-proj` & `v14-kv`).
  3. `FlexWindowedAttention` enabled for `window >= 16` when `T >= 128` and `T % 128 == 0` (`max|dy| = 2.68e-7`, `max|dx| = 4.37e-10` FP32 at `T=2048, w=16`).
  4. `train_v5.py`: `torch.set_float32_matmul_precision("high")`, `AdamW(..., fused=True)`, `--batch-size 16 --grad-accum 1 --eval-batches 5`, and `--compile` (`model.inner.compile(dynamic=True)`).
  *(Caveat vs `v13` Arm D: `bs=16, ga=1` averages `ratio_loss` over 32 KB vs 8 KB per micro-batch, and `train_v5.py` trainer eval covers 5 vs 20 batches; the frozen 64 KB `probe_abl_64k.json` and 540-row `eval_rpg_barks.py` numbers are identical across `v13` and `v14`.)*

### Pretraining (`15k` steps FineWeb) + Replay-Controlled RPG SFT (`--replay-frac 0.15`)

| Arm | Variant (`runs/v14/...`) | Params | 64 KB `full_bpb` | `resample` (nats) | `pass_norms` `step_rms` | RPG `bark_bpb` / `fact_bpb` | RPG sampled / greedy `strict` | RPG `slot` / `accent` / `rep_3` | Post-SFT 64 KB FineWeb |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | ---: |
| **D (no replay)** | `v13-ov-d384-L1-R6-wnorm` | 2,933,280 | `1.5988` | `−0.3476 ± 0.0165` | `1.03..1.30` | `1.1151 / 2.2924` (`@750`) | `44.8%` / `46.5%` | `46.3% / 35.6% / 0.054` | `3.0443` |
| **D (replay15)** | `v13-ov-d384-L1-R6-wnorm` | 2,933,280 | `1.5988` | `−0.3476 ± 0.0165` | `1.03..1.30` | `1.0361 / 2.2548` (`@1250`) | `44.8%` / `45.4%` | `45.4% / 39.4% / 0.050` | `1.7154` |
| **v14-proj** | `v14-d384-L1-R6-wn-proj` | 3,056,320 | `1.5941` | `−0.3349 ± 0.0200` | `1.00..1.19` | `0.8791 / 1.7405` (`@1000`) | `42.0%` / `44.4%` | `39.8% / 35.6% / 0.078` | `1.7343` |
| **v14-R4** | `v14-d384-L1-R4-wn` | 2,932,512 | **`1.5772`** | `−0.5614 ± 0.0238` | `1.03..1.25` | **`0.6183 / 1.3068`** (`@1750`) | `44.6%` / `42.6%` | `49.1% / 47.2% / 0.093` | `1.6914` |
| **v14-kv** | `v14-d384-L1-R6-wn-kv8` | 2,933,280 | `1.5941` | `−0.3674 ± 0.0202` | `1.03..1.22` | `0.9440 / 2.0349` (`@1750`) | `43.9%` / `44.8%` | `48.1% / 37.8% / 0.074` | `1.6999` |
| **v14-pcc** | `v14-d384-pre1-L1R4-post1-wn` | 6,178,080 | `1.5803` | `−0.3958 ± 0.0208` | `1.00..1.03` | `0.8950 / 1.8923` (`@1000`) | `42.8%` / `44.4%` | `40.7% / 38.9% / 0.144` | `1.7059` |
| **v14-iso** | `v14-d384-L3-R2-wn` | 6,177,312 | **`1.5342`** | **`−0.6427 ± 0.0237`** | `1.15..1.18` | `0.6933 / 1.5608` (`@1500`) | **`45.4%` / `46.7%`** | `48.1% / 62.8% / 0.085` | **`1.6161`** |

### Gate Verdicts & Locked `v15` Architecture

1. **`--inner-proj` (`v14-proj` vs `D`) → REJECT:** Missed `0.005` FineWeb gate (`1.5941` vs `1.5988`, `−0.0047` bpb; tied `v14-kv`) and dropped RPG strict (`−0.9 pp` greedy / `−2.8 pp` sampled). Keep `PadTo`.
2. **`R=4` vs `R=6` (`v14-R4` vs `D`) → ADOPT `R=4`:** Beats `D` by `−0.0216` bpb on 64 KB FineWeb (`1.5772` vs `1.5988`; `−0.0169` bpb vs same-regime `v14-kv`/`v14-proj`), cuts RPG `bark_bpb` (`0.6183`) and `fact_bpb` (`1.3068`), and holds sampled strict within `−0.2 pp` (`44.6%` vs `44.8%`).
3. **Shared-Memory KV (`v14-kv` vs `D`) → PASS & ADOPT (`--loop-kv-sharing --loop-local-window 8`):** Beats `D` on FineWeb (`−0.0047` bpb) and holds RPG strict within `≤ 1.0 pp` (`−0.6 pp` greedy / `−0.9 pp` sampled) while cutting decode loop KV cache from `R×` to `~1.1×`.
4. **Prelude–Core–Coda (`v14-pcc` vs `v14-iso`) → DECISIVE REJECT (`pre=0, post=0`):** Uniform whole-stack looping (`v14-iso`, `L=3, R=2`) beats iso-parameter `v14-pcc` across every metric (`−0.0461` bpb FineWeb `1.5342` vs `1.5803`, beating `11.05M` Arm B `1.5701`; `+2.6 pp` sampled / `+2.2 pp` greedy strict; `62.8%` vs `38.9%` accent; `+0.0818` post-SFT FineWeb forgetting).

**Sources:** `runs/v14/{v14-*,sft-*,rpg_eval/sft_*.json}`, `benchmarks/samples/v14/*`, `runs/v13-step3/rpg_eval/sft_D.json`. Recommended `v15` (`48.66M` params): `--n-stages 1 --d-outer 256 --d-inner 896 --inner-layers 5 --inner-loops 4 --inner-pre-blocks 0 --inner-post-blocks 0 --inner-write-norm --inner-gate-init 1.0 --inner-pattern A --loop-kv-sharing --loop-local-window 8 --flex-attention --compile`.

---

## 26. `v15` (`48.66M`) GB10 Compute-Saturation Upgrade & Roofline

Added 2026-12-05 ([`benchmarks/v15-gb10-roofline/README.md`](../benchmarks/v15-gb10-roofline/README.md)). Upgrades training saturation on the locked `v15a` (`48,661,632` params) architecture before launching multi-hour pretraining:

- **Local BF16 GEMM ceiling (`bench_gb10.py`):** `95.88` TFLOP/s (`8192³`), `70.14` (`28672×896×3200`), `68.93` (`28672×896×2176`, actual inner SwiGLU), `39.44` (`131072×256×640`, actual Stage-0 SwiGLU) at sustained `2307 MHz` (`87.6 W`, `3003 MHz` max, zero throttling).
- **Compiler & numeric upgrades:** Upgraded `smooth_triton.py` to `torch.library.triton_op` (`opcheck` + parity clean), eliminated all `HNetV5ByteLM` graph breaks (`graph_count=1, graph_break_count=0` under `fullgraph=True`), added `--compile-scope`/`--compile-mode`/`--ffn-align`, fixed BF16 residual propagation under `--no-residual-fp32` (`+13%` at `bs=16`), and added `--flex-kv-sharing --chunk-bucket 128` after `torch.profiler` showed `22.0%` GPU time in explicit-mask SM80 Cutlass `efficient_attention` (`3.1×` faster per call).
- **Peak safe operating point (`C2-flexkv128-bs64`):** `bs=64` (`128 KB/step`), `mode="default"`, `--no-residual-fp32`, `--flex-kv-sharing --chunk-bucket 128` hits **`124.3 KB/s`** (`1054.22 ms/step` median, `38.78 TFLOP/s` = **`56.3%` of actual inner FFN roof**, `37.23 GB` PyTorch, `65.15 GiB` Host RAM; `bs=96` crossed the `88 GiB` stop at `111.27 GiB` and dropped to `105.9 KB/s`). `torchao` Float8 ran `-20.3%` slower (`99.0 KB/s`) and MXFP8 was unsupported on `sm_121a`.
- **500-step stability & exact `--resume`:** `stab-bf16` beat `stab-fp32` on 64 KB FineWeb (`2.1151` vs `2.1267` bpb, `resample −0.0461` vs `−0.0221`, `n4−n1 −0.20038` vs `−0.14433` nats) with bounded `probe_pass_norms` (`step_rms ≈ 1.004–1.007`) at `105.3 KB/s` steady trainer throughput (`~22.2 h` projected for `8 GB` locally). Fixed `--resume` (`start = int(ck["step"])`, full RNG + `_mult` restoration): verified `0.000e+00` loss difference at first resumed step `100`.
- **Width vs depth (`v15a-wide` `256/1024, L=4, R=4, 50.02M` vs `v15a` `256/896, L=5, R=4, 48.66M`):** Although `v15a-wide`'s isolated `28672×1024×2432` inner FFN GEMM reached `76.70` TFLOP/s (`+11.3%` vs `68.93`), controlled `bs=64` roofline throughput fell `−11.9%` (`109.5` vs `124.3 KB/s`, `67.72` vs `65.15 GiB` Host RAM), trainer steady throughput gained only `+4.27%` (`109.75` vs `105.26 KB/s`, `< +5%`), and 500-step `stab-bf16-wide` trailed `stab-bf16` on 64 KB FineWeb (`2.1209` vs `2.1151` bpb, `+0.0058`), `eval@499` (`2.2207` vs `2.2168`), `resample` (`−0.0348` vs `−0.0461`), and `n4−n1` (`−0.15935` vs `−0.20038` nats). **Verdict: Keep `v15a` (`256/896, L=5, R=4`).**

---

## 27. `v15a` (`48.66M`, `60k` Steps / `7.86 GB`) WSD Pretraining, Cooldown & Entity/Loop Diagnostics

Added 2026-12-06 ([`benchmarks/v15a/README.md`](../benchmarks/v15a/README.md), [`benchmarks/samples/v15a/v15a_prose_samples.html`](../benchmarks/samples/v15a/v15a_prose_samples.html)). First multi-hour (`23h 25m`) pretraining run on the locked `v15a` architecture (`48,661,632` params, `--lr 3e-4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `0` NaNs / `0` alarms):

- **LN-EPUB corpus & pre-launch calibration:** Single-pass audit/packing (`tools/collect/pack_ln_pretrain.py`) produced a strict series-level `98/2` split (`2,688` vols / `494` series; train `951,993,843 B`, eval `19,273,796 B`, stratified `64 KB` eval slice). `bs=64` LR sweep selected `--lr 3e-4` (`2.1011` 64 KB bpb vs `2.1151` at `2e-4`; `4.5e-4` DNF @ step `226`), and `expandable_segments:True` cured bucket-fragmented unified memory (`55.36` vs `92.46 GiB` in `76`-step verification; `89.56` / `78.74 GiB` max live host RAM across Phases 1 and 2).
- **WSD `75/25 → 35/65` cooldown (`48k → 60k`) improves both domains:** Held-out trainer eval bpb dropped on FineWeb (`1.2027 → 1.1644`) and LN-EPUB (`1.2426 → 1.1641`). Frozen 64 KB `probe_abl.py` confirmed **`−0.0349` bpb on FineWeb (`1.2432 → 1.2083`)** and **`−0.0887` bpb on LN-EPUB (`1.2411 → 1.1524`)** (`past_uniform_floor == False` everywhere), while `resample` reached `−1.0182 ± 0.0437` (FineWeb) and **`−1.4014 ± 0.0175`** nats (LN-EPUB).
- **4-pass loop keeps strengthening through step `60k`:** Unlike smaller 2-stage runs that idled, `n4 − n1` grew monotonically from `−0.235` (`4k`) → `−0.481` (`20k`) → `−0.727` (`48k`) → **`−0.88057 ± 0.02432` nats on FineWeb** and **`−1.01898 ± 0.01280` nats on LN-EPUB** at `60k`, with every single pass statistically helpful (`R=4` adj Δ `−0.10089` `z=−27.9` FineWeb, `−0.09545` `z=−35.6` LN-EPUB) and bounded `probe_pass_norms` (`init_rms=0.24585`, `step_rms=0.614..1.562`, `cos_prev=[0.197, 0.534, 0.896, 0.916]`).
- **Emergent long-range recall & mention compression without Stage-0 word-level chunks:** `name_split` stays subword-level at Stage 0 (`word0=1.000, name0=1.000` on `n=91` FineWeb / `n=82` LN-EPUB), yet `v15a-60k` jumps from `v13` (`recall500 +0.0058`, flat mention `1→5`, `0/18` re-emission) to **`+2.560 / +2.562 / +2.469` nats/byte unseen-entity recall at `200 / 500 / 1000` bytes** (`74–77%` surprise reduction on FineWeb; `+2.568 / +2.250 / +1.878` on LN-EPUB), **`12.76×` mention `1→5` surprise drop on invented names** (`2.984 → 0.234`, and `5.86×` on nonsense `5.170 → 0.883`), and **`8/18` (`44.4%`) exact invented-name re-emission** (`Mirielle 5/6`, `Kaelen 3/6`, `Vaelthorn 0/6`, up from `3/18` at `48k`), alongside fluent `400`-byte nucleus-sampled prose/dialogue (`distinct-2 = 0.895` at `48k`, `0.884` at `60k`).

---

## 28. `v15a-cm` (`48.66M`, `48k → 60k → 72k`) `code + math` WSD Branch vs. Prose-Only `v15a-60k`

Added 2026-12-07 ([`benchmarks/v15a-cm/README.md`](../benchmarks/v15a-cm/README.md), [`benchmarks/samples/v15a-cm/ab_samples_bal_minp.html`](../benchmarks/samples/v15a-cm/ab_samples_bal_minp.html)). Resumed `runs/v15a-phase1/ckpt_0048000.pt` through a `45/20/20/15` mid-training phase (`48k → 60k`, `lr=3e-4`, `code_6000mb` + `math_4000mb`, `0%` `synth_math`) and `45/35/10/10` linear cooldown (`60k → 72k`), matching `131,072` B/step (`0` NaNs, `0` alarms):

- **Batch-size memory interaction on source code:** `code` produces substantially higher Stage-0 chunk counts (`mean=763.2`, `p99=1497`, `max=1618` per `2,048`-byte window vs FineWeb `max=716`). Under `bs=64`, a single outlier code sequence pushed padded `chunk_bucket=128` inner activations to `86.0 GB` peak (`94.5 GiB` host RAM); switching to `--batch-size 32 --grad-accum 2` halved peak footprint (`46.4 GB` max GPU, `55.89 GiB` max host RAM) at `70.0–76.1 KB/s`.
- **Cross-domain gains without FineWeb forgetting:** Frozen 64 KB `probe_abl` at `72k` dropped **FineWeb from `1.2083` (`v15a-60k`) to `1.1990` bpb (`−0.0093`)**, held **LN-EPUB at `1.1748` bpb** (despite only `35%` vs `65%` LN cooldown), and cut **Code `1.6489 → 0.7802` bpb** and **Math `1.6563 → 1.1229` bpb** (`past_uniform_floor == False` everywhere), with `resample = −2.6179` (Code) and `−2.3746` nats (Math).
- **Stronger 4-pass loop & mixed entity shifts:** Loop depth became even more load-bearing after `code+math` (`n4 − n1`: **`−1.03340 ± 0.02721` nats FineWeb** and **`−1.24274 ± 0.01319` nats LN-EPUB**, vs `−0.88057 / −1.01898` in `v15a-60k`; `gshare=46.82%`; bounded pass norms `step_rms=0.618..1.665`). `re_emission` rose on familiar (`6/18 → 11/18`) and nonsense strings (`1/18 → 7/18`, `13.74×` mention drop) while staying at `7/18` on invented names; `recall500` gained on LN-EPUB (`+2.250 → +2.261`, `+1.878 → +2.200` at `1000 B`) while easing slightly on FineWeb (`+2.562 → +2.192`).
- **Coherence takeaway (`bal_minp`):** Factual/historical prompts stayed markedly more on-topic and `rep-3` fell (`0.667 → 0.500`), confirming `code+math` helps register grounding, while mid-continuation semantic slips show `48.66M` capacity/architecture (Stages 2–3) remains the primary bottleneck.

---

## 29. `v16` Stage 2 — Stage-0 Hybrid `GatedDeltaNet + Attn` (`GA`) Unlocks `−0.141` bpb & `5.5M`-Param In-Context Recall Without Bypassing the Loop

Added 2026-12-07 ([`benchmarks/v16-stage0-mixers/README.md`](../benchmarks/v16-stage0-mixers/README.md), [`benchmarks/samples/v16-stage0-mixers/s0_samples_bal_minp.html`](../benchmarks/samples/v16-stage0-mixers/s0_samples_bal_minp.html)). Controlled 5-arm `v13`-scale ablation (`d_outer=256, d_inner=384, L=1, R=6`, `15,000` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `--compile --compile-scope inner`, `mamba-ssm 2.3.1` / `v2.3.2` Triton SSD built via `tools/hnet_ref/build_mamba.sh` and hard-guarded in `mixers.py`):

- **`S0-GDN-Hyb` (`GA`, `1×GatedDeltaNet + 1×Attn(w=16)` per Stage-0 enc/dec, `5.51M`) clears every gate decisively:** Cuts 64 KB FineWeb `full_bpb` by **`−0.1414` bpb** vs `S0-A` (`1.3970` vs `1.5384`), running at `209.2 KB/s` (`82.1%` of `S0-A`, `max_ram=13.77 GiB`) with sharp routing (`keep0=0.226`, `p0_std=0.289`, `p0_frac_thr=0.055`).
- **Why hybrid `GA` beats pure recurrent Stage 0 (`S0-GDN`, `S0-M2`) on loop preservation:** Pure `S0-GDN` (`G`, `6.04M`: `1.4256` bpb, `−0.1128`) and pure `S0-M2` (`G`, `5.65M`: `1.4552` bpb, `−0.0832`) both improved prose loss cleanly, **but weakened inner-loop necessity (`resample = −0.1072` and `−0.1542` nats vs `S0-A`'s `−0.2313`)**, failing the `<= −0.25` bypass gate. Interleaving `GatedDeltaNet` with local `window=16` attention (`S0-GDN-Hyb`) flipped this: `resample` strengthened to **`−0.2708 ± 0.0146` nats**, `n6 − n1` steepened `2.44×` to **`−0.71940 ± 0.01242` nats** (`R=6 z=−9.0`), `gshare` hit `36.39%`, and `probe_pass_norms` stayed bounded (`step_rms=1.002..1.150`). `S0-M2-Hyb` (`GA` Mamba-2, `5.31M`) gained little (`1.5269` bpb, `−0.0115`) and lost entity recall (`0/18`).
- **5.5M-param emergent entity consolidation & recall:** Behind `S0-GDN-Hyb`, Stage-0 word splitting dropped from `0.901` (`S0-A`) to **`0.374`** (`62.6%` whole common words in 1 chunk), **`recall500` jumped from `+0.003` (`S0-A`) to `+1.473` nats/B**, invented-name `mention 1→5` dropped **`125×`** (`2.627 → 0.021` vs flat `2.603 → 2.774`), and spontaneous invented re-emission hit **`15/18` (`83.3%`, `Vaelthorn 4/6`)** vs `0/18` in `S0-A` (pure `S0-GDN`: `+0.965`, `14/18`; `S0-M2`: `+0.577`, `5/18`). Adopt `--stage0-pattern GA --stage0-window 16 --mixer-kind gdn` as the Stage-0 backbone for Stage 3.

---

## 30. `v16` Stage 3a — Qwen4-Inspired Byte Engram at Stage-0 Exit (`E1-Stage0`) Cuts `−0.032` bpb & Boosts In-Context Entity Recall Without Slowing Training

Added 2026-12-07 ([`benchmarks/v16-engram/README.md`](../benchmarks/v16-engram/README.md), [`benchmarks/samples/v16-engram/engram_samples_bal_minp.html`](../benchmarks/samples/v16-engram/engram_samples_bal_minp.html)). Controlled 2-arm placement ablation (`E1-Stage0` vs `E2-Inner`) in `experiments/train/engram.py` behind the locked `S0-GDN-Hyb` backbone (`d_outer=256, d_inner=384, L=1, R=6`, `15,000` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `--compile --compile-scope inner`). `ByteEngram` hashes causal suffix byte n-grams `(2,3,4,6)` (`2` heads each = `8` prime-modulo tables totaling `262,353 × 32 = 8,395,328` `_no_weight_decay` weights + `132,864` active projection/gate/Conv1d weights; total `14,035,920` params vs `5,507,728` baseline) using RMSNorm Q/K sigmoid gating and zero-init causal depthwise `conv1d(k=4)` (`init_diff = 9.69e-07`, `causal_diff = 0.00e+00`):

- **`E1-Stage0` (`engram_mode="stage0"`, injected after `stage0.enc[0]`) wins cleanly over `E2-Inner`:** Cuts 64 KB FineWeb `full_bpb` by **`−0.0321` bpb** (`1.3649` vs `1.3970`, clearing the `<= 1.3670` quality bar; trainer `heldout_fineweb_bpb = 1.3602`, `−0.0439`) at **`190.4 KB/s`** (`91.0%` of baseline, only `9.0%` throughput cost, well inside `< 15%`), `max_mem_peak_gb = 5.0 GB`, `max_ram_gib = 13.77 GiB`. Conversely, chunk-boundary `E2-Inner` (`engram_mode="inner"`, `198.1 KB/s`) reached only `1.3921` bpb (`−0.0050` bpb, failing the `>= 0.03` gate) and degraded entity recall because Stage-0 byte positions missed intra-chunk n-gram priors.
- **Whole-name chunking & `16/18` entity re-emission:** `E1-Stage0` dropped Stage-0 proper-noun splitting from `0.967` (`S0-GDN-Hyb`) to **`0.758`** (keeping `"Vaelthorn"` in 1 Stage-0 chunk), lifted `recall @ 200 / 500 / 1000 B` to **`+2.232 / +1.723 / +0.622`** (`+0.251` over `S0-GDN-Hyb` at `500 B`), deepened invented-name `mention 1→5` reduction to **`222.4×`** (`2.755 → 0.0124`), reached **`16/18` (`88.9%`, `Vaelthorn 6/6`)** invented and **`14/18` (`77.8%`)** nonsense re-emission, and reproduced unseen `Kaelorrow` in free `bal_minp` prose. `E2-Inner` regressed to `recall500 = +0.808` and `9/18` invented re-emission.
- **Loop utility & borderline `resample` note:** `E1-Stage0` preserved 6-pass convergence (`n6 − n1 = −0.5063 ± 0.0101` nats `<= −0.40`, `pass 6 z = −6.70`), raised **`gshare` to `38.79%`** (`+2.4pp`), sharpened Stage-0 routing (`p0_std = 0.312`, `thr = 0.042`), and kept bounded `probe_pass_norms` (`step_rms = 1.011..1.035`). `resample` eased slightly from `−0.2708` to **`−0.2238 ± 0.0123`** (`0.026` nats shy of `−0.2500`), consistent with Stage 0 now carrying static lexical n-gram lookup rather than collapsing the inner loop (`abl = −0.4546`, `compute = −0.3218`). Advance `E1-Stage0` (`--engram-mode stage0`) into Stage 3b and track `resample` under 4-branch Hyper-Connections.

---

## 31. `v16` Stage 3b — 4-Branch mHC Hyper-Connections (`HC4-mHC`) Hurts `L=1` Looped Depth & Long-Range Recall; Reject for `v16`

Added 2026-12-07 ([`benchmarks/v16-hc/README.md`](../benchmarks/v16-hc/README.md), [`benchmarks/samples/v16-hc/hc_samples_bal_minp.html`](../benchmarks/samples/v16-hc/hc_samples_bal_minp.html)). Controlled 1-variable ablation (`HC4-mHC` in `experiments/train/hyper_conn.py`: `--hc-count 4 --hc-lowrank 32 --hc-sinkhorn-iters 10`, `92,710` routing params -> `14,128,630` total) inside `InnerLoopedNet` behind the locked `S0-GDN-Hyb + E1-Stage0` backbone (`d_outer=256, d_inner=384, L=1, R=6`, `15,000` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `--compile --compile-scope inner`):

- **Uniform mHC init is bf16-degenerate on shared streams:** Expanding `m` symmetrically (`expand(m)`) with `b_pre = b_post = 0, alpha = 0.01` leaves `H_mixed == H` for any doubly-stochastic `H_res` and rounds `2*sigmoid(0.01 * d_post)` to exact `1.0` in `bf16`, pinning `spread = 0.0` and `exit_logits.grad = 0`. Switching to staggered round-robin asymmetry (`b_pre[r, r%4] = 1.5`, `b_post[r, r%4] = 1.5` vs `-0.5`, `alpha = 0.05`) broke symmetry immediately (`init_diff = 9.69e-07`, `exit_grad = 4.01e-04`, `causal_diff = 0.00e+00`, `gate[n:]=0` vs `_passes_override=n` `max_pass_diff = 0.00e+00`), kept streams separated across passes (`stream_cos_mean = 0.836..0.965`), and learned clean `exit_weights = [0.412, 0.305, 0.163, 0.120]` in training.
- **Failed the quality & throughput bar (`+0.0254` bpb regression):** Despite clean mathematical behavior, `HC4-mHC` regressed 64 KB FineWeb `full_bpb` to **`1.3903`** vs `E1-Stage0`'s **`1.3649`** (`+0.0254` bpb worse, failing `<= 1.3499`; trainer `heldout_fineweb_bpb = 1.3799` vs `1.3602`) at `166.5 KB/s` (`87.4%` of `E1-Stage0`, `max_mem_peak_gb = 5.9` vs `5.0 GB`, `max_ram_gib = 15.05 GiB`).
- **Why multi-stream mHC hurts a 1-layer shared loop:** Splitting a single `L=1` looped block's writes across 4 streams lowered pass-1 loss (`n1 = 1.2071` vs `E1` `1.4524`) via shallower cross-stream buffering, but halved iterative pass refinement (**`n6 − n1 = −0.2434 ± 0.0049` vs `−0.5063`**), weakened inner importance (`abl = −0.3122` vs `−0.4546`, `resample = −0.2058` vs `−0.2238`), and cut long-range **`recall @ 500 B` from `+1.723` (`E1`) down to `+0.614`** (and invented re-emission `16/18 → 14/18`, nonsense `14/18 → 4/18`), even though short-range `m1→m5` dropped `422.1×` (`2.805 → 0.0066`). **Verdict: Reject `hc_count=4` inside `InnerLoopedNet`; lock `hc_count=1` (`S0-GDN-Hyb + E1-Stage0 + --inner-write-norm`) for Stage 3c scale-up.**

---

## 32. `v16` Stage 3c — `49.33M` Active + `16.78M` Engram Multi-Domain Calibration & `--compile-scope inner` FlexKV Memory Fix

Added 2026-12-07 ([`benchmarks/v16-cal/README.md`](../benchmarks/v16-cal/README.md), [`docs/archive/specs/v16-scaleup-spec.md`](./archive/specs/v16-scaleup-spec.md)). Calibrated the combined Stage-1–3b winner (`66,113,744` total = `49,331,344` active + `16,782,400` `_no_weight_decay` `524K×32` Engram lookup weights; `d_outer=256`, Stage-0 `2+2 GA(w=16, gdn)` + `E1` Engram, inner `d_inner=896, L=5, R=4`, `hc_count=1`) for `500` steps (`131,072` B/step at `--batch-size 32 --grad-accum 2`) on the `45/20/20/15` FineWeb/LN-EPUB/Code/Math mix:

- **Bug found and fixed in `--compile-scope inner` + `--flex-kv-sharing`:** Unlike `--compile-scope full`, `train_v5.py`'s `--compile-scope inner` branch omitted `model.prebuild_flex_masks(args.block_size)` and `torch._dynamo.config.cache_size_limit` elevation. Across multi-domain `code+math` batches where Stage-0 chunk counts span more than 8 `chunk_bucket=128` buckets (`640`, `896`, ...), Dynamo hit `cache_size_limit=8` and fell back to eager `FlexAttention`, spiking `cal-lr3e4` from `31.5 GB / 39.74 GiB` (step `300`) → `56.5 GB / 64.18 GiB` (step `350`) → **`89.0 GB / 94.60 GiB` (step `450`)**. Adding `prebuild_flex_masks` and `cache_size_limit = max(..., 24)` (`cal-lr3e4-fixed`) eliminated all `recompile_limit` warnings (`0`), cut peak memory by **`−58.66 GiB`** (`27.3 GB` GPU / **`35.94 GiB` host RAM** max), lifted steady throughput (`73.6 → 77.4 KB/s`), and improved step-500 64 KB FineWeb `full_bpb` (`1.9164 → 1.9011`).
- **`lr=3e-4` beats `lr=2e-4` across every domain cleanly:** At step `500`, `cal-lr3e4-fixed` outperformed `cal-lr2e4` (`77.7 KB/s`, `39.74 GiB`) on trainer eval@499 FineWeb (`1.9465` vs `2.0101`), LN-EPUB (`1.9104` vs `1.9770`), Code (`2.0873` vs `2.2146`), and Math (`2.3559` vs `2.4599`), and on 64 KB `probe_abl` FineWeb (**`1.9011`** vs `1.9560`, **`−0.200` bpb ahead of `v15a`'s `2.1011` step-500 FineWeb baseline**), LN-EPUB (**`1.8959`** vs `1.9656`), and Code (**`1.9773`** vs `2.0985`, `n4−n1 = −0.09608` nats), with `max_grad_norm(>=100) = 0.4595`, `0` NaNs, `0` alarms, and bounded `probe_pass_norms` (`step_rms = 1.011..1.015`).
- **Locked `v16` scale-up projection:** At `77.4 KB/s`, `--batch-size 32 --grad-accum 2`, and `lr=3e-4`, a `60k`-step (`7.86 GB`) Phase 1 + `12k`-step (`1.57 GB`) WSD cooldown (`72k` total / `9.44 GB`) projects to `~33.9 h` inside `< 36 GiB` host RAM.

---

## 33. `v16` (`49.33M` Active + `16.78M` Engram, `72k` Steps / `9.44 GB`) Beats `v15a-cm-72k` Across All 4 Domains and Doubles Novel Entity Re-Emission

Added 2026-12-09 ([`benchmarks/v16/README.md`](../benchmarks/v16/README.md), [`benchmarks/samples/v16/ab_samples_bal_minp.html`](../benchmarks/samples/v16/ab_samples_bal_minp.html)). Executed the calibrated `v16` recipe (`66,113,744` total = `49,331,344` active + `16,782,400` `_no_weight_decay` Stage-0 `ByteEngram`, `S0-GDN-Hyb + E1-Stage0`, `d_outer=256, d_inner=896, L=5, R=4, hc_count=1`, `--batch-size 32 --grad-accum 2`, `--lr 3e-4`, `0` NaNs, `0` alarms):

- **37.1 h WSD runtime & `cache_size_limit=64` follow-up:** Phase 1 (`0 → 60,000`, `45/20/20/15` FineWeb/LN-EPUB/Code/Math) ran `1,863.6 min` at `70.8 KB/s` median (`max_mem_peak_gb=59.7 GB`, `max_host_ram_gib=76.07 GiB`). Multi-batch eval + training pushed past `cache_size_limit=24` once at step `~15,350` (`M=1792`), after which RAM stayed flat (`71.3–76.07 GiB`). Raising `cache_size_limit` from `24 → 64` in `train_v5.py` before Phase 2 (`60,000 → 72,000`, `45/35/10/10`, linear `3e-4 → 0`) gave **`0` `recompile_limit` warnings**, **`73.3 KB/s`**, `max_mem_peak_gb=48.8 GB`, `max_host_ram_gib=67.51 GiB` (`361.1 min`).
- **Gate 1 — Cross-domain 64 KB `probe_abl` (`PASS`, `past_uniform_floor == False` everywhere):** Even before cooldown, `v16-phase1-60k` (`1.1938` FineWeb, `1.1854` LN-EPUB) already matched or beat cooled `v15a-cm-72k`. After cooldown, `v16-72k` dropped **FineWeb `1.1990 → 1.1416` (`−0.0574` bpb)**, **LN-EPUB `1.1748 → 1.1211` (`−0.0537` bpb, also `−0.0313` ahead of `65%`-EPUB `v15a-60k`)**, **Code `0.7802 → 0.7020` (`−0.0782` bpb)**, and **Math `1.1229 → 1.0189` (`−0.1040` bpb)** (final trainer eval `1.0988 / 1.1224 / 0.6909 / 1.1469` bpb).
- **Gate 2 — Loop utility & pass norms (`PARTIAL / SUBSTANTIVE PASS`):** `resample` (`−0.902` FW, `−1.331` EPUB, `−1.197` Code, `−1.666` Math), `gshare` (**`46.84%`**), and `R=4` significance (**`z = −21.44` FW, `−42.16` EPUB**) all cleared their bars, as did `n4 − n1` on LN-EPUB (`−0.818`) and Math (`−0.944`). FineWeb `n4 − n1` (`−0.6925 ± 0.0179` nats) landed `0.107` nats shy of `−0.80` because Stage-0 `GA + E1` cut `R=1` loss from `1.8645 → 1.4838` nats while `R=4` still deepened to `0.7913`; `step_rms` stayed cleanly bounded (`0.416..1.775`, `m_rms 0.498 → 3.504`, `cos_prev 0.562 → 0.936`).
- **Gate 3 — Entity consolidation & recall (`PASS`):** Stage-0 boundary splitting dropped from `1.000/1.000` (`v15a-cm`) → **`0.571/0.418`** (FW, `n=91`) and **`0.524/0.439`** (EPUB, `n=82`), keeping novel `"Vaelthorn"` in 1 chunk. **`recall @ 200 / 500 B` surged to `+3.072 / +2.825`** (FW) and **`+2.774 / +2.580`** (EPUB; vs `v15a-cm` `+2.192 / +2.261`), invented `mention 1→5` plunged **`90.3×`** (`2.688 → 0.0298` nats/B vs `4.57×`), and exact invented `re_emission` more than doubled to **`15/18` (`83.3%`, `Vaelthorn 4/6`)** on FW and **`14/18` (`77.8%`, `Vaelthorn 3/6`)** on EPUB (`2/3` raw `Vaelthorn` continuations hitting vs `0/3`), with only FineWeb `recall1000` easing (`+2.209 → +1.912`; EPUB `recall1000` gained `+2.200 → +2.236`).
- **Gate 4 — Prose coherence (`MIXED: GROUNDED SEMANTICS vs SHORT-SPAN ECHO`):** On the 12-prompt `bal_minp` panel (`400` B, `temp=0.68, min_p=0.06, dry=0.8`), `v16-72k` eliminated `v15a-cm-72k`'s surreal object hallucinations and spelling errors (`"said the lantern"`, `"bucket of condom"`, `"box containing the sounds of clothes"`, `"software develow"`) and held prompt anchors cleanly (`dialogue_1`, `dialogue_2`, `description_2`, `interior_1` `"three days"`, `fineweb_tech_1`, `fineweb_hist_1`). However, stronger local lexical priming echoed key nouns (`straps`, `smell/reeds`, `shutters`, `railway`) inside DRY's `14`-byte window, raising sampled `rep-3` (`0.500 → 0.917`) and nudging `distinct-2` (`0.838 → 0.820`).
- **Pre-SFT NPC / market haggling & `dry_min_len=10` probe (`runs/v16-npc-samples/v16_npc_samples.{json,md,html}`):** Sampling `v16-72k` across 8 custom NPC bark and market-haggling prompts (`320` B, `temp=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10, seed=1337`) cut sampled `rep-3` to **`0.125`** (`distinct-2 = 0.911`, vs `0.917` / `0.820` at `dry_min_len=14`). Pretrained `v16-72k` maintained dialogue quoting and repeated structured headers (`Environment:/NPC:/Bark:`, `Merchant:/Buyer:`), but could not enforce zero-/2-shot traits/alignments or multi-turn bargaining (echoing `"Chaotic Neutraeus!"` and drifting into web-novel prose), motivating replay-controlled RPG SFT (`experiments/train/sft_rpg.py --no-flex --replay-frac 0.15`; `--no-flex` disables `flex_attention`/`flex_kv_sharing` during variable-length SFT/generation to avoid `torch.compile(flex_attention, dynamic=False)` recompiles).

---

## 34. `v16-sft-rpg` (`66.11M`): Replay-Controlled RPG NPC SFT Reaches `86.5–87.0%` Strict Grounding & `74.2%` Unseen Multi-Fact Rumors

Added 2026-12-09 (`runs/v16-sft-rpg/`). Fine-tuned cooled `v16-72k` (`runs/v16-cool/ckpt_0072000.pt`) for `2,000` steps (`31.4 min`, `batch_size=16`, `lr=6e-5`, `--replay-frac 0.15`, `--no-flex`, `seed=1337`) on the frozen `9,000`-row RPG dataset (`runs/v13-step3/rpg_data/rpg_train.jsonl`). Best checkpoint: `ckpt_best.pt` at step `1,700` (`keep0 = 0.222`, `train_replay_bpb = 1.1595`, `0` NaNs):

| Model | Params | Eval `bark_bpb` / `fact_bpb` | Sampled `fmt` / `grd` / `strict` (`n=540`) | Greedy `strict` | `slot` / `para` / unseen 3-fact `rumor` | `accent` (ref `75.0%`) | `d2` / `rep_3` | Post-SFT `64 KB` FW / EPUB bpb |
| --- | ---: | --- | --- | ---: | --- | ---: | --- | --- |
| **`v14-D-replay15`** | 2,933,280 | `1.0361 / 2.2548` | `98.5% / 45.2% / 44.8%` | `45.4%` | `45.4% / 17.3% / 0.0%` (`0/128`) | `39.4%` | `0.283 / 0.050` | `1.7154` / — |
| **`v16-sft-rpg`** | **66,113,744** | **`0.0581 / 0.0438`** | `98.5%` / **`88.0%` / `86.5%`** | **`87.0%`** | **`89.8% / 81.0% / 74.2%`** (`95/128`) | **`75.0%`** | **`0.307 / 0.011`** | **`1.1570 / 1.2000`** |

- **Solves unseen 3-field `rumor`/`gossip` paraphrase barks (`0/128 → 95/128`):** Every `v13`/`v14` (`2.9M–11.1M`) model scored `0/128` (`0.0%`) on unseen 3-fact `rumor`/`gossip` paraphrases (`§24`–`§25`). `v16-sft-rpg` jumps to **`74.22%` (`95/128`)**, **`80.99%` (`230/284`)** overall paraphrase grounding, **`89.81%` (`97/108`)** slot accuracy, **`100.0%` (`148/148`)** no-confabulation on factless turns, and matches the **`75.0%`** eval orthographic accent rate identically with `1.1%` `rep_3` (`rep_4 = 0.56%`).
- **Loop & pretraining retention stay intact:** On the 540-row RPG eval set, `gshare = 47.55%`, `gate_zero = −2.2986`, `resample = −2.9967` nats, and the 4-pass curve drops monotonically (`2.0610 → 0.9342 → 0.2038 → 0.0676` bpb, `n4 − n1 = −1.3817 ± 0.0161` nats). On frozen 64 KB `probe_abl`, `--replay-frac 0.15` held FineWeb at **`1.1570` bpb** (`+0.0154` vs pre-SFT `1.1416`; `resample = −0.8924`, `n4 − n1 = −0.7330`) and LN-EPUB at **`1.2000` bpb** (`+0.0789` vs `1.1211`; `resample = −1.4308`, `n4 − n1 = −0.8650`).
- **Live market barks & 3-turn haggling ([`market_haggle_samples.md`](../benchmarks/samples/v16-sft-rpg/market_haggle_samples.md), [`v16_rpg_bark_samples.html`](../benchmarks/samples/v16-sft-rpg/v16_rpg_bark_samples.html)):** In `### role / ### voice / ### player / ### intent / ### facts / ### reply` rollouts (`temp=0.7, top_p=0.9`), all 6 custom market barks and 3 live 3-turn exchanges ended cleanly on `\n` (`eos=True`) and tracked role voices + supplied facts across turns (`Cloak Haggle`, `Night-Market Fence Exchange`), while unseen custom phrasing (`"stall dues before dusk"` → `"stall duds before duds"`, `"guildmaster's cloak"` → `"guildmaster's clothier clothier"`, and `blacksmith` saying `"Ask the carpenter"` on `"I don't haggle on my iron"`) marks the current edge of this narrow `18`-role synthetic SFT grammar.

---

## 35. `v16` Cached Incremental Decoder: Parity, CUDA Graphs & `torch.compile` Throughput on GB10

Added 2026-12-09 ([`experiments/train/incremental_v5.py`](../experiments/train/incremental_v5.py), [`experiments/train/incremental_graph.py`](../experiments/train/incremental_graph.py), [`experiments/train/bench_decode_v16.py`](../experiments/train/bench_decode_v16.py), `runs/v16-decode-bench/bench_decode_v16_compiled.json`).

- **Streaming decoder & bug fixes (`incremental_v5.py`, `mixers.py`, `engram.py`, `attention.py`, `hnet_v5.py`):**
  - Extended `incremental_v5.py` with `n_stages=1` streaming, `fla.models.utils.Cache` state in `mixers.py` (`chunk` prefill → `fused_recurrent` single-byte step), rolling `conv_state` + byte tail hashing in `engram.py`, `--inner-write-norm` + `--loop-kv-sharing` inside `_run_inner_cached`, and vectorized `prefill()`.
  - Fixed an in-place `WindowedAttention` cache truncation bug (`attention.py`: slicing `own_k` in place before attention masked out earlier prefill keys when `T > window + 1`).
- **Two structural requirements for static CUDA-graph + `fullgraph=True` decode (`incremental_graph.py`):**
  1. **`ByteEngram.hash_bytes` host sync:** `self.primes.tolist()` triggered a GPU→CPU sync on every call; caching `self.primes_list = list(primes)` in `__init__` (`engram.py`) removed all host syncs in Stage 0.
  2. **`fla` `GatedDeltaNet` out-of-place `recurrent_state`:** `ShortConvolution` updates `conv_state` tensors in place (`same ptr: True`), whereas `fused_recurrent_gated_delta_rule` allocates a new `recurrent_state` tensor each call (`same ptr: False`, stored in `fla_cache.layers[idx].state["recurrent_state"]`). Inside static graphs, `StaticV16Decoder` explicitly calls `rec_buf.copy_(new_rec)` and rebinds `state["recurrent_state"] = rec_buf` so replays preserve state across steps, and updates circular `pos_buf[slot]` *before* computing SDPA window masks.
- **Exactness parity (`v16-72k`, `runs/v16-cool/ckpt_0072000.pt`, `66.11M`):**
  - *CPU FP32 unit suite (`CUDA_VISIBLE_DEVICES=""`):* 2-stage `small()` step (`T=128`): `max_abs_diff = 6.56e-07`; 1-stage step (`T=128`): `2.09e-07`; 1-stage `prefill(64) + decode(64)`: `2.09e-07` (`argmax = 1.0`, `boundary = 1.0` everywhere).
  - *GPU BF16 on `v16-72k`:* Every mode (`eager_cached`, `eager_static`, `cudagraph`, `compile_inner_cudagraph`, `compile_all_cudagraph`) passes `prefill(128) + decode(64)` with **`argmax_agreement = 1.000`**, **`boundary_agreement = 1.000`**, `mean_abs_diff = 0.0199–0.0217`, and **`32 / 32` exact byte match (`full_match = True`)** against uncached greedy `sample_full_forward`.
- **Measured GB10 batch-1 decode throughput (BF16, `gen=128` B; `tok/s` at `4.5` B/tok):**

| Mode | Setup (s) | `nb` / `bd` step (ms) | `P=64` B/s (`tok/s`) | `P=256` B/s (`tok/s`) | `P=512` B/s (`tok/s`) | `P=1024` B/s (`tok/s`) | `P=256` vs uncached | Peak MB (`P=256`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`uncached` (`sample_full_forward`)** | — | — | — | `117.3` (`26.1`) | — | — | `1.00×` | `391.1` |
| **`eager_cached` (`incremental_v5`)** | `0.00` | `2.898` / `8.411` | `280.2` (`62.3`) | `228.1` (`50.7`) | `227.5` (`50.6`) | `231.6` (`51.5`) | `1.94×` | `398.7` |
| **`eager_static` (preallocated)** | `0.00` | `2.881` / `9.125` | `274.7` (`61.0`) | `218.4` (`48.5`) | `218.7` (`48.6`) | `222.9` (`49.5`) | `1.86×` | `420.5` |
| **`cudagraph` (3 static graphs)** | `0.07` | `0.781` / `6.216` | `665.0` (`147.8`) | `441.1` (`98.0`) | `477.3` (`106.1`) | `525.1` (`116.7`) | `3.76×` | `442.3` |
| **`compile_inner_cudagraph`** | `10.73` | `0.682` / `6.133` | `756.9` (`168.2`) | `454.8` (`101.1`) | `485.6` (`107.9`) | `472.2` (`104.9`) | `3.88×` | `420.5` |
| **`compile_all_cudagraph`** | **`4.70`** | **`0.242`** / **`5.683`** | **`1153.1`** (`256.2`) | **`561.4`** (`124.8`) | **`621.9`** (`138.2`) | **`652.2`** (`144.9`) | **`4.79×`** | `420.5` |

- **Takeaways:** Splitting streaming decode into 3 captured & Inductor-compiled static graphs (`compile_all_cudagraph`, `4.70 s` warmup) cuts non-boundary Stage-0 latency **`12.0×`** (`2.898 → 0.242 ms/B`), reaches **`561–1,153 B/s` (`125–256 tok/s`, `4.79–9.83×` over `P=256` uncached, `2.46–4.12×` over `eager_cached`)** at `410–463 MB` GPU RAM (`~0.11–0.13 s` for a 75-byte bark), and leaves boundary-step execution (`5.683 ms` across `L=5×R=4` inner layers + weight reads) as the remaining cost.

---

## 36. `v16-sft-ambient` (`66.11M`): Grounded Multi-Turn Ambient NPC Scenes, `next_turn` Rollouts & Barks via `qwen4-max` Distillation

Added 2026-12-10 ([`tools/sft/gen_prosium_ambient.py`](../tools/sft/gen_prosium_ambient.py), [`tools/sft/split_ambient_sft.py`](../tools/sft/split_ambient_sft.py), [`experiments/train/sft_ambient.py`](../experiments/train/sft_ambient.py), [`experiments/train/eval_ambient.py`](../experiments/train/eval_ambient.py), [`ambient_samples.md`](../benchmarks/samples/v16-sft-ambient/ambient_samples.md), [`eval_ambient.json`](../benchmarks/samples/v16-sft-ambient/eval_ambient.json)). Distilled a 13-biome dark-fantasy ambient dialogue dataset from `qwen4-max` (`--no-thinking`) seeded with 54 human-authored gold scenes (`tools/sft/data/prosium_ambient_seed_54.jsonl`) and fine-tuned cooled `v16-72k` (`runs/v16-cool/ckpt_0072000.pt`) with `15%` FineWeb replay and uniform `\n\n` EOS delimitation:

- **Teacher generation & leak-free splits (`2,500` primary scenes in `21.1 min`):** `gen_prosium_ambient.py` (`--count 2500 --single-bark-frac 0.15 --workers 10 --derive-next-turn --no-thinking --seed-rng 1337`) achieved **`99.5%` acceptance (`2,500 / 2,513`, `12` `utterance_len`, `1` `bad_line_format`, `0` hard slop, `0` API errors)**. Biome-stratified `95/5` splitting at the parent-scene ID level (`split_ambient_sft.py`, zero parent overlap across splits, 100% ASCII, `max <= 1,329 B`) produced:
  - `train` (`ambient_npc_2500_train.jsonl`): **`6,398`** rows (`2,028` `ambient_scene`, `342` `single_bark`, `4,028` `next_turn`, mean `799.8 B`).
  - `eval_gen` (`ambient_npc_2500_eval.jsonl`): **`344`** rows (`108` `ambient_scene`, `22` `single_bark`, `214` `next_turn`, mean `797.1 B`).
  - `eval_gold` (`ambient_npc_gold_eval.jsonl`): **`124`** untouched seed rows (`38` `ambient_scene`, `7` `single_bark`, `79` `next_turn` incl. derived cuts, mean `759.5 B`).
- **Replay-controlled SFT curve (`sft_ambient.py`, `20.1 min`, `2,400` steps, `bs=16, lr=6e-5, --replay-frac 0.15 --no-flex`):** `ckpt_best.pt` saved at **step `900`** (~2 epochs, `keep0 = 0.2603`, `train_replay_bpb = 1.1723`) before multi-epoch memorization drove `train_ambient_bpb` down (`0.8313 → 0.2563`) and `eval_gen` up (`1.0725 → 1.6630`):
  - **`eval_gen` weighted completion bpb (`n=344`):** `1.59446` (`step 0`) → `1.09173` (`450`) → **`1.07253`** (`900`: `ambient_scene=1.0463, next_turn=1.1700, single_bark=1.0545`).
  - **`eval_gold` weighted completion bpb (`n=124`):** `1.65826` (`step 0`) → **`1.32076`** (`450`, min) → **`1.34850`** (`900`: `ambient_scene=1.3038, next_turn=1.4884, single_bark=1.3648`).
- **Fast `StaticV16Decoder` (`cudagraph`, `0.11 s` setup) validation & live rollouts ([`ambient_samples.md`](../benchmarks/samples/v16-sft-ambient/ambient_samples.md), [`eval_ambient.json`](../benchmarks/samples/v16-sft-ambient/eval_ambient.json)):** Sampling under `temp=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10` at **`455–501 B/s`**:
  - **`eval_gen` sampled (`n=344`):** **`219/344` (`63.7%`)** strict `validate_dialogue` pass (`85.8%` clean `\n\n` stop, `rep-3 = 0.0552`, `distinct-2 = 0.6669`, `0` hard-slop rejections), reaching **`21/22` (`95.5%`)** on `single_bark`, `139/214` (`65.0%`) on `next_turn`, and `59/108` (`54.6%`) on `ambient_scene` (`47` of `49` scene misses were `scene_lines=3` — 3 clean alternating lines stopping before the 4-line validator minimum).
  - **`eval_gold` (`n=124`):** `62/124` (`50.0%`, `rep-3 = 0.0726`, `0` soft warnings) sampled vs `60/124` (`48.4%`, `rep-3 = 0.3387`) greedy (`next_turn`: `67.1%` sampled / `72.2%` greedy). Gold multi-line failure modes reflect domain-distribution shifts between hand-written seeds and synthetic teacher scenes (`scene_lines=3: 24`, plus role-titled seed names like `Grumpy Baker` / `Brother Marek` vs single first names in generated cards).
  - **Live demos ([`ambient_samples.md`](../benchmarks/samples/v16-sft-ambient/ambient_samples.md)):** **`4/4`** custom single barks (`market_haggling`, `blacksmith`, `guard_post`, `road_bandits`) passed strictly with `\n\n` EOS; **`4/4`** interactive 6-turn turn-by-turn `next_turn` rollouts (`live_market_haggle`, `live_tavern_gossip`, `live_guard_post`, `live_mage_immaterial`) passed strict format & speaker alternation (`1/4` one-shot `ambient_scene` passed `>=4` lines cleanly, `2/4` stopped cleanly at 3 lines, `1/4` truncated `Sergeant Hale` to `Sergeant`). Multi-turn numeric/pragmatic coherence (`17 → 16` silvers drift and occasional word slips) marks the main remaining gap at `66M`.
- **Pretraining retention & loop health (`64 KB` `probe_abl.py`, `past_uniform_floor == False`):** FineWeb holds **`1.1793` bpb** (`+0.0377` vs `1.1416`, `resample = −0.8679`, `n4 − n1 = −0.71797 ± 0.01626` nats); LN-EPUB holds **`1.1968` bpb** (`+0.0757` vs `1.1211`, `resample = −1.2458`, `n4 − n1 = −0.80635 ± 0.00813` nats).

---

## 37. `v17` Stage 1 — Zero-Centered RMSNorm, QK-Norm Weight Decay & MSA2 Shared-KV MQA (`E1-Stage0`, `15k` Steps)

Added 2026-12-10 ([`experiments/train/norms.py`](../experiments/train/norms.py), [`experiments/train/attention_msa2.py`](../experiments/train/attention_msa2.py), [`benchmarks/v17-norm-skvmqa/README.md`](../benchmarks/v17-norm-skvmqa/README.md)). Controlled `v13`-scale ablation behind `S0-GDN-Hyb + E1-Stage0` (`d_outer=256, d_inner=384, L=1, R=6`, `15k` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms):

- **GB10 `sm_121a` Triton SRAM ceiling for `SharedKVMQAAttention`:** `FlexAttention` backward with `d_qk=256, d_v=192` exceeded GB10's `101,376 B` per-SM shared memory (`114,688 B` required); capping `kv_rope_dim=32, kv_nope_dim=96` (`d_qk=128, d_v=96`) passed full compiled forward+backward, exact `0.0` FP32 causality, and `3.81e-06` BF16 streaming cache parity while shrinking inner KV cache **`6.0×`** at `d_inner=384`.
- **Stage-1 metrics (`512 KB` = `256` windows, `past_uniform_floor == False` everywhere):**
  - **`1A-norm` (`--zero-centered-norm --qk-norm --qk-norm-wd`, `14.04M`, `~176 KB/s`):** Landed within `0.6 SEM` of `E1-Stage0` on 512 KB FineWeb (`1.3638 ± 0.0108` vs `1.3572 ± 0.0107`; 64 KB `1.3713` vs `1.3649`; trainer `1.3277` vs `1.3602`), strengthened `resample` (`−0.2482` vs `−0.2238`), raised `gshare` (`39.59%`), improved `recall500` (`+1.7588`), deepened invented `m1→m5` (`2.772 → 0.009`), and kept `step_rms = 0.993..1.050`.
  - **`1B-skvmqa` (`1A + --shared-kv-mqa --kv-heads 1 --kv-rope-dim 32 --kv-nope-dim 96`, `14.01M`, `~170 KB/s`):** Matched `1A` within `+0.0027` bpb on 512 KB (`1.3665 ± 0.0108`; 64 KB `1.3755`), boosted `R=1` bpb (`2.0478 → 1.7002`), and hit `17/18` invented re-emission (`94.4%`). However, squeezing 6 query heads into 1 KV head at `d_inner=384` dropped `recall500` (`+1.7588 → +0.7021`) and narrowed `n6 − n1` (`−0.4690 → −0.2250`, missing `<= −0.45`).
- **Stage-2 handoff:** Carry `--zero-centered-norm --qk-norm --qk-norm-wd` (`1A-norm`) into Stage 2 Looped MoE, keep dense MHA in Stage 2 to avoid the `kv_heads=1` recall bottleneck, and revisit `SharedKVMQAAttention` in Stage 3 (`MSA2` sparse + `8K`) and Stage 5 (`kv_heads=2`).

---

## 38. `v17` Stage 2 — Per-Pass Routers Unlock Looped Fine-Grained MoE (`2B-moe-perpass` −0.028 bpb, Zero Dead Experts)

Added 2026-12-10 ([`experiments/train/moe.py`](../experiments/train/moe.py), [`benchmarks/v17-looped-moe/README.md`](../benchmarks/v17-looped-moe/README.md)). Controlled ablation behind `1A-norm` (`d_outer=256, d_inner=384, L=1, R=6`, `15k` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `0` Dynamo `recompile_limit` warnings), replacing the single `L=1` inner FFN (`1.03M`) with `FineGrainedMoEFFN` (`1` shared expert + `16` routed experts `top_k=2`, `H=384`, CUDA BF16 `torch._grouped_mm`, aux-loss-free bias balancing `bias_lr=1e-3` + `z_loss=1e-4`; total `20.5M` vs `14.04M` dense, `~6.0M` active):

- **Shared router (`2A-moe-shared`, `20.53M`, `150.3 KB/s`) fails to balance across loop depths:** Sharing one router and one `expert_bias[1,16]` across `R=6` passes (`m_rms 0.80 → 4.89`) caused cross-pass load conflict (`Pass 0 min_load=0.000`, `load_cv=0.92` vs `Pass 5 max_load=0.419`, `load_cv=1.68`), halved inner information utility (`resample = −0.2482 → −0.1240` nats, `gshare = 39.6% → 33.2%`), and yielded **zero** bpb gain (`1.3644 ± 0.0105` 512 KB vs `1A-norm` `1.3638 ± 0.0108`; 64 KB `1.3733`; trainer `1.3289`).
- **Per-pass routers (`2B-moe-perpass`, `20.56M`, `150.5 KB/s`, `+30,720` router params) resolve the loop-MoE conflict (fixes the open question from §10):** Giving each pass `r = 0..5` its own router and `expert_bias[r]` eliminated bias tug-of-war: every pass stayed balanced (**`min_load = 0.0184..0.0368 >= 0.01`**, `load_cv = 0.25..0.77`, zero dead experts) while specializing strongly across passes (`top1_eq_vs_0 = 6.4%..15.8%`, `topk_overlap = 12.8%..20.4%`).
- **Measured quality & inner-loop gains (`2B-moe-perpass`):**
  - Cut FineWeb loss to **`1.3011` bpb** trainer (`−0.0266` vs `1A` `1.3277`, `−0.0591` vs `E1-Stage0` `1.3602`), **`1.3362 ± 0.0107`** 512 KB (`−0.0276` vs `1A` `1.3638`, `−0.0210` vs `E1-Stage0` `1.3572`), and **`1.3486`** 64 KB (`−0.0227` vs `1A` `1.3713`).
  - Lifted inner utility well above `1A` and `2A` (`abl = −0.5182`, `gate_zero = −0.3669`, `compute = −0.3814`, **`resample = −0.3149 ± 0.0151`** nats, `gshare = 38.27%`), sharpened Stage-0 routing (`p0_std = 0.327`), kept `step_rms = 0.985..1.031`, and maintained statistically significant improvements through Pass 6 (`R=1` `1.6819 → R=6` `1.3486` bpb, `n6 − n1 = −0.2310 ± 0.0060`, `R=6 z = −7.5`). Advance `2B-moe-perpass` into Stage 3.

---

## 39. `v17` Stage 3 — MSA2 Exp-Free Block-Sparse Indexer, Cross-Pass Lookahead & `2K → 8K` Progressive Context Extension

Added 2026-12-10 ([`experiments/train/sparse_msa2.py`](../experiments/train/sparse_msa2.py), [`experiments/train/bench_msa2_longctx.py`](../experiments/train/bench_msa2_longctx.py), [`benchmarks/v17-msa2-sparse/README.md`](../benchmarks/v17-msa2-sparse/README.md)). Implemented `MSA2BlockSparseAttention` (`16`-chunk blocks, `4→1` causal learned softmax key pooling, exp-free `max`-reduction block scoring, forced local blocks + top-`16` historical blocks `<= 304` keys, cross-pass `lookahead_x` from `r - 1`, and detached KL block-mass `aux_index_loss`), plus `--init-from` progressive `2K → 8K` extension (`2,000` steps, `lr=1e-4`, `bs=2×2`) warm-started from `2B-moe-perpass` (`ckpt_0015000.pt`, `0` NaNs):

- **Inductor `amax` backward bug caught & fixed (`sparse_msa2.py`):** Under `torch.compile(dynamic=True)` in BF16 autocast, `raw.amax(dim=4).amax(dim=1)` produced `NaN` gradients on `idx_q_proj`, `idx_k_proj`, and `pool_gate`; replacing `.amax(...)` with sequential `.max(dim=4).values.max(dim=1).values` + `torch.matmul` yielded clean finite gradients and **`53.4 KB/s` (`14.3 GB` peak)** compiled `8K` training.
- **Progressive `2K → 8K` works cleanly and `MSA2 Sparse` matches `Dense 8K` at `< 17%` chunk density:**
  - `3A (8K Dense)` (`157.7 KB/s`, `7.5 min`, `38.1 GiB` RAM): Improved `0..2048 B` FineWeb bpb (`1.2814 → 1.2732`), held `2048..4096 B` at `1.2734`, reached `1.2839 ± 0.0257` across `256 KB` (`64 KB (8K) = 1.3143`, trainer `1.2907`, `resample = −0.3522`), and boosted entity recall at every distance (`200/500/1000/2000 B = +2.266 / +1.608 / +0.983 / +0.451`).
  - `3B (8K MSA2 Sparse)` (`52.3 KB/s`, `28.4 min`, `45.6 GiB` RAM, attending to `<= 304 / ~1,800` chunks): Matched Dense `8K` within **`+0.00145` bpb** on `256 KB` (`1.2854 ± 0.0257`; `0..2K = 1.2730`, `2K..4K = 1.2745`, `4K..8K = 1.2970`, `64 KB = 1.3152`, trainer `1.2919`), matched recall (`+2.259 / +1.599 / +0.958 / +0.438`, `4000/6000 B = +0.044 / +0.027`), and strengthened inner utility (`resample = −0.3574`, `n6 − n1 = −0.2642`). (At `d=384, L=1` extended for only `2k` steps, raw recall beyond `2000 B` remained small `< +0.1` for both `3A` and `3B`.)
- **Crossover scaling sweep (`M = 512..16,384` chunks / up to `~73 KB` raw bytes, `B=1, d=384, H=6`, BF16):** PyTorch's fused causal Flash SDPA (`Dense MHA`) stayed fast and sub-330 MB through `M = 16,384` (`2.40 ms / 46 MB` @ `512` → `6.54 ms / 163 MB` @ `8,192` → **`18.64 ms / 321 MB` @ `16,384`**), whereas unfused gathered PyTorch tensors in `msa2_sparse` materialized `[Mc, S_keys, D]` (`894.0 ms / 15.1 GB` @ `16,384`) and asymmetric `D_qk=128 != D_v=96` `SharedKVMQAAttention` bypassed the fastest Flash path (`77.08 ms / 325 MB` @ `16,384`). **Verdict:** Adopt Dense MHA + progressive `2K → 8K` cooldown for `v17` Stage 5 (`7.5 min`, `3×` faster than gathered sparse), while keeping verified `sparse_msa2.py` ready for `> 100 KB` contexts once paired with a fused Triton block-sparse kernel.

---

## 40. `v16` Stage 4 — Anti-Jumble On-Policy DPO & 3-Teacher Mini-MOPD Consolidation

Added 2026-12-13 ([`experiments/train/dpo_ambient.py`](../experiments/train/dpo_ambient.py), [`experiments/train/mopd_v16.py`](../experiments/train/mopd_v16.py), [`benchmarks/v16-mopd/README.md`](../benchmarks/v16-mopd/README.md), [`mopd_ambient_samples.md`](../benchmarks/samples/v16-mopd/mopd_ambient_samples.md)). Validated on-policy post-training and multi-teacher consolidation on `v16` (`66.11M`) ahead of `v17`:

- **On-policy rollout + `qwen4-max` pair mining (`dpo_ambient.py build-pairs`):** Generating `K = 4` rollouts across `400` stratified prompts via `StaticV16Decoder(cudagraph)` (`486.9 B/s`, `794.2 s`) and scoring with programmatic anti-bleed/format/price verifiers + blind `qwen4-max` (`90.3 s`, `0` errors) yielded **`133` clear-margin pairs** (`65` `single_bark`, `59` `next_turn`, `9` `ambient_scene`; mean judge `1.62`, chosen **`3.27`** vs rejected **`1.09`**).
- **Aggressive DPO (`lr=2e-5, steps=400, beta=2.0` — overfit pitfall) vs conservative DPO (`lr=4e-6, steps=60, beta=0.5, rpo_alpha=0.25, replay_frac=0.25`):**
  - Training `400` steps (`~27` epochs on `117` train pairs) overfit by step `100` (`rpo_nll = 0.1346 → 0.0048`), exploding `eval_gen / eval_gold` (`1.0726 / 1.3485 → 2.7288 / 3.0095`), collapsing `ambient_scene` to `0.0%` (`55` non-ASCII leaks), and hurting blind `qwen4-max` coherence (`1.6364 → 1.3636`, `9W/14T/21L`).
  - Constraining DPO to **`60` steps at `lr=4e-6, beta=0.5, rpo_alpha=0.25, replay_frac=0.25`** (`runs/v16-dpo-ambient-v2`) kept `eval_gen / eval_gold` bounded (`1.1335 / 1.4294`, `val_dpo = 0.6891`, `val_pair_acc = 0.812`), boosted blind `qwen4-max` coherence by **`+0.5000` (`1.8182` vs `1.3182`, `30W / 5T / 9L` across `44` prompts/live scenes)**, lifted strict pass rates across every split (`Gold greedy 48.39% → 58.87%`, `Gold sampled 50.00% → 54.03%`, `Gen sampled 63.66% → 65.99%`), and cut sampled `rep-3` (`0.0726 → 0.0484` gold; `0.0552 → 0.0349` eval).
- **3-Teacher On-Policy Mini-MOPD (`mopd_v16.py`, `1,200` steps, `lr=5e-5`, `0` NaNs):** Distilling `T_rpg` (`0.35`, `v16-sft-rpg`), `T_amb` (`0.45`, `v16-dpo-ambient-v2`), and `T_base` (`0.20`, `v16-72k`) via symmetric completion JSD on mixed ground-truth + student on-policy rollouts (refreshed every `200` steps via `StaticV16Decoder`) plus forward-KL FineWeb/LN-EPUB replay consolidated all three skills into `runs/v16-mopd/ckpt_best.pt`:
  - **Composite convergence (`0 → 1200`):** `1.29648 → 0.95180` monotonically (`rpg_bpb 1.1209 → 0.3408`, `amb_gen 1.5945 → 1.2283`, `amb_gold 1.6583 → 1.4709`, `fw_64k 1.1422 → 1.1650`, `keep0 = 0.243..0.266`).
  - **Prose retention & loop health (`64 KB` `probe_abl.py`):** Retained FineWeb at **`1.1650` bpb** (`+0.0234` vs `v16-72k` `1.1416`, `resample = −0.8724`, `n4 − n1 = −0.7062`) and **LN-EPUB at `1.1451` bpb** (`+0.0240` vs `v16-72k` `1.1211`, beating single-task `v16-sft-rpg`'s `1.2000` by `−0.0549` bpb and `v16-sft-ambient`'s `1.1968` by `−0.0517` bpb; `n4 − n1 = −0.7995`).
  - **Multi-domain NPC capability:** Ambient `Gold greedy` rose `+8.87%` over SFT (`57.26%` vs `48.39%`, `4/4` custom barks valid); RPG hit `99.07%` format (`bark_bpb = 0.3121`, `fact_bpb = 0.0638`, `gshare = 48.23%`) and **`77.78%` greedy / `78.33%` sampled** strict (`59.38% / 57.81%` rumor), landing `~2%` below the `80% / 65%` target only because `rpg_bpb` was still falling steeply at step `1,200` (`2,000–2,400` steps recommended for `v17` MOPD). *(Upstream `qwen4-max` blind judge for `v16-mopd` hit persistent `HTTP 429 Too Many Requests` at concurrency 10, 2, and 1.)*

---

## 41. `v17` Stage 5 — Multi-Layer MoE Autocast Fix, Bias-LR Calibration & `229.42M` (`51.34M` Active) Scale-Up Spec

Added 2026-12-13 ([`experiments/train/moe.py`](../experiments/train/moe.py), [`benchmarks/v17-cal/README.md`](../benchmarks/v17-cal/README.md), [`docs/todo/v17-scaleup-spec.md`](todo/v17-scaleup-spec.md)). Combined `v17` Stage 1 (`--zero-centered-norm --qk-norm --qk-norm-wd`) + Stage 2 (`FineGrainedMoEFFN` `16` experts `top_k=2, H=768`, `per_pass` routers) + `1.05M`-entry Stage-0 `ByteEngram` (`33.57M` LUT) at `d_outer=256, d_inner=896, L=5, R=4` (`229,418,000` total = `51,339,280` active/token + `33,571,840` Engram LUT + `165,150,720` routed MoE + `10,321,920` shared MoE + `286,720` per-pass routers), calibrated across three `500`-step multi-domain runs (`45/20/20/15` FineWeb/LN-EPUB/Code/Math, `bs=32, grad_accum=2`, `--compile --compile-scope inner`, `cache_size_limit=64`, `0` NaNs, `0` alarms, `0` recompile warnings):

- **Bug 1 fixed — Multi-layer MoE BF16→FP32 autocast promotion (`moe.py`):** Under CUDA BF16 autocast, `out_sorted.view(N, K, D).sum(dim=1)` promoted the output tensor from `bfloat16` to `float32`. In Stage 2 (`L=1`), `InnerLoopedNet` cast `delta` back to `bfloat16` after the single layer; at `L=5`, Block `0` returned `float32`, causing Blocks `1..4` to fail `x_flat.dtype == torch.bfloat16`, skip `torch._grouped_mm`, and hit a **`252 GiB` OOM** inside the `self.w13[topk]` fallback at `(32, 2048)`. Checking `torch.is_autocast_enabled("cuda")`, casting `x_in = x_flat.to(torch.bfloat16)`, and casting `.sum(dim=1).to(x_in.dtype)` keeps all `20` `(block, pass)` MoE calls on `torch._grouped_mm` (`35.70 GB` peak CUDA in standalone `(32, 2048)` compiled verification).
- **Bug 2 diagnosed — Step-500 `--moe-bias-lr` & deep-pass `token_cos_to_mean = 1.000` alignment transient:**
  - At `--moe-bias-lr 1e-3`, `500` steps only opened a `0.60–0.75` `expert_bias` span against `[0, 1]` softmax `probs` peaking at `0.77–0.90`, leaving `14/16` experts inactive (`min_load = 0.0, max_load = 0.50`, `entropy = 0.28..1.2` across `blk1..4, p1..3`).
  - Raising **`--moe-bias-lr 5e-3`** (`v17-cal-lr3e4-b5e3`) doubled routing entropy (`1.10..2.34` / `2.77`), deepened `abl` (`−0.0657 → −0.1062` FW, `−0.1051 → −0.1901` Math) and `n4 − n1` (`−0.0151 → −0.0252` FW, `−0.0176 → −0.0392` EPUB), and kept `expert_bias` span moderate (`0.25..0.71`, rotating batch winners across steps). Probing router features revealed why single-snapshot `blk2..4, p1..3` still showed `min_load = 0.0` at step `500`: deeper-pass residual vectors remain transiently batch-aligned (`token_cos_to_mean = 1.000`, `logit_tok_std = 0.017–0.028` vs `blk0 p0`'s `0.273 / 1.438`), so `step >= 10k` routing checks are gated alongside Phase 1.
- **Step-500 Calibration Winner (`v17-cal-lr3e4-b5e3`, `52.9 KB/s`, `43.1 GB` peak GPU / `56.72 GiB` peak host RAM, `max_gn = 0.3204`, `step_rms = 1.014..1.018`):** Beat `v16-cal` (`1.9011 / 1.8959 / 1.9773`) across **every** domain on both `Eval@499` (`1.9345 / 1.9006 / 2.0604 / 2.3448` vs `1.9465 / 1.9104 / 2.0873 / 2.3559`) and `64 KB probe_abl` (**FineWeb `1.8945`**, **LN-EPUB `1.8955`**, **Code `1.9401`**, **Math `2.4056`**), outperforming both `v17-cal-lr2e4` (`1.9470 / 1.9609 / 2.0978 / 2.5455`, `67.92 GiB` RAM) and `v17-cal-lr3e4` at `bias_lr=1e-3` (`1.8993 / 1.9034 / 1.9746 / 2.4360`). Locked into [`docs/todo/v17-scaleup-spec.md`](todo/v17-scaleup-spec.md) for sequential `0→60k→72k→8K` (`~51.1–51.6 h`) pretraining.

## 42. Agent-Sandbox Access to the GPU and `uv`: NVML Error `999` and `304` Are Sandbox Artifacts, Not Hardware Faults

Added 2026-12-14 during `v17` scale-up pre-flight. This entry exists because the symptom is indistinguishable from a driver fault and was reported as one in the repo (`AGENTS.md` "CUDA works directly on the host — the old `cuInit` error 304 is gone"), while the actual cause is the *sandbox mode the agent's shell runs in*.

- **Symptom.** Under a restricted (workspace-only) agent sandbox, `nvidia-smi` prints `Failed to initialize NVML: Unknown Error`, `libnvidia-ml` `nvmlInit_v2()` returns **`999`**, and `torch.cuda.is_available()` is `False` with `Error 304: OS call failed or operation not supported on this OS`. The kernel side looks healthy throughout: `/proc/driver/nvidia/version` reads `580.178.04`, the open kernel module (`nvidia_uvm`, `nvidia`, `nvidia_modeset`, `nvidia_drm`) is loaded, and `/dev/nvidia0` / `/dev/nvidiactl` / `/dev/nvidia-uvm` are present with mode `666`. No process holds an `nvidia` fd, which rules out ordinary GPU-memory contention.
- **Cause.** The sandbox denies the NVIDIA device ioctls (`/dev/nvidiactl`, `/dev/nvidia-uvm`), so NVML cannot initialise. It is **not** a driver fault and **not** a stale GPU context, so do not chase module reloads, `nvidia-persistenced`, or reboots.
- **Verified 2026-12-14.** The identical commands run with full access succeed: `nvidia-smi -L` → `GPU 0: NVIDIA GB10 (UUID: GPU-f7f0e20a-…)`; `torch 2.15.0+cu132` → `cuda_available=True`, capability `(12, 1)`, and a `4096²` bf16 matmul executes. Re-running the same `nvidia-smi -L` back under the restricted sandbox reproduces `Unknown Error`, so the mode is the only variable.
- **Second, independent blocker in the same class: the `uv` cache.** `uv run --no-sync python …` failed with `Failed to initialize cache at ~/.cache/uv … Permission denied (os error 13)` on `~/.cache/uv/sdists-v9/.git` even though that path is owned by `chaana` at mode `775`. `--offline` and `UV_OFFLINE=1` do **not** help: uv opens the cache before it reads any flag. Under full access the standard `uv run --no-sync python` works with the default cache.
- **Consequence for any GPU job here.** Launch training, evaluation and probe runs from a shell with full filesystem/device access. A GPU job started from a restricted sandbox fails in a way that looks like hardware breakage; check `nvidia-smi -L` first and treat a `999`/`304` pair as "wrong sandbox", not "broken GPU".

---

## 43. `v17` Full Pretraining (`0 → 60k → 72k → 8K`): MoE Bias-LR Damping & Cross-Domain / Long-Context Gains

Added 2026-12-16 ([`benchmarks/v17/README.md`](../benchmarks/v17/README.md), [`docs/todo/v17-scaleup-spec.md`](todo/v17-scaleup-spec.md)). Executed the full `v17` (`229.42M` total / `51.34M` active + `33.57M` `1M`-vocab Stage-0 `ByteEngram` + `165.15M` routed MoE) pretraining schedule on ASUS Ascent GX10 (`0` NaNs, `0` alarms, `0` `recompile_limit` warnings across `60.82 h` total):

- **Phase 1 (`0 → 60,000` steps, `2K`, `35/10/20/20/15` FineWeb/Gutenberg/LN-EPUB/Code/Math, `2,970.4 min`, `44.1 KB/s` median, `78.4 GB` peak GPU / `89.06 GiB` host RAM):**
  - **Mid-run `--moe-bias-lr` finding (`10k → 20k` gate):** While step-`9,999` trainer eval already beat `v16-phase1` (`fw=1.2765` vs `1.2888`, `epub=1.2793` vs `1.2994`), probing `ckpt_0010000.pt` on `32 KB` FineWeb found `5/20` single-pass slots at `0.0` (`16/20` `< 0.01`, `max_load=0.2793`), and `ckpt_0010119.pt` showed those `0.0` slots flipping between `p2`/`p3` while all 80 block-level experts stayed active (`agg_mix min = 0.0258..0.0382`, `w13_norm = 27.2..33.9`). Histogram inspection traced this to a **bang-bang limit cycle**: once deeper-pass softmax logits sharpened (`logit_std = 1.97..5.78`, dominant `mean_prob = 0.62..0.72`), the remaining experts' `1e-5..5e-4` probabilities were smaller than the `--moe-bias-lr 5e-3` (`±0.005`) quantized bias step. Resuming from `ckpt_0010119.pt` at **`--moe-bias-lr 1e-3`** cleared all dead slots by step `20,000` (`0/20` dead on `32 KB` FineWeb, `agg_mix = 0.0379..0.0984` across all 5 blocks).
  - End-of-Phase-1 `64 KB` `probe_abl` (`ckpt_0060000.pt`) already beat `v16-phase1` (`FineWeb 1.1676` vs `1.1938`, `LN-EPUB 1.1435` vs `1.1854`, `gshare=44.47%`, `step_rms=0.878..1.252`).
- **Phase 2 Cooldown (`60,000 → 72,000` steps, `2K`, `30/15/35/10/10`, `--moe-bias-lr 5e-4`, `583.9 min`, `45.4 KB/s` median, `75.9 GB` / `88.77 GiB`):** Cleared every pre-registered gate against `v16-72k` (`past_uniform_floor=False` everywhere, `gshare=44.39%`, bounded `step_rms = 0.786..1.454` FW / `0.753..1.492` EPUB):
  - **`64 KB` `probe_abl` vs `v16-72k`:** **FineWeb `1.1127`** (vs `1.1416`, `−0.0289` bpb; `resample = −0.9866 ± 0.0359`, `n4−n1 = −0.2910`, `z=−46.4`), **LN-EPUB `1.0867`** (vs `1.1211`, `−0.0344` bpb; `resample = −1.3730 ± 0.0159`, `n4−n1 = −0.2784`, `z=−76.5`), **Gutenberg `1.1539`** (`resample = −1.3353 ± 0.0278`, `n4−n1 = −0.3021`, `z=−54.2`), **Code `0.6387`** (vs `0.7020`, `−0.0633` bpb; `resample = −1.7086 ± 0.0564`, `n4−n1 = −0.3019`), and **Math `0.9645`** (vs `1.0189`, `−0.0544` bpb; `resample = −2.0273 ± 0.0669`, `n4−n1 = −0.3759`).
  - **`72k` MoE routing:** `0/20` dead single-pass slots (`3/20 < 0.01`, `min=0.00332`, `max=0.20435`) and near-uniform 4-pass aggregated `80 KB` load (`0.0472..0.0901` around `0.0625`).
- **Phase 3 `2K → 8K` Extension (`+2,000` steps, `bs=4 × grad_accum=4 × 8192`, `30/15/35/10/10`, `--moe-bias-lr 0.0`, `94.9 min`, `49.1 KB/s` median, `39.8 GB` / `57.82 GiB`):** Preserved `0..2048 B` (`256 KB` FineWeb positional `1.04226 ± 0.02462` vs `v17-cool`'s `1.03769 ± 0.02449`, `+0.0046` bpb; `64 KB` `2K` FineWeb `1.1143`, LN-EPUB `1.0859`, Gutenberg `1.1573`), improved monotonically through `2K..4K` (**`1.03385 ± 0.02983`**) and `4K..8K` (**`1.03174 ± 0.02145`**, full `0..8K = 1.03489`), and delivered **`+3.206 / +3.215 / +2.751 / +2.355 / +1.307`** entity recall margins (`94.3% / 92.1% / 82.1% / 73.6% / 44.2%`) across `200 / 500 / 1000 / 2000 / 4000 B`. Selected `runs/v17-8k/ckpt_0002000.pt` as Stage-2 base.

---

## 44. `v17` Fast Decoder Extension & Post-Training (`SFT` → Conservative `DPO` → `2,400`-Step `3`-Teacher Mini-MOPD)

Added 2026-12-17 ([`benchmarks/v17-mopd/README.md`](../benchmarks/v17-mopd/README.md), [`benchmarks/v17/decoder_bench.json`](../benchmarks/v17/decoder_bench.json), [`custom_npc_archaic_haggling.md`](../benchmarks/samples/v17-mopd/custom_npc_archaic_haggling.md)). Starting from `runs/v17-8k/ckpt_0002000.pt` (`229.42M` total / `51.34M` active):

- **`StaticV16Decoder` extension for `v17` ([`incremental_graph.py`](../experiments/train/incremental_graph.py), [`norms.py`](../experiments/train/norms.py)):**
  - Added `ZeroCenteredRMSNorm.normalized_shape`, `attn._apply_qk_norm(q, k)` prior to RoPE in `_sdpa_static` / `_sdpa_static_shared`, and `pass_idx=r` routing in `_rms_block_ffn_tail` across all three `_inner_step` branches.
  - **Parity & throughput (`bench_decode_v16.py` + CPU FP32 test):** Matches eager & full-forward FP32 `96 B` (`max_diff = 0.000e+00`, `64/64` tokens); all five GPU modes achieve `1.0` argmax/boundary agreement and `32/32` greedy tokens. At `P=256`, `compile_inner_cudagraph` hits **`405.41 B/s` (`90.09 tok/s`, `17.88×` over uncached `22.68 B/s`)**; at `P=1024`, **`480.29 B/s` (`106.73 tok/s`, `21.18×`)** (`cudagraph = 285.60 / 323.51 B/s`).
- **MoE SFT/DPO/MOPD loss hygiene ([`sft_rpg.py`](../experiments/train/sft_rpg.py), [`sft_ambient.py`](../experiments/train/sft_ambient.py), [`dpo_ambient.py`](../experiments/train/dpo_ambient.py), [`mopd_v16.py`](../experiments/train/mopd_v16.py)):** Added `collect_moe_aux_loss(model)` before every `backward()` without calling `update_moe_biases` (clearing `last_aux_loss` so graphs never retain stale tensors), and switched `_encode_pair_side` in `dpo_ambient.py` to UTF-8 encoding (`errors="replace"` safe for `\ufffd` rollouts).
- **Specialists & conservative on-policy DPO (`v17-sft-rpg`, `v17-sft-ambient`, `v17-dpo-ambient`):**
  - **`v17-sft-rpg` (`2,000` steps, `lr=6e-5, bs=16, replay=0.15, --no-flex`, `52.7 min`):** `bark_bpb = 0.04625` (`fact_bpb = 0.02781`), greedy **`90.56%`** (`489/540`, `multifact_rumor = 90.62%`), sampled **`90.74%`** (`490/540`, `d2 = 0.3127`), improving over `v16-sft-rpg` (`87.04% / 86.48%`).
  - **`v17-sft-ambient` (`2,400` steps, best@`450`, `57.7 min`):** `eval_gen = 1.0480`, `eval_gold = 1.2863`, `gold_greedy = 58.06%` (`72/124`), `gold_sampled = 41.13%`, `eval_gen_sampled = 57.27%` (`197/344`).
  - **`v17-dpo-ambient` (`116` pairs from `400 × K=4` rollouts at `285.6 B/s`; `60` steps at `lr=4e-6, beta=0.5, rpo_alpha=0.25, replay=0.25`):** Lifted `eval_gen_sampled` **`+9.59 pp`** (`57.27% → 66.86%`, `next_turn 92.52%`, `single_bark 100.0%`), `gold_greedy` to **`60.48%`**, `gold_sampled` to **`45.97%`**, cut `rep_3_rate` (`0.0610 → 0.0407`), and won blind `qwen4-max` head-to-head judging **`+0.4091`** (`1.2045 → 1.6136`, **`23 W / 12 T / 9 L`**, `n=44`).
- **`2,400`-step 3-teacher Mini-MOPD (`v17-mopd`, `0.35 T_rpg / 0.45 T_amb / 0.20 T_base`, `lr=5e-5`):**
  - Surpassed every `v17` target in one consolidated checkpoint: **`87.96%`** RPG greedy strict (`475/540`, `+9.7 pp` vs `v16-mopd`, exceeding `v16`'s dedicated specialist; **`86.48%`** sampled, `multifact_rumor = 80.47%` greedy), **`66.86%`** ambient `eval_gen_sampled` (`single_bark 100.0%`, `next_turn 92.06%`, lowest `rep_3_rate = 0.0378`, `gold_greedy 59.68%` / `100.0%` EOS at `292.3 B/s`), and retained prose within `+0.0163 / +0.0197 / +0.0448` bpb of `v17-8k` (**FineWeb `1.1306`**, **LN-EPUB `1.1056`**, **Gutenberg `1.2021`**, `resample = −0.9463 / −1.2524 / −1.2828` nats, `n4−n1 = −0.3022 / −0.2850 / −0.3186` nats).
  - **Prose retention & loop health (`64 KB` `probe_abl.py`):** Consolidated weights retain `1.1306` FW / `1.1056` EPUB / `1.2021` Gutenberg (`resample = −0.9463 / −1.2524 / −1.2828` nats, `n4−n1 = −0.3022 / −0.2850 / −0.3186` nats).
  - *Sample inspection (`306–421 B/s` live decode):* Format compliance, EOS stopping, Gutenberg archaic open-prose style, and RPG entity-slot grounding are crisp; across multi-turn `Scene:/Dialogue:` exchanges, `51.34M` active parameters still exhibit occasional price-anchor priors (`"Twenty-one"`), missed single-turn lines, or semantic/physical drift over longer turns.

---

## 45. `v17-mopd-20k`: Isolating Data Starvation vs. the `51M` Active Ceiling via 7-Teacher `20k` SFT & `364`-Pair DPO

Added 2026-12-21 ([`benchmarks/v17-mopd-20k/README.md`](../benchmarks/v17-mopd-20k/README.md), [`custom_npc_archaic_haggling.md`](../benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md)). To separate SFT data scarcity (`6,398` rows from `359` scene templates, `116` DPO pairs) from the `51.34M`-active-param world-model ceiling, expanded [`tools/sft/gen_prosium_ambient.py`](../tools/sft/gen_prosium_ambient.py) across `13` biomes (with [`run_ambient_15k_mix.py`](../tools/sft/run_ambient_15k_mix.py)) to build a deduplicated **7-teacher `19,771`-scene / `52,332`-row dataset** (`4,700` each from `qwen4-max`, `deepseek-v4.1-flash-1214`, `glm-5.4`, `MiniMax-M4`, plus `546` `gemini-pro`, `275` `gemini`, `150` `fable`; `17.7%` archaic, `32.1%` titled cast, `0` dedup drops, `51,649` train / `683` eval / `124` gold rows) and re-ran post-training from `runs/v17-8k/ckpt_0002000.pt`:

- **6-epoch SFT overfitting vs. 1-epoch 7-teacher convergence (`v17-sft-ambient` vs. `v17-sft-ambient-20k`):** Old `v17-sft-ambient` (`6,398` rows / `359` templates, `bs=16, replay=0.15` → `~470` steps/ep) peaked at step `450` (~`1.1` ep: `eval_gen = 1.0480`, `eval_gold = 1.2863`) and overfit severely by step `2,400` (~`6` ep: `train = 0.1243`, `eval_gen = 1.7699`, `eval_gold = 2.1514`). By contrast, 1.0-epoch `v17-sft-ambient-20k` (`51,649` rows / `19,511` scenes, `3,800` steps, `bs=16, lr=4e-5, replay=0.15`, `99.6 min`) converged monotonically through the final step (`train = 0.9576`, `eval_15k = 1.00125`, `eval_2500 = 1.00451` vs old `1.04802`), cutting human-written **`eval_gold` NLL by `−0.0972` bpb (`1.28631 → 1.18911`)** (`gold_greedy = 58.06%`, `gold_sampled = 38.71%`).
- **`364`-Pair On-Policy DPO (`v17-dpo-ambient-20k`) & length-compression trade-off:** Generating `1,000 × K=4` rollouts at `302.2 B/s` (`0` `qwen4-max` judge errors) yielded `364` clean pairs and ran `120` steps (`lr=4e-6, beta=0.5, rpo_alpha=0.25, replay=0.25`): lifted `gold_greedy` to **`61.29%`** (`100%` EOS), `gold_sampled` to **`48.39%`** (vs `45.97%` old DPO, `rep_3 = 0.0565`), `eval_15k_sampled` to `60.18%` (`eval_2500 = 64.83%`), held `eval_gold = 1.25160` (`−0.0735` vs `1.32506`), and pushed blind `qwen4-max` head-to-head coherence (`n=44`) from **`1.5000 → 1.8864` (`+0.3864`, `30 W / 3 T / 11 L`)** vs. old `1.2045 → 1.6136`. *Trade-off:* `120` steps of length-normalized DPO compressed `ambient_scene` length toward `3` lines (`avg_scene_lines: 4.29 → 3.00` greedy, `4.66 → 3.55` sampled), dropping strict 4–8-line `ambient_scene` pass (`47.4% → 0.0%` greedy, `36.8% → 5.3%` sampled) even as `next_turn` rose to `82.5–89.7%` and `single_bark` hit `95.5–97.5%`.
- **`2,400`-Step 3-Teacher Mini-MOPD (`v17-mopd-20k`, `score = 0.82680`) & `T_amb` dilution:** Consolidating `T_rpg` (`0.35`), `T_amb-20k` (`0.45`), and `v17-8k` (`0.20`) raised unified RPG strict to **`89.63%` greedy (`484/540`, `multifact_rumor = 86.72%`) / `89.44%` sampled (`483/540`)** with `bark_bpb = 0.0978`, `fact_bpb = 0.04025`, and `gshare = 47.52%`, while keeping `64 KB` prose retention intact (**FineWeb `1.1325`**, **LN-EPUB `1.1077`**, **Gutenberg `1.2069`**, `n4−n1 = −0.3056 / −0.2910 / −0.3222` nats). *Dilution caveat:* mixing `0.45 T_amb / 0.35 T_rpg / 0.20 T_base` diluted Ambient `eval_gold` NLL from `1.25160` (`v17-dpo-ambient-20k`) back to `1.34287` (`+0.091` bpb, matching old `v17-mopd`'s `1.3425`), yielding `gold_sampled = 44.35%` (`gold_greedy = 59.68%` / `99.19%` EOS, `eval_2500_sampled = 63.08%`, `eval_15k_sampled = 58.13%`).
- **Multi-teacher synthetic generation operational notes:** Both `MiniMax-M4` and `glm-5.4` are forced-thinking endpoints that reject `thinking: disabled` (HTTP 400) and share `max_tokens` with reasoning tokens (`reasoning_effort="low"`, `max_tokens=2048`, `<think>` stripping required). Across generation, `MiniMax-M4` yields `~1,066–1,084` primary scenes per 5h rolling quota window (`workers=4`, ~`23–25` min/window, cleanly resumable via `--max-consecutive-api-errors 40`); `qwen4-max` (~`66`/min), `deepseek-v4.1-flash-1214` (~`135`/min), and `glm-5.4` (~`40`/min) finished `4,700` scenes each with `0` API errors; and `run_workflow` parallel `"pro"` agents produced `546/546` (`100%` pass, `0` soft warnings) across `13` biomes with zero external API spend.
- **Conclusion:** Scaling to `~20k` 7-teacher scenes cleanly eliminated memorized price-anchor priors (`"Twenty-one"` → prompt-faithful `"Fourteen"` / `"Thirty-two"` / `"Nineteen"`), fixed titled speaker preservation (`Sexton Oswin:`), and substantially improved gold NLL and blind judge quality; remaining multi-turn semantic/lexical slips (`apprentary`, `corward`) reflect the `51.34M`-active-param pretraining ceiling rather than SFT data starvation.

---

## 46. GB10 Unified-Memory Page-Cache CUDA OOM (`cuDevicePrimaryCtxRetain`)

Added 2026-12-21 during `v17-sft-ambient-20k` startup (`v17-mopd-20k` campaign).

- **Symptom.** After heavy disk I/O (large checkpoint and dataset reads/writes), `sft_ambient.py` crashed at CUDA initialization with `CUDA_ERROR_OUT_OF_MEMORY` (`Returning 2 from cuDevicePrimaryCtxRetain`). Meanwhile `free -h` showed `105 GiB` available and `6.2 GiB` `MemFree` with **`100 GiB` in `buff/cache`** (`Inactive(file)`), while `torch.cuda.mem_get_info()` reported only **`6.07 GB` free** out of `130.59 GB`.
- **Cause & Fix.** Known GB10 / DGX Spark unified-memory (UMA) page-cache contention (`NVIDIA DGX Spark Known Issues`): Linux file page cache is not always reclaimed synchronously on CUDA context allocation. Asking the user to run `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` immediately restored `MemFree = 105 GiB` and `torch.cuda.mem_get_info() = 111.90 GB` free, after which SFT, DPO, and Mini-MOPD all ran cleanly without errors.
- **Operational Rule.** Do not treat `free -h` `available` as immediate CUDA-allocatable headroom on GB10; if a job OOMs at startup with `>50 GiB` in `buff/cache`, verify with `torch.cuda.mem_get_info()` and ask the user to flush page caches rather than invoking `sudo` unprompted.
