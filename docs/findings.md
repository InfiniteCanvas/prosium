# prosium — findings

Small prose-specialised LM for roleplay (SillyTavern). One DGX Spark (GB10).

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

- CPU-side streaming bandwidth: ~35 GB/s read, ~52 GB/s (2r+1w), ~41 GB/s copy.
  This is the CPU's view and understates the GPU path; use 273 GB/s for planning.
- Host CUDA userspace is currently broken: `cuInit` returns **error 304**.
  A container with `--gpus all` works fine (nvidia-smi sees GB10, driver 580.178.04).
  Cause is unknown (`nvCheckOkFailedNoLog ... NV_ERR_NO_MEMORY` seen in the kernel log).
  **Work around with docker; do not assume host-inference is available.**

### Software stack (correct pins)

PyPI's default aarch64 wheel is the cu130 build. The only build carrying a native
**sm_121a** cubin is `torch 2.15.0+cu132`, available only on download.pytorch.org.
Without `--index-strategy unsafe-best-match` uv silently picks PyPI's cu130 build and
the whole box gets slower with no error.

    UV_INDEX_STRATEGY=unsafe-best-match
    UV_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu132 https://download.pytorch.org/whl/cpu"

Verified: `torch 2.15.0+cu132`, `triton 3.9.0` for cp312/aarch64.
`torch.float4_e2m1fn_x2` and `torch._scaled_mm` are present.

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