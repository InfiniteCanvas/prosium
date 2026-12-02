# Base model spec

Status: **provisional.** Sizing is confirmed by the architecture sweep
(`architecture-sweep.md`), which must run before anything here is final.

## Job description

The base model is deliberately unopinionated. Its job is **competence in English prose**,
not charm. Every voice decision lives in a downstream finetune. If the base already has
"a voice", the finetunes inherit a bias they have to fight.

## Constraints inherited from the project

1. **No fixed token dictionary.** Users invent names mid-conversation. Byte-level input.
2. **Decode budget.** 273 GB/s; tok/s ≈ 273e9 × eff / (params × bytes_per_param).
3. **Latency is not a constraint.** Only tok/s matters.
4. **Data ceiling.** Broad data is available (FineWeb-Edu); literary-only is not enough.

## Sizing

| Property | Value | Rationale |
| --- | --- | --- |
| Parameters | **250–400M** | below ~250M fluency suffers; above ~400M needs data we do not have |
| Layers | 14–20 | confirm via sweep |
| d_model | 768–1024 | aspect ratio D/L ≈ 40–50 |
| Heads | d_model / 64 | head dim 64 is fine at this size |
| FFN | SwiGLU, ~3.6×d, rounded | |
| Vocab | **256 (bytes)** | the no-dictionary requirement |
| Context | 2048 (train), 4096 if it fits | roleplay needs history |
| Norm | RMSNorm, pre-norm | |
| Pos | RoPE | |
| Tied embeddings | yes (input = output) | saves ~0.2M×vocab params |
| Dropout | 0 at this data scale | |

### Two traps at this size

**Byte-level costs ~4× sequence length.** The same text is ~4.5× more tokens than BPE.
At 250M that is real compute you cannot afford, and it is the price of the no-dictionary
constraint. Dynamic chunking is the mechanism supposed to pay it back — which is exactly
what the sweep measures. Do not pre-assume it works.

**Deeper beats wider under 500M.** Published small-model recipes (Phi, SmolLM, TinyLlama)
converge on D/L ≈ 40–50. An under-depth 250M model cannot compose multi-step behaviour;
an over-wide one wastes compute representing the same features twice.

## Candidate configs to sweep (dense reference)

| Name | L | d_model | D/L | ~params (with FFN) |
| --- | --- | --- | --- | --- |
| S | 12 | 640 | 53 | ~110M |
| M | 16 | 768 | 48 | ~200M |
| L | 20 | 896 | 45 | ~330M |
| XL | 22 | 1024 | 47 | ~430M |

Exact parameter counts to be printed by a counter, not estimated by hand.

## Looped variant

Same total parameter budget as its dense sibling, with a shared block applied R times.
Configuration to be settled by the sweep, but the shape is:

- block of `Lb` layers, applied `R` times (`L_effective = Lb × R`)
- **zero-initialised output gate** per loop, so the model starts as a pure deepen-then-identity
- **input injection** each loop, so depth is distinguishable
- `R` scheduled 1 → R_max, do not start at max

**The claim under test:** looping buys *depth* at equal weight bytes, which is free under
our bandwidth bound. It does **not** buy decode speed at batch 1 (bytes-neutral: dense `D`
read once ≡ `L` unique read `R` times when `D = L·R`). Anyone tuning decode speed with
loops is solving the wrong problem.

## H-Net variant

Byte-level 1-stage first, 2-stage only if the 1-stage result justifies it.
Note from the paper: **1-stage collapses to whitespace boundaries** — it rediscovers words.
2-stage is what finds multi-word groups. 2-stage also needs SSM outer layers to match the
paper, and `mamba-ssm` on aarch64 + CUDA 13 + sm_121a is a build risk. Budget for it.

## Training recipe (provisional)

| Item | Setting |
| --- | --- |
| Optimiser | AdamW (β 0.9/0.95), wd 0.1, or Muon if available |
| LR peak | ~6e-4 at 250M, sqrt-scaled from batch and d_model |
| Schedule | WSD — warmup 2%, stable, decay 20% |
| Batch | tokens-per-step ~0.5–1M, grad-accum to fit memory |
| Precision | bf16 compute, fp32 master weights |
| Loss | next-byte, reported as **bpb** (`nats/token × n_tokens / (ln2 × n_bytes)`) |
| Grad ckpt | if memory requires; costs ~30% |

**bpb is the training metric, not the objective.** bpb will happily reward a model for
becoming maximally predictable. See `eval.md` — that is the failure mode we care about.

## Downstream layering

    base (250–400M, byte-level, FineWeb-Edu ~8-20B tok)     <- train once
      ├─ anneal: gutenberg_clean_en      -> literary voice
      ├─ sft:    dialogue sets (small)   -> format + register
      └─ sft:    your novels (+ RL later) -> the voice that matters

Each finetune needs: a held-out slice, a **diversity early-stop**, and a fixed eval prompt
set so runs are comparable.

Note on adapters: at 250M a full finetune copy is ~500 MB — cheap. LoRA is only worth the
plumbing if you want to *swap voices without reloading*. For a personal model, plain
checkpoints are probably less friction.

## Open questions this spec does not answer

- Does dynamic chunking pay back the 4× byte-level tax at 250M? **Unmeasured.**
- Do loops beat a FLOP-matched dense model at 250M? **Unmeasured.**
- Does the model track invented entity names across turns? **Unmeasured.** See `eval.md`.

All three are addressed by `architecture-sweep.md`.