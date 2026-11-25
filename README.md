# prosium

Pretraining experiments for a small prose-specialised language model.

**Target:** roleplay/creative prose on a single DGX Spark (GB10). Well under 1B parameters.

## Why this shape

Three constraints drive every decision:

1. **No fixed token dictionary.** SillyTavern users invent names that cannot be in any
   vocab. Byte-level substrate.
2. **Decode is bandwidth-bound.** 273 GB/s, so tok/s ≈ 273e9 × eff / (params × bytes/param).
   Latency is *not* a constraint here; only tok/s is.
3. **Good prose ≠ low loss.** bpb is indifferent to whether prose is interesting. The eval
   has to defend against the model becoming bland.

## Status

**Planning.** No training code. The docs below are the current state of thinking.

## Read in this order

| Doc | Contents |
| --- | --- |
| [docs/findings.md](docs/findings.md) | Verified facts: hardware, decode budget, NVFP4/CSF, data volume. Sources cited. |
| [docs/design.md](docs/design.md) | The arguments, the constraints, and what the evidence does *not* support. |
| [docs/research-notes.md](docs/research-notes.md) | Literature summary + ranked open questions. |
| [docs/data-collection.md](docs/data-collection.md) | **Read before downloading anything.** Corpus plan. |
| [docs/corpus-status.md](docs/corpus-status.md) | What is actually on disk, measured sizes, and what the cleaning did. |
| [docs/training-harness.md](docs/training-harness.md) | The training code, what is verified, measured throughput, and the data-budget decision. |
| [docs/base-model.md](docs/base-model.md) | Base model spec (provisional until the sweep runs). |
| [docs/architecture-sweep.md](docs/architecture-sweep.md) | The three experiments that decide the design. |
| [docs/eval.md](docs/eval.md) | How to measure prose without a judge, and the diversity safeguard. |

## The three open questions

Everything hinges on these, and all three are cheaper to answer than to assume:

1. **Does looped depth beat FLOP-matched dense depth?** → sweep Block A
2. **Does dynamic chunking pay back the ~4× byte-level tax?** → sweep Block B
3. **Can a byte-level model consolidate invented names in context?** → sweep Block C

Q3 is the novel one and the one that matters most for the roleplay requirement.

## Design in one picture

![architecture](docs/architecture.svg)

    base     250-400M, byte-level, FineWeb-Edu ~8-20B tok    <- train once
      └─ anneal   gutenberg_clean_en          -> literary voice
      └─ sft      dialogue sets (small)       -> format + register
      └─ sft      your novels (+ RL later)    -> the voice that matters

## Environment

- Host: **ASUS Ascent GX10** (partner GB10 system, aarch64), 128 GB unified pool→**121.6 GiB usable**, 273 GB/s, driver 580.178.04.
- Host CUDA userspace is currently broken (`cuInit` → error 304). **Use docker `--gpus all`.**
- Torch pins matter: only `torch 2.15.0+cu132` carries a native sm_121a cubin.

      UV_INDEX_STRATEGY=unsafe-best-match
      UV_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu132 https://download.pytorch.org/whl/cpu"

  Without `unsafe-best-match`, uv silently picks PyPI's cu130 wheel and the box is slower
  with no error. See `findings.md` §1.

## Layout

    docs/          design + findings (the real content right now)
    configs/       model/training configs
    experiments/   sweep code and results
    data/          corpora (gitignored; private corpora under data/private/)