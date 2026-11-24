# Architecture sweep

The sweep decides three things at once, at a size small enough to run in a few GPU-days.
It is the cheapest way to convert the project's three open questions into facts.

Run it **before** committing to a base configuration.

## Questions

| # | Question | Why it gates the project |
| --- | --- | --- |
| Q1 | Does looped depth beat FLOP-matched dense depth? | decides base architecture |
| Q2 | Does dynamic chunking (H-Net) pay back the ~4× byte-level tax? | decides vocab/encoding |
| Q3 | Does a byte-level model consolidate **invented names** in context? | decides whether the roleplay requirement is met at all |

Q3 is the novel one. Q1 and Q2 have partial prior art; Q3 does not.

## Non-negotiable controls

These are the mistakes that would make the whole sweep meaningless:

1. **Fixed data, fixed token count, across all arms.** Same byte stream, same number of
   bytes seen. This is what makes a *data-efficiency* claim possible at all — the
   published H-Net multipliers are compute-optimal-frontier multipliers at 1e19+ FLOPs and
   do not transfer to our regime.
2. **Match FLOPs, not parameters.** Looped-layer literature reports wins at fixed
   *parameters*; at fixed FLOPs the advantage usually shrinks. Both numbers get reported.
3. **Match tokens-per-parameter**, not just total tokens. A 400M arm on 2B tokens is
   undertrained by construction and will look bad for the wrong reason.
4. **Same optimiser, same schedule shape, same LR sweep budget** per arm.
5. **3 seeds minimum** on the headline comparison, report mean ± spread. At this scale,
   noise between arms is easily larger than the effect being hunted.
6. **Report bpb, and report bytes seen.** Never compare across tokenizers without bpb.

## Scale

Deliberately small: **~30–80M parameters**, ~1–3B bytes seen.

Reason: the questions are architectural, and architecture effects show up at small scale
first. A 30M model trains in ~15–40 GPU-minutes on a GB10; a few dozen arms is a
day or two of wall-clock. Running the sweep at 250M would cost 100× more to answer
the same question.

Risk to state plainly: **effects can shrink or vanish when you scale up.** A sweep at 30M
tells you which way to bet, not what will happen at 300M. Mitigate by including **two
sizes** (e.g. 30M and 60M) and checking the *trend*, not a single point.

## Arms

### Block A — looped vs dense (Q1)

| Arm | Config | Notes |
| --- | --- | --- |
| A1 | dense, L layers | reference |
| A2 | looped, Lb = L/R, R loops | **same params as A1**, more serial depth |
| A3 | dense, L·1.5 layers | FLOP-matched to A2-extra-depth, more params |

Report: bpb vs. bytes seen, for each. A2 wins only if it beats A1 at matched FLOPs **and**
A3 at matched params.

Stability work: zero-init gate, input injection, `R` ramped 1→R_max.

### Block B — encoding (Q2)

| Arm | Config | Notes |
| --- | --- | --- |
| B1 | BPE baseline (in-corpus tokenizer) | the honest baseline; a pretrained tokenizer is biased |
| B2 | byte-level dense | no dictionary, 4× longer sequences |
| B3 | 1-stage H-Net | router + DC; expect whitespace-ish boundaries |
| B4 | 2-stage H-Net | only if B3 is not obviously bad; needs SSM outer layers |
| B5 | H-Net with frozen boundaries from a proxy | isolates "end-to-end matters" |

Report: **bpb at matched bytes and matched FLOPs**. The headline number is the compute
multiplier each arm needs to reach B1's bpb.

Block B is where the Mamba-on-aarch64 build risk lives. If `mamba-ssm` will not build for
sm_121a, substitute a causal-conv/GLA outer layer and **record the deviation** — results
will not be directly comparable to the paper.

### Block C — in-context entity consolidation (Q3)

The novel experiment. Not a training arm — an evaluation applied to arms from A and B.

**Benchmark construction**

1. Take held-out prose containing a recurring character.
2. Replace the name with an invented one, drawn from a **difficulty ladder**:
   - T1 plausible: `Vaelthorn`, `Mirielle`, `Kaelen`
   - T2 unlikely bigrams: `Xzqath`, `Thrillion`, `Vquorim`
   - T3 string noise: `K'vrnnth`, `Zhaa'qel`, `Xtz-9`
3. Keep everything else identical.

**Measurement**

- Compression per mention: bytes (or chunks) consumed per token at each occurrence of the
  name, over turns 1..N. *Does it shrink?* That is consolidation.
- Prediction gain: does model loss on later mentions improve relative to first mention,
  more than a frequency-matched control name that appeared equally often?
- Baselines: same text with a *real* well-known name, and with a *frequent common noun*.

**The key comparison:** consolidation rate for H-Net vs. BPE vs. byte-level.
Cartesia reports in-context tokenization qualitatively. Nobody has measured it for invented
proper nouns, at small scale, against a tokenized baseline.

If H-Net does not consolidate invented names faster than BPE, then **the central
architectural bet of the project fails** and the byte-level substrate is justified only by
the no-dictionary requirement, not by any learning advantage. That is worth knowing early.

## Decode benchmark (separate, cheap)

Not part of the sweep's scientific claims, but do it first because it is 20 minutes:

- dense vs looped at matched params, batch 1 / 4 / 8, R ∈ {1,2,3,4}
- report tok/s
- expect: **loops are bytes-neutral at batch 1**; they may be *slower* in wall-clock due to
  serial launches. Confirming this takes the "loops make decode faster" myth off the table
  and leaves the honest claim (depth at equal decode cost).

## Deliverables

- `experiments/sweep/results.csv` — one row per arm/seed/size
- a short `docs/sweep-report.md` with the three answers and explicit kill criteria
- the config that `base-model.md` should adopt

## Kill criteria (write these down now, before seeing results)

- **Q1**: if looped does not beat FLOP-matched dense by ≥3% bpb at both sweep sizes,
  drop looping from the base design. Do not keep it "because the hardware argument is nice."
- **Q2**: if H-Net does not beat byte-level dense by ≥5% bpb at matched FLOPs, use plain
  byte-level. If it does not beat BPE at all, the 4× tax is unpaid and vocab choice must be
  revisited (possibly a small BPE vocab as a pragmatic fallback — which would break the
  no-dictionary requirement, so this outcome needs a product decision, not just a technical one).
- **Q3**: if invented-name consolidation is not measurably better than BPE, record it and
  reframe the project around data and post-training rather than encoding.

## Order of operations

1. Decode benchmark (~20 min)
2. Block C harness against an *existing small byte model* if one is handy — validates the
   metric before any training
3. Block A at 30M, 3 arms × 3 seeds
4. Block B at 30M
5. Repeat winners at 60M to check the trend

Stop after step 3 if Q1 is clearly negative; no point sweeping encodings for an
architecture family that is not going to ship.