# Seeds

Every seed in the project, what it controls, and where it is recorded. The purpose is that a
number quoted in a report can be reproduced without reading the code.

**Rule:** every training run writes its full argument set (including `--seed`) to
`runs/<name>/config.json`, and every probe/gate writes its own seed into the output JSON. If a
number cannot be traced to one of these, it is not a measurement.

## The seeds

| seed | value | controls | set by |
| --- | --- | --- | --- |
| **training** | `1337` default; `1337 + attempt` in the ladder | `torch.manual_seed`, `random.seed`, `np.random.seed`, the corpus RNG, the training batch RNG | `train_v5.py --seed` (lines 648–650, 692) |
| **generation samples** | `step` | temperature samples printed during training | `generate_bytes(..., seed=i)` |
| **eval batches** | `step + 7` | the small batch used for in-training instruments | `random.Random(step + 7)` |
| **eval buffer** | **`999_999`, fixed** | the held-out synthetic buffer used for `heldout_synth_bpb` | `synth_math.py:427` |
| **ladder stage data** | `--seed`, plus `seed + 1 + stage.idx` per earlier rung | rehearsal documents for each earlier stage | `curriculum.py:127–128` |
| **ladder attempts** | `1337 + attempt` | the retry seed for a stalled rung | `ladder.py:100` |
| **gate problems** | **`1234`, fixed** | which 800 held-out problems the gate evaluates | `curriculum.py:188` |
| **held-out seed split** | **`778899`, fixed** | which 200 seeds are the gate partition | `synth_math.py` `GATE_SPLIT_SEED` |
| **v9 program run** | `1337` | `ProgSource` document stream, model init, batch order | `train_v5.py --seed` |
| **v9 program gate** | **`1234`, fixed** | the 800 fresh programs `prog_gate` evaluates | `prog_curriculum.py` default |
| **program task ranges** | `a∈2..9, b∈0..99, M∈9 primes, n0<M, k∈1..8` | the whole support; a fresh draw is held out | `synth_prog.py` |
| **probe: cot vs direct** | `11` | problems drawn for `probe_cot_pair.py` | `--seed` |
| **probe: error taxonomy** | `7` (+ `k`) | problems drawn for `probe_direct_errors.py` | `--seed` |
| **probe: loop reads** | `3` | sequences drawn for `probe_loop_reads.py` | `--seed` |
| **flat-pointer training** | `1337` default; `1337–1341` for the 5-seed sweep | model init, document stream (table/start/k and the pass count per batch) | `flat_pointer.py --seed` |
| **flat-pointer eval set** | **`1234`, fixed** | the 4,000 held-out documents; the first 400 are the original n=400 eval set | `flat_pointer.py --eval-seed` |
| **v10 / v11 training** | `1337`; `1338` for the second control (`v11-r1-s2`) | model init, corpus order, batch RNG, pass-count RNG (separate stream, `--seed + 100003`) | `train_v5.py --seed` |
| **probe_abl buffer** | n/a — deterministic | the prose eval buffer is the corpus constructor's own stream, **not** `--seed`; `--seed` only seeds synthetic buffers (program draws, GATE partition) | `probe_abl.py`; default `999_999` |
| **probe_next_head marginal** | n/a — deterministic | a disjoint 1 MB slice, out of sample | `probe_next_head.py` |
| **boundary-timing probe** | **`1234`, fixed** | the documents and packed windows | `probe_boundary_timing.py --seed` |
| **RPG SFT replay** | **`seed + 7919`** (`9256` at `--seed 1337`) | `np.random.default_rng` sampling FineWeb train windows & stochastic replay count | `sft_rpg.py --replay-frac` |

## The held-out prompt split

The split is a **frozen random 80/20 assignment**, not a numeric range and not a residue:

| | |
| --- | --- |
| gate set | `random.Random(778899).sample(range(1000), 200)` — exactly 200 seeds |
| train set | the other 800 seeds |
| constants | `GATE_SPLIT_SEED = 778899`, `GATE_FRACTION = 0.2` (`synth_math.py`) |

Verified: disjoint; uniform in every decimal digit position on both sides (chi-square
1.5–9.4 on 9 df, critical value 16.9 at p=0.05); same set in every process (Mersenne Twister
is stable). The prompt space is `10 rules x 1000 seeds x k`; a gated prompt is one whose
*operand* the model has never seen.

**Two earlier splits were wrong in the same way and both were caught by reading raw sampled
prompts, not the summary number.** A split keyed on the seed's numeric residue is a split on a
digit:

| split | what it removed from training | how it showed up |
| --- | --- | --- |
| contiguous 000–799 / 800–999 | hundreds digit 8–9 | 72% of errors had the last two digits right, only the hundreds digit wrong; every sampled error had an input hundreds digit of 8 |
| `seed % 5` | units digit 0 and 5 (`s % 5 == 0` *is* "units digit is 0 or 5") | 58% of answers ended in 0 against 15% of targets; 40% were the correct answer rounded to the nearest ten |

Both produced gate readings (21.0% and 2.6–5.4%) that looked like partial competence and were
distribution shift.

**Critical caveat — this only holds for runs trained through the curriculum path.** The seed
split was added with the ladder (`versions/v8-ladder/`). The generator's default range is
`(0, mod)`, i.e. 0–1000, so **every earlier run (v1–v7) trained on seeds 800–999 as well.** The
gate is therefore *not* a held-out instrument for those checkpoints; running it on a v6/v7
checkpoint measures retrieval, not generalisation. This is the same contamination the scale
audit found at 94.5% (`docs/audit-scale.md` B1).

## What is reproducible, and what is not

Measured directly:

| | reproducible from the seed? |
| --- | --- |
| synthetic documents (any kind) | **yes, byte-identical** (SHA-256 verified) |
| curriculum stage documents | **yes** |
| gate problem set | **yes** (fixed seed 1234) |
| eval buffer | **yes, and identical for every run** — it uses 999_999 regardless of `--seed`, which is deliberate: held-out numbers are comparable across runs and checkpoints |
| model initialisation | **yes** |
| a training run, bit-exactly | **no** — same seed diverges at ~5×10⁻⁷ after ~3 steps |

The divergence is floating-point nondeterminism: `torch.are_deterministic_algorithms_enabled()`
is `False`, and the chunkers use `scatter_reduce`/index assignment where CUDA does not
guarantee ordering. It compounds.

**Consequence for method.** Two runs of the same arm will not match loss-for-loss. Every
comparison must go through a held-out gate with a confidence interval, never a loss-trajectory
match. Bit-exact reproduction is available with
`torch.use_deterministic_algorithms(True)` plus `CUBLAS_WORKSPACE_CONFIG=:4096:8` and a
deterministic replacement for the scatter in the chunk-index computation, at a throughput cost
— worth it only for debugging a specific numerical difference.

## Dead parameter, recorded so it does not mislead

`SynthMathSource(seed=...)` stores the seed but the eval buffer uses `999_999` and the training
stream comes from the trainer's RNG. Passing a different `seed` therefore does **not** change
the held-out evaluation set. The parameter is inert; do not assume it separates runs.

## A dead `--seed` that was found and fixed

`probe_abl.py`'s `--seed` was inert for prose: a `Random` was constructed and never used, and the
"held-out" buffer was the first bytes of the **training** stream. Fixed 2026-12-01 (review 4, T8):
prose checkpoints now read the run's own held-out eval buffer, and `--seed` is documented as
seeding synthetic buffers only. The label it prints names which buffer was used — check it before
quoting a delta.

## Values actually used by each recorded run

| run | seed | steps | stage | d_outer |
| --- | --- | --- | --- | --- |
| `runs/v6-scalar-stop/direct` | 1337 | 2400 | — | 160 |
| `runs/v6-scalar-stop/ramp` | 1337 | 2400 | — | 160 |
| `runs/v7-recon/small` | 1337 | 2400 | — | 160 |
| `runs/v7-lookback/small` | 1337 | 2400 | — | 160 |
| `runs/v7-lookback/alldec` | 1337 | 2400 | — | 160 |
| `runs/ladder/stage0-a0` | 1337 | 2000 | 0 | 160 |
| `runs/v10-0`, `runs/v10-a`, `runs/v10-b` | 1337 | 5000 | — | 160 |
| `runs/v11-r1` | 1337 | 8000 | — | 160 |
| `runs/v11-r1-s2` | 1338 | 8000 | — | 160 |
| `runs/v11-r3` | 1337 | 8000 | — | 160 |
| `runs/flat-pointer` | **not archived** — run predates args logging; 1337 is the `flat_pointer.py` default, not a record | 40000 | — | 256 (`d`) |
| `runs/flat-pointer-ext/start-at-end-s1337` | 1337 | 40000 | — | 256 (`d`) |
| `runs/flat-pointer-ext/seed-1337..1341` | 1337–1341 | 200000 | — | 256 (`d`) |
| `runs/step1*` (`chunked_pointer.py`) | 1337 (train/data; pass RNG `seed+100003`); `1234` (eval); `778899` (disjoint entity pool split) | 15000–30000 | 1 | 128 / 256 |
| `runs/step2-1s-*`, `runs/step2b-1s-L2-R6-norm` | 1337 (`999_999` for `probe_abl` 64 KB buffer) | 5000 | 1 | 160 |
| `runs/v13-1s-d512-L{1,6}-R1` | 1337 (`fineweb_400mb.eval.npy`, seed `999_999` for `probe_abl`) | 5000 | 1 | 160 |
| `runs/v13-ov-d384-*` | 1337 (`fineweb_11500mb.eval.npy`, seed `999_999` for `probe_abl` & `probe_pass_norms`) | 15000 | 1 | 160 |
| `runs/v13-step3/wp1/` | `probe_v13_diag.py`: `name_split` `0`, `fineweb_11500mb.eval.npy` (`999_999`), re-emission `0..5` | — | 1 | 160 |
| `runs/v13-step3/cp-*` | 1337 (train batches), 1234 (eval `n=1000` / `500`), 778899 (`fixed12` pool) | 8000 / 4000 | 1 | 160 |
| `runs/v13-step3/rpg_data/` | `build_rpg_split.py`: pool split `778899`, train `1337` (9,000 rows), eval `4242` (540 rows) | — | — | — |
| `runs/v13-step3/sft-*` & `rpg_eval/` | `sft_rpg.py` `1337` (2,250 steps); `eval_rpg_barks.py` `--gen-seed 1234`; `sample_panel.py` `--seed 1337` | 2250 | 1 | 160 |
| `runs/v14/v14-d384-*` | `1337` (`fineweb_11500mb.eval.npy`, `999_999` for `probe_abl`/`probe_pass_norms`/`probe_v13_diag`, `sample_panel` `1337`) | 15000 | 1 | 160 |
| `runs/v14/sft-*` & `rpg_eval/` | `sft_rpg.py` `1337` + replay RNG `seed+7919` (`9256`); `eval_rpg_barks.py` `1234` | 2250 | 1 | 160 |

Read from each run's `config.json`, which is the authority.