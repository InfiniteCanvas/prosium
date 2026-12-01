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
| **probe: cot vs direct** | `11` | problems drawn for `probe_cot_pair.py` | `--seed` |
| **probe: error taxonomy** | `7` (+ `k`) | problems drawn for `probe_direct_errors.py` | `--seed` |
| **probe: loop reads** | `3` | sequences drawn for `probe_loop_reads.py` | `--seed` |

## The held-out prompt split

| range | use |
| --- | --- |
| seeds **000–799** | curriculum **training** (`TRAIN_SEEDS`) |
| seeds **800–999** | curriculum **gating** (`GATE_SEEDS`) — never trained on |

The prompt space is `10 rules × 1000 seeds × k`; the split is on the seed, so a gated prompt is
one whose *operand* the model has never seen.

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

## Values actually used by each recorded run

| run | seed | steps | stage | d_outer |
| --- | --- | --- | --- | --- |
| `runs/v6-scalar-stop/direct` | 1337 | 2400 | — | 160 |
| `runs/v6-scalar-stop/ramp` | 1337 | 2400 | — | 160 |
| `runs/v7-recon/small` | 1337 | 2400 | — | 160 |
| `runs/v7-lookback/small` | 1337 | 2400 | — | 160 |
| `runs/v7-lookback/alldec` | 1337 | 2400 | — | 160 |
| `runs/ladder/stage0-a0` | 1337 | 2000 | 0 | 160 |

Read from each run's `config.json`, which is the authority.