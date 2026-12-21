# AGENTS.md

Instructions for AI agents working in this repo. Read this **and** `docs/` before
changing anything. The docs are the project's memory; this file is the subset you will
get wrong if you only skim.

---

## Python: uv, exclusively, no exceptions

There is **one** way to run Python here:

    uv run python script.py
    uv run python -m pytest
    uv sync                      # create/refresh .venv from pyproject.toml + uv.lock
    uv add <pkg>                 # never pip install

`uv` is at `~/.local/bin/uv` and is **not on `PATH`** — either use the full path or
`export PATH="$HOME/.local/bin:$PATH"`. Do not install uv into the project `.venv`
(that creates a bootstrap problem: removing `.venv` takes uv with it).

Do **not** use `pip`, `python3 -m venv`, `virtualenv`, `conda`, `pyenv`, or system
`python3` for anything in this repo. Do not create a second environment "just for
scratch". If a package is missing, `uv add` it and commit the lockfile change.

Why this is not cosmetic: the default aarch64 torch wheel on PyPI is the **cu130** build,
and the only wheel carrying a native `sm_121a` cubin for this GPU is **`torch 2.15.0+cu132`**
from `download.pytorch.org`. An unpinned install silently picks the slower build — no
error, no warning, just a box that runs slower forever. uv is configured in
`pyproject.toml` with `index-strategy = "unsafe-best-match"` and an explicit
`pytorch-cu132` index to prevent exactly that.

Corollary: if `pyproject.toml` and `uv.lock` disagree with what you installed, the lockfile
is right and your environment is wrong. Run `uv sync`.

---

## The hardware is not what the docs first said

This machine is an **ASUS Ascent GX10** — an OEM partner GB10 system, *not* an NVIDIA DGX
Spark Founders Edition. See `docs/findings.md` §1. Consequences that bite:

- **121.6 GiB usable memory, not 128.** The official figure is 128 **decimal** GB; `free -g`
  printing `121` is correct, not a fault, and not missing RAM. Plan against ~113 GiB free.
- **GB10 UMA page-cache CUDA OOM trap (`docs/findings.md` §46).** After heavy disk I/O,
  Linux `buff/cache` (`Inactive(file)`) is not always reclaimed synchronously on CUDA init,
  starving `torch.cuda.mem_get_info()` (`cuDevicePrimaryCtxRetain` OOM even when `free -h`
  shows `>100 GiB` available). If CUDA OOMs at startup with `>50 GiB` in `buff/cache`,
  verify with `free -h` and `torch.cuda.mem_get_info()` and ask the user to flush caches
  (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`).
- **CUDA works directly on the host — the old `cuInit` error 304 is gone.**
  Verified 2026-11-25: `torch 2.15.0+cu132` reports `cuda_available=True`, capability
  **`(12, 1)`**, and a bf16 matmul executes on `NVIDIA GB10` with no container (`docs/findings.md`
  §1 records the same). Training runs on the host. Keep the docker path as a fallback only if
  the fault returns; do not reach for it by default.
- **`aarch64` only.** No x86-64 artifacts, no wheels that "should be fine".
- GB10 targets compute capability **12.1** (`121-real` in CMake); CUDA Toolkit **13.0** is
  the current minimum.
- Partner OEMs publish firmware independently of NVIDIA — **DGX Spark update instructions
  do not transfer to this box.** Use ASUS guidance.

---

## Data lives on an external drive, behind symlinks

`data/raw` and `data/processed` are **symlinks** into `/media/chaana/Data/prosium/data/`
(a USB4 NTFS drive). `data/private/` stays on the internal SSD.

**The HuggingFace cache is also on the drive**: `~/.cache/huggingface` is a symlink to
`/media/chaana/Data/prosium/hf/` (moved 2026-11-25; 74 GB freed on the SSD). Every model
and dataset `from_pretrained` or `snapshot_download` pulls lands on the drive
automatically. Consequence: **if the drive is unmounted, any model load fails** with a
confusing "not a local folder and is not a valid model identifier" error rather than a
clear unmounted-path message. Check the mount first.

The drive is **94% full (60 GiB free)** as of 2026-12-02. A 4B donor is ~10 GB, a 27B is
~55 GB in bf16 — check `df` before a large pull. If udisks2 automounts the drive at
`/media/chaana/Data1` instead of `/media/chaana/Data`, `experiments/train/data_v5.py` falls back
to `/media/chaana/Data1/prosium/data/processed` for **reads** (`docs/findings.md` §8).

**Before any job that writes under `data/`, run:**

    tools/collect/check_mount.sh

If the drive is unplugged the symlink target is an unmounted mountpoint: writes silently
land on the SSD instead, and a "clean up" can look like it succeeded. The guard refuses to
run in that state; do not work around it.

Do not put secrets in `data/processed/`: NTFS has no POSIX modes, so nothing there can be
private. Private corpora (novels, preferences) go in `data/private/`, which is gitignored.

---

## Read this before training or proposing architecture

The project has **already rejected** some questions as not worth answering. Do not
re-propose them:

- **Do not benchmark decode speed to decide anything.** At batch 1, looping is
  *bytes-neutral*: dense `D` params read once costs the same weight bytes as `L` shared
  params read `R` times when `D = L·R`. Loops are not a decode-speed win and nobody here
  thinks they are. (This was measured, then discussed, then dropped.)
- **Do not run a FLOP-matched dense-vs-looped sweep to "find out if looping wins".** The
  reason for looping is *capacity*: this box has far more compute than bandwidth, so extra
  serial compute is nearly free. That is an accepted design decision, not a hypothesis
  under test.
- **Q3 ("does the model consolidate invented names in context?") is answered** in
  `docs/findings.md` §5c: at stage-1 resolution (~37 B/chunk) the 2-stage H-Net keeps novel proper
  nouns in **1 chunk from the first mention** (1.3% internal split rate) rather than
  consolidating them gradually across mentions. Note that in 1-stage (`--n-stages 1`, v12) at
  stage-0 resolution (~4.57 B/chunk), 9-byte tokens operate at subword granularity
  (`word_stage0=1.0`, `name_stage0=0.946–1.000`).
- **Do not propose a fixed-R loop again without reading the findings below.** Fixed-R looped
  depth inside a 2-stage H-Net bypass gets compiled away at inference, whereas removing the
  bypass in `versions/flat-pointer/` or removing Stage 1 in `versions/v12-1stage-loop/`
  fundamentally changes what is load-bearing.

Target for the first model: **~80–150M params, looped depth, dynamic encoding, emergent
entity awareness, byte-level.** Build the training harness first; keep the architecture
minimal and make one change at a time so failures stay attributable.

### The loop finding, and the versions that produced it

The project's premise was that looping buys capacity for free: `L` shared layers applied `R`
times cost `L` parameters and `L·R` compute, and this box has compute to spare. The premise
is sound about *parameters*. It is wrong about *inference*.

**A fixed-R loop is load-bearing while the rest of the network is immature, and then the
model finds a one-pass circuit that does the same thing.** Measured four times, in four
different settings, with two instruments that agree:

| setting | loop ablation | what happened |
| --- | --- | --- |
| v1, 156.6M, prose | *(invalid: −4.12 nats exceeded 5.5452 uniform floor)* → **0.000** by step 5,000 | held-out bpb fell 2.37 → 1.41 while the loop went idle (`versions/archive/v1-two-stage-pass-through/`) |
| v2, 58M, empty latent state | −0.34 → −0.68, a third of v1's | **twice** the gradient share: used more, needed less |
| recurrence task, exact answers | R=4 trained to 0.346 nats, R=1 to 1.214 | but R=4 predicted *identically* with 1 or 4 passes |
| curriculum stage 1, verified maths | n1:0.458→n4:0.453 at step 227 | dead flat by step 499, at bpb 0.42 |

Five mechanical fixes were applied first and all worked as designed without changing the
outcome: tied router projections, gate init 1.0, 12 layers as three GGGA cycles, the middle
stage's residual removed, and an orthogonal write with a write norm. They are why the
architecture trains stably; they are not why the loop would matter.

Two things *did* delay the collapse, and both are dead ends:

- **Shallower passes.** Holding total work at 48 layer-applications but cutting each pass
  from 12 layers to 4 (4×12 instead of 12×4) gives n1:0.798 → n4:0.454 at step 249 — a
  0.344-nat gap against the deep version's 0.002, seventy times larger. It still flattened,
  by step 749. **Do not cite this as "delaying the collapse" as if it were a fix**: it moved
  the floor and not the outcome, and v11 closed the question directly (below).
- **Adaptive computation time** (`--inner-act`, `versions/archive/v5-act/` — closed dead end).
  Each position halted itself in `[inner_act_min, inner_loops]` against a ponder cost. The
  ponder weight was a knife edge (0.01 spent 11 passes everywhere, 0.20 spent 1) — both
  degenerate (`std = 0`), and price conditioning was inert to four decimal places.

**A sixth finding, and the one that constrains any adaptive-depth design: giving the model
the option to skip the loop lets it skip the loop.** With a free stop counter at 156.6M the
pass count collapsed to 1.00 within 200 steps, while the routers were recovering normally.
The mechanism is structural, not a bug: at init the loop's random increments add noise, so
halting immediately lowers the loss, and once at one pass the model never discovers the loop
was worth using. v1's loop was load-bearing for a thousand steps only because it had no
choice — it always ran four passes.

Two consequences.

- **A stopping rule must not be free from step 0.** The floor has to be ramped: force the
  maximum passes while the loop is learning to be worth running, then decay the floor and let
  skipping become possible. `--act-ramp-frac` does this, and the forced branch must emit a
  *zero* increment, not a one — saturating the counter forces a halt at the first pass, which
  is the opposite of a floor.
- **Report the pass count, not the loss, when judging an adaptive-depth fix.** The loss looks
  fine while the counter collapses, because skipping a useless loop is locally optimal.

**A seventh finding, and the one that resolves the question: depth in tokens works where
depth in weights does not.** The same checkpoint, the same distribution, one prefix, two
operators. The `answer_pair` generator emits both forms in training, so the model has seen
each:

    series x-11  seed 606 n 02 ⇛ 544      want 584   -> WRONG (echoed a neighbour)
    series x-11  seed 606 n 02 ⇝ 606→595→584          -> RIGHT
    series x*2+3 seed 133 n 04 ⇛ 133      want 173   -> WRONG (echoed the seed)
    series x*2+3 seed 133 n 04 ⇝ 133→269→541→85→173  -> RIGHT

Exact match over 100 problems (25 each at depths 2, 4, 6, 8): **direct 1%, chain 95%.**

The model executes a depth-8 recurrence correctly 92% of the time when it spends tokens on it,
and 0% when it must compose the same recurrence into one forward pass — with twelve inner-loop
passes available to try. So depth in weights was never a capacity ceiling. The capacity is
present and unusable inside a single pass. Serial depth inside a forward pass gets compiled
away; serial depth in the token stream does not, because each token's computation is trivial
and the composition lives in the data.

Two caveats, both real. The chain form also gets more total compute, so this is not a
FLOP-matched comparison — but that is the mechanism under test, and the asymmetry is far too
large to be a compute accounting artifact. And the direct arm may be recoverable with pressure
aimed at it specifically; it was never trained on, because the loss does not distinguish the
two forms.

**Third caveat, resolved 2026-12-01 by finding 15.** The 1% was measured on a direct arm that
had never been trained on, with prompts from seeds the model had seen. With pressure aimed at
the direct form and a correctly split gate, the same question reads:

| arm | held-out accuracy (n=800) |
| --- | --- |
| trained on chain, depth 2 | **100.0%** |
| trained on direct, depth 2 | **97.1%** (two attempts: 97.5%, 97.1%) |
| trained on chain, asked in **direct** form | 0.2% — **retracted, invalid test** |

Direct composition of two steps is **learnable**: 97.1%, missing a 99% mastery bar on
arithmetic slips (293 of 300 exact, 4 within ±9, no echoed seeds, none applied once).

**The "chain does not transfer" row is retracted.** A stage-1 checkpoint was asked `n 02 ⇛`, a
format it had never seen — its training contains `n 02 ⇝` 7,727 times, `n 01 ⇛` 1,362 times and
`n 02 ⇛` **zero** times — so `⇛` meant "apply once" to it, and it answered the one-step value in
four of five sampled prompts (141/565, 820/833, 485/455, 224/261). The 0.2% measures operator
semantics, not transfer. Zero-shot transfer needs a savings curve, which has not been run.

What the original 1% figure measured was still a direct arm that had never been trained on.

**An eighth finding, and it is upstream of the loop: the chunk state does not carry the
bytes. The loop never received the operands.** A linear probe on the loop's *input* at the
seed's chunk, trained to recover the seed value: R² 0.025. A nonlinear MLP probe: R² 0.001.
The rule at the rule position: 11% against 10% chance. The sanity check that makes this
believable: the same probe reads the seed at R² 0.984 from the *byte embedding*, so the method
works and the chunk state genuinely lacks the information.

Why: the byte head is fed by stage 0's byte-level residual path, which sees raw bytes. Next-
byte prediction is served by that path. The chunked path — stage 1, the loop, the dechunk —
only has to contribute whatever the byte path cannot do alone, and for `seed 013 n 04 ⇛` that
is format and long-range structure, never digit identity. The digits are already available to
the head a shorter way round. So nothing ever pressured the chunk bottleneck to preserve byte
identity, and it learned exactly the semantic compression it was asked for.

This explains every earlier finding at once. The loop is load-bearing early (the byte path is
weak, the chunk path carries structure) and idles later (the byte path handles everything
local). The chain works because each step is written in bytes and read back through the byte
path — the computation is scaffolded across tokens, each one locally readable. Direct fails at
depth 2 because the answer needs a seed that is not in the chunk state, and the byte path
cannot do thirteen blocks of arithmetic on digits it sees once. And the pass curve is flat
because more passes on a state without the operand cannot compute anything.

It also names the tension at the heart of the project. Entity chunking *wants* to abstract
away surface form — that is what makes a name one token. Arithmetic *needs* surface form. The
router is doing the right thing for entities and the wrong thing for numbers, and both are
the same mechanism.

**What this means for the next architecture proposal.** Buying serial depth in weights at
58–157M has now failed in every variant tried: fixed R at two depths, an empty latent state, three router
and gate fixes, ACT with a free halting head, ACT with price conditioning, a scalar counter
with four different poolings, a ramped floor, convergence-trained halting, and
correctness-gated halting. Every one reproduces the same pass curve: load-bearing early, flat
within a few hundred steps, then either idling or running to maximum while changing nothing.

Depth in tokens is measured and works — 95% against 1%. **Do not build another loop
variant** — every variant above failed, and the eighth finding says why: they were all a state
that did not contain the question. Fix the bottleneck before the loop. Until then every loop
measurement is confounded by a reading failure one stage upstream.

**Byte-reconstruction on the chunk state was tried and does not work** — four variants in
`versions/archive/v7-recon/`, the clean one with the router held healthy by a 1.0 anchor: recon at the
digit floor, seed R² 0.000 at step 1000. Forward reconstruction is causally impossible (the
chunk state is the hidden at a boundary and the encoder is causal). Backward reconstruction
collapses the router unless anchored, and anchored, the target is too demanding for an
auxiliary loss to impose against an LM loss that has no reason to want it. Do not propose it
again. The architectural alternative — **a byte lookback** (`versions/archive/v7-lookback/`, closed
partial) — moved seed R² only slightly from −0.004 to **+0.014** at `n=2,000`, far too weak to
make a bypassed 2-stage loop compute.

**The one loop experiment still worth running was run, and it worked** (`versions/flat-pointer/`,
findings §20). Strip the token escape hatch: a model with no chunkers and no residual bypass, so
the shared block applied R times is the only trunk, on k-hop pointer chasing with R drawn per
batch. The loop is load-bearing there. The strongest form, replicated on **five seeds** at
200,000 steps (`runs/flat-pointer-ext/seed-*/`): because `k` and `R` are drawn independently,
`acc(k=1)` against `R` is a pass-count sweep at fixed depth, and it reads
**0.167–0.199 at R=1 against 0.993–1.000 at R >= 2, in all five seeds.** Two corrections to the
first reading of that result:

- **The ceiling was a one-byte layout offset, not the loop.** The answer position held `k=` right
  before the letter to predict, so one attention hop was spent fetching the operand.
  `--prompt-format start_at_end` removes it and the ceiling goes 0.83 → 0.99 at the same pass
  count. What the layout fixed was the ceiling, not the cost: one-short accuracy is
  0.34 / 0.61 / 0.73 at 200k across five seeds (`R = k+1` at 0.96–0.99), cheaper with training than
  at 40k and never free. **`acc(4,R=4) >= 0.85` is met on 3/5 seeds with a spread of 0.55–0.85 —
  report "passes compile into fewer" as *not established*, not as a pass.**
- **The gates vary by seed and predict the results.** Final gates run from
  `[0.03,0.08,0.17,0.35,0.69,0.35]` to `[0.05,0.12,0.32,0.76,1.53,1.36]`; the weakest-gate seed has
  the lowest `R = k+1` cells. Accuracy at a given `R` measures gate configuration as well as pass
  count, so report the gates with any pass-count claim. Revisit documents explain only 0–33% of
  the `R >= k+1` errors, so the residual ceiling is not cycles.
- **"0.9 at the matching pass count" was a `n = 400` artifact.** At `n = 4,000` the one-short
  diagonal is 0.19 / 0.40 / 0.39 and the R=1 floor is mostly an *echo of the neighbouring token*
  (59–95% of predictions), not a chance level.

**v11 closed the extra-passes question in 2-stage `v10-a` directly** (`versions/archive/v11-extra-passes/`, findings §22).
Extending a load-bearing inner stage from R=1 to R=3, with the new gates zero-initialised so they
are an exact no-op: the gates opened to **1.2%** of pass 1's magnitude and stopped, and two extra
passes bought nothing. The run-to-run noise bar was measured with a second control seed
(**0.0020 bpb mean, 0.0046 max**); the treatment differs from the control by 0.0024 / 0.0082 — a
measured tie. The 64 KB pass curve reads `n2−n1 = +0.00004 ± 0.00003` nats. So: **a load-bearing
loop does not become more useful by being given more passes at 50M params on prose when stage 1
remains in front of it.** That is a different claim from "loops cannot be load-bearing", which
flat-pointer falsifies.

**v12 (2026-12-02) proved a 1-stage local codec clears T9 Item 3 cleanly (`versions/v12-1stage-loop/`,
findings §23).** Removing stage 1 (`--n-stages 1`, `v10-a`'s `2+2` `window=16` attn stage 0) puts
a shallow global-attention `InnerLoopedNet` directly on the critical path:
- **T9 Item 3 cleared at 21–22M params** (400 MB FineWeb, 5k steps): `gate_zero` reads
  `−1.731` (`2A`: `L=2, R=1`), `−1.766` (`2B`: `L=2, R∈1..6`), and `−1.158` nats (`2C`: `L=12, R=1`);
  `resample` reads `−0.2646` / `−0.0976` / `−0.2426` nats (`18.8–29.0%` gradient share), all under the
  `5.5452` uniform floor, and all three beat 50M `v10-a` (`1.6376–1.7045` vs `1.7509` bpb).
- **Stage-0 router MUST remain untied (`router_tie_outer=False`):** a tied router (`cos(u_t, u_{t-1}) < 0`)
  is symmetric and double-fires around single-byte delimiters (`|z|o|ra|>`, `s|aba|:t|ali|`),
  burning chunk budget (`ent_split = 0.430`).
- **Do not enable `--inner-proj --inner-state-norm` on prose (`2B-norm`):** post-update `RMSNorm`
  collapsed into a `cos_prev = 0.99990` fixed-point attractor, degraded bpb (`1.7511`), cut
  `resample` to `−0.0165`, and made extra passes hurt (`n6 − n1 = +0.00096 ± 0.00028` nats).
- **Why `L=2, R∈1..6` (`2B`) still lost to `2A`/`2C` on 5k prose:** `random_passes=1,6` created a
  12:1 Pass-1 norm spike (`|step| = 14.67` vs `1.26` in pass 2) and penalized `R=1` batches
  (`1.7045` vs `1.6376` / `1.6384` trainer bpb), leaving `n6 − n1 = −0.00138 ± 0.00035` nats
  (`3.9σ`, monotonic through `n5`, ~0.002 bpb). Meanwhile `L=2, R=1` and `L=12, R=1` tied on 5k prose.
- **Cold-start synthetic pointer chasing (`experiments/train/chunked_pointer.py`):** stalled at the
  12-entity uniform guess floor (`ans_ce = 0.437`, `resample = +0.0001`) because Stage 0's
  `residual_proj` (`s0_res = 1.874`) captured the local floor first. Test retrieval via
  prose-pretrained fine-tuning next (`docs/todo/README.md`).

**v13 (2026-12-04) delivered the first confound-free prose looping win behind `v12`'s 1-stage local codec
(`versions/v13-write-norm-loop/`, findings §24).** In a width-matched (`d_inner=384`, 15k steps, 492 MB
FineWeb) comparison:
- **Confound-free `R=1 → R=6` gain (`Arm D`, `--inner-write-norm`, `2.93M` params):** hits **`1.5451` bpb**
  (`1.5988` 64 KB) vs **`1.5873`** for the `L=1, R=1 + write_norm` control (`A-wn`, `2.93M`), **`1.5959`**
  for plain `L=1, R=1` (`A`, `2.93M`), and **`1.5153`** for unshared `L=6, R=1` (`B`, `11.05M`). Pure
  `R=1 → R=6` looping accounts for **83%** of the gain (`−0.0422` trainer / `−0.0381` 64 KB bpb), closing
  **58.6%** of the `A-wn → B` (`63.0%` of `A → B`) depth gap with `3.77×` fewer total params.
- **Router & inner utility match/exceed 11M `L=6`:** `Arm D` lifts `resample` to **`−0.3476 ± 0.0165`** nats
  (vs `−0.3288` in `B`), `gshare` to **`39.72%`**, and sharpens Stage-0 routing to `p0_std = 0.312` /
  `p0_frac_thr = 0.033` (vs `0.247 / 0.157` in `A-wn`), while `--inner-write-norm` keeps per-pass updates
  bounded (`step_rms = 1.04..1.30`, `gate_corr_vs_0 = +0.44..+0.76`) without `v12 2B-norm`'s fixed-point collapse.
- **Unnormalized fixed `R=6` (`C`: `1.5793`) and `--inner-input-mix` alone (`E`: `1.5901`, `α = 0.215`)
  missed the gate:** both blew up Pass 5–6 update norms (`step_rms = 4.98 / 5.33`, anti-correlated late
  gates `−0.53..−0.73`). Keep `--inner-write-norm` on for fixed-`R` prose runs.


---

## uv does not re-download: it hardlinks from a 109 GB cache

`~/.cache/uv` was already populated on this box. Installing torch is a cache hit, not a
2 GB download, and `uv sync` finishes in minutes. If a "reinstall" seems slow, check
whether you are on a different filesystem than the cache (uv falls back to copying) rather
than assuming network.

The side effect that confuses everyone: `.venv` reports ~5.3 GB but those bytes are
**shared** with the cache via hardlinks (same inode, link count 2). `.venv` is not really
5.3 GB of new disk. Do not measure disk cost with `du -sh .venv`.

## Data budget, stated correctly

The model is **byte-level**: ~4.5 bytes per token. So "tokens per parameter" needs
converting:

    bytes seen = (target_tokens_per_param / 4.5) × params

The corpus budget, in **bytes per parameter** (the model is byte-level, so this is the
unit that matters):

    14.86 GB of bytes / 20 B/param = **743M params in a single pass**

At 150M params that is 20 B/param after only 1/5 of one pass; 2–4 passes are healthy at
this scale. **FineWeb-Edu is not needed below ~750M.** Do not quote "we don't have enough
data" for a 150–300M model.

The constraint is **training time, not data**. Measured on this box: the 75M H-Net trains
at ~80 KB/s, the 94M dense at ~20 KB/s; throughput scales ~1/params. So 150M at 40 B/param
is ~42 h, 300M is ~167 h, 740M is ~507 h — but those are a 1/params extrapolation that was
**measured 3× too pessimistic** at 4B (findings.md §12). Gemma-4-E2B (5.1B) trains at a
measured **1.1 Ktok/s, bs4×1024, 67.6 GiB, no headroom**: 0.5 B/param is 6 days exclusive.
See `findings.md` §7 and §12 before proposing a run, and measure before quoting an
extrapolation as a number.

**On the GB10, GPU memory is host memory.** A larger batch OOM-killed the kernel, not CUDA
(findings.md §12). Budget against ~113 GiB total system.

**Memory-resident jobs run one at a time; everything else can overlap.** The rule is about
*memory contention*, not concurrency. On unified memory, a resident model + optimizer +
activations all count against the same 113 GiB, so:

- **One memory-resident job at a time** — training, or anything loading a model. Before
  launching: `ps -eo cmd | grep "[p]ython3 experiments"` — if it prints a line, wait.
  A 3-model evaluation run *alongside* a 53 GiB training job was driver-OOM-killed and took
  the training run with it, at step 250 with no checkpoint (2026-11-26). Both lost.
- **E2B (4B) is the hard ceiling case:** 67.6 GiB torch-reported with effectively no
  headroom — nothing else resident, not even a small eval.
- **0.8B-class jobs (25–50 GiB) have room** for pure-CPU work in parallel: data pulls,
  log analysis, editing code. These do not contend for memory.
- **Verify a guard actually gates its launch.** A `cmd && echo BUSY || echo clear; nohup …`
  chain ran the `nohup` unconditionally and left two writers on one output file. If a guard
  matters, put the launch inside the success branch.

(Correction: this file earlier said the corpus carried "80–150M". That was BPE-token
arithmetic applied to a byte-level model — the bytes-per-parameter figure is 4.5× larger.)

Do not report tokens without saying whether they are bytes or BPE tokens. Report **bpb**,
never raw loss, when comparing anything.

---

## Corpora: what exists and what it is for

See `docs/corpus-status.md` for the authoritative table. In brief:

| Corpus | Path | Stage |
| --- | --- | --- |
| Gutenberg, cleaned + normalised | `data/processed/gutenberg_norm.jsonl` | pretrain / anneal |
| Dialogue sets | `data/processed/sft/*.jsonl` | **SFT only, never pretrain** |
| Novels | `data/private/novels/in/` | **empty — do not fabricate** |

- `role-play-bench` is **eval-only and deliberately not downloaded**. Never train on it.
- The dialogue sets carry `"split": "sft_only"`. Respect it.
- The corpus has already had Gutenberg boilerplate stripped and typography normalised
  corpus-wide. **If you add a new corpus, run it through the same
  `tools/collect/normalise.py` table** — otherwise curly quotes become a style signal that
  only exists in one corpus.

---

## Things that are deliberately absent

Do not "helpfully" add these:

- **Tokeniser / packing code.** Byte-level substrate; there is no vocab to train. Packing
  depends on decisions not yet made.
- **A base-model training run at 250–400M.** The spec in `docs/archive/specs/base-model.md` is
  provisional and the first target scale remains small while resolving prose loop gains.
- **FineWeb-Edu corpus caveat.** `data/processed/fineweb_edu.jsonl` was **downloaded
  2026-11-26** (43.7 GiB, 9.67M docs — `docs/corpus-status.md`). While Gutenberg alone suffices
  for <750M token-budget arithmetic (above), FineWeb-Edu is used for broader prose training
  and caches (`fineweb_400mb.*`); **the pull is unfiltered and not typography-normalised**
  (see `docs/archive/audits/v5-audit.md` P6 and `docs/corpus-status.md`).
- **Novel texts.** No synthetic stand-ins, no downloading copyrighted works. The pipeline
  exists; the user supplies the files.

---

## Say where it came from

Every borrowed component — dynamic chunking, the mixers, the loop, the loop's framing — is
tabulated in **`docs/provenance.md`** with its source, its status (**faithful** / **adapted** /
**inspired only** / **not used**) and the file it lives in. Do not describe something as "H-Net
style" or "GLM-style" in a doc without naming which of those three it is; the distinction is
the difference between a result that can be compared with the source and one that cannot.
`provenance.md` §9 lists the borrowings that have *not* been checked against their sources,
which is the list to read before trusting a comparison.

## Verify before you claim

- Numbers in `docs/` are **measured**, with the method stated. If you add a number, say how
  it was measured. If you cannot measure it, label it as an estimate.
- Prefer running a small check to asserting. Several claims in this repo began as
  plausible assumptions and were wrong (e.g. `gutenberg_clean_en` is not clean; the "128 GB"
  reading; the corpus token estimate).
- When a doc contradicts a measurement, **fix the doc**, including this one.
---

## Mistakes this project has already made

Every one of these produced a confident, wrong result that was reported before it was caught.
They are here because knowing the shape of an error is what lets you catch the next one.

### Measurement errors, the expensive class

- **An inverted sign, repeated for many rounds.** The ablation delta was documented as
  "positive means the inner stack helps" when the arithmetic made negative the helpful
  direction. Every ablation reading in the docs during that period was interpreted backwards.
  *Guard:* when a metric is a difference, write the sign convention into the log line and the
  docstring, and sanity-check the first value against the uniform floor.
- **Reading a curve off too few points.** Three points showed -4.12, -0.34, -0.011 and were
  called "a clean decay to zero". A fourth point, -0.056, contradicted it, and a correction
  was issued saying "there may be a floor". A fifth point, -0.0000, plus an independent
  checkpoint, showed the original reading was right and the *correction* was wrong. Two
  corrections in two rounds, both from deciding on one new sample.
  *Guard:* five points before calling a trend, and a single new point may not overturn an
  established one - it may only raise a question.
- **Ablating the path instead of the computation.** Zeroing the inner output, or replacing it
  with its own input, hands the stage decoder input it never saw. Values past the uniform
  floor of 5.5452 nats (8 bits over 256 bytes) mean the decoder broke, not that compute was
  removed. The v1 "compute" ablation read -3.59 nats while the loop's gradient share was
  0.2% - a decoder depending on the loop's output *shape*, not its work.
  *Guard:* use the gate-zero ablation (path keeps its shape and scale) and the pass curve;
  reject anything past uniform.
- **Gradient share as proof of usefulness.** v2 doubled the inner net's share (5.8% vs 2.9%)
  while halving the loss it was responsible for (-0.34 against -1.13 nats). Share measures
  where gradient flows, not what the network needs.
  *Guard:* significance needs a causal measure - ablation or the pass curve - never share
  alone.
- **A short arm is not a small experiment.** 600-step arms with `--warmup-frac 0.10` reach
  full learning rate by step 60 and measure the wrong regime: the same architecture reads
  -0.0007 there and -2.96 under a slow schedule. Two arms were also compared at different
  steps and the difference attributed to the change.
  *Guard:* match the regime (slow warmup or constant lr at the rate being compared), and
  compare at matched steps only.

- **A held-out split keyed on a numeric residue is a split on a digit — made twice.** The
  curriculum gate needs operands the training set never saw, so the seed split has to be
  disjoint without shifting the operand distribution. The first split was contiguous
  (train 000-799, gate 800-999) and removed the hundreds digit 8-9 from training: the first
  ladder gate read 21.0%, and 72% of the errors had the last two digits exactly right with
  only the hundreds digit wrong, every sampled error on an input whose hundreds digit was 8.
  The fix was `seed % 5`, which *is* the units digit — `s % 5 == 0` means the last digit is
  0 or 5 — so the gate became 100% seeds ending in 0 or 5 and training saw neither. The
  second ladder gate read 2.6% and 5.4%, with 58% of answers ending in 0 against 15% of
  targets and 40% equal to the correct answer rounded to the nearest ten.
  *Guard:* any split keyed on a residue is a split on a digit. Use a frozen fixed-seed random
  assignment (`GATE_SPLIT_SEED = 778899`), and check the digit histogram of both partitions
  before running anything. Both defects were caught by printing raw prompts, not by the
  summary number.
- **A gate can be out of distribution while looking strict.** Both bad splits produced a
  held-out number that read as *partial competence* (21%, 2.6%, 5.4%) rather than as a
  nonsense reading, because the model interpolates smoothly from what it saw. A held-out
  accuracy between chance and 99% is not automatically evidence of learning; it must first be
  shown that the held-out distribution is the same distribution.
- **The invariance prompt was missing a space, so the guard read 53% on one rung and 99.6%
  on another.** The gate's invariance check builds its second prompt in code:
  `comp = f"series x+{b} seed {x2:03d} n {k:02d}"` then `+ " ⇛ "`. It was `+ "⇛ "`, one
  character short, so the model was asked `... n 02⇛ ` where every training document reads
  `... n 02 ⇛ `. Every invariance number on that instrument measured robustness to a
  malformed prompt: stage 0 read 99.6%, stage 2 read 53%, and stage 1 passed its 95% bar off the
  same broken signal. Accuracy was unaffected, because the primary decode builds its prompt on
  the correct path.
  *Guard:* when a probe composes a prompt in code, assert the composed string matches the corpus
  format before the run, not after. `gate()` now asserts the trailing operator. A guard that
  reads *plausible but wrong* is worse than no guard: 99.6% looked like success and 53% looked
  like a real finding, and both were the same formatting error.
- **A batch of four copies of the same 2 KB.** `get_batch` on the synthetic paths asked for
  `block_size + 1 + batch_size * 64` bytes and then cut `batch_size` windows of `block_size`
  out of it. With `batch_size=4, block_size=2048` that is a 2,305-byte buffer, so every window
  start landed in `[0, 256)` and all four "examples" were the same ~2.3 KB of text shifted by a
  few dozen bytes. Measured: **9,220 distinct bytes per step** where the log printed
  `bytes/step=32768`, and each document was processed about 3.5 times redundantly. Every
  synthetic and curriculum run before 2026-12-01 trained this way.
  *Guard:* the buffer must hold one stride per example - `stride = block_size + 1 + 64`,
  `need = batch_size * stride`, window `i` starting at `i * stride + jitter`. Verify by
  measuring the longest shared run between two windows of a real batch, not by reading the
  code: after the fix it is < 10 bytes, before it was ~2,000.
- **The structured log said bpb = 0.0 while the console printed the right number.** The JSONL
  record wrote `"bpb": acc_lm / ln2`, and `acc_lm` is only accumulated when `--chunk-recon` is
  on (`if model.last_recon is not None: ... acc_lm += ...`). Every run without reconstruction —
  which is almost all of them — wrote `bpb: 0.0` into `runs/*/log.jsonl` while `print()` used
  `acc / ln2` and was correct. `acc` accumulates the model's LM cross-entropy only (ratio,
  anchor, ponder and recon go to their own accumulators), so `acc / ln2` *is* the LM bpb.
  *Guard:* a structured log and a console line that compute the same quantity from different
  variables will drift. Have the print read the dict it just wrote, not its own expression.
  Existing `log.jsonl` files from before this fix have `bpb: 0`; the `EVAL` lines in the journal
  are the record for those runs.
### Launch and wiring errors, found the same day (2026-12-01)

Four in one evening, all in new v10/v11 code. Each was caught by a cheap check rather than by
reasoning, and three of them would have produced a confident wrong result.

- **A launcher ran an all-attention stack for 2,900 steps.** `run_v10.sh` set the architecture
  through `--inner-pattern GGGA` but never passed `--mixer-kind gdn` or `--mixer-pattern GGGA`,
  and the config defaults to `attn`. With `mixer_kind = attn`, every `G` in the pattern resolves
  to attention, so the run was labelled GGGA and contained no GDN at all. Worse, v10-a's whole
  treatment is "demote stage 0 to attention-only", which is a no-op if the control is already
  attention-only.
  *Guard:* after every launch, read `config.json` and diff it against intent — the same guard this
  file already states for a different bug. It was honoured the second time and the run was
  restarted. Do not trust a launcher, including one written minutes earlier.
- **A head of the wrong width.** `Stage.forward` returns `y[..., :self.d_parent]`, so the child's
  output is already truncated to `d_outer`. The next-chunk head was built at `d_middle` and
  crashed on the first forward. Caught by a 6-step smoke test, which is what smoke tests are for.
- **A bare `except Exception` hid a real TypeError for a whole 5,000-step run.** `_next_chunk_loss`
  did `loss + aux` where `loss` is `None` when `model(x)` is called without targets. The
  gradient-share probe calls exactly that, inside `except Exception: return nan`, so every v10-b
  eval logged `gshare=nan` with no traceback. The bug was found by calling the probe outside the
  try block and reading the traceback.
  *Guard:* a bare `except` around a measurement is a silenced instrument. Catch, name the
  exception in the log, and return nan — never swallow silently.
- **Arms that "finished" in four seconds.** `--steps 3000` was passed to a run resumed from
  step 5,001, so the training loop `range(5001, 3000)` never executed and both arms exited
  immediately with status 0. The log said "done in 0.0 min" and looked like a fast success.
  *Guard:* `--steps` is an absolute target, not a delta. After a resume, check the first logged
  step number is above the resume step and advancing.

And one measurement error, the same class as the others in this file:

- **A positive control that could not have passed.** To check whether the next-chunk head was
  broken, the trained head was fed the byte embedding instead of the chunk state. It failed —
  but the head had never trained on that input, so failure was guaranteed and the control
  measured nothing. The valid control was to fit a *fresh* head on the source in question and
  see whether any head could beat the marginal. It also failed, and that time the failure was
  informative.
  *Guard:* a positive control must be something the instrument could plausibly succeed at.
  Feeding a trained probe a distribution it never saw is a negative result by construction, not
  a control.

### Silent bugs

- **The ponder cost had no gradient.** `passes_used` was accumulated with `.detach()`, so
  the ACT cost was a constant added to the loss whose gradient never reached the halting
  head. Weight 0.01 spent 11 of 12 passes for every position; raising the weight tenfold to
  0.1 changed nothing, and both runs were meaningless. The bug was found by asking why a
  tenfold increase had no effect, not by reading the code.
  *Guard:* for any loss term, check it is in the graph (`assert term.requires_grad`) and that
  changing its weight changes behaviour.
- **A launcher set flags it never passed.** `launch_v5_fixed_router.sh` set
  `INNER_ORTHOGONAL_WRITE=1` and `INNER_WRITE_NORM=1` but only the *other* launcher forwarded
  them, so a 2,000-step run trained the wrong architecture. Caught by diffing the run's
  `config.json` against the intended config.
  *Guard:* after launching, read `config.json` from the run directory and diff it against
  what you meant to run. Never trust the launcher.
- **A verifier that was wrong four times, blamed on the generator.** The sympy checker
  compared `x^5/5!` against `x^5/5` by stripping the bang, read a correct `correct: no` as a
  broken chain, failed to parse `6x` and `C exp(3x)`, and missed the `chain with rule` form.
  Each looked like a 25% generator failure rate.
  *Guard:* when a checker disagrees with a constructive generator, suspect the checker first,
  and fix it rather than loosening the check.
- **Real generator bugs the verifier did catch.** The rotation table was indexed one
  quarter-turn off, so every generated rotation was wrong by 90 degrees; the camera
  projection used floor division and printed coordinates that were not `f*x/z`.
  *Lesson:* a second implementation is worth more than a careful first one.

### Probes and process

- **A probe whose prompt never appeared in training.** The chain-of-thought comparison
  returned 0%/0% at every depth. Both causes were in the probe: the `seed ... k ... answer:`
  format exists only in an earlier probe, not in the corpus, and generation was capped at 30
  bytes so the last number was truncated (`361` read as `36`).
  *Guard:* print three raw generations before believing any accuracy number, and verify the
  prompt format is one the model has actually seen.
- **Background jobs that die with the tool call.** `nohup ... &` inside a short-lived shell
  was reaped when the call returned, leaving empty logs and "started" messages with nothing
  behind them. Two launches were believed to be running and were not.
  *Guard:* launch long jobs with `systemd-run --user --unit=... --collect`, then confirm with
  `systemctl --user is-active` and a non-empty log.
- **Argument order.** A rewritten launcher was not saved, so `run.sh 0.1 1500` fed `0.1` into
  `--steps` and argparse exited 2 without writing a log. The unit showed
  `status=2/INVALIDARGUMENT` and the run directory was empty.
  *Guard:* a script that fails instantly leaves an empty output directory - check for the
  first log line, not for the process.

---

## Smoke tests: never use a tiny corpus

**Do not shorten a smoke test by shrinking the corpus.** A router's chunk rate is a *batch
statistic*; on a corpus with a few dozen documents it measures corpus composition, not
model behaviour, and it produces confidently wrong conclusions.

This has already cost two false diagnoses:

1. A 20 MB smoke corpus made both routers appear collapsed to the degenerate corner
   (keep = 0.00 / 1.00). With 300 MB they settled to 0.18–0.26. The loss weights were never
   the problem.
2. Router-tuning A/Bs on **two fixed sequences** over 300 steps measured *overfitting
   speed* rather than stability — faster-learning configs memorised the pair, hit loss
   0.002, and destabilised downstream modules. That made a harmless change (per-stage LR
   multipliers) look three times harmful.

**Rules:**

- Minimum **300 MB** of corpus for anything involving routers, chunking, or per-stage
  statistics. `--max-corpus-bytes 400000000` is the default for short runs.
- Always sample **fresh batches** each step; never reuse a fixed tensor for >1 step.
- Always evaluate on **held-out** data and compare `heldout_bpb`, never train loss.
- Shorten a run by reducing **steps**, not data.

```
# the correct shape of a 10-minute experiment
uv run python experiments/train/train_v5.py --n-stages 1 --steps 700 --block-size 512 \
    --batch-size 4 --grad-accum 2 --fineweb-bytes 400000000 --gutenberg-bytes 0 \
    --eval-every 200 --log-every 25 --out /tmp/ab-<name>
```

If a result only reproduces on a tiny corpus, it is not a result.

---

## Probes: the three rules, each paid for by a wrong result

Four measurement bugs were found in one stretch, every one caught by a cheap check rather than
by reasoning. The checks are now mandatory.

- **Recover a known-present quantity before trusting a null result.** Every probe ships a
  positive control *in the same run*: the byte embedding recovers the seed at R² 0.984 where the
  chunk state reads 0.025, so a low reading is evidence and not a broken probe. Without a
  control, a null result is indistinguishable from a measurement failure — the reconstruction
  runs were nearly read that way.
- **n ≥ 4d for any fitted probe,** and report a held-out R², never in-sample. A 480-feature
  ridge on 320 samples read the *same checkpoint* at +0.049 and +0.017 on different steps; those
  were fitting noise presented as a 4.3× improvement.
- **Read the position that can hold the information.** The chunk state is the hidden at a
  boundary and its lookback covers the bytes *before* that boundary, so the chunk containing the
  seed cannot contain the seed. Probing there returned ~0 for the baseline and the intervention
  alike, because the answer was fixed before the run started.
- **Check the config the run actually used** against what the flags were meant to do. A
  proposed "unwindow the loop attention" experiment was a no-op: `loop_local_window` only
  applies when `loop_kv_sharing` is on, and it was off. Read `config.json` first.

Also: a measurement difference of a few percent in R² is not a result. Report the control and
the sample count alongside it, or do not report it.

- **Every number in a planning document names the file it came from; every verdict names the
  instrument and its sample size.** Four adversarial audits of one plan found it misquoting its
  own project in six places and resting a "closed" verdict on an instrument the same document
  declared invalid. Details in `docs/archive/audits/audit-summary.md`.
- **Every seed is written down in `docs/seeds.md`.** Training seed, eval-buffer seed (fixed
  `999_999`, identical for every run so held-out numbers are comparable), gate seed (fixed
  `1234`), and the held-out prompt split (`GATE_SPLIT_SEED = 778899`, a frozen random 20% of
  seeds — see `docs/seeds.md`). The split only holds for curriculum runs: pre-ladder runs drew
  seeds 0–999, so 19% of the gate's "held-out" seeds were in their training data. Never call
  the gate a held-out instrument for a v1–v7 checkpoint.
- **Decompose the bpb floor before interpreting an accuracy number.** The v9 program task
  scores 0.4% exact, which reads as "the model cannot do it". Its loss decomposes into 25.78
  bits of random inputs plus 9.97 bits of answer over 87.9 bytes, so a model that computes
  floors at **0.293 bpb** and a model that cannot compute floors at **0.407**. Measured:
  **0.412**. The model has learned the document perfectly and recovered none of the answer —
  it has not started solving, which is a statement about the training budget, not about
  capacity. Exact match is blind between "0% because it cannot" and "0% because it has not
  begun"; the gap between the two bpb floors says which, and moves continuously.
  *Guard:* for any generated task, compute both floors (inputs-only vs inputs+answer) from the
  generator's own distributions before reading an accuracy number.
- **Archive probe outputs.** For most of this project the measurements existed only in markdown
  and commit messages, so an auditor could not reproduce them. Write probe output to
  `runs/<name>/probe_*.json`, not just into a report.

## Repository layout (reorganized 2026-12-02)

- `docs/` — active reference docs (`findings.md`, `provenance.md`, `seeds.md`, `corpus-status.md`).
- `docs/todo/` — prioritized open experiments (`todo/README.md`) and deferred tracks (`eval.md`, `rpg-npc-sft.md`, `vision-plan.md`).
- `docs/archive/` — superseded goals, audits, Revision 4 snapshot, historical specs, diagrams, and old JSONs.
- `versions/` — active milestone versions (`v12-1stage-loop/`, `flat-pointer/`) and `versions/archive/` (`v1`–`v11`).
- `experiments/train/` — active model, training, verification, and probe harness (keep sibling imports together here); retired scripts/launchers live in `experiments/archive/`.
- `tools/` — corpus ingestion/cleaning (`collect/`), RPG SFT generator (`sft/`), diagrammer (`viz/`).

## Process checks: `pgrep -f` matches itself

`pgrep -f "<pattern>"` matches the shell running the `pgrep` command when the pattern
appears in that command line. This produced **three separate false "STILL RUNNING"
readings** in this project, including once while the process was actually cleanly stopped.

Use one of these instead:

```
# correct: only real python processes, no self-match
ps -eo pid,etime,cmd | grep "[p]ython3 experiments/train"

# correct: bracket trick prevents the match
pgrep -f "[t]rain_hnet2.py"

# wrong: matches the bash -c wrapper that contains the literal string
pgrep -f "train_hnet2.py"
```

When reporting whether a job is alive, report the `ps` output, not a bare `pgrep` result.
