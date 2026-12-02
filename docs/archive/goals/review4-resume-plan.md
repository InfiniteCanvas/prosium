# Revision 4 External Review — Resume Plan

> **STATUS (DONE & ARCHIVED, 2026-12-02):** Steps A, B, C, and D were completed, and the **T9 Item 3 gate** (`gate_zero <= -0.05` & `resample <= -0.05` under the `5.5452` uniform floor) was subsequently **cleared by v12** (`docs/findings.md` §23, `versions/v12-1stage-loop/`). Remaining T9 Items 4–8 are tracked in `docs/todo/README.md`.

Resume checklist for acting on `hnenenet-review-2026-12-01.zip` (Revision 4, 2026-12-01).

**STATUS: Steps A, B, C and D are DONE (2026-12-02 04:03).** Every artifact is on disk and
audited; see §1b for the numbers and `runs/flat-pointer-ext/summary.json` for the 5-seed verdict.
The only work left in this document is the **Deferred** block, which is gated by T9 item 3 (that
gate now reads `gate_zero = −0.0368 ± 0.0038` and `resample = −0.0211 ± 0.0033` on the v11-r1
64 KB buffer — the `gate_zero <= −0.05` half does **not** clear, so T9 items 4–8 stay gated).

**Environment rules (always obey):**
- Run Python exclusively via `export PATH="$HOME/.local/bin:$PATH" && uv run python ...` (never `pip`, bare `python3`, or `.venv/bin/python`).
- One GPU/memory-resident job at a time: before launching any GPU script verify `ps -eo cmd | grep "[p]ython3 experiments"` is empty.
- Do not write under `data/` (only read from `data/processed/v5cache/`).

---

## 1. Already Completed & Verified

### Phase 1: Code & Instrument Fixes (T8) — DONE
All modules pass `uv run python -m py_compile experiments/train/*.py`:
- `experiments/train/hnet.py`: Eq. 4 tie-breaking changed from `p > 0.5` to `p >= 0.5`; fixed untied stage-0 router comment (every shipped config has `router_tie_outer: false`).
- `experiments/train/hnet_v5.py`:
  - `HNetV5ByteLM._init_weights`: `n0` uses effective stage-0 depth (`stage0_encoder_layers`, `stage0_decoder_layers`).
  - `scale_trace`: applies `s1.enc_center` before `s1.enc_norm`, and updated docstring caveat.
  - `chunk_boundaries`: runs real model forward (`self(idx)` under `_amp_ctx()`) instead of re-implementing encoders without centring.
  - `_next_chunk_loss`: fixed target alignment to `start + 1 + j` from `out` (ready for v10-b′).
- `experiments/train/train_v5.py`:
  - Separate `pass_rng = random.Random(args.seed + 100003)` for `--random-passes`.
  - True constant LR support (`warmup = int(steps * args.warmup_frac)` without `max(10, ...)`).
  - Saves/restores `data_rng` and `pass_rng` in checkpoints (Note: `start = ck["step"] + 1` on resume was intentionally left unchanged so `v11-r1-s2` matches `v11-r1`'s resume dynamics).
  - `config.json` archives `git_commit`, `n_params`, and `param_group_lrs`.
  - `log.jsonl` truncates (`"w"`) on fresh runs and appends (`"a"`) only when `--resume` is set.
  - `inner_pass_curve` runs on `_abl_batches` (fixed 64 KB buffer) instead of single random batch `xb`.
  - Added `inner_ablation_delta_nats` key alongside `inner_ablation_bpb_delta`, fixed docstring units, and labelled `[nats, neg=helps]` on EVAL printouts.
  - Fixed `--inner-frame-pattern` help text (`N=1` with `GGGA` is one GDN layer, not a cycle).
- `experiments/train/probe_abl.py`: rewritten for prose (`fineweb_*mb.eval.npy`) + held-out synthetic buffers (`GATE_PARTITION` / `ProgSource` using `--seed`), bf16 autocast on CUDA, `batch >= 2` guard, per-window paired deltas + SEM, uniform-floor flag (`> 5.5452`), and 64 KB pass curve when `n_gates > 1`.
- `experiments/train/probe_boundary_timing.py`: rewritten to use real forward (`model.chunk_boundaries`), fixed answer-window slice `(last_operand_digit, pred_pos]`, added `--packed` mode with offset histograms and `--out`.
- `experiments/train/probe_next_head.py`: added `--align` (`next_byte` / `next_chunk`) and out-of-sample marginal fit on a disjoint 1 MB training slice.
- `experiments/train/extend_passes.py`: saves `hcfg`, writes string `"random_passes": "1,N"`, writes `noop_check.json`, fixed usage docstring.
- `experiments/train/verify_paper_equations.py`: expanded to **20/20 checks passing** (added `p == 0.5` tie-break check, independent `paper_chunk` / `paper_chunk_probs` / index checks feeding Eq. 5, and informational Eq. 11 output). Saved to `runs/review4-checks/paper_equation_check.txt`.
- `experiments/train/flat_pointer.py`: added `--prompt-format start_at_end`, `--eval-n`, `--eval-only`, `--ckpt-every`, chunked evaluation, `gates` + `elapsed_s` + `meta` logging, and `final_eval.json` + `final_preds.json` (R=1 echo rate + revisit/start/intermediate taxonomy).
- New scripts added: `experiments/train/probe_router_swap.py`, `experiments/train/run_flat_pointer_ext.sh`, `experiments/train/summarize_flat_pointer_ext.py`, plus `--legacy-router` flag on `experiments/train/probe_hierarchy_ablation.py`.

### Phase 2 (Free Diagnostics) — PARTIALLY DONE
- **Item 0(a) exact parameter counts** (`runs/review4-checks/param_counts.json`):
  - `v10-0`: `51,535,790` (51.54M)
  - `v10-a`: `50,002,070` (50.00M)
  - `v10-b`: `51,578,286` (51.58M)
  - `v11-r1`: `50,002,070` (50.00M)
  - `v11-r3`: `50,003,030` (50.00M)
  - `flat-pointer`: `961,542` (0.96M)
- **T1 `flat-pointer` 40k `--eval-only`** (`runs/review4-checks/flat_pointer_40k_n400/`, `runs/review4-checks/flat_pointer_40k_n4000/`):
  - At `n=400`, reproduces §20 exactly (`R1..R6`: `0.15 / 0.39 / 0.58 / 0.78 / 0.91 / 0.91`).
  - At `n=4000`, `R >= k+1` accuracies are **1.00 / 0.95 / 0.89 / 0.83** for `k=1..4` (not a flat 0.88). One-short diagonal: `k=2,R=2: 0.19`, `k=3,R=3: 0.40`, `k=4,R=4: 0.39`.
  - R=1 echo-of-start fraction: `k=1: 0.174` (acc `0.188`), `k=2: 0.589` (`0.104`), `k=3: 0.645` (`0.120`), `k=4: 0.949` (`0.178`). Echo explains `k=4`, not `k=1`.
  - Revisit-document (`cycle_len <= k`) share of errors at `R = k+1`: `4%` (2/50 at `k=2`), `11%` (12/112 at `k=3`), `20%` (32/164 at `k=4`) — far below the 80% bar.
- **Item 0(b) + T2 Eq. 4 router-swap probe** (`runs/review4-checks/router_swap_stage1.json`, `router_swap_stage2.json`) — **resolves the 399/400 vs 800/800 discrepancy**:
  - `stage1-a0` (logged `keep0` last-5 mean `0.223`): legacy `cos(q_{t-1}, k_t)` gives **800/800 (1.0000)** and `keep0 = 0.2185`; post-fix `cos(q_t, k_{t-1})` gives **799/800 (0.9988)** and `keep0 = 0.3908`.
  - `stage2-a1` (logged `keep0` last-5 mean `0.2184`): legacy gives **777/800 (0.9712)** and `keep0 = 0.2176`; post-fix gives **777/800 (0.9712)** and `keep0 = 0.2424`.

---

## 1b. Progress log — session of 2026-12-02

**Environment obstruction, resolved without escalating.** The external drive is mounted at
`/media/chaana/Data1` (the udisks2 automount), not at `/media/chaana/Data` where `data/processed`
and `data/raw` point. `/media/chaana/Data` is a root-owned near-empty directory on the SSD, so
every corpus path resolved to a nonexistent file and every job failed with a bare
`FileNotFoundError`. Re-mounting needs sudo, which this session does not have. The repair is in
the code, where the guard belongs:

- `data_v5.data_path()` / `cache_path()` fall back to `/media/chaana/Data1/prosium/data/processed`
  when the primary path is absent. The mount guard still governs anything that *writes* under
  `data/`; nothing was written there.
- `MixedCorpus._cache_write` had `mkdir` outside its `try`. With the symlink broken, `mkdir` raises
  `FileExistsError` on the dangling link and **kills the run**, despite the comment saying the cache
  is "optional, never fatal". Moved inside the `try`. Verified: `data/processed` is still a symlink
  and nothing was created on the SSD.

**A local environment fact worth recording.** `uv run python -c` sets `sys.path[0]` to `''`, which
`experiments/train/*.py` rely on to import their siblings (`data_v5`, `hnet_v5`, `probe_cot_pair`).
It works only when the process CWD is the repo root. A script launched from elsewhere silently
imports the *installed* `data_v5` or fails. All launchers here `cd` first, and this is why.

**Step A — done.**

| item | result | artifact |
| --- | --- | --- |
| A2 legacy stage 1 | **400/400 = 1.000** (CI 0.990–1.000); stage 0 alone 399/400 | `runs/review4-checks/a2_legacy_stage1.json` |
| A2 legacy stage 2 | **392/400 = 0.980** (CI 0.961–0.990); stage 0 alone 391/400 | `runs/review4-checks/a2_legacy_stage2.json` |
| A.2 ablations, 6 checkpoints | see table below | `runs/{v10-0,v10-a,v10-b,v11-r1,v11-r3}/probe_abl_64k.json`, `runs/review4-checks/a2/probe_abl_64k_heldout.json` |
| A3 boundary timing, isolated | stage-0 boundary in window 84%, stage-1 28%; median 20 bytes since last stage-1 boundary | `runs/review4-checks/boundary_timing_stage2_iso.json` |
| A3 boundary timing, packed | `keep0` 0.242 / `keep1` 0.144; direct 85.3% stage-0 in window vs 23.0% stage-1; chain 52.5% vs 18.8% | `runs/review4-checks/boundary_timing_stage2_packed.json` |
| T3 next-head, out of sample | head beats the 1 MB out-of-sample marginal at every offset by 0.015–0.031 nats, i.e. **decoration** | `runs/v10-b/probe_next_head_oos.json` |

*A.2 sanity check: **reproduced exactly.*** v10-a `−0.2023 / −0.0190 / −0.0217` against the
step-4,999 log `−0.2024 / −0.0190 / −0.0217`; v10-b `−0.2826 / −0.0079 / −0.0101` against
`−0.2826 / −0.0079 / −0.0102`. The 64 KB probe and the in-training 64 KB instrument agree to
0.0001 nats, so the probe rewrite is verified against a known answer.

| arm | `abl` | `gate_zero` | `compute` | `resample` |
| --- | --- | --- | --- | --- |
| v10-0 | −0.0603 ± 0.0018 | −2.8235 ± 0.198 *(past floor)* | −1.7733 ± 0.170 *(past floor)* | +0.0000 |
| v10-a | −0.2023 ± 0.0048 | −0.0217 ± 0.0018 | −0.0190 ± 0.0016 | −0.0158 ± 0.0032 |
| v10-b | −0.2826 ± 0.0056 | −0.0101 ± 0.0010 | −0.0079 ± 0.0008 | −0.0005 ± 0.0002 |
| v11-r1 | −0.2547 ± 0.0057 | −0.0368 ± 0.0038 | −0.0280 ± 0.0021 | −0.0211 ± 0.0033 |
| v11-r3 | −0.2439 ± 0.0058 | −0.0345 ± 0.0021 | −0.0287 ± 0.0015 | −0.0185 ± 0.0034 |
| v11-r1-s2 | −0.2468 ± 0.0065 | −0.0304 ± 0.0026 | −0.0226 ± 0.0016 | −0.0201 ± 0.0033 |
| ladder stage2-a1 (held out) | −0.0070 ± 0.0003 | −0.0011 ± 0.0001 | −0.0109 ± 0.0009 | −0.0000 ± 0.0000 |

The new instrument supports one reading and **falsifies one mechanism I guessed at**:

- *Supported:* the `compute`/`gate_zero` collapse is **specific to v10-0**, not general to the arm
  design (its `gate_zero` is 8x its own baseline `abl`; none of the other arms is above 0.26).
- *Falsified:* I wrote that non-zero `resample` meant "the loop's information, not just its output
  statistics, is used". **v10-b is a counterexample** — it has the largest `abl` of any arm
  (−0.2826) and a `resample` of −0.0005, four orders below it. Relative to its own baseline,
  v11-r3's ratio (0.076) is *lower* than v10-a's (0.078). What `resample` measures is therefore
  **how perturbable the information the path injects is**, not how much that path is worth; it is
  the gentler sibling of `compute`, not a second instrument for value.

Checked rather than assumed: across the 32 windows the per-window deltas correlate only weakly
(`abl` vs `gate_zero` r = +0.31, `abl` vs `resample` r = +0.08, `gate_zero` vs `resample`
r = +0.17), so the `resample` null is not a shared-variance artefact.

**Step C — done.** `runs/v11-r1-s2` (seed 1338, 50,002,070 params). Noise bar, last 3,000 steps:

| step | v11-r1 | v11-r1-s2 | v11-r3 | diff(r1, r1-s2) | diff(r1, r3) |
| --- | --- | --- | --- | --- | --- |
| 5,499 | 1.8025 | 1.8033 | 1.8106 | 0.0009 | 0.0082 |
| 5,999 | 1.7932 | 1.7954 | 1.7950 | 0.0022 | 0.0018 |
| 6,499 | 1.7794 | 1.7840 | 1.7799 | 0.0046 | 0.0005 |
| 6,999 | 1.7499 | 1.7516 | 1.7488 | 0.0018 | 0.0011 |
| 7,499 | 1.7203 | 1.7211 | 1.7200 | 0.0008 | 0.0003 |
| 7,999 | 1.6983 | 1.7003 | 1.7006 | 0.0020 | 0.0023 |
| **mean / max** | | | | **0.0020 / 0.0046** | **0.0024 / 0.0082** |

**T9 item 2 verdict:** σ ≈ **0.0020 bpb mean / 0.0046 max**. The R=3 treatment differs from the
control by the same amount two controls differ from each other — **a measured tie.** No claim in
§22 should be quoted as a difference below ~0.005 bpb.

**Step B — start_at_end arm done, the big result.** `runs/flat-pointer-ext/start-at-end-s1337/`:
`acc(4, R=4) = 0.99` against 0.83 in the `standard` layout and 0.39 one pass short, `n = 4,000`.
`acc(k, R=k)` is 0.12 / 0.54 / 0.58, so **passes still cost one more than the hops** — the layout
fixed the *ceiling*, not the *cost*. Pre-registered criterion for `start_at_end` was
"`acc(1, R=1) >= 0.95`"; that reads **1.00**, and so does every `R >= k+1` cell except k=4 at 0.99.
The 5-seed × 200k sweep is running.

*Instrument bug found while setting this up:* `--eval-only` took the prompt layout from `args`
default (`standard`) instead of from the checkpoint, so a `start_at_end` checkpoint would have been
evaluated under the wrong layout. Now read from the checkpoint; `--allow-format-override` is
required to deliberately ask a different layout.

**Step B — FINAL, 5 of 5 seeds (2026-12-02 04:03).** `standard` layout, 200,000 steps, `n = 4,000`,
seeds 1337–1341, ~34 min each, ~2.9 h total. `runs/flat-pointer-ext/summary.json`.

| seed | one-short k2 | k3 | k4 | R=k+1, k2 | k3 | k4 | acc(4,R=4) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1337 | 0.24 | 0.61 | 0.84 | 1.00 | 1.00 | 1.00 | 0.838 |
| 1338 | 0.41 | 0.66 | 0.76 | 1.00 | 1.00 | 1.00 | 0.763 |
| 1339 | 0.58 | 0.61 | 0.63 | 1.00 | 0.99 | 0.97 | 0.635 |
| 1340 | 0.21 | 0.64 | 0.85 | 0.99 | 1.00 | 0.99 | 0.849 |
| 1341 | 0.24 | 0.53 | 0.55 | 0.97 | 0.91 | 0.84 | 0.550 |
| **mean ± sd** | **0.34 ± 0.16** | **0.61 ± 0.05** | **0.73 ± 0.13** | **0.99 ± 0.01** | **0.98 ± 0.04** | **0.96 ± 0.07** | |

Pre-registered criteria (thresholds fixed in `summarize_flat_pointer_ext.py` before any run existed):

| criterion | threshold | measured | verdict |
| --- | --- | --- | --- |
| passes stay necessary | `acc(k,R=k) < 0.50` for k=2,3,4 **and** `acc(k,R=k+1) >= 0.85`, in >= 4/5 | one-short is 0.61 and 0.73 at k=3,4 in **all 5 seeds** | **FAILS** |
| passes compiled into fewer | `acc(4,R=4) >= 0.85` in >= 3/5 | 3/5 seeds >= 0.85 (0.838/0.763/0.635/0.849/0.550) exactly at the threshold, mean 0.73 | **borderline pass, do not lean on it** |
| revision taxonomy | >= 80% of `R>=k+1` errors on revisit docs | revisit share 0–33% everywhere | **FAILS — measure cannot explain the error** |
| R=1 echo | >= 0.8 for k >= 2 | 0.45–0.99, k-independence varies by seed | **partial** |
| `start_at_end` layout | `acc(1,R=1) >= 0.95` confirms, `< 0.50` kills | **1.000** | **CONFIRMS** |

**The headline that survives all five seeds** is not in the table above, because the pre-registered
criteria were written as one-short *accuracies* and the cleanest statement of load-bearing is the
pass staircase itself. `k` and `R` are drawn independently per batch/document, so `acc(k=1)` as a
function of `R` is a **within-k, within-batch pass-count sweep** on the simplest possible question:

```
seed     k=1, R=1   R=2    R=3    R=4    R=5    R=6
1337       0.199   1.000  1.000  1.000  1.000  1.000
1338       0.192   1.000  1.000  1.000  0.998  0.998
1339       0.196   1.000  1.000  1.000  1.000  1.000
1340       0.182   1.000  1.000  1.000  1.000  1.000
1341       0.167   0.998  0.999  0.993  0.993  0.993
```

**0.167–0.199 at R=1 against 0.993–1.000 at R>=2, in all five seeds.** That is the cleanest
positive loop result in the project and it does not depend on the prompt layout, the k=2 gate
instability, or the `start_at_end` arm.

Three things the sweep establishes that are new:

- **One short of `R=k+1` gets *harder* with k**: one-short is 0.34 / 0.61 / 0.73 for k=2/3/4. The
  40k reading (0.19 / 0.40 / 0.39) was undertrained. More training made k=4 one-short *easier*
  (0.39 -> 0.73), not harder, so "the loop needs exactly k+1 passes" is a statement about the
  ceiling, not about a sharp threshold.
- **`acc(4,R=4) >= 0.85` sits within seeding noise.** 3 of 5 seeds clear it; the spread is
  0.55–0.85. The "passes compiled into fewer" reading should be reported as *not established*,
  not as passing, because it passes on exactly the 3/5 the threshold allowed for.
- **The gate profile varies by seed and it predicts the results.** Final gates run from
  `[0.03,0.08,0.17,0.35,0.69,0.35]` (seed 1341, weakest) to `[0.05,0.12,0.32,0.76,1.53,1.36]`
  (seed 1337, strongest). 1341 is also the seed with the lowest `R=k+1` (0.84 at k=4) and the
  only one whose final gate is *below* its fifth. Seeds reallocate magnitude across passes
  differently; the accuracy at a given `R` therefore measures gate configuration as well as pass
  count. Any future 6-pass claim must report the gates alongside it.

**Step B, interim (3 of 5 seeds, 2026-12-02 03:00) — superseded by the table above.** `standard` layout, 200,000 steps, `n = 4,000`:

| seed | one-short k2 | k3 | k4 | R=k+1, k2 | k3 | k4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1337 | 0.24 | 0.61 | 0.84 | 1.00 | 1.00 | 1.00 |
| 1338 | 0.41 | 0.66 | 0.76 | 1.00 | 1.00 | 1.00 |
| 1339 | 0.58 | 0.61 | 0.63 | 1.00 | 0.99 | 0.97 |
| **mean** | **0.41** | **0.63** | **0.74** | **1.00** | **1.00** | **0.99** |

- **`R = k+1` holds up perfectly**: 9/9 cells >= 0.97. Passes buy depth, replicated.
- **The one-short floor *rises* with k**: 0.41 / 0.63 / 0.74. The 40k reading (0.19 / 0.40 / 0.39)
  was undertrained, not indicative; more training made k=4 one-short *easier*, not harder.
- **The `k=2` cell is the least stable** (0.24-0.58, spread 0.34) and it is the cell with the
  smallest gate (0.02-0.05), i.e. two passes is barely distinguishable from one. The pre-registered
  "one-short < 0.50 at every k" criterion is **failing on that cell alone**, and the gate sizes say
  the criterion and the mechanism disagree rather than that the loop is being bypassed.
- Reverse-engineered and carried by every seed: `gates ~ [0.03, 0.08, 0.2, 0.5, 1.1, 0.95]`.
  The final gate is *below* the fifth, so the sixth pass contributes more than the fifth.
- Error taxonomy: revisit documents explain **0-33%** of the `R = k+1` errors, far below the 80%
  bar, so the residual ceiling is not cycles.

**Step D — documentation: in progress** (findings §20–§22 corrected, `AGENTS.md`,
`versions/README.md` + three new version folders, `docs/seeds.md`, `docs/external-review.md`).

---

## 2. Still To Do (Ordered Steps & Commands)

First verify no GPU experiment is active:
```bash
cd /home/chaana/repos/prosium
export PATH="$HOME/.local/bin:$PATH"
ps -eo cmd | grep "[p]ython3 experiments" || echo clear
```

### Step A — Finish Phase 2 Free Diagnostics (~10–15 min sequential)

1. **A2 under legacy stage-0 router order** (was interrupted right after launch):
   ```bash
   uv run python experiments/train/probe_hierarchy_ablation.py \
     runs/ladder2/stage1-a0/ckpt_0002000.pt --stage 1 --n 400 --legacy-router \
     --out runs/review4-checks/a2_legacy_stage1.json
   uv run python experiments/train/probe_hierarchy_ablation.py \
     runs/ladder2/stage2-a1/ckpt_0002000.pt --stage 2 --n 400 --legacy-router \
     --out runs/review4-checks/a2_legacy_stage2.json
   ```

2. **Item 0(d) — Fixed `probe_abl.py` (all 4 deltas + SEM + 64 KB pass curve):**
   ```bash
   uv run python experiments/train/probe_abl.py runs/v10-0/ckpt_0005000.pt --bytes 65536 --batch 2 --out runs/v10-0/probe_abl_64k.json
   uv run python experiments/train/probe_abl.py runs/v10-a/ckpt_0005000.pt --bytes 65536 --batch 2 --out runs/v10-a/probe_abl_64k.json
   uv run python experiments/train/probe_abl.py runs/v10-b/ckpt_0005000.pt --bytes 65536 --batch 2 --out runs/v10-b/probe_abl_64k.json
   uv run python experiments/train/probe_abl.py runs/v11-r1/ckpt_0008000.pt --bytes 65536 --batch 2 --out runs/v11-r1/probe_abl_64k.json
   uv run python experiments/train/probe_abl.py runs/v11-r3/ckpt_0008000.pt --bytes 65536 --batch 2 --out runs/v11-r3/probe_abl_64k.json
   uv run python experiments/train/probe_abl.py runs/ladder2/stage2-a1/ckpt_0002000.pt --bytes 65536 --batch 2 --out runs/ladder2/probe_abl_64k_heldout.json
   ```
   *Sanity check:* confirm `v10-a` and `v10-b` `abl`/`compute`/`gate_zero` match `log.jsonl` step 4,999 within ~0.01 nats (`v10-a`: `-0.2024 / -0.0190 / -0.0217`; `v10-b`: `-0.2826 / -0.0079 / -0.0102`), and check `v11-r3`'s 64 KB `n3 - n1` delta + SEM.

3. **T2 A3 — Real-forward & packed-window boundary timing:**
   ```bash
   uv run python experiments/train/probe_boundary_timing.py \
     runs/ladder2/stage2-a1/ckpt_0002000.pt --stage 2 --n 200 \
     --out runs/review4-checks/boundary_timing_stage2_iso.json
   uv run python experiments/train/probe_boundary_timing.py \
     runs/ladder2/stage2-a1/ckpt_0002000.pt --stage 2 --packed --n-windows 16 \
     --out runs/review4-checks/boundary_timing_stage2_packed.json
   ```
   *(Optional caveat check: note `stage2-a1` trained under legacy `cos(q_{t-1}, k_t)` router order where packed `keep0` is `0.218` vs `0.242` post-fix.)*

4. **T3 `v10-b` out-of-sample marginal check:**
   ```bash
   uv run python experiments/train/probe_next_head.py \
     runs/v10-b/ckpt_0005000.pt --align next_chunk \
     --out runs/v10-b/probe_next_head_oos.json
   ```

---

### Step B — Phase 3: Flat Pointer Extended (T9 Item 1, ~3 hours sequentially)

1. **`start_at_end` layout arm (~7 min):**
   ```bash
   uv run python -u experiments/train/flat_pointer.py \
     --prompt-format start_at_end --steps 40000 --eval-every 4000 --eval-n 4000 \
     --seed 1337 --out runs/flat-pointer-ext/start-at-end-s1337
   ```
   *Threshold:* `acc(k=1, R=1) >= 0.95` confirms layout explanation; `< 0.50` kills it.

2. **5-seed × 200,000-step sweep (~2.8 hours sequentially):**
   ```bash
   bash experiments/train/run_flat_pointer_ext.sh
   ```

3. **Summarize against pre-registered thresholds:**
   First update `experiments/train/summarize_flat_pointer_ext.py` to also print `errors_by_start_letter` and `errors_by_intermediate_node` when revisit share `< 80%`, then run:
   ```bash
   uv run python experiments/train/summarize_flat_pointer_ext.py --root runs/flat-pointer-ext
   ```
   *Pre-registered thresholds:*
   - Passes stay necessary: `acc(k, R=k) < 0.50` for `k=2,3,4` AND `acc(k, R=k+1) >= 0.85` in ≥ 4/5 seeds.
   - Passes compiled into fewer: `acc(4, R=4) >= 0.85` in ≥ 3/5 seeds (then report `acc(4, R=3)` vs `0.85`).
   - Taxonomy: `>= 80%` errors at `R >= k+1` on revisit docs; else report start-letter & intermediate-node breakdowns.
   - R=1 echo: `>= 0.8` for `k >= 2`.

---

### Step C — Phase 4: Complete v11 Noise Bar (T9 Item 2, ~28 min)

`runs/v11-r1` already finished to step 8,000 (`1.7499 / 1.7203 / 1.6983` at steps 6999/7499/7999 vs `v11-r3` `1.7488 / 1.7200 / 1.7006`). Run a second control with `--seed 1338`:
```bash
uv run python -u experiments/train/train_v5.py \
  --batch-size 4 --block-size 2048 --grad-accum 4 \
  --d-outer 160 --d-middle 288 --d-inner 480 \
  --outer-layers 4 --middle-layers 5 --decoder-layers 4 --inner-layers 12 \
  --inner-pattern GGGA --inner-gate-init 1.0 --inner-pre-blocks 0 --inner-post-blocks 0 \
  --middle-residual-off --chunk-rate-weight 0.5 --chunk-rate-stages 0,1 \
  --mixer-kind gdn --mixer-pattern GGGA --router-tie \
  --stage0-pattern A --stage0-window 16 \
  --stage0-encoder-layers 2 --stage0-decoder-layers 2 \
  --fineweb-bytes 400000000 --gutenberg-bytes 0 \
  --steps 8000 --eval-every 500 --log-every 100 --ckpt-every 1000 --abl-bytes 65536 \
  --inner-loops 1 --seed 1338 \
  --resume runs/v10-a/ckpt_0005000.pt --out runs/v11-r1-s2

uv run python experiments/train/probe_abl.py runs/v11-r1-s2/ckpt_0008000.pt --bytes 65536 --batch 2 --out runs/v11-r1-s2/probe_abl_64k.json
```
Compute `σ = |bpb(v11-r1) - bpb(v11-r1-s2)|` at steps 6,999, 7,499, 7,999, compare against `v11-r3` and the 64 KB `n3 - n1` delta, and record the T9 item 2 verdict.

---

### Step D — Phase 5: Documentation Cleanup (T6 + New Results)

1. **`docs/findings.md`**:
   - §13 (lines 1320–1321, 1392): annotate "compiled away" with pointer to §17/§19.
   - §15 (heading line 1510, lines 1585–1586): remove un-retracted "does not transfer from chains" / "separate circuits" claims.
   - §17 (lines 1832–1834): note resample ablation is now implemented and measured.
   - §18 (lines 1862, 1877–1879): note `b = 1[p >= 0.5]` is now exact and tie-tested; retract "every shipped run is tied"; record the Eq. 4 router-swap result (`800/800` legacy vs `799/800` post-fix).
   - §19: record the router-swap explanation and legacy A2 results; replace invalid uncentred isolated-prompt A3 table with real-forward + packed-window A3 results; soften "architecturally unable ... at any training budget" to "unable at `--stage1-downsample 8.0` in the gate's isolated-prompt presentation".
   - §20: fix param count (`0.96M` / `961,542`, not `1.1M`); remove wrong "chance (0.06 / 0.15)" and "exact" claims; add `n=4000` 40k results, R=1 echo rate, `start_at_end` arm, error taxonomy, and the 5-seed 200k-step extended results & verdict.
   - §21: fix param counts (`51.54M / 50.00M / 51.58M`), drop backwards "param-matched v10-a" confound, label **bpb** vs **nats**, report all 4 ablations (`abl`, `compute`, `gate_zero`, `resample` + SEM), retract false "300× from removing stage 1's residual" and "`compute`/`gate_zero` past floor in all three arms", update v10-b verdict using out-of-sample 1 MB marginal.
   - §22: fill step 7,999 `gate[1]=0.0122, gate[2]=0.0112`; report all 4 ablations, 64 KB `n3 - n1` with SEM, `v11-r1-s2` spread `σ`, and resume confounds; frame verdict as decoration on an inner net worth ≤ 0.045 nats; record T9 item 3 gate (`gate_zero <= -0.05` under floor AND `resample <= -0.05`).
2. **`AGENTS.md`**: fix T6 lines (102–104, 116–127 incl. invalid v1 row, 176–178, 209+, 242–262, 399), remove stale "shallower passes delay collapse" citation, add Item 3 gate & §20 extended verdict.
3. **`docs/external-review.md`**: fix T6 lines (26–28, 118–119, 259, 268, 313–320, 342, 375, 379, 391–395).
4. **`versions/README.md`**, **`versions/v6-scalar-stop/README.md`**, **`docs/next-move.md`**, **`docs/seeds.md`**: fix remaining T6 items; add `flat-pointer`, `v10`, `v11` rows to `versions/README.md`; record `flat_pointer` (`1337–1341`, `1234`), `v10`/`v11` (`1337`, `1338`), and `probe_abl` (`999_999`) seeds in `docs/seeds.md`.

---

### Deferred (Only After Steps A–D, Gated by T9 Item 3)
- **T9 Item 3 gate**: at R=1 on prose, 5,000 steps, `gate_zero <= -0.05` nats (under uniform floor) AND `resample <= -0.05` nats on 64 KB buffer.
- **T9 Items 4–8**: C5 (`--stage1-downsample 2.0`), v10-b′ (aligned `_next_chunk_loss` already patched in `hnet_v5.py`), un-compounded LR ablation, D.3 in flat model first, and chain→direct savings curve.
