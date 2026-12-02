# v10 — removing the bypass: can the chunked path be made load-bearing?

Added 2026-12-01. Three arms, 5,000 steps each, prose (400 MB FineWeb cache), R=1, 12 inner
layers `GGGA`, 64 KB fixed-buffer ablations. Findings: `docs/findings.md` §21.

## Hypothesis

Every loop result before this was confounded: the decoder has a residual route that does not pass
through the loop, and findings §19 measured that it takes it (deleting the loop and the whole upper
hierarchy costs **0.2%** accuracy). If the path can be bypassed, "the loop idles" can always be
answered with "it was never used".

v10 removes the bypass and asks whether the inner stage then becomes load-bearing.

## The three arms

| arm | change |
| --- | --- |
| `runs/v10-0` | control: v9-shaped model, no loop, no write norm, no orthogonal write, `--middle-residual-off`, rate anchor on both stages |
| `runs/v10-b` | control + a forward next-8-bytes head on the stage-1 output (the review's §4C.2), weight 0.2 |
| `runs/v10-a` | control + stage 0 demoted to a local codec: attention-only, window 16, 2 encoder + 2 decoder layers |

Common config is archived in each `config.json`. `--middle-residual-off` removes *stage 1's*
residual; stage 0 keeps its own byte-level residual, so `abl` is still "what the chunked path adds
on top of stage 0". The rate anchor on both stages is load-bearing: without it stage 0 collapses to
keep0 = 0 within a few steps and there is no chunked path to measure.

## Results (64 KB held-out buffer, nats, negative = the path helps)

Exact parameter counts (`runs/review4-checks/param_counts.json`, recounted from checkpoints):

| arm | params | bpb @5k | `abl` | `gate_zero` | `compute` | `resample` |
| --- | --- | --- | --- | --- | --- | --- |
| v10-0 (control) | 51,535,790 | **1.6098** | −0.0603 ± 0.0018 | −2.8235 ± 0.198 *(past floor)* | −1.7733 ± 0.170 *(past floor)* | +0.0000 |
| v10-b (aux head) | 51,578,286 | 1.6409 | −0.2826 ± 0.0056 | −0.0101 ± 0.0010 | −0.0079 ± 0.0008 | −0.0005 ± 0.0002 |
| v10-a (demoted s0) | 50,002,070 | 1.7509 | −0.2023 ± 0.0048 | −0.0217 ± 0.0018 | −0.0190 ± 0.0016 | −0.0158 ± 0.0032 |

For reference, the same instrument on v9 read −0.0002. **The chunked path is no longer bypassed**:
`abl` is two orders of magnitude off the v9 floor and does not decay.

## Verdicts

- **v10-a passes.** `abl` −0.20 and still growing at step 5,000, at a cost of 0.14 bpb. It is
  also **1.53M parameters smaller** than the control and shallower in stage 0 — the confound this
  README's first draft recorded ("50.0M against 42.1M, attention is heavier") was wrong twice: the
  control is 51.54M, and a GDN layer is the *heavier* mixer (5 projections against attention's
  qkv+o). The 1.53M is lost depth (4 layers → 2+2), not mixer efficiency.
- **v10-b's aux head fails its floor and its `abl` is unreadable.** The head beats the
  out-of-sample offset-conditional marginal by only 0.015–0.031 nats while the model's next-byte
  loss is 1.143 nats. A fresh MLP fitted directly on the state converges *to* the marginal and
  never through it. The chunk state does not contain the next eight bytes at any useful precision.
- **The refined instruments break in the control arm only.** In v10-0, `gate_zero` and `compute`
  are at −2.8 and −1.8 nats at step 5,000 — the decoder had learned to depend on the path's exact
  output, so removing it breaks the model. In v10-a and v10-b they are small and readable. The
  earlier doc sentence generalised a v10-0-specific failure across all three arms.

  Two things follow that are worth keeping.

  **First, `gate_zero` is not the gentle ablation in v10-0; it is a magnitude ablation.** Read
  `experiments/train/hnet_v5.py`: the inner block returns `out_norm(acc)` where
  `acc = sum_r gate[r] * delta_r`, so zeroing the gates still applies `out_norm` — but RMSNorm does
  not preserve magnitude, so the decoder receives a *unit-RMS vector* instead of one with the scale
  it trained on. In v10-0 that is the whole reading: −0.06 for `abl` (output removed, stage-1
  residual off) against −2.82 for `gate_zero` (output replaced by a unit-RMS vector). v10-0's
  decoder learned a path output whose scale it needed. No other arm shows this (`gate_zero`/`abl`
  is 0.11 in v10-a, 0.04 in v10-b, 0.14 and 0.13 in v11) — consistent with v10-a's stage 0, a
  ~64-byte attention codec rather than a GDN stack, not building that dependence.

  **Second, the `compute` / `gate_zero` order flips with it.** In v10-0 `compute` is the *gentler*
  ablation (−1.77 against −2.82); in v11-r3 `compute` is the harsher one (−0.0287 against
  −0.0345). Which ablation is "clean" is a property of the checkpoint, not of the instrument
  family, so neither number is meaningful without the other.

## What this means for the next version

v10-a is the checkpoint v11 extends. See `../v11-extra-passes/`.