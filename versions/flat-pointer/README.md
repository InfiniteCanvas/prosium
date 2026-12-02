# flat-pointer — the loop is load-bearing where it cannot be bypassed

Added 2026-12-01 (as `docs/findings.md` §20; extended after review 4, 2026-12-01). Findings:
`docs/findings.md` §20.

## Hypothesis

Every loop result before this is confounded, because the H-Net's decoder has a residual route that
does not pass through the loop (§19: deleting the whole upper hierarchy costs 0.2% accuracy). This
model removes the bypass rather than arguing about it:

```
x = embed(tokens) + pos
for r in range(R):  x = x + gate[r] * block(norm(x))     # the only trunk; no chunkers, no skip
logits = head(norm(x))
```

Path and compute are the same thing: delete the block and there is no model. So the question is
not "does an ablation show the loop matters" (it trivially would) but **does more passes buy
accuracy**.

## The task

k-hop pointer chasing over a permutation table written in the prompt, one letter per node:

```
a>k b>o c>f d>g ... p>m
s=j k=2 r=l
```

One hop is one attention lookup, so the sequential depth of the task is exactly `k`. `k` is drawn
per document and the pass count `R` is drawn **per batch**, so the pass curve is measured in
distribution rather than by ablation.

Model: 961,542 params (0.96M), d=256, 4 heads, 6 max passes. This is **not** 1.1M — the earlier
figure was wrong.

## Result: `start_at_end` reaches 99% at four hops in four passes

Two prompt layouts, both present in training (the `answer_pair`-style generator emits both):

- `standard`: `... s=j k=2 r=` — the answer position holds `k=`, so one attention op is spent
  fetching the operand.
- `start_at_end`: `... s=j k=2 j` — the prompt ends on the start letter itself.

40,000 steps, seed 1337, `n = 4,000` held-out documents, accuracy at the answer position:

### `standard` (`runs/flat-pointer/`, re-evaluated at n=4,000)

| hops `k` | R=1 | R=2 | R=3 | R=4 | R=5 | R=6 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.19 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 0.10 | 0.19 | 0.95 | 0.95 | 0.95 | 0.95 |
| 3 | 0.12 | 0.15 | 0.40 | 0.89 | 0.89 | 0.89 |
| 4 | 0.18 | 0.18 | 0.39 | 0.83 | 0.83 | 0.83 |
| **overall** | 0.18 | 0.39 | 0.58 | 0.78 | 0.89 | 0.89 |

### `start_at_end` (`runs/flat-pointer-ext/start-at-end-s1337/`)

| hops `k` | R=1 | R=2 | R=3 | R=4 | R=5 | R=6 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 0.12 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | 0.12 | 0.54 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4 | 0.17 | 0.17 | 0.58 | 0.99 | 0.99 | 0.99 |
| **overall** | 0.35 | 0.68 | 0.90 | 1.00 | 1.00 | 1.00 |

### The 5-seed sweep, `standard` layout, 200,000 steps

| seed | acc(2,2) | acc(3,3) | acc(4,4) | acc(2,3) | acc(3,4) | acc(4,5) |
| --- | --- | --- | --- | --- | --- | --- |
| 1337 | 0.24 | 0.61 | 0.84 | 1.00 | 1.00 | 1.00 |
| 1338 | 0.41 | 0.66 | 0.76 | 1.00 | 1.00 | 1.00 |
| 1339 | 0.58 | 0.61 | 0.63 | 1.00 | 0.99 | 0.97 |
| 1340 | 0.21 | 0.64 | 0.85 | 0.99 | 1.00 | 0.99 |
| 1341 | 0.24 | 0.53 | 0.55 | 0.97 | 0.91 | 0.84 |
| **mean ± sd** | **0.34 ± 0.16** | **0.61 ± 0.05** | **0.73 ± 0.13** | **0.99 ± 0.01** | **0.98 ± 0.04** | **0.96 ± 0.07** |

`k` and `R` are drawn independently, so `acc(k=1)` against `R` is a pass-count sweep at fixed depth.
**R=1 reads 0.167–0.199; R >= 2 reads 0.993–1.000, in all five seeds.** That, not the
`acc(4,R=4)` cell, is the load-bearing result.

## Verdict

- **Passes buy depth where the path cannot be bypassed.** "Loops compile away" is not a general
  fact; it is a fact about a loop with a bypass.
- **The ceiling was a one-byte layout offset, not the loop.** `acc(4, R=4)` goes 0.83 → 0.99 and
  `acc(k, R>=k+1)` goes 0.89 → ~1.00 for every depth, purely by moving the operand one position
  nearer.
- **Passes do not compile into fewer passes — but this is inconclusive, not established.**
  `acc(k, R=k)` is 0.12 / 0.54 / 0.58 in the `start_at_end` layout at 40k. At 200k in `standard`
  the one-short cells are 0.34 / 0.61 / 0.73 across five seeds, so being one short gets *cheaper*
  with training and never becomes free. The pre-registered `acc(4,R=4) >= 0.85 in >= 3/5` criterion
  is met on exactly 3/5 seeds with a spread of 0.55–0.85 — that is a coincidence at the
  boundary, not evidence. Report it as **not established**.
- The earlier "0.88 saturates for k ≥ 2" reading came from a single `n = 400` cell per `k`; the
  `n = 4,000` per-(k, R) tables above are the record.

## Caveats

1.0M params (961,542), synthetic task; five seeds for the `standard` layout, one for
`start_at_end`. The R=1 "accuracy" is mostly an echo of the token after the start letter (echo rate
0.075 / 0.604 / 0.718 / 0.824 for k = 1..4 in `start_at_end`), so the R=1 floor is a layout artifact
rather than a chance level (chance is 1/16 = 0.0625) — which is why the pass-count sweep above
should be read as R=1 vs R>=2, not as "near chance to solved".

**The gates vary by seed and predict the results.** Final gates run from
`[0.03, 0.08, 0.17, 0.35, 0.69, 0.35]` (seed 1341) to `[0.05, 0.12, 0.32, 0.76, 1.53, 1.36]`
(seed 1337). 1341 has the lowest `R = k+1` and the only final gate below its fifth. Accuracy at a
given `R` measures gate configuration as well as pass count.

The residual ceiling is not cycles: revisit documents explain 0–33% of the `R >= k+1` errors,
below the pre-registered 80% bar. Nothing here says anything about prose or about the H-Net.

## Runs

| run | what |
| --- | --- |
| `runs/flat-pointer/` | 40,000 steps, `standard` layout, seed 1337 (the original §20 run); re-evaluated at n=4000 in `runs/review4-checks/flat_pointer_40k_n4000/` |
| `runs/flat-pointer-ext/start-at-end-s1337/` | 40,000 steps, `start_at_end`, seed 1337 |
| `runs/flat-pointer-ext/seed-{1337..1341}/` | 5 seeds x 200,000 steps, `standard` (review 4 T9 item 1); summarised by `experiments/train/summarize_flat_pointer_ext.py` |

`flat_pointer.py` takes the prompt layout from the checkpoint under `--eval-only`;
`--allow-format-override` is required to deliberately ask a checkpoint a different layout, because
that is a different question.