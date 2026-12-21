# `flat-pointer` — unbypassable loop on k-hop pointer chasing

Added `2026-12-01` ([`docs/findings.md`](../../docs/findings.md) §20).

## Setup

No chunkers and no residual bypass (`961,542` params, `d=256`, `4` heads, 1 shared block × `R∈1..6` via `x = x + gate[r] * block(norm(x))` with `R` drawn per batch) on `k∈1..4`-hop permutation pointer chasing (`a>k b>o ...`, `n=4,000` held-out docs):
- `standard`: `... s=j k=2 r=` (1 hop fetches operand → needs `k+1` passes).
- `start_at_end`: `... s=j k=2 j` (start letter immediately before prediction).

## Results (`n = 4,000`)

### `40k` Single-Seed (`1337`): `standard` vs `start_at_end`

| `k` | `std R=1..6` (`runs/flat-pointer/`) | `start_at_end R=1..6` (`start-at-end-s1337`) |
| --- | --- | --- |
| `1` | `0.19 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00` |
| `2` | `0.10 / 0.19 / 0.95 / 0.95 / 0.95 / 0.95` | `0.12 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00` |
| `3` | `0.12 / 0.15 / 0.40 / 0.89 / 0.89 / 0.89` | `0.12 / 0.54 / 1.00 / 1.00 / 1.00 / 1.00` |
| `4` | `0.18 / 0.18 / 0.39 / 0.83 / 0.83 / 0.83` | `0.17 / 0.17 / 0.58 / 0.99 / 0.99 / 0.99` |
| **overall** | `0.18 / 0.39 / 0.58 / 0.78 / 0.89 / 0.89` | `0.35 / 0.68 / 0.90 / 1.00 / 1.00 / 1.00` |

### `200k` 5-Seed `standard` Sweep (`seeds 1337–1341`, `runs/flat-pointer-ext/seed-*/`)

| seed | `acc(k=1, R=1→2)` | `acc(2,2)` / `acc(3,3)` / `acc(4,4)` | `acc(2,3)` / `acc(3,4)` / `acc(4,5)` |
| --- | --- | --- | --- |
| `1337` | `0.199 → 1.000` | `0.24 / 0.61 / 0.84` | `1.00 / 1.00 / 1.00` |
| `1338` | `0.192 → 1.000` (`R=5,6: 0.998`) | `0.41 / 0.66 / 0.76` | `1.00 / 1.00 / 1.00` |
| `1339` | `0.196 → 1.000` | `0.58 / 0.61 / 0.63` | `1.00 / 0.99 / 0.97` |
| `1340` | `0.182 → 1.000` | `0.21 / 0.64 / 0.85` | `0.99 / 1.00 / 0.99` |
| `1341` | `0.167 → 0.998` (`R=4..6: 0.993`) | `0.24 / 0.53 / 0.55` | `0.97 / 0.91 / 0.84` |
| **mean ± sd** | **`0.167–0.199 → 0.993–1.000`** | **`0.34±0.16 / 0.61±0.05 / 0.73±0.13`** | **`0.99±0.01 / 0.98±0.04 / 0.96±0.07`** |

## Verdicts & Caveats

- **Loops work when unbypassable:** `acc(k=1)` jumps `0.167–0.199` (`R=1`) → `0.993–1.000` (`R≥2`) in all 5 seeds; `start_at_end` removes the `0.83 → 0.99` 1-byte fetch ceiling (`1.00/1.00/1.00/0.99` @ `R=k`).
- **"Passes compile into fewer" is NOT established:** `acc(4, R=4) >= 0.85` met on `3/5` seeds (`0.55–0.85` spread); final gates run `[0.03..0.69, 0.35]` (`1341`) to `[0.05..1.53, 1.36]` (`1337`) and predict accuracy.
- `R=1` floor reflects neighbor echoing (`0.075–0.824` in `start_at_end`), not `1/16 = 0.0625` chance; revisits explain `0–33%` of `R ≥ k+1` errors. (`eval-only` reads layout from checkpoint; use `--allow-format-override` to switch.)
