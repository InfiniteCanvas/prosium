# v11 — the extra passes open, plateau, and buy nothing

Added 2026-12-01. Findings: `docs/findings.md` §22.

## Hypothesis

v10-a made the inner stage load-bearing (`abl` −0.20). v11 asks the next question: if the loop
matters, does giving it **more passes** buy held-out performance?

The review's proposal for avoiding the old zero-gate failure: extend R from 1 to 3 with
`experiments/train/extend_passes.py`, which copies `gate[0]` and `loop_pos[0]` and
**zero-initialises** `gate[1:]`. The new passes are therefore an exact no-op, and can only open if
they pay.

```
loss at R=1 (original checkpoint)   : 1.52745795
loss at R=3 (extended, gates zeroed) : 1.52745795
|difference| = 0.000e+00
```

## Runs

| run | what | params |
| --- | --- | --- |
| `runs/v11-r1` | control: v10-a continued at R=1, same data, same steps | 50,002,070 |
| `runs/v11-r1-s2` | second control: same as v11-r1 with `--seed 1338` (`experiments/train/run_v11_r1_s2.sh`) | 50,002,070 |
| `runs/v11-r3` | treatment: v10-a extended to R=3, pass count drawn 1..3 per micro-batch | 50,003,030 |

Common config: `--d-outer 160 --d-middle 288 --d-inner 480 --outer-layers 4 --middle-layers 5
--decoder-layers 4 --inner-layers 12 --inner-pattern GGGA --mixer-kind gdn --mixer-pattern GGGA
--router-tie --stage0-pattern A --stage0-window 16 --stage0-encoder-layers 2
--stage0-decoder-layers 2 --fineweb-bytes 400000000 --gutenberg-bytes 0 --steps 8000 --batch-size 4
--block-size 2048 --grad-accum 4 --lr 2e-4 --warmup-frac 0.05 --abl-bytes 65536 --seed 1337`.

**Resume convention, deliberate:** `start = ck["step"] + 1` was left unchanged so `v11-r1-s2` shares
`v11-r1`'s resume dynamics. All three arms carry the same convention, so it cancels in the
comparison.

## Results

### The gates opened — to 1.2%, then stopped

| step | gate[0] | gate[1] | gate[2] | bpb | `abl` |
| --- | --- | --- | --- | --- | --- |
| 5,499 | 0.986 | 0.0053 | 0.0048 | 1.8106 | −0.1811 |
| 5,999 | 0.984 | 0.0101 | 0.0082 | 1.7950 | −0.1933 |
| 6,499 | 0.980 | 0.0117 | 0.0105 | 1.7799 | −0.1946 |
| 6,999 | 0.979 | 0.0121 | 0.0115 | 1.7488 | −0.2142 |
| 7,499 | 0.979 | 0.0124 | 0.0113 | 1.7200 | −0.2300 |
| 7,999 | 0.979 | — | — | 1.7006 | −0.2439 |

This is the first time an added pass has moved off zero in this project. It opened over the first
1,500 steps and then plateaued at ~1.2% of pass 1's magnitude.

### bpb against the controls: a tie, now measured

| step | v11-r1 (R=1) | v11-r1-s2 (R=1, seed 1338) | v11-r3 (R∈{1,3}) | diff(r1, r1-s2) | diff(r1, r3) |
| --- | --- | --- | --- | --- | --- |
| 5,499 | 1.8025 | 1.8033 | 1.8106 | 0.0009 | 0.0082 |
| 5,999 | 1.7932 | 1.7954 | 1.7950 | 0.0022 | 0.0018 |
| 6,499 | 1.7794 | 1.7840 | 1.7799 | 0.0046 | 0.0005 |
| 6,999 | 1.7499 | 1.7516 | 1.7488 | 0.0018 | 0.0011 |
| 7,499 | 1.7203 | 1.7211 | 1.7200 | 0.0008 | 0.0003 |
| 7,999 | 1.6983 | 1.7003 | 1.7006 | 0.0020 | 0.0023 |
| **mean / max** | | | | **0.0020 / 0.0046** | **0.0024 / 0.0082** |

The run-to-run bar is ~0.002 bpb mean / 0.005 max over the last 3,000 steps. The treatment differs
from the control by the same amount two controls differ from each other.

## Verdict

**Negative, and attributable.** At 50M parameters on prose, adding passes to a load-bearing inner
stage does not buy held-out performance. The extra passes were free to open, opened, and the loss
did not care. This is not "loops never work" — `../flat-pointer/` shows a loop carrying sequential
depth where it cannot be bypassed. It is that the extra passes here had nothing left to compute,
which is what the flat pass curve says.

Caveats: single seed per arm (now two for the control); 3,000 steps after a resume with a fresh
optimiser (Adam moments reset — both arms carry it, so it cancels); gates plateaued rather than
collapsed, so a longer run could in principle open them further. What is measured is that they had
not opened usefully by step 8,000.

### The 64 KB pass curve on the fixed buffer

`runs/v11-r3/probe_abl_64k.json`: `n2 − n1 = +0.00004 ± 0.00003`, `n3 − n1 = −0.00000 ± 0.00004`
nats. Extra passes change the loss by less than one tenth of a millibit — the flat pass curve in
its clearest form so far.