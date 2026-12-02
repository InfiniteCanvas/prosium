#!/usr/bin/env python3
"""Mixed-distribution source and gate for the v9 program task.

There is no curriculum here. Every document draws its own function, modulus, seed and depth from
the full space, so the training distribution and the evaluation distribution are the same
distribution and no rung structure is needed. This is the direct replacement for
`curriculum.CurriculumSource` (v8), which needed a held-out split only because its support was
8,000 problems wide.

Why no held-out split: `ProgramTask` measures 400 distinct problems in 400 draws (see
`synth_prog.py`), so a fresh draw *is* held out. The split machinery was the component that went
wrong three times in v8; removing it removes that failure mode rather than guarding it.

Usage:
    .venv/bin/python experiments/train/prog_curriculum.py --samples 4
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from synth_prog import DEFAULT_MODULI, MODULI_BY_BAND, ProgramTask  # noqa: E402


def _band(m: int) -> str:
    if m < 500:
        return "100"
    if m < 5000:
        return "1000"
    return "10000"


class ProgSource:
    """Interface parity with `curriculum.CurriculumSource` so the trainer needs no special case."""

    def __init__(self, form: str = "direct", moduli: tuple[int, ...] = DEFAULT_MODULI,
                 max_depth: int = 8, seed: int = 0):
        self.task = ProgramTask(moduli=moduli, max_depth=max_depth)
        self.form = form
        self.rng = random.Random(seed)
        self.eval_buf = None
        self.eval_bufs: dict = {}
        self.weights = {"prog": 1.0}
        self.probe_docs = [b"".join(self.doc().encode() for _ in range(40)) for _ in range(8)]

    def doc(self) -> str:
        return self.task.doc(self.rng, self.form)

    def sample_bytes(self, n_bytes: int) -> np.ndarray:
        chunks, total = [], 0
        while total < n_bytes:
            d = self.doc().encode()
            chunks.append(d)
            total += len(d)
        return np.frombuffer(b"".join(chunks)[:n_bytes], dtype=np.uint8)

    def get_batch(self, batch_size, block_size, rng, device="cuda"):
        """Independent windows - see the sampler note in curriculum.py."""
        import torch
        stride = block_size + 1 + 64
        buf = self.sample_bytes(batch_size * stride)
        starts = [i * stride + rng.randrange(64) for i in range(batch_size)]
        x = np.stack([buf[s:s + block_size] for s in starts])
        y = np.stack([buf[s + 1:s + 1 + block_size] for s in starts])
        return (torch.from_numpy(x.copy()).long().to(device),
                torch.from_numpy(y.copy()).long().to(device))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


@torch.no_grad()
def _generate(model, prompt: bytes, n_new: int, device: str) -> str:
    import torch
    ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    out = []
    for _ in range(n_new):
        logits, _ = model(ids)
        tok = int(logits[0, -1].argmax())
        out.append(tok)
        ids = torch.cat([ids, torch.tensor([[tok]], dtype=torch.long, device=device)], dim=1)
        if chr(tok) == "\n":
            break
    return bytes(out).decode("utf-8", "ignore")


ALL_MODULI = {97, 101, 103, 997, 1009, 1013, 9973, 10007, 10009, 100, 1000, 10000}


def classify_prog(p: dict, got: int | None) -> str:
    """What kind of wrong is it?

    The categories are chosen so that "did not read the modulus" is separable from "cannot
    compute", because those are different findings:

        exact                 right
        echo_n0 / echo_nj     emitted an intermediate step's value
        wrong_modulus_<M>     computed the right recurrence but reduced modulo some OTHER
                              modulus - the smoking gun for not reading `%M` off the prompt
        no_modulus            computed the recurrence without reducing at all
        near_miss             within a small constant of right
        other                 none of the above
    """
    if got is None:
        return "no_number"
    a, b, M = p["a"], p["b"], p["M"]
    vals = p["vals"]
    if got == vals[-1]:
        return "exact"
    for j, v in enumerate(vals):
        if got == v:
            return "echo_n0" if j == 0 else f"echo_n{j}"
    # an unreduced value is checked first: it is also "consistent with" any modulus larger than
    # itself, so the simpler explanation has to win or every no_modulus case reads as a
    # wrong-modulus case against a large prime.
    v = vals[0]
    for _ in range(p["k"]):
        v = a * v + b
    if got == v:
        return "no_modulus"
    # priority order: the moduli a model would most plausibly assume first
    matching = []
    for m2 in (1000, 10000, 100, 97, 101, 103, 997, 1009, 1013, 9973, 10007, 10009):
        if m2 == M:
            continue
        v = vals[0]
        for _ in range(p["k"]):
            v = (a * v + b) % m2
        if got == v:
            matching.append(m2)
    if matching:
        return f"wrong_modulus_{matching[0]}" + (f"+{len(matching)-1}" if len(matching) > 1 else "")
    if abs(got - vals[-1]) <= max(1, a):
        return "near_miss"
    return "other"


@torch.no_grad()
def prog_gate(model, n: int = 800, device: str = "cuda", seed: int = 1234,
              moduli=DEFAULT_MODULI, max_depth: int = 8, max_new: int = 8) -> dict:
    """Exact-match accuracy on freshly drawn programs, broken down by modulus band and depth.

    No held-out split: the support is ~10^9 and a draw is novel by construction. The breakdown
    matters because a single aggregate can hide the case where the model handles M~100 and fails
    at M~10000, which is the reading that says the modulus is not being read.
    """
    model.eval()
    rng = random.Random(seed)
    task = ProgramTask(moduli=moduli, max_depth=max_depth)
    cells: dict[tuple[str, int], list[int]] = {}
    rows = []
    ok = 0
    for _ in range(n):
        p = task.sample(rng)
        prompt = task.prompt(p, "direct").encode()
        txt = _generate(model, prompt, max_new, device)
        m = re.search(r"\d{1,6}", txt)
        got = int(m.group()) if m else None
        want = p["vals"][-1]
        hit = int(got == want)
        ok += hit
        cells.setdefault((_band(p["M"]), p["k"]), []).append(hit)
        rows.append({"a": p["a"], "b": p["b"], "M": p["M"], "n0": p["n0"], "k": p["k"],
                     "got": got, "want": want, "hit": hit, "raw": txt,
                     "class": classify_prog(p, got)})
    lo, hi = wilson(ok, n)
    per_cell = {f"M~{band},k={k}": sum(v) / len(v) for (band, k), v in sorted(cells.items())}
    per_band: dict[str, list[int]] = {}
    per_depth: dict[int, list[int]] = {}
    for (band, k), v in cells.items():
        per_band.setdefault(band, []).extend(v)
        per_depth.setdefault(k, []).extend(v)
    return {
        "n": n, "correct": ok, "accuracy": ok / n, "wilson": [lo, hi],
        "per_band": {b: sum(v) / len(v) for b, v in per_band.items()},
        "per_depth": {k: sum(v) / len(v) for k, v in sorted(per_depth.items())},
        "per_cell": per_cell,
        "taxonomy": {c: sum(1 for r in rows if r["class"] == c)
                     for c in sorted({r["class"] for r in rows})},
        "raw_samples": rows[:5],
        "all_rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--form", default="direct", choices=["direct", "chain"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate", default=None, help="checkpoint to gate on fresh draws")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.gate:
        from hnet_v5 import HNetV5ByteLM
        from probe_cot_pair import build_cfg
        ck = torch.load(args.gate, map_location="cpu", weights_only=False)
        model = HNetV5ByteLM(build_cfg(ck)).to(args.device)
        model.load_state_dict(ck["model"], strict=False)
        res = prog_gate(model, n=args.n, device=args.device)
        print(f"program gate: {res['correct']}/{res['n']} = {res['accuracy']:.3f} "
              f"(95% CI {res['wilson'][0]:.3f}-{res['wilson'][1]:.3f})")
        print("  per modulus band:", {k: round(v, 3) for k, v in res["per_band"].items()})
        print("  per depth       :", {k: round(v, 3) for k, v in res["per_depth"].items()})
        print("  taxonomy        :", res["taxonomy"])
        for r in res["raw_samples"]:
            print(f"  raw: a={r['a']} b={r['b']} M={r['M']} n0={r['n0']} k={r['k']} "
                  f"-> got {r['got']} want {r['want']} [{r['class']}]")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
            print(f"wrote {args.out}")
        return 0
    src = ProgSource(form=args.form, seed=args.seed)
    for _ in range(args.samples):
        print("-" * 62)
        print(src.doc(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())