#!/usr/bin/env python3
"""Parameterized per-document modular recurrence task (`direct` vs `chain`) over ~10^9 problems.

Usage:
    uv run --no-sync python experiments/train/synth_prog.py --samples 6
"""
from __future__ import annotations

import argparse
import random

# Prime moduli avoid decimal-digit alignment shortcuts; multiple primes per band force reading M from the header.
PRIMES_NEAR_100 = (97, 101, 103)
PRIMES_NEAR_1000 = (997, 1009, 1013)
PRIMES_NEAR_10000 = (9973, 10007, 10009)

MODULI_BY_BAND = {
    "100": PRIMES_NEAR_100,
    "1000": PRIMES_NEAR_1000,
    "10000": PRIMES_NEAR_10000,
}

DEFAULT_MODULI = PRIMES_NEAR_100 + PRIMES_NEAR_1000 + PRIMES_NEAR_10000


class ProgramTask:
    """Random affine recurrences with every operand stated in the prompt."""

    def __init__(self, moduli: tuple[int, ...] = DEFAULT_MODULI,
                 max_depth: int = 8, coeff_range: tuple[int, int] = (2, 9),   # a>=2: a=1 degenerates to the old additive series
                 offset_range: tuple[int, int] = (0, 99)):
        self.moduli = moduli
        self.max_depth = max_depth
        self.coeff_range = coeff_range
        self.offset_range = offset_range

    # ------------------------------------------------------------------ a problem
    def sample(self, rng: random.Random) -> dict:
        a = rng.randint(*self.coeff_range)
        b = rng.randint(*self.offset_range)
        m = rng.choice(self.moduli)
        n0 = rng.randrange(m)
        k = rng.randint(1, self.max_depth)
        vals = [n0]
        for _ in range(k):
            vals.append((a * vals[-1] + b) % m)
        pre = [a * v + b for v in vals[:-1]]          # value of f before the modulus
        return {"a": a, "b": b, "M": m, "n0": n0, "k": k, "vals": vals, "pre": pre}

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def header(p: dict) -> str:
        return f"f(x)=x*{p['a']}+{p['b']}\n"

    @staticmethod
    def step_line(p: dict, i: int) -> str:
        return f"n{i}=f(n{i - 1})%{p['M']}\n"

    def prompt(self, p: dict, form: str) -> str:
        """The bytes fed to the model. Ends exactly where generation begins."""
        out = [self.header(p), f"n0={p['n0']}\n"]
        if form == "direct":
            for i in range(1, p["k"] + 1):
                out.append(self.step_line(p, i))
            out.append(f"n{p['k']}=")                 # the answer slot
        elif form == "chain":
            # every step is listed, but the values are withheld: the model writes all of them
            for i in range(1, p["k"] + 1):
                out.append(self.step_line(p, i))
            out.append("")
        else:
            raise ValueError(form)
        return "".join(out)

    def target(self, p: dict, form: str) -> str:
        """What the model must emit after the prompt."""
        if form == "direct":
            return f"{p['vals'][-1]}\n"
        # chain: "<pre>%<M>=<residue>" for every step, one per line
        lines = [f"{p['pre'][i - 1]}%{p['M']}={p['vals'][i]}" for i in range(1, p["k"] + 1)]
        return "\n".join(lines) + "\n"

    def doc(self, rng: random.Random, form: str = "direct") -> str:
        p = self.sample(rng)
        return self.prompt(p, form) + self.target(p, form)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--depth", type=int, default=0, help="fixed k, 0 = random 1..8")
    ap.add_argument("--form", default="direct", choices=["direct", "chain"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    task = ProgramTask()
    for _ in range(args.samples):
        p = task.sample(rng) if not args.depth else None
        if p is None:
            while True:
                p = task.sample(rng)
                if p["k"] == args.depth:
                    break
        body = task.prompt(p, args.form) + task.target(p, args.form)
        print("-" * 62)
        print(body, end="" if body.endswith("\n") else "\n")
        print(f"  [k={p['k']} M={p['M']} n0={p['n0']} answer={p['vals'][-1]}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())