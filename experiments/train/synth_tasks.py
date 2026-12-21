#!/usr/bin/env python3
"""Synthetic mathematics, modular recurrences, mastery curricula, and ladder driver."""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from common import build_cfg, wilson as _wilson  # noqa: E402

# Frozen random 80/20 seed split so every decimal digit stays uniform on both sides.
GATE_SPLIT_SEED = 778899
GATE_FRACTION = 0.2
TRAIN_PARTITION = "train"
GATE_PARTITION = "gate"
FORCE_DIRECT = False

PRIMES_NEAR_100 = (97, 101, 103)
PRIMES_NEAR_1000 = (997, 1009, 1013)
PRIMES_NEAR_10000 = (9973, 10007, 10009)
MODULI_BY_BAND = {"100": PRIMES_NEAR_100, "1000": PRIMES_NEAR_1000, "10000": PRIMES_NEAR_10000}
DEFAULT_MODULI = PRIMES_NEAR_100 + PRIMES_NEAR_1000 + PRIMES_NEAR_10000
ALL_MODULI = {97, 101, 103, 997, 1009, 1013, 9973, 10007, 10009, 100, 1000, 10000}

_SPLIT_CACHE: dict[int, tuple[frozenset[int], frozenset[int]]] = {}


def _split_for(mod: int) -> tuple[frozenset[int], frozenset[int]]:
    if mod not in _SPLIT_CACHE:
        rng = random.Random(GATE_SPLIT_SEED)
        n_gate = max(1, int(round(mod * GATE_FRACTION)))
        gate_set = frozenset(rng.sample(range(mod), n_gate))
        _SPLIT_CACHE[mod] = (frozenset(s for s in range(mod) if s not in gate_set), gate_set)
    return _SPLIT_CACHE[mod]


def _signed_sum(terms: list[tuple[str, str]]) -> str:
    if not terms:
        return "0"
    out = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, body in terms[1:]:
        out += f" {sign} {body}"
    return out


def frac_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def poly_str_frac(coeffs: list, var: str = "x") -> str:
    terms = []
    for power in range(len(coeffs) - 1, -1, -1):
        c = coeffs[power]
        if c == 0:
            continue
        mag = abs(c)
        mag_s = frac_str(mag) if isinstance(mag, Fraction) else str(mag)
        if power == 0:
            body = mag_s
        elif power == 1:
            body = var if mag == 1 else f"{mag_s}{var}"
        else:
            body = f"{var}^{power}" if mag == 1 else f"{mag_s}{var}^{power}"
        terms.append(("-" if c < 0 else "+", body))
    return _signed_sum(terms)


def poly_str(coeffs: list[int], var: str = "x") -> str:
    return poly_str_frac(coeffs, var)


def pow_str(p: Fraction, var: str = "x") -> str:
    return f"{var}^{p}" if p != 1 else var


def _vec_str(v) -> str:
    return "(" + ", ".join(str(int(x)) for x in v) + ")"


def _mat_str(m) -> str:
    return "[" + ", ".join("[" + ", ".join(str(int(x)) for x in row) + "]" for row in m) + "]"


def _vdot(a, b) -> int:
    return sum(x * y for x, y in zip(a, b))


def _vcross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _mmul(a, b):
    return [[sum(a[i][t] * b[t][j] for t in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def _det2(m) -> int:
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def _det3(m) -> int:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _rotate90(v, axis: str, quarter_turns: int):
    x, y, z = v
    q = quarter_turns % 4
    table = {
        "z": [(x, y, z), (-y, x, z), (-x, -y, z), (y, -x, z)],
        "y": [(x, y, z), (z, y, -x), (-x, y, -z), (-z, y, x)],
        "x": [(x, y, z), (x, -z, y), (x, -y, -z), (x, z, -y)],
    }
    return list(table[axis][q])


def _rand_vec(rng, n=3, lo=-9, hi=9):
    return [rng.randint(lo, hi) for _ in range(n)]


class SynthMathGenerator:
    """Weighted mixture of constructive exact mathematical tasks."""

    KINDS = (
        ("arith", 0.11), ("poly", 0.10), ("taylor", 0.06), ("fourier", 0.04),
        ("ode", 0.06), ("series", 0.09), ("chain", 0.06), ("answer_pair", 0.12),
        ("verify", 0.07), ("vector", 0.11), ("matrix", 0.10), ("transform", 0.06),
        ("camera", 0.06), ("quat", 0.07), ("visibility", 0.07),
    )
    RULES = [
        ("x+7", 7), ("x+13", 13), ("x+37", 37), ("x-11", -11), ("x*2", None),
        ("x*3", None), ("x*2+1", None), ("x*3-2", None), ("x*2+3", None), ("x*4+1", None),
    ]
    _RULE_FNS = {
        "x+7": lambda x, m: (x + 7) % m, "x+13": lambda x, m: (x + 13) % m,
        "x+37": lambda x, m: (x + 37) % m, "x-11": lambda x, m: (x - 11) % m,
        "x*2": lambda x, m: (x * 2) % m, "x*3": lambda x, m: (x * 3) % m,
        "x*2+1": lambda x, m: (x * 2 + 1) % m, "x*3-2": lambda x, m: (x * 3 - 2) % m,
        "x*2+3": lambda x, m: (x * 2 + 3) % m, "x*4+1": lambda x, m: (x * 4 + 1) % m,
    }

    def __init__(self, mod: int = 1000, max_poly: int = 3,
                 seed_range: tuple[int, int] | None = None, seed_split: str | None = None):
        self.mod, self.max_poly, self.seed_split = mod, max_poly, seed_split
        self.seed_lo, self.seed_hi = seed_range if seed_range else (0, mod)

    def _seed(self, rng: random.Random) -> int:
        if self.seed_split is None:
            return rng.randrange(self.seed_lo, self.seed_hi)
        train_set, gate_set = _split_for(self.mod)
        pool = gate_set if self.seed_split == "gate" else train_set
        for _ in range(1000):
            v = rng.randrange(self.mod)
            if v in pool:
                return v
        return rng.randrange(self.seed_lo, self.seed_hi)

    def doc(self, rng: random.Random) -> str:
        r, acc, kind = rng.random(), 0.0, self.KINDS[-1][0]
        for name, w in self.KINDS:
            acc += w
            if r <= acc:
                kind = name
                break
        return getattr(self, "_" + kind)(rng)

    def _arith(self, rng: random.Random) -> str:
        kind = rng.choice(["+", "-", "*", "//", "mod"])
        a, b = rng.randrange(self.mod), rng.randrange(1, self.mod)
        if kind == "//":
            q, r = rng.randrange(1, 40), rng.randrange(b)
            a = q * b + r
            return f"{a} / {b} = {q} remainder {r}\n" if r else f"{a} / {b} = {q}\n"
        if kind == "mod":
            return f"{a} mod {b} = {a % b}\n"
        val = a + b if kind == "+" else a - b if kind == "-" else a * b
        return f"{a} {kind} {b} = {val}\n"

    def _rand_poly(self, rng: random.Random, lo: int = 1, hi: int | None = None) -> list[int]:
        degree = rng.randint(lo, hi if hi is not None else max(2, self.max_poly))
        return [rng.randint(-9, 9) for _ in range(degree)] + [rng.randint(1, 9)]

    def _poly(self, rng: random.Random) -> str:
        mode = rng.choice(["eval", "diff", "int", "add", "mul"])
        if mode == "eval":
            c, x = self._rand_poly(rng), rng.randint(-5, 9)
            return f"let p(x) = {poly_str(c)}\np({x}) = {sum(ci * x ** i for i, ci in enumerate(c))}\n"
        if mode == "diff":
            c = self._rand_poly(rng, 1)
            return f"differentiate: {poly_str(c)}\nd/dx = {poly_str([c[i] * i for i in range(1, len(c))])}\n"
        if mode == "int":
            c = self._rand_poly(rng)
            d = [Fraction(0)] + [Fraction(c[i], i + 1) for i in range(len(c))]
            return f"integrate: {poly_str(c)}\nintegral = {poly_str_frac(d)} + C\n"
        if mode == "add":
            a, b = self._rand_poly(rng), self._rand_poly(rng)
            s = [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(max(len(a), len(b)))]
            return f"add: ({poly_str(a)}) + ({poly_str(b)})\nsum = {poly_str(s)}\n"
        a, b = self._rand_poly(rng, 1, 2), self._rand_poly(rng, 1, 2)
        prod = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            for j, bj in enumerate(b):
                prod[i + j] += ai * bj
        return f"multiply: ({poly_str(a)})({poly_str(b)})\nproduct = {poly_str(prod)}\n"

    def _taylor(self, rng: random.Random) -> str:
        which, n = rng.choice(["exp", "sin", "cos", "geom", "log"]), rng.randint(3, 6)
        if which == "exp":
            terms = [f"x^{i}/{i}!" if i > 1 else ("1" if i == 0 else "x") for i in range(n)]
            return f"Taylor series of exp(x) about 0, {n} terms:\n" + " + ".join(terms) + "\n"
        if which == "geom":
            terms = [f"x^{i}" if i > 1 else ("1" if i == 0 else "x") for i in range(n)]
            return f"Taylor series of 1/(1-x) about 0, {n} terms:\n" + " + ".join(terms) + "\n"
        if which == "sin":
            terms = [("-" if j % 2 else "+", f"x^{2*j+1}/{2*j+1}!") for j in range(n)]
            return f"Taylor series of sin(x) about 0, {n} terms:\n{_signed_sum(terms)}\n"
        if which == "cos":
            terms = [("-" if j % 2 else "+", "1" if j == 0 else f"x^{2*j}/{2*j}!") for j in range(n)]
            return f"Taylor series of cos(x) about 0, {n} terms:\n{_signed_sum(terms)}\n"
        terms = [("+" if i % 2 else "-", "x" if i == 1 else f"x^{i}/{i}") for i in range(1, n + 1)]
        return f"Taylor series of ln(1+x) about 0, {n} terms:\n{_signed_sum(terms)}\n"

    def _fourier(self, rng: random.Random) -> str:
        n = rng.randint(2, 5)
        if rng.choice(["square", "saw"]) == "square":
            terms = [f"sin({2*j-1}x)/{2*j-1}" for j in range(1, n + 1)]
            return f"Fourier series of the square wave on [-pi, pi]:\nf(x) = (4/pi)( " + " + ".join(terms) + " )\n"
        terms = [("-" if j % 2 == 0 else "+", f"sin({j}x)/{j}") for j in range(1, n + 1)]
        return f"Fourier series of the sawtooth on (-pi, pi):\nf(x) = (2/pi)( {_signed_sum(terms)} )\n"

    def _ode(self, rng: random.Random) -> str:
        k, mode = rng.randint(1, 6), rng.choice(["first", "exp2", "osc", "inhom"])
        if mode == "first":
            return f"solve y' = {k} y\ny = C exp({k}x)\n"
        if mode == "exp2":
            return f"solve y'' = {k * k} y\ny = C1 exp({k}x) + C2 exp(-{k}x)\n"
        if mode == "osc":
            return f"solve y'' = -{k * k} y\ny = C1 cos({k}x) + C2 sin({k}x)\n"
        b = k * rng.randint(1, 9)
        return f"solve y' = {k} y + {b}\ny = C exp({k}x) - {b // k}\n"

    def _series(self, rng: random.Random) -> str:
        mode, n = rng.choice(["arith", "geom", "fib", "square", "cube", "diff"]), rng.randint(4, 8)
        if mode == "arith":
            a, d = rng.randrange(60), rng.randint(1, 13)
            return "arithmetic series, first term {}, common difference {}:\n{}\nnext term: {}\n".format(
                a, d, ", ".join(str(a + i * d) for i in range(n)), a + n * d)
        if mode == "geom":
            a, r = rng.randint(1, 5), rng.randint(2, 4)
            return "geometric series, first term {}, ratio {}:\n{}\nnext term: {}\n".format(
                a, r, ", ".join(str(a * r ** i) for i in range(n)), a * r ** n)
        if mode == "fib":
            terms = [rng.randint(1, 9), rng.randint(1, 9)]
            for _ in range(n - 2):
                terms.append(terms[-1] + terms[-2])
            return "fibonacci-type series:\n" + ", ".join(map(str, terms)) + f"\nnext term: {terms[-1] + terms[-2]}\n"
        if mode in ("square", "cube"):
            p = 2 if mode == "square" else 3
            s = rng.randint(1, 6 if p == 2 else 4)
            return f"{mode}s series:\n" + ", ".join(str((s + i) ** p) for i in range(n)) + f"\nnext term: {(s + n) ** p}\n"
        a, b, c, s = rng.randint(1, 4), rng.randint(-6, 6), rng.randint(-9, 9), rng.randint(0, 5)
        f = lambda i: a * i * i + b * i + c
        return "quadratic sequence:\n" + ", ".join(str(f(s + i)) for i in range(n)) + f"\nnext term: {f(s + n)}\n"

    @classmethod
    def _apply(cls, name: str, x: int, mod: int) -> int:
        return cls._RULE_FNS[name](x, mod)

    def _recurrence_parts(self, rng: random.Random, k: int) -> tuple[str, list[int]]:
        name, _ = self.RULES[rng.randrange(len(self.RULES))]
        x = self._seed(rng)
        parts = [x]
        for _ in range(k):
            x = self._apply(name, x, self.mod)
            parts.append(x)
        return name, parts

    def _depth_pair(self, rng: random.Random, k: int) -> str:
        name, parts = self._recurrence_parts(rng, k)
        prefix = f"series {name} seed {parts[0]:03d} n {k:02d}"
        if rng.random() < 0.5 or FORCE_DIRECT:
            return prefix + f" ⇛ {parts[-1]}\n"
        return prefix + " ⇝ " + "→".join(str(v) for v in parts) + "\n"

    def _answer_pair(self, rng: random.Random) -> str:
        return self._depth_pair(rng, rng.randint(2, 10))

    def _chain(self, rng: random.Random) -> str:
        if FORCE_DIRECT:
            return self._answer_pair(rng)
        k = rng.randint(2, 12)
        name, parts = self._recurrence_parts(rng, k)
        head = rng.choice([f"rule: {name}\nsteps: ", f"apply {name} {k} times starting from {parts[0]}\n", f"chain with rule {name}\n"])
        return head + " -> ".join(map(str, parts)) + "\n"

    def _verify(self, rng: random.Random) -> str:
        k = rng.randint(2, 9)
        name, parts = self._recurrence_parts(rng, k)
        shown = list(parts)
        if rng.random() >= 0.5:
            i = rng.randrange(1, len(shown))
            shown[i] = (shown[i] + rng.choice([-3, -2, -1, 1, 2, 3, 7])) % self.mod
        return f"rule: {name}\ncheck: " + " -> ".join(map(str, shown)) + f"\ncorrect: {'yes' if shown == parts else 'no'}\n"

    def _vector(self, rng: random.Random) -> str:
        mode, a, b = rng.choice(["dot", "cross", "add", "scale", "mag2", "angle"]), _rand_vec(rng), _rand_vec(rng)
        if mode == "dot":
            return f"dot: {_vec_str(a)} . {_vec_str(b)} = {_vdot(a, b)}\n"
        if mode == "cross":
            return f"cross: {_vec_str(a)} x {_vec_str(b)} = {_vec_str(_vcross(a, b))}\n"
        if mode == "add":
            return f"vadd: {_vec_str(a)} + {_vec_str(b)} = {_vec_str([x + y for x, y in zip(a, b)])}\n"
        if mode == "scale":
            k = rng.randint(-4, 4)
            return f"scale: {k} * {_vec_str(a)} = {_vec_str([x * k for x in a])}\n"
        if mode == "mag2":
            return f"|{_vec_str(a)}|^2 = {_vdot(a, a)}\n"
        a0, a1, m = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)])
        k, n = rng.choice([1, 2]), rng.choice([1, 2, 5])
        return f"cos angle between ({a0 * k}, {a1 * k}, 0) and ({m * k * n}, 0, 0) = {Fraction(a0, m)}\n"

    def _matrix(self, rng: random.Random) -> str:
        mode = rng.choice(["mul", "det2", "det3", "transpose", "matvec", "trace", "inverse"])
        if mode == "mul":
            a = [[rng.randint(-4, 4) for _ in range(2)] for _ in range(2)]
            b = [[rng.randint(-4, 4) for _ in range(2)] for _ in range(2)]
            return f"matmul: {_mat_str(a)} * {_mat_str(b)} = {_mat_str(_mmul(a, b))}\n"
        if mode == "det2":
            m = [[rng.randint(-6, 6) for _ in range(2)] for _ in range(2)]
            return f"det: {_mat_str(m)} = {_det2(m)}\n"
        if mode == "det3":
            m = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(3)]
            return f"det3: {_mat_str(m)} = {_det3(m)}\n"
        if mode == "transpose":
            m = [[rng.randint(-5, 5) for _ in range(3)] for _ in range(2)]
            return f"transpose: {_mat_str(m)} = {_mat_str([[m[i][j] for i in range(2)] for j in range(3)])}\n"
        if mode == "matvec":
            m = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(3)]
            v = _rand_vec(rng)
            return f"matvec: {_mat_str(m)} * {_vec_str(v)} = {_vec_str([sum(m[i][j] * v[j] for j in range(3)) for i in range(3)])}\n"
        if mode == "trace":
            m = [[rng.randint(-6, 6) for _ in range(3)] for _ in range(3)]
            return f"trace: {_mat_str(m)} = {m[0][0] + m[1][1] + m[2][2]}\n"
        while True:
            m = [[rng.randint(-5, 5) for _ in range(2)] for _ in range(2)]
            d = _det2(m)
            if d != 0:
                break
        inv = [[Fraction(m[1][1], d), Fraction(-m[0][1], d)], [Fraction(-m[1][0], d), Fraction(m[0][0], d)]]
        body = "[[" + ", ".join(str(x) for x in inv[0]) + "], [" + ", ".join(str(x) for x in inv[1]) + "]]"
        return f"inverse: {_mat_str(m)} det {d} = {body}\n"

    def _transform(self, rng: random.Random) -> str:
        a = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(2)]
        b = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(2)]
        t1, t2, v = _rand_vec(rng, 2), _rand_vec(rng, 2), _rand_vec(rng, 2)
        p1 = [sum(a[i][j] * v[j] for j in range(2)) + t1[i] for i in range(2)]
        p2 = [sum(b[i][j] * p1[j] for j in range(2)) + t2[i] for i in range(2)]
        return f"transform: rot {_mat_str(a)} then move {_vec_str(t1)}, rot {_mat_str(b)} then move {_vec_str(t2)}\napply to {_vec_str(v)} = {_vec_str(p2)}\n"

    def _camera(self, rng: random.Random) -> str:
        mode = rng.choice(["project", "view", "screen"])
        f, z = rng.choice([1, 2, 4]), rng.choice([2, 4, 5, 8])
        sx, sy = rng.randint(-6, 6), rng.randint(-6, 6)
        if mode == "project":
            x = (sx * z) // f if (sx * z) % f == 0 else sx * z
            y = (sy * z) // f if (sy * z) % f == 0 else sy * z
            return f"project: point ({x}, {y}, {z}) focal {f}\nscreen = ({Fraction(f * x, z)}, {Fraction(f * y, z)})\n"
        if mode == "screen":
            x, y = sx * z, sy * z
            return f"screen space: x={x} y={y} z={z} focal {f}\nndc = ({Fraction(f * x, z)}, {Fraction(f * y, z)})\n"
        cam, axis, q, world = _rand_vec(rng), rng.choice(["x", "y", "z"]), rng.choice([1, 2, 3]), _rand_vec(rng)
        rel = [world[i] - cam[i] for i in range(3)]
        return f"view: camera at {_vec_str(cam)} q={q} about {axis}, world {_vec_str(world)}\nrelative = {_vec_str(rel)}\nview = {_vec_str(_rotate90(rel, axis, q))}\n"

    def _quat(self, rng: random.Random) -> str:
        mode = rng.choice(["mul", "conj", "norm2", "rotate"])
        a, b = [rng.randint(-4, 4) for _ in range(4)], [rng.randint(-4, 4) for _ in range(4)]
        if mode == "mul":
            return f"quat mul: {_vec_str(a)} * {_vec_str(b)} = {_vec_str(_qmul(a, b))}\n"
        if mode == "conj":
            return f"quat conj: {_vec_str(a)} = {_vec_str([a[0], -a[1], -a[2], -a[3]])}\n"
        if mode == "norm2":
            return f"quat norm2: {_vec_str(a)} = {sum(x * x for x in a)}\n"
        axis, q, v = rng.choice(["x", "y", "z"]), rng.choice([1, 2, 3]), _rand_vec(rng)
        return f"rotate {_vec_str(v)} by {q} quarter turns about {axis} = {_vec_str(_rotate90(v, axis, q))}\n"

    def _visibility(self, rng: random.Random) -> str:
        mode = rng.choice(["dot", "cross", "behind"])
        fwd = rng.choice([(0, 0, -1), (0, 0, 1), (1, 0, 0), (0, 1, 0)])
        up = (0, 1, 0) if fwd != (0, 1, 0) else (0, 0, 1)
        right, pt = _vcross(fwd, up), _rand_vec(rng)
        d = _vdot(fwd, pt)
        if mode == "dot":
            return f"camera forward {_vec_str(fwd)}, point {_vec_str(pt)}\ndot = {d} -> {'in front' if d > 0 else 'behind'}\n"
        if mode == "cross":
            return f"camera forward {_vec_str(fwd)}, up {_vec_str(up)}\nright = forward x up = {_vec_str(right)}\npoint {_vec_str(pt)} lateral = dot(right, point) = {_vdot(right, pt)}\n"
        move = _rand_vec(rng)
        return f"camera basis right {_vec_str(right)} up {_vec_str(up)} fwd {_vec_str(fwd)}\nmove {_vec_str(move)} in camera space = {_vec_str((_vdot(right, move), _vdot(up, move), _vdot(fwd, move)))}\n"


def _sample_bytes_from_doc(doc_fn, n_bytes: int) -> np.ndarray:
    chunks, total = [], 0
    while total < n_bytes:
        d = doc_fn().encode("utf-8")
        chunks.append(d)
        total += len(d)
    return np.frombuffer(b"".join(chunks)[:n_bytes], dtype=np.uint8)


def _strided_batch(src, batch_size: int, block_size: int, rng: random.Random, device: str):
    stride = block_size + 1 + 64
    buf = src.sample_bytes(batch_size * stride)
    starts = [i * stride + rng.randrange(64) for i in range(batch_size)]
    x = np.stack([buf[s : s + block_size] for s in starts])
    y = np.stack([buf[s + 1 : s + 1 + block_size] for s in starts])
    return torch.from_numpy(x.copy()).long().to(device), torch.from_numpy(y.copy()).long().to(device)


class SynthMathSource:
    """On-the-fly synthetic math byte source with deterministic held-out eval buffer."""

    def __init__(self, seed: int = 0, eval_bytes: int = 8_000_000):
        self.seed, self.gen, self._n = seed, SynthMathGenerator(), 0
        self.eval_buf = _sample_bytes_from_doc(lambda rng=random.Random(999_999): self.gen.doc(rng), eval_bytes)

    def sample_bytes(self, n_bytes: int, rng: random.Random) -> np.ndarray:
        return _sample_bytes_from_doc(lambda: self.gen.doc(rng), n_bytes)


# --------------------------------------------------------------------------- modular program task
class ProgramTask:
    """Random affine recurrences over prime moduli (`direct` vs `chain`)."""

    def __init__(self, moduli: tuple[int, ...] = DEFAULT_MODULI, max_depth: int = 8,
                 coeff_range: tuple[int, int] = (2, 9), offset_range: tuple[int, int] = (0, 99)):
        self.moduli, self.max_depth = moduli, max_depth
        self.coeff_range, self.offset_range = coeff_range, offset_range

    def sample(self, rng: random.Random) -> dict:
        a, b = rng.randint(*self.coeff_range), rng.randint(*self.offset_range)
        m = rng.choice(self.moduli)
        n0, k = rng.randrange(m), rng.randint(1, self.max_depth)
        vals = [n0]
        for _ in range(k):
            vals.append((a * vals[-1] + b) % m)
        return {"a": a, "b": b, "M": m, "n0": n0, "k": k, "vals": vals, "pre": [a * v + b for v in vals[:-1]]}

    def prompt(self, p: dict, form: str) -> str:
        out = [f"f(x)=x*{p['a']}+{p['b']}\n", f"n0={p['n0']}\n"]
        out.extend(f"n{i}=f(n{i - 1})%{p['M']}\n" for i in range(1, p["k"] + 1))
        if form == "direct":
            out.append(f"n{p['k']}=")
        elif form == "chain":
            out.append("")
        else:
            raise ValueError(form)
        return "".join(out)

    def target(self, p: dict, form: str) -> str:
        if form == "direct":
            return f"{p['vals'][-1]}\n"
        return "\n".join(f"{p['pre'][i - 1]}%{p['M']}={p['vals'][i]}" for i in range(1, p["k"] + 1)) + "\n"

    def doc(self, rng: random.Random, form: str = "direct") -> str:
        p = self.sample(rng)
        return self.prompt(p, form) + self.target(p, form)


class ProgSource:
    """CurriculumSource-compatible byte source for `ProgramTask`."""

    def __init__(self, form: str = "direct", moduli: tuple[int, ...] = DEFAULT_MODULI, max_depth: int = 8, seed: int = 0):
        self.task, self.form, self.rng = ProgramTask(moduli=moduli, max_depth=max_depth), form, random.Random(seed)
        self.eval_buf, self.eval_bufs, self.weights = None, {}, {"prog": 1.0}
        self.probe_docs = [b"".join(self.doc().encode() for _ in range(40)) for _ in range(8)]

    def doc(self) -> str:
        return self.task.doc(self.rng, self.form)

    def sample_bytes(self, n_bytes: int) -> np.ndarray:
        return _sample_bytes_from_doc(self.doc, n_bytes)

    def get_batch(self, batch_size, block_size, rng, device="cuda"):
        return _strided_batch(self, batch_size, block_size, rng, device)


# --------------------------------------------------------------------------- mastery curriculum & ladder
RULE_NAMES = [n for n, _ in SynthMathGenerator.RULES]
gen_mod = SynthMathGenerator()
gate_gen = SynthMathGenerator(seed_split=GATE_PARTITION)


@dataclass(frozen=True)
class Stage:
    idx: int
    name: str
    depths: tuple[int, ...]
    form: str
    note: str = ""

    def gate_depths(self) -> tuple[int, ...]:
        return self.depths


STAGES: tuple[Stage, ...] = (
    Stage(0, "one-step-direct", (1,), "direct", "read the operands and apply one rule"),
    Stage(1, "two-step-chain", (2,), "chain", "execute two steps with the intermediate written in bytes"),
    Stage(2, "two-step-direct", (2,), "direct", "compose two steps inside one forward pass"),
    Stage(3, "three-four-direct", (3, 4), "direct", "composition scales"),
    Stage(4, "six-eight-direct", (6, 8), "direct", "long composition"),
)


class CurriculumGen:
    def __init__(self, stage: Stage, partition: str = TRAIN_PARTITION, seed: int = 0):
        self.stage, self.gen, self.rng = stage, SynthMathGenerator(seed_split=partition), random.Random(seed)

    def doc(self) -> str:
        k, name = self.rng.choice(self.stage.depths), self.rng.choice(RULE_NAMES)
        x = self.gen._seed(self.rng)
        parts = [x]
        for _ in range(k):
            x = self.gen._apply(name, x, self.gen.mod)
            parts.append(x)
        prefix = f"series {name} seed {parts[0]:03d} n {k:02d}"
        if self.stage.form == "direct":
            return prefix + f" ⇛ {parts[-1]}\n"
        return prefix + " ⇝ " + "→".join(str(v) for v in parts) + "\n"

    def sample_bytes(self, n_bytes: int):
        return _sample_bytes_from_doc(self.doc, n_bytes)


class CurriculumSource:
    def __init__(self, stage_idx: int, rehearsal: float = 0.15, seed: int = 0):
        self.stage, self.rehearsal = STAGES[stage_idx], rehearsal
        self.own = CurriculumGen(self.stage, TRAIN_PARTITION, seed=seed)
        self.earlier = [CurriculumGen(s, TRAIN_PARTITION, seed=seed + 1 + s.idx) for s in STAGES[:stage_idx]]
        self.eval_buf, self.eval_bufs, self.weights = None, {}, {"curriculum": 1.0}
        self.probe_docs = [b"".join(self.own.doc().encode() for _ in range(120)) for _ in range(8)]

    def doc(self) -> str:
        if self.earlier and self.own.rng.random() < self.rehearsal:
            return self.earlier[self.own.rng.randrange(len(self.earlier))].doc()
        return self.own.doc()

    def sample_bytes(self, n_bytes: int):
        return _sample_bytes_from_doc(self.doc, n_bytes)

    def get_batch(self, batch_size, block_size, rng, device="cuda"):
        return _strided_batch(self, batch_size, block_size, rng, device)


@torch.no_grad()
def _generate(model, prompt: bytes, n_new: int, device: str) -> str:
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


def _parse_last_number(txt: str) -> int | None:
    nums = re.findall(r"\d{1,4}", txt)
    return int(nums[-1]) if nums else None


def gate(model, stage: Stage, n: int = 800, device: str = "cuda", seed: int = 1234) -> dict:
    """Held-out exact-match accuracy plus same-depth additive invariance."""
    model.eval()
    rng = random.Random(seed)
    ok = inv_ok = inv_n = 0
    per_depth: dict[int, list[int]] = {}
    raw_samples: list[tuple[str, str, int | None, int]] = []
    for _ in range(n):
        k, name = rng.choice(stage.gate_depths()), rng.choice(RULE_NAMES)
        x = gate_gen._seed(rng)
        parts = [x]
        for _ in range(k):
            x = gen_mod._apply(name, x, gen_mod.mod)
            parts.append(x)
        want = parts[-1]
        prefix = f"series {name} seed {parts[0]:03d} n {k:02d}"
        got_txt = _generate(model, (prefix + (" ⇛ " if stage.form == "direct" else " ⇝ ")).encode(),
                            6 if stage.form == "direct" else (k + 1) * 6 + 8, device)
        got = _parse_last_number(got_txt)
        hit = int(got == want)
        ok += hit
        per_depth.setdefault(k, []).append(hit)
        if len(raw_samples) < 5:
            raw_samples.append((prefix, got_txt, got, want))
        if name.startswith("x+"):
            a = int(name[2:])
            b = 13 if a == 7 else 7
            x2 = (parts[0] + k * (a - b)) % gen_mod.mod
            prompt2 = f"series x+{b} seed {x2:03d} n {k:02d}" + (" ⇛ " if stage.form == "direct" else " ⇝ ")
            inv_n += 1
            inv_ok += int(_parse_last_number(_generate(model, prompt2.encode(), (k + 1) * 6 + 8, device)) == want)
    _, lo, hi = _wilson(ok, n)
    _, inv_lo, inv_hi = _wilson(inv_ok, inv_n) if inv_n else (0.0, 0.0, 0.0)
    return {
        "stage": stage.idx, "name": stage.name, "depths": list(stage.depths), "form": stage.form,
        "n": n, "correct": ok, "accuracy": ok / n, "wilson_lo": lo, "wilson_hi": hi,
        "invariance_n": inv_n, "invariance_accuracy": (inv_ok / inv_n) if inv_n else None,
        "invariance_wilson": [inv_lo, inv_hi] if inv_n else None,
        "per_depth": {str(k): {"n": len(v), "correct": sum(v)} for k, v in sorted(per_depth.items())},
        "raw_samples": raw_samples,
    }


def passed(result: dict, min_acc: float = 0.99, min_lo: float = 0.97, min_inv: float | None = 0.95) -> tuple[bool, str]:
    if result["accuracy"] < min_acc:
        return False, f"accuracy {result['accuracy']:.3f} < {min_acc}"
    if result["wilson_lo"] < min_lo:
        return False, f"wilson lower bound {result['wilson_lo']:.3f} < {min_lo}"
    if min_inv is not None and result["invariance_accuracy"] is not None and result["invariance_accuracy"] < min_inv:
        return False, f"invariance {result['invariance_accuracy']:.3f} < {min_inv}"
    return True, "passed"


def classify_prog(p: dict, got: int | None) -> str:
    if got is None:
        return "no_number"
    a, b, M, vals = p["a"], p["b"], p["M"], p["vals"]
    if got == vals[-1]:
        return "exact"
    for j, v in enumerate(vals):
        if got == v:
            return "echo_n0" if j == 0 else f"echo_n{j}"
    v = vals[0]
    for _ in range(p["k"]):
        v = a * v + b
    if got == v:
        return "no_modulus"
    matching = []
    for m2 in (1000, 10000, 100, 97, 101, 103, 997, 1009, 1013, 9973, 10007, 10009):
        if m2 == M:
            continue
        v2 = vals[0]
        for _ in range(p["k"]):
            v2 = (a * v2 + b) % m2
        if got == v2:
            matching.append(m2)
    if matching:
        return f"wrong_modulus_{matching[0]}" + (f"+{len(matching)-1}" if len(matching) > 1 else "")
    return "near_miss" if abs(got - vals[-1]) <= max(1, a) else "other"


@torch.no_grad()
def prog_gate(model, n: int = 800, device: str = "cuda", seed: int = 1234,
              moduli=DEFAULT_MODULI, max_depth: int = 8, max_new: int = 8) -> dict:
    model.eval()
    rng, task = random.Random(seed), ProgramTask(moduli=moduli, max_depth=max_depth)
    cells, rows, ok = {}, [], 0
    band_of = lambda m: "100" if m < 500 else ("1000" if m < 5000 else "10000")
    for _ in range(n):
        p = task.sample(rng)
        txt = _generate(model, task.prompt(p, "direct").encode(), max_new, device)
        m = re.search(r"\d{1,6}", txt)
        got = int(m.group()) if m else None
        hit = int(got == p["vals"][-1])
        ok += hit
        cells.setdefault((band_of(p["M"]), p["k"]), []).append(hit)
        rows.append({"a": p["a"], "b": p["b"], "M": p["M"], "n0": p["n0"], "k": p["k"],
                     "got": got, "want": p["vals"][-1], "hit": hit, "raw": txt, "class": classify_prog(p, got)})
    _, lo, hi = _wilson(ok, n)
    per_band, per_depth = {}, {}
    for (band, k), v in cells.items():
        per_band.setdefault(band, []).extend(v)
        per_depth.setdefault(k, []).extend(v)
    return {
        "n": n, "correct": ok, "accuracy": ok / n, "wilson": [lo, hi],
        "per_band": {b: sum(v) / len(v) for b, v in per_band.items()},
        "per_depth": {k: sum(v) / len(v) for k, v in sorted(per_depth.items())},
        "per_cell": {f"M~{b},k={k}": sum(v) / len(v) for (b, k), v in sorted(cells.items())},
        "taxonomy": {c: sum(1 for r in rows if r["class"] == c) for c in sorted({r["class"] for r in rows})},
        "raw_samples": rows[:5], "all_rows": rows,
    }


def cmd_synth_prog(args) -> int:
    rng, task = random.Random(args.seed), ProgramTask()
    for _ in range(args.samples):
        while True:
            p = task.sample(rng)
            if not args.depth or p["k"] == args.depth:
                break
        body = task.prompt(p, args.form) + task.target(p, args.form)
        print("-" * 62)
        print(body, end="" if body.endswith("\n") else "\n")
        print(f"  [k={p['k']} M={p['M']} n0={p['n0']} answer={p['vals'][-1]}]")
    return 0


def cmd_curriculum(args) -> int:
    if args.list:
        for s in STAGES:
            print(f"{s.idx}  {s.name:18} depths={s.depths} form={s.form}  {s.note}")
        return 0
    if not args.gate:
        raise SystemExit("--gate CKPT is required unless --list")
    from hnet_v5 import HNetV5ByteLM
    ck = torch.load(args.gate, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(args.device)
    model.load_state_dict(ck["model"], strict=False)
    stages = STAGES if args.all_stages else (STAGES[args.stage],)
    results = []
    for st in stages:
        r = gate(model, st, n=args.n, device=args.device)
        ok, why = passed(r)
        results.append({**r, "passed": ok, "reason": why})
        print(f"stage {st.idx} {st.name}: {r['correct']}/{r['n']} = {r['accuracy']:.1%} -> {why}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


def cmd_prog_curriculum(args) -> int:
    if args.gate:
        from hnet_v5 import HNetV5ByteLM
        ck = torch.load(args.gate, map_location="cpu", weights_only=False)
        model = HNetV5ByteLM(build_cfg(ck)).to(args.device)
        model.load_state_dict(ck["model"], strict=False)
        res = prog_gate(model, n=args.n, device=args.device)
        print(f"program gate: {res['correct']}/{res['n']} = {res['accuracy']:.3f} taxonomy={res['taxonomy']}")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
        return 0
    src = ProgSource(form=args.form, seed=args.seed)
    for _ in range(args.samples):
        print("-" * 62)
        print(src.doc(), end="")
    return 0


def cmd_ladder(args) -> int:
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    record, record_path = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": []}, out / "ladder.json"
    flush = lambda: record_path.write_text(json.dumps(record, indent=2))

    for stage in STAGES[args.start_stage :]:
        attempt, cleared = 0, False
        while attempt < args.max_attempts and not cleared:
            run_dir = out / f"stage{stage.idx}-a{attempt}"
            cmd = [
                sys.executable, "-u", str(ROOT / "experiments/train/train_v5.py"),
                "--out", str(run_dir), "--steps", str(args.steps_per_stage),
                "--d-outer", str(args.d), "--d-middle", str(int(args.d * 1.8)), "--d-inner", str(int(args.d * 3.0)),
                "--outer-layers", "4", "--middle-layers", "5", "--decoder-layers", "4",
                "--inner-layers", "4", "--inner-pattern", "GGGA", "--inner-loops", "12",
                "--inner-pre-blocks", "1", "--inner-post-blocks", "1", "--inner-frame-pattern", "GGGA",
                "--mixer-kind", "gdn", "--mixer-pattern", "GGGA", "--window-stage1", "4", "--layer-scale-init", "0.1",
                "--ratio-loss-weight", "0.03", "--inner-gate-init", "1.0", "--router-tie", "--middle-residual-off",
                "--inner-orthogonal-write", "--inner-write-norm", "--chunk-rate-weight", "0.1", "--chunk-rate-stages", "1",
                "--stage1-downsample", "8.0", "--batch-size", "4", "--grad-accum", "4", "--block-size", "2048",
                "--flex-attention", "--fineweb-bytes", "0", "--gutenberg-bytes", "0", "--code-bytes", "0",
                "--math-bytes", "0", "--synth-bytes", "2000000000", "--allow-small-corpus",
                "--curriculum-stage", str(stage.idx), "--curriculum-rehearsal", str(args.rehearsal),
                "--lr", "3e-4", "--warmup-frac", "0.05", "--decay-frac", "0.2",
                "--eval-every", "200", "--eval-batches", "8", "--entity-every", "0", "--samples-every", "0",
                "--ckpt-every", str(max(args.steps_per_stage // 2, 100)), "--ckpt-keep", "2",
                "--log-every", "50", "--seed", str(1337 + attempt),
            ]
            if args.dry_run:
                print(" ".join(cmd))
                return 0
            if subprocess.run(cmd, cwd=ROOT).returncode != 0:
                record["error"] = f"train failed at stage {stage.idx}"
                flush()
                return 1
            cks = sorted(run_dir.glob("ckpt_*.pt"))
            if not cks:
                record["error"] = f"no checkpoint at stage {stage.idx}"
                flush()
                return 1
            from hnet_v5 import HNetV5ByteLM
            ck = torch.load(cks[-1], map_location="cpu", weights_only=False)
            model = HNetV5ByteLM(build_cfg(ck)).to(args.device)
            model.load_state_dict(ck["model"], strict=False)
            results = []
            for st in STAGES[: stage.idx + 1]:
                r = gate(model, st, n=args.gate_n, device=args.device)
                r["passed"], r["reason"] = passed(r)
                results.append(r)
            ok, why = passed(results[-1])
            record["stages"].append({"stage": stage.idx, "name": stage.name, "attempt": attempt, "run_dir": str(run_dir), "checkpoint": str(cks[-1]), "gates": results, "cleared": ok, "reason": why})
            flush()
            cleared, attempt = ok, attempt + 1
        if not cleared:
            record["stalled_at"] = stage.idx
            flush()
            return 2
    record["completed"] = True
    flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthetic math, program tasks, curricula, and mastery ladder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synth-prog", help="Print sample parameterized modular programs")
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--depth", type=int, default=0)
    p.add_argument("--form", default="direct", choices=["direct", "chain"])
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_synth_prog)

    p = sub.add_parser("curriculum", help="List curriculum stages or gate a checkpoint")
    p.add_argument("--list", action="store_true")
    p.add_argument("--gate", metavar="CKPT")
    p.add_argument("--stage", type=int, default=None)
    p.add_argument("--all-stages", action="store_true")
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_curriculum)

    p = sub.add_parser("prog-curriculum", help="Sample ProgSource or run prog_gate on a checkpoint")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--form", default="direct", choices=["direct", "chain"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gate", default=None)
    p.add_argument("--n", type=int, default=800)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_prog_curriculum)

    p = sub.add_parser("ladder", help="Run mastery ladder stages end-to-end")
    p.add_argument("--out", default="runs/ladder")
    p.add_argument("--steps-per-stage", type=int, default=2000)
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--start-stage", type=int, default=0)
    p.add_argument("--gate-n", type=int, default=800)
    p.add_argument("--rehearsal", type=float, default=0.15)
    p.add_argument("--d", type=int, default=160)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_ladder)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
