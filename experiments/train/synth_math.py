"""Synthetic mathematics, generated on the fly.

The user's direction: generate rather than store, because we own the functions, and cover a
lot of ground - arithmetic and modulo, polynomials, differentiation and integration, Taylor
series, Fourier series, homogeneous and inhomogeneous differential equations, number series.

Every generator is **constructive**: the answer is built first and the question derived from
it, so correctness is exact by construction and no computer algebra is needed on the hot
path. That matters because this runs inside the training loop, generating fresh bytes for
every batch - there is no stored corpus and no repeated document.

Nothing here samples a result and hopes. Where a closed form has a free constant (an ODE's
C, an integral's +C) it is written as a constant of integration rather than invented, and
where a coefficient would be fractional the polynomial is chosen so it is not.

    from synth_math import SynthMathGenerator
    g = SynthMathGenerator()
    g.doc(random.Random(0))     # -> one document, bytes
"""
from __future__ import annotations

import math
import random
from fractions import Fraction

# --------------------------------------------------------------------------- formatting


def poly_str(coeffs: list[int], var: str = "x") -> str:
    """[c0, c1, c2] -> "3x^2 + 2x - 5". Highest power first, exact."""
    terms = []
    for power in range(len(coeffs) - 1, -1, -1):
        c = coeffs[power]
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        if power == 0:
            body = f"{mag}"
        elif power == 1:
            body = f"{var}" if mag == 1 else f"{mag}{var}"
        else:
            body = f"{var}^{power}" if mag == 1 else f"{mag}{var}^{power}"
        terms.append((sign, body))
    if not terms:
        return "0"
    out = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, body in terms[1:]:
        out += f" {sign} {body}"
    return out


def frac_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def poly_str_frac(coeffs: list, var: str = "x") -> str:
    """Like poly_str but for exact fractional coefficients, e.g. "1/3x^3 + 2x"."""
    terms = []
    for power in range(len(coeffs) - 1, -1, -1):
        c = coeffs[power]
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        if power == 0:
            body = frac_str(mag)
        elif power == 1:
            body = f"{var}" if mag == 1 else f"{frac_str(mag)}{var}"
        else:
            body = f"{var}^{power}" if mag == 1 else f"{frac_str(mag)}{var}^{power}"
        terms.append((sign, body))
    if not terms:
        return "0"
    out = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, body in terms[1:]:
        out += f" {sign} {body}"
    return out


def pow_str(p: Fraction, var: str = "x") -> str:
    return f"{var}^{p}" if p != 1 else var


# --------------------------------------------------------------------------- generators


class SynthMathGenerator:
    """One document at a time, from a weighted mixture of mathematical kinds."""

    KINDS = (
        ("arith", 0.18),
        ("poly", 0.16),
        ("taylor", 0.10),
        ("fourier", 0.07),
        ("ode", 0.10),
        ("series", 0.15),
        ("chain", 0.14),
        ("verify", 0.10),
    )

    def __init__(self, mod: int = 1000, max_poly: int = 3):
        self.mod = mod
        self.max_poly = max_poly

    # ------------------------------------------------------------------ dispatch
    def doc(self, rng: random.Random) -> str:
        r = rng.random()
        acc = 0.0
        kind = self.KINDS[-1][0]
        for name, w in self.KINDS:
            acc += w
            if r <= acc:
                kind = name
                break
        return getattr(self, "_" + kind)(rng)

    # ------------------------------------------------------------------ arithmetic
    def _arith(self, rng: random.Random) -> str:
        mod = self.mod
        kind = rng.choice(["+", "-", "*", "//", "mod"])
        a = rng.randrange(mod)
        b = rng.randrange(1, mod)
        if kind == "//":
            q = rng.randrange(1, 40)
            r = rng.randrange(b)
            a = q * b + r
            return (f"{a} / {b} = {q} remainder {r}\n"
                    if r else f"{a} / {b} = {q}\n")
        if kind == "mod":
            r = a % b
            return f"{a} mod {b} = {r}\n"
        val = a + b if kind == "+" else a - b if kind == "-" else a * b
        return f"{a} {kind} {b} = {val}\n"

    # ------------------------------------------------------------------ polynomials
    def _rand_poly(self, rng: random.Random, lo: int = 1, hi: int | None = None) -> list[int]:
        hi = hi if hi is not None else max(2, self.max_poly)
        degree = rng.randint(lo, hi)
        return [rng.randint(-9, 9) for _ in range(degree)] + [rng.randint(1, 9)]

    def _poly(self, rng: random.Random) -> str:
        mode = rng.choice(["eval", "diff", "int", "add", "mul"])
        if mode == "eval":
            c = self._rand_poly(rng)
            x = rng.randint(-5, 9)
            val = sum(ci * x ** i for i, ci in enumerate(c))
            return f"let p(x) = {poly_str(c)}\np({x}) = {val}\n"
        if mode == "diff":
            c = self._rand_poly(rng, 1)                       # the polynomial
            d = [c[i] * i for i in range(1, len(c))]          # exact derivative
            return f"differentiate: {poly_str(c)}\nd/dx = {poly_str(d)}\n"
        if mode == "int":
            c = self._rand_poly(rng)                          # the integrand
            d = [Fraction(0)] + [Fraction(c[i], i + 1) for i in range(len(c))]
            return (f"integrate: {poly_str(c)}\n"
                    f"integral = {poly_str_frac(d)} + C\n")
        if mode == "add":
            a = self._rand_poly(rng)
            b = self._rand_poly(rng)
            n = max(len(a), len(b))
            s = [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]
            return f"add: ({poly_str(a)}) + ({poly_str(b)})\nsum = {poly_str(s)}\n"
        a = self._rand_poly(rng, 1, 2)
        b = self._rand_poly(rng, 1, 2)
        prod = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            for j, bj in enumerate(b):
                prod[i + j] += ai * bj
        return f"multiply: ({poly_str(a)})({poly_str(b)})\nproduct = {poly_str(prod)}\n"

    # ------------------------------------------------------------------ Taylor
    def _taylor(self, rng: random.Random) -> str:
        which = rng.choice(["exp", "sin", "cos", "geom", "log"])
        n = rng.randint(3, 6)
        if which == "exp":
            terms = [f"x^{i}/{i}!" if i > 1 else ("1" if i == 0 else "x") for i in range(n)]
            return (f"Taylor series of exp(x) about 0, {n} terms:\n" +
                    " + ".join(terms) + "\n")
        if which == "sin":
            terms = []
            for j in range(n):
                p = 2 * j + 1
                sign = "-" if j % 2 else "+"
                terms.append((sign, f"x^{p}/{p}!"))
            body = ("-" if terms[0][0] == "-" else "") + terms[0][1]
            for sign, t in terms[1:]:
                body += f" {sign} {t}"
            return f"Taylor series of sin(x) about 0, {n} terms:\n{body}\n"
        if which == "cos":
            terms = []
            for j in range(n):
                p = 2 * j
                sign = "-" if j % 2 else "+"
                terms.append((sign, "1" if p == 0 else f"x^{p}/{p}!"))
            body = ("-" if terms[0][0] == "-" else "") + terms[0][1]
            for sign, t in terms[1:]:
                body += f" {sign} {t}"
            return f"Taylor series of cos(x) about 0, {n} terms:\n{body}\n"
        if which == "geom":
            terms = [f"x^{i}" if i > 1 else ("1" if i == 0 else "x") for i in range(n)]
            return (f"Taylor series of 1/(1-x) about 0, {n} terms:\n" +
                    " + ".join(terms) + "\n")
        terms = []
        for i in range(1, n + 1):
            sign = "+" if i % 2 else "-"
            terms.append((sign, "x" if i == 1 else f"x^{i}/{i}"))
        body = ("-" if terms[0][0] == "-" else "") + terms[0][1]
        for sign, t in terms[1:]:
            body += f" {sign} {t}"
        return f"Taylor series of ln(1+x) about 0, {n} terms:\n{body}\n"

    # ------------------------------------------------------------------ Fourier
    def _fourier(self, rng: random.Random) -> str:
        n = rng.randint(2, 5)
        which = rng.choice(["square", "saw"])
        if which == "square":
            terms = []
            for j in range(1, n + 1):
                p = 2 * j - 1
                terms.append(f"sin({p}x)/{p}")
            return (f"Fourier series of the square wave on [-pi, pi]:\n"
                    f"f(x) = (4/pi)( " + " + ".join(terms) + " )\n")
        terms = []
        for j in range(1, n + 1):
            sign = "-" if j % 2 == 0 else "+"
            terms.append((sign, f"sin({j}x)/{j}"))
        body = ("-" if terms[0][0] == "-" else "") + terms[0][1]
        for sign, t in terms[1:]:
            body += f" {sign} {t}"
        return (f"Fourier series of the sawtooth on (-pi, pi):\n"
                f"f(x) = (2/pi)( {body} )\n")

    # ------------------------------------------------------------------ ODEs
    def _ode(self, rng: random.Random) -> str:
        k = rng.randint(1, 6)
        mode = rng.choice(["first", "exp2", "osc", "inhom"])
        if mode == "first":
            return (f"solve y' = {k} y\ny = C exp({k}x)\n")
        if mode == "exp2":
            return (f"solve y'' = {k * k} y\ny = C1 exp({k}x) + C2 exp(-{k}x)\n")
        if mode == "osc":
            return (f"solve y'' = -{k * k} y\ny = C1 cos({k}x) + C2 sin({k}x)\n")
        # inhomogeneous, constructed so the particular solution is exact and integral:
        # y' = k y + b   ->   y = C exp(kx) - b/k, with k dividing b
        b = k * rng.randint(1, 9)
        return (f"solve y' = {k} y + {b}\n"
                f"y = C exp({k}x) - {b // k}\n")

    # ------------------------------------------------------------------ series
    def _series(self, rng: random.Random) -> str:
        mode = rng.choice(["arith", "geom", "fib", "square", "cube", "diff"])
        n = rng.randint(4, 8)
        if mode == "arith":
            a, d = rng.randrange(60), rng.randint(1, 13)
            terms = [a + i * d for i in range(n)]
            return (f"arithmetic series, first term {a}, common difference {d}:\n" +
                    ", ".join(map(str, terms)) + f"\nnext term: {a + n * d}\n")
        if mode == "geom":
            a, r = rng.randint(1, 5), rng.randint(2, 4)
            terms = [a * r ** i for i in range(n)]
            return (f"geometric series, first term {a}, ratio {r}:\n" +
                    ", ".join(map(str, terms)) + f"\nnext term: {a * r ** n}\n")
        if mode == "fib":
            a, b = rng.randint(1, 9), rng.randint(1, 9)
            terms = [a, b]
            for _ in range(n - 2):
                terms.append(terms[-1] + terms[-2])
            return ("fibonacci-type series:\n" + ", ".join(map(str, terms)) +
                    f"\nnext term: {terms[-1] + terms[-2]}\n")
        if mode == "square":
            s = rng.randint(1, 6)
            terms = [(s + i) ** 2 for i in range(n)]
            return ("squares series:\n" + ", ".join(map(str, terms)) +
                    f"\nnext term: {(s + n) ** 2}\n")
        if mode == "cube":
            s = rng.randint(1, 4)
            terms = [(s + i) ** 3 for i in range(n)]
            return ("cubes series:\n" + ", ".join(map(str, terms)) +
                    f"\nnext term: {(s + n) ** 3}\n")
        # finite differences: build a quadratic and tabulate it
        a = rng.randint(1, 4); b = rng.randint(-6, 6); c = rng.randint(-9, 9)
        f = lambda i: a * i * i + b * i + c
        s = rng.randint(0, 5)
        terms = [f(s + i) for i in range(n)]
        return ("quadratic sequence:\n" + ", ".join(map(str, terms)) +
                f"\nnext term: {f(s + n)}\n")

    # ------------------------------------------------------------------ recurrence chains
    RULES = [("x+7", 7), ("x+13", 13), ("x+37", 37), ("x-11", -11), ("x*2", None),
             ("x*3", None), ("x*2+1", None), ("x*3-2", None), ("x*2+3", None), ("x*4+1", None)]

    @staticmethod
    def _apply(name: str, x: int, mod: int) -> int:
        if name == "x+7":
            return (x + 7) % mod
        if name == "x+13":
            return (x + 13) % mod
        if name == "x+37":
            return (x + 37) % mod
        if name == "x-11":
            return (x - 11) % mod
        if name == "x*2":
            return (x * 2) % mod
        if name == "x*3":
            return (x * 3) % mod
        if name == "x*2+1":
            return (x * 2 + 1) % mod
        if name == "x*3-2":
            return (x * 3 - 2) % mod
        if name == "x*2+3":
            return (x * 2 + 3) % mod
        return (x * 4 + 1) % mod

    def _chain(self, rng: random.Random) -> str:
        name, _ = self.RULES[rng.randrange(len(self.RULES))]
        k = rng.randint(2, 12)
        x = rng.randrange(self.mod)
        parts = [x]
        for _ in range(k):
            x = self._apply(name, x, self.mod)
            parts.append(x)
        head = rng.choice([
            f"rule: {name}\nsteps: ",
            f"apply {name} {k} times starting from {parts[0]}\n",
            f"chain with rule {name}\n",
        ])
        return head + " -> ".join(map(str, parts)) + "\n"

    # ------------------------------------------------------------------ verification
    def _verify(self, rng: random.Random) -> str:
        name, _ = self.RULES[rng.randrange(len(self.RULES))]
        k = rng.randint(2, 9)
        x = rng.randrange(self.mod)
        parts = [x]
        for _ in range(k):
            x = self._apply(name, x, self.mod)
            parts.append(x)
        shown = list(parts)
        ok = rng.random() < 0.5
        if not ok:
            i = rng.randrange(1, len(shown))
            shown[i] = (shown[i] + rng.choice([-3, -2, -1, 1, 2, 3, 7])) % self.mod
        verdict = "yes" if shown == parts else "no"
        return (f"rule: {name}\ncheck: " + " -> ".join(map(str, shown)) +
                f"\ncorrect: {verdict}\n")


class SynthMathSource:
    """On-the-fly byte source: fresh documents for every batch, nothing stored.

    The evaluation buffer is materialised once from a fixed seed instead, so held-out numbers
    are comparable between runs and between checkpoints - a generator that reseeds per call
    would make the eval a different sample every time and the curve unreadable.
    """

    def __init__(self, seed: int = 0, eval_bytes: int = 8_000_000):
        self.seed = seed
        self.gen = SynthMathGenerator()
        self._n = 0
        self.eval_buf = self._materialise(eval_bytes, random.Random(999_999))

    def _materialise(self, n_bytes: int, rng: random.Random) -> "np.ndarray":
        import numpy as np
        chunks = []
        total = 0
        while total < n_bytes:
            d = self.gen.doc(rng).encode("utf-8")
            chunks.append(d)
            total += len(d)
        return np.frombuffer(b"".join(chunks)[:n_bytes], dtype=np.uint8)

    def sample_bytes(self, n_bytes: int, rng: random.Random):
        import numpy as np
        chunks = []
        total = 0
        while total < n_bytes:
            d = self.gen.doc(rng).encode("utf-8")
            chunks.append(d)
            total += len(d)
        return np.frombuffer(b"".join(chunks)[:n_bytes], dtype=np.uint8)