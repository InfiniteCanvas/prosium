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

# --------------------------------------------------------------------------- held-out split
#
# The seed split decides whether "generalisation" means anything. Two splits were tried and
# both were splits on a digit:
#   contiguous (000-799 / 800-999) removed the hundreds digit 8-9 from training
#   seed % 5 removed the units digit 0 and 5 from training (`s % 5 == 0` means the units
#             digit is 0 or 5, so the partition *is* the units digit)
# Both produced gate numbers that looked like partial competence and were distribution shift.
# A frozen random assignment has no such structure: every digit is uniform on both sides.
GATE_SPLIT_SEED = 778899
GATE_FRACTION = 0.2

_SPLIT_CACHE: dict[int, tuple[frozenset[int], frozenset[int]]] = {}


def _split_for(mod: int) -> tuple[frozenset[int], frozenset[int]]:
    """(train, gate) seed sets, disjoint, deterministic, uniform in every digit."""
    if mod not in _SPLIT_CACHE:
        rng = random.Random(GATE_SPLIT_SEED)
        n_gate = max(1, int(round(mod * GATE_FRACTION)))
        gate = frozenset(rng.sample(range(mod), n_gate))
        train = frozenset(s for s in range(mod) if s not in gate)
        _SPLIT_CACHE[mod] = (train, gate)
    return _SPLIT_CACHE[mod]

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


# Strip the token escape hatch: emit only the bare-answer form of every recurrence, and
# drop the kinds that write intermediate steps. With no worked chain anywhere in the
# data, the inner loop is the only serial resource the model has for composing one.
FORCE_DIRECT = False


class SynthMathGenerator:
    """One document at a time, from a weighted mixture of mathematical kinds."""

    KINDS = (
        ("arith", 0.11),
        ("poly", 0.10),
        ("taylor", 0.06),
        ("fourier", 0.04),
        ("ode", 0.06),
        ("series", 0.09),
        ("chain", 0.06),
        ("answer_pair", 0.12),
        ("verify", 0.07),
        ("vector", 0.11),
        ("matrix", 0.10),
        ("transform", 0.06),
        ("camera", 0.06),
        ("quat", 0.07),
        ("visibility", 0.07),
    )

    def __init__(self, mod: int = 1000, max_poly: int = 3,
                 seed_range: tuple[int, int] | None = None,
                 seed_split: str | None = None):
        self.mod = mod
        self.max_poly = max_poly
        self.seed_split = seed_split
        # Held-out prompt split. The graded recurrence task draws its starting value from
        # [seed_lo, seed_hi); training uses 0..800 and every gate uses 800..1000. Without the
        # split the probe measures retrieval: at 524 MB of data every prompt in the 90,000-point
        # space has been seen ~19 times (docs/audit-scale.md B1).
        self.seed_lo, self.seed_hi = seed_range if seed_range else (0, mod)

    def _seed(self, rng: random.Random) -> int:
        """A starting value from the train or gate partition.

        The split is a FROZEN RANDOM assignment, because both obvious splits are splits on a
        digit and both were caught only by reading raw sampled prompts:

          contiguous (train 000-799, gate 800-999) - the hundreds digit 8 or 9 was never
              trained. First ladder run: 72% of errors had the last two digits right and only
              the hundreds digit wrong, and every sampled error had an input hundreds digit
              of 8.
          stratified (seed % 5) - `seed % 5 == 0` *is* "units digit is 0 or 5". Train saw
              units digits {1,2,3,4,6,7,8,9} and never 0 or 5; the gate saw only 0 and 5.
              Second ladder run: 58% of answers ended in 0 against 15% of targets, and 40%
              were the correct answer rounded to the nearest ten.

        Any split keyed on the seed's numeric residue is a split on a digit. `_split_for`
        assigns seeds with a fixed-seed `random.sample`, which is uniform in every digit on
        both sides, disjoint, and reproducible across processes (Mersenne Twister is stable).
        The 20% gate is exactly `random.Random(GATE_SPLIT_SEED).sample(range(mod), mod // 5)`.
        """
        if self.seed_split is None:
            return rng.randrange(self.seed_lo, self.seed_hi)
        train_set, gate_set = _split_for(self.mod)
        pool = gate_set if self.seed_split == "gate" else train_set
        for _ in range(1000):
            v = rng.randrange(self.mod)
            if v in pool:
                return v
        return rng.randrange(self.seed_lo, self.seed_hi)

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

    def _depth_pair(self, rng: random.Random, k: int) -> str:
        """One recurrence at a fixed depth, in the direct or chain form.

        The curriculum's graded unit: (rule, seed, k) -> answer is deterministic, so a model
        that memorises prompts gets 0 on a held-out seed range and only the algorithm
        generalises."""
        name, _ = self.RULES[rng.randrange(len(self.RULES))]
        x = self._seed(rng)
        parts = [x]
        for _ in range(k):
            x = self._apply(name, x, self.mod)
            parts.append(x)
        prefix = f"series {name} seed {parts[0]:03d} n {k:02d}"
        if rng.random() < 0.5 or FORCE_DIRECT:
            return prefix + f" ⇛ {parts[-1]}\n"
        return prefix + " ⇝ " + "→".join(str(v) for v in parts) + "\n"

    def _answer_pair(self, rng: random.Random) -> str:
        """The same recurrence in two forms, so direct-vs-chain can be compared.

        Both variants share one prefix and differ in the operator that follows it:

            series x*2+1 seed 13 n 05 ⇛ 447                  answer only
            series x*2+1 seed 13 n 05 ⇝ 13→27→55→111→223→447   worked steps

        A probe can supply either operator as the prompt and compare accuracies on the same
        distribution. Without a bare-answer form in the corpus the comparison is impossible,
        which is what made the earlier chain-of-thought probe return 0%/0% (a probe bug: the
        prompt it used existed only in an earlier probe, not in training).
        """
        name, _ = self.RULES[rng.randrange(len(self.RULES))]
        k = rng.randint(2, 10)
        x = self._seed(rng)
        parts = [x]
        for _ in range(k):
            x = self._apply(name, x, self.mod)
            parts.append(x)
        prefix = f"series {name} seed {parts[0]:03d} n {k:02d}"
        if rng.random() < 0.5 or FORCE_DIRECT:
            return prefix + f" ⇛ {parts[-1]}\n"
        return prefix + " ⇝ " + "→".join(str(v) for v in parts) + "\n"

    def _chain(self, rng: random.Random) -> str:
        if FORCE_DIRECT:
            return self._answer_pair(rng)
        name, _ = self.RULES[rng.randrange(len(self.RULES))]
        k = rng.randint(2, 12)
        x = self._seed(rng)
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
        x = self._seed(rng)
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

# --------------------------------------------------------------------------- linear algebra
# Vectors, matrices, transforms, camera maths and quaternions - the game-development end of
# the user's list. Every operation here chains multiply-adds, which is the structure the loop
# is supposed to help with, and every answer is constructible exactly with integers or with
# 90-degree rotations, so nothing needs a CAS to be right.

def _vec_str(v, ) -> str:
    return "(" + ", ".join(str(int(x)) for x in v) + ")"


def _mat_str(m) -> str:
    return "[" + ", ".join("[" + ", ".join(str(int(x)) for x in row) + "]" for row in m) + "]"


def _vadd(a, b):
    return [x + y for x, y in zip(a, b)]


def _vscale(a, k):
    return [x * k for x in a]


def _vdot(a, b) -> int:
    return sum(x * y for x, y in zip(a, b))


def _vcross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _mmul(a, b):
    n, k, m = len(a), len(b), len(b[0])
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def _det2(m) -> int:
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def _det3(m) -> int:
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _qconj(q):
    return [q[0], -q[1], -q[2], -q[3]]


# 90-degree rotations as quaternions (w, x, y, z) with the 1/sqrt(2) shown explicitly, so the
# rotated vector stays exact.
_AXIS90 = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


def _rotate90(v, axis: str, quarter_turns: int):
    """Rotate by quarter_turns * 90 degrees about an axis. Index 0 must be the identity."""
    x, y, z = v
    q = quarter_turns % 4
    if axis == "z":
        out = [(x, y, z), (-y, x, z), (-x, -y, z), (y, -x, z)][q]
    elif axis == "y":
        out = [(x, y, z), (z, y, -x), (-x, y, -z), (-z, y, x)][q]
    else:                                        # x
        out = [(x, y, z), (x, -z, y), (x, -y, -z), (x, z, -y)][q]
    return list(out)


def _rand_vec(rng, n=3, lo=-9, hi=9):
    return [rng.randint(lo, hi) for _ in range(n)]


def _gen_vector(self, rng):
    mode = rng.choice(["dot", "cross", "add", "scale", "mag2", "angle"])
    a, b = _rand_vec(rng), _rand_vec(rng)
    if mode == "dot":
        return f"dot: {_vec_str(a)} . {_vec_str(b)} = {_vdot(a, b)}\n"
    if mode == "cross":
        return f"cross: {_vec_str(a)} x {_vec_str(b)} = {_vec_str(_vcross(a, b))}\n"
    if mode == "add":
        return f"vadd: {_vec_str(a)} + {_vec_str(b)} = {_vec_str(_vadd(a, b))}\n"
    if mode == "scale":
        k = rng.randint(-4, 4)
        return f"scale: {k} * {_vec_str(a)} = {_vec_str(_vscale(a, k))}\n"
    if mode == "mag2":
        return f"|{_vec_str(a)}|^2 = {_vdot(a, a)}\n"
    # a Pythagorean triple keeps the angle and the magnitude exact
    a0, a1, m = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)])
    k = rng.choice([1, 2])
    n = rng.choice([1, 2, 5])
    return (f"cos angle between ({a0 * k}, {a1 * k}, 0) and ({m * k * n}, 0, 0) = "
            f"{Fraction(a0, m)}\n")


def _gen_matrix(self, rng):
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
        t = [[m[i][j] for i in range(2)] for j in range(3)]
        return f"transpose: {_mat_str(m)} = {_mat_str(t)}\n"
    if mode == "matvec":
        m = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(3)]
        v = _rand_vec(rng)
        out = [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]
        return f"matvec: {_mat_str(m)} * {_vec_str(v)} = {_vec_str(out)}\n"
    if mode == "trace":
        m = [[rng.randint(-6, 6) for _ in range(3)] for _ in range(3)]
        return f"trace: {_mat_str(m)} = {m[0][0] + m[1][1] + m[2][2]}\n"
    # 2x2 inverse with exact rational entries; the document prints the exact fractions
    while True:
        m = [[rng.randint(-5, 5) for _ in range(2)] for _ in range(2)]
        d = _det2(m)
        if d != 0:
            break
    inv = [[Fraction(m[1][1], d), Fraction(-m[0][1], d)],
           [Fraction(-m[1][0], d), Fraction(m[0][0], d)]]
    body = "[[" + ", ".join(str(x) for x in inv[0]) + "], [" + \
           ", ".join(str(x) for x in inv[1]) + "]]"
    return f"inverse: {_mat_str(m)} det {d} = {body}\n"


def _gen_transform(self, rng):
    """Compose a 2D transform then apply it: a chain of a matrix product and a matvec."""
    a = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(2)]
    b = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(2)]
    t1 = _rand_vec(rng, 2)
    t2 = _rand_vec(rng, 2)
    v = _rand_vec(rng, 2)
    # T2 o T1: rotate by T1 then translate t1, then rotate by T2 and translate t2
    p1 = [sum(a[i][j] * v[j] for j in range(2)) + t1[i] for i in range(2)]
    p2 = [sum(b[i][j] * p1[j] for j in range(2)) + t2[i] for i in range(2)]
    return (f"transform: rot {_mat_str(a)} then move {_vec_str(t1)}, "
            f"rot {_mat_str(b)} then move {_vec_str(t2)}\n"
            f"apply to {_vec_str(v)} = {_vec_str(p2)}\n")


def _gen_camera(self, rng):
    mode = rng.choice(["project", "view", "screen"])
    f = rng.choice([1, 2, 4])                          # focal length, chosen to divide
    z = rng.choice([2, 4, 5, 8])
    sx, sy = rng.randint(-6, 6), rng.randint(-6, 6)
    if mode == "project":
        # screen coordinates are printed as exact fractions: f*x/z is not an integer in
        # general, and rounding it would make the document wrong rather than instructive
        x, y = sx * z, sy * z                       # keep the numbers moderate
        x, y = x // f if x % f == 0 else sx * z, y // f if y % f == 0 else sy * z
        return (f"project: point ({x}, {y}, {z}) focal {f}\n"
                f"screen = ({Fraction(f * x, z)}, {Fraction(f * y, z)})\n")
    if mode == "screen":
        x, y = sx * z, sy * z
        return (f"screen space: x={x} y={y} z={z} focal {f}\n"
                f"ndc = ({Fraction(f * x, z)}, {Fraction(f * y, z)})\n")
    # view space: rotate the world point by the camera's inverse orientation (90-degree
    # multiples only, so it stays exact) and translate by the camera position
    cam = _rand_vec(rng)
    axis = rng.choice(["x", "y", "z"])
    q = rng.choice([1, 2, 3])
    world = _rand_vec(rng)
    rel = [world[i] - cam[i] for i in range(3)]
    view = _rotate90(rel, axis, q)
    return (f"view: camera at {_vec_str(cam)} q={q} about {axis}, world {_vec_str(world)}\n"
            f"relative = {_vec_str(rel)}\nview = {_vec_str(view)}\n")


def _gen_quat(self, rng):
    mode = rng.choice(["mul", "conj", "norm2", "rotate"])
    a = [rng.randint(-4, 4) for _ in range(4)]
    b = [rng.randint(-4, 4) for _ in range(4)]
    if mode == "mul":
        return f"quat mul: {_vec_str(a)} * {_vec_str(b)} = {_vec_str(_qmul(a, b))}\n"
    if mode == "conj":
        return f"quat conj: {_vec_str(a)} = {_vec_str(_qconj(a))}\n"
    if mode == "norm2":
        return f"quat norm2: {_vec_str(a)} = {sum(x * x for x in a)}\n"
    axis = rng.choice(["x", "y", "z"])
    q = rng.choice([1, 2, 3])
    v = _rand_vec(rng)
    # unit quaternion for q quarter-turns about the axis, written with 1/sqrt(2) so the
    # rotated vector is exact
    if q == 2:
        quat_str = f"(0, {_AXIS90[axis][0]}, {_AXIS90[axis][1]}, {_AXIS90[axis][2]})"
    else:
        k = 1 / 2 ** 0.5
        comps = [k * c for c in _AXIS90[axis]]
        quat_str = (f"(1, {comps[0]:.4f}, {comps[1]:.4f}, {comps[2]:.4f}) / sqrt(2)")
    return (f"rotate {_vec_str(v)} by {q} quarter turns about {axis} = "
            f"{_vec_str(_rotate90(v, axis, q))}\n")


def _gen_visibility(self, rng):
    mode = rng.choice(["dot", "cross", "behind"])
    fwd = rng.choice([(0, 0, -1), (0, 0, 1), (1, 0, 0), (0, 1, 0)])
    up = (0, 1, 0) if fwd != (0, 1, 0) else (0, 0, 1)
    right = _vcross(fwd, up)
    pt = _rand_vec(rng)
    d = _vdot(fwd, pt)
    if mode == "dot":
        verdict = "in front" if d > 0 else "behind"
        return (f"camera forward {_vec_str(fwd)}, point {_vec_str(pt)}\n"
                f"dot = {d} -> {verdict}\n")
    if mode == "cross":
        return (f"camera forward {_vec_str(fwd)}, up {_vec_str(up)}\n"
                f"right = forward x up = {_vec_str(right)}\n"
                f"point {_vec_str(pt)} lateral = dot(right, point) = {_vdot(right, pt)}\n")
    # a movement relative to the camera basis: express it in (right, up, forward) components
    move = _rand_vec(rng)
    comp = (_vdot(right, move), _vdot(up, move), _vdot(fwd, move))
    return (f"camera basis right {_vec_str(right)} up {_vec_str(up)} fwd {_vec_str(fwd)}\n"
            f"move {_vec_str(move)} in camera space = {_vec_str(comp)}\n")


SynthMathGenerator._vector = _gen_vector
SynthMathGenerator._matrix = _gen_matrix
SynthMathGenerator._transform = _gen_transform
SynthMathGenerator._camera = _gen_camera
SynthMathGenerator._quat = _gen_quat
SynthMathGenerator._visibility = _gen_visibility
