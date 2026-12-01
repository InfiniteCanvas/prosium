#!/usr/bin/env python3
"""Verify the synthetic maths independently, with sympy.

Generated training data with a wrong answer silently teaches the model to be wrong, and the
generators are constructive - they build the answer first - so the one thing they cannot do
is check themselves. This parses the generated documents and re-derives every claim with
sympy, which shares no code with the generator.

    uv run python experiments/train/verify_synth_math.py --docs 2000

Exits non-zero if any claim fails and prints the first failures with their documents.
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from synth_math import SynthMathGenerator  # noqa: E402

X = sp.Symbol("x")
Y = sp.Symbol("y")
LOCALS = {"x": X, "y": Y, "C": sp.Symbol("C"), "C1": sp.Symbol("C1"),
          "C2": sp.Symbol("C2"), "exp": sp.exp, "sin": sp.sin, "cos": sp.cos,
          "pi": sp.pi, "factorial": sp.factorial}

RULE_FNS = {
    "x+7": lambda v: (v + 7) % 1000, "x+13": lambda v: (v + 13) % 1000,
    "x+37": lambda v: (v + 37) % 1000, "x-11": lambda v: (v - 11) % 1000,
    "x*2": lambda v: (v * 2) % 1000, "x*3": lambda v: (v * 3) % 1000,
    "x*2+1": lambda v: (v * 2 + 1) % 1000, "x*3-2": lambda v: (v * 3 - 2) % 1000,
    "x*2+3": lambda v: (v * 2 + 3) % 1000, "x*4+1": lambda v: (v * 4 + 1) % 1000,
}


def parse_expr(txt: str) -> sp.Expr:
    """sympify with the implicit multiplications the documents use: 6x, C exp(3x)."""
    t = txt.replace("^", "**")
    t = re.sub(r"(\d+)!", r"factorial(\1)", t)                    # 5! -> factorial(5)
    t = re.sub(r"(\d)\s*([A-Za-z])", r"\1*\2", t)              # 6x -> 6*x
    t = re.sub(r"([A-Za-z0-9\)])\s+([A-Za-z]+\()", r"\1*\2", t)  # "C exp(" -> "C*exp("
    t = re.sub(r"\)\s*\(", ")*(", t)
    t = re.sub(r"(\d)x", r"\1*x", t)
    return sp.sympify(t, LOCALS)


def check_doc(doc: str) -> list[str]:
    fails: list[str] = []
    lines = [l for l in doc.strip().splitlines() if l.strip()]
    if not lines:
        return ["empty"]

    # ---------------------------------------------------------------- polynomials
    if doc.startswith("differentiate:"):
        p = parse_expr(lines[0].split(":", 1)[1])
        got = parse_expr(lines[1].split("=", 1)[1])
        if sp.simplify(sp.expand(got - sp.diff(p, X))) != 0:
            fails.append(f"derivative {got} != {sp.diff(p, X)}")
        return fails
    if doc.startswith("integrate:"):
        p = parse_expr(lines[0].split(":", 1)[1])
        got = parse_expr(lines[1].split("=", 1)[1].replace("+ C", "").replace("+C", ""))
        if sp.simplify(sp.expand(sp.diff(got, X) - p)) != 0:
            fails.append(f"integral d/dx({got}) != {p}")
        return fails
    if doc.startswith("let p(x)"):
        p = parse_expr(lines[0].split("=", 1)[1])
        at = int(re.search(r"p\((-?\d+)\)", lines[1]).group(1))
        got = int(lines[1].split("=")[-1])
        if int(p.subs(X, at)) != got:
            fails.append(f"p({at}) = {int(p.subs(X, at))} != {got}")
        return fails
    if doc.startswith("add:"):
        m = re.match(r"add: \((.*)\) \+ \((.*)\)", lines[0])
        got = parse_expr(lines[1].split("=", 1)[1])
        want = sp.expand(parse_expr(m.group(1)) + parse_expr(m.group(2)))
        if sp.simplify(sp.expand(got) - want) != 0:
            fails.append("poly add")
        return fails
    if doc.startswith("multiply:"):
        m = re.match(r"multiply: \((.*)\)\((.*)\)", lines[0])
        got = parse_expr(lines[1].split("=", 1)[1])
        want = sp.expand(parse_expr(m.group(1)) * parse_expr(m.group(2)))
        if sp.simplify(sp.expand(got) - want) != 0:
            fails.append("poly multiply")
        return fails

    # ---------------------------------------------------------------- Taylor
    if doc.startswith("Taylor series"):
        fname = lines[0].split("of ")[1].split(" about")[0]
        f = {"exp(x)": sp.exp(X), "sin(x)": sp.sin(X), "cos(x)": sp.cos(X),
             "1/(1-x)": 1 / (1 - X), "ln(1+x)": sp.log(1 + X)}[fname]
        got = parse_expr(lines[1])
        deg = int(sp.degree(sp.expand(got), X))
        want = sp.series(f, X, 0, deg + 1).removeO()
        if sp.simplify(sp.expand(got - want)) != 0:
            fails.append(f"taylor {fname}: {got} != {want}")
        return fails

    # ---------------------------------------------------------------- Fourier
    if doc.startswith("Fourier series"):
        square = "square" in lines[0]
        terms = [(int(k), int(d)) for k, d in re.findall(r"sin\((\d+)x\)/(\d+)", lines[1])]
        if not terms:
            fails.append("fourier: no terms parsed")
            return fails
        ns = [k for k, _ in terms]
        for k, d in terms:
            if k != d:
                fails.append(f"fourier: sin({k}x)/{d} numerator != denominator")
            if square:
                if k % 2 == 0:
                    fails.append(f"fourier square: even harmonic {k}")
            else:
                want_sign = 1 if k % 2 == 1 else -1          # (-1)^(n+1)
                # read the sign actually printed before this term
                pos = lines[1].rindex(f"sin({k}x)")
                prefix = lines[1][:pos].rstrip()
                got_sign = -1 if prefix.endswith("-") else 1
                if got_sign != want_sign:
                    fails.append(f"fourier saw: harmonic {k} sign {got_sign}"
                                 f" != {want_sign}")
        if ns != sorted(ns) or len(set(ns)) != len(ns):
            fails.append("fourier: harmonics not ascending/unique")
        return fails

    # ---------------------------------------------------------------- ODEs
    if doc.startswith("solve "):
        eq = lines[0][6:].strip()
        sol = lines[1].split("=", 1)[1].strip()
        sol_expr = parse_expr(sol)
        if "y'' =" in eq:
            rhs = parse_expr(eq.split("=", 1)[1])
            resid = sp.diff(sol_expr, X, 2) - rhs.subs(Y, sol_expr)
        elif "y' =" in eq:
            rhs = parse_expr(eq.split("=", 1)[1])
            resid = sp.diff(sol_expr, X) - rhs.subs(Y, sol_expr)
        else:
            return ["ode: unrecognised"]
        if sp.simplify(resid) != 0:
            fails.append(f"ode: residual {resid}")
        return fails

    # ---------------------------------------------------------------- verify forms
    mv = re.search(r"check: (.+)\ncorrect: (yes|no)", doc)
    if mv:
        rule = re.search(r"rule: (\S+)", doc).group(1)
        vals = [int(v) for v in re.findall(r"-?\d+", mv.group(1))]
        f = RULE_FNS.get(rule)
        if f:
            ok = all(f(vals[i]) == vals[i + 1] for i in range(len(vals) - 1))
            if (mv.group(2) == "yes") != ok:
                fails.append("verify verdict")
        return fails

    # ---------------------------------------------------------------- recurrence chains
    m = (re.search(r"rule:?\s+(\S+)", doc)
         or re.search(r"apply (\S+) \d+ times", doc))
    if m and "->" in doc:
        seq_line = [l for l in lines if "->" in l][0]
        vals = [int(v) for v in re.findall(r"-?\d+", seq_line)]
        f = RULE_FNS.get(m.group(1))
        if f:
            for i in range(len(vals) - 1):
                if f(vals[i]) != vals[i + 1]:
                    fails.append(f"chain step {i}: {f(vals[i])} != {vals[i + 1]}")
                    break
        return fails

    # ---------------------------------------------------------------- series
    m = re.search(r"next term: (-?\d+)", doc)
    if m and ("series" in doc or "sequence" in doc):
        got = int(m.group(1))
        nums = [int(v) for v in re.search(r"([-\d, ]+)\nnext term", doc).group(1).split(",")]
        if "arithmetic" in doc:
            want = nums[-1] + (nums[1] - nums[0])
        elif "geometric" in doc:
            r = nums[1] // nums[0]
            want = nums[-1] * r
        elif "fibonacci" in doc:
            want = nums[-1] + nums[-2]
        elif "squares" in doc:
            root = sp.integer_nthroot(nums[-1], 2)[0]
            want = (root + 1) ** 2
        elif "cubes" in doc:
            root = int(round(nums[-1] ** (1 / 3)))
            while root ** 3 > nums[-1]:
                root -= 1
            while (root + 1) ** 3 <= nums[-1]:
                root += 1
            want = (root + 1) ** 3
        else:                                    # quadratic: constant second difference
            d1 = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
            want = nums[-1] + d1[-1] + (d1[-1] - d1[-2])
        if want != got:
            fails.append(f"series: {want} != {got}")
        return fails

    # ---------------------------------------------------------------- arithmetic
    m = re.match(r"(-?\d+) ([-+*]) (-?\d+) = (-?\d+)", doc.strip())
    if m:
        a, op, b, got = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        want = a + b if op == "+" else a - b if op == "-" else a * b
        if want != got:
            fails.append(f"arith {want} != {got}")
        return fails
    m = re.match(r"(-?\d+) / (-?\d+) = (-?\d+)(?: remainder (-?\d+))?", doc.strip())
    if m:
        a, b, q = int(m.group(1)), int(m.group(2)), int(m.group(3))
        r = int(m.group(4)) if m.group(4) else 0
        if q * b + r != a or not (0 <= r < b):
            fails.append(f"division {q}*{b}+{r} != {a}")
        return fails
    m = re.match(r"(-?\d+) mod (-?\d+) = (-?\d+)", doc.strip())
    if m:
        if int(m.group(1)) % int(m.group(2)) != int(m.group(3)):
            fails.append("modulo")
        return fails

    return ["unrecognised document: " + lines[0][:60]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    gen = SynthMathGenerator()
    rng = random.Random(args.seed)
    n_fail = shown = 0
    for _ in range(args.docs):
        doc = gen.doc(rng)
        try:
            fails = check_doc(doc)
        except Exception as e:
            fails = [f"parse: {type(e).__name__}: {e}"]
        if fails:
            n_fail += 1
            if shown < 6:
                print("FAIL:", fails)
                print(doc.rstrip())
                print("-" * 60)
                shown += 1
    pct = 100.0 * n_fail / max(args.docs, 1)
    print(f"{args.docs} documents, {n_fail} failed ({pct:.2f}%)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())