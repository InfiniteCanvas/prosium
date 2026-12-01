#!/usr/bin/env python3
"""Generate synthetic mathematics for a curriculum stage.

The user's proposal: train on synthetic maths first, until the model can predict, then open
up to the mixed corpus. The recurrence probe gives a reason to expect this to matter — the
same blocks with 4 loop passes fitted recurrence chains far better than with 1 (0.346 nats
against 1.214), so there is a regime where depth is converted into learning. A curriculum
puts the model in that regime first, before the much larger and more diffuse language mix.

What is generated, and why each kind:

  chain        f applied k times, written out step by step:
                 7 -> 7*3+1 = 22 -> 22*3+1 = 67 -> ...
               The next step depends on the previous result, so predicting it requires
               carrying a running value. This is the shape the loop can help with.
  series       n, f(n), f(f(n)), ... with the rule stated, continued one term further.
  arith        two- and three-digit addition / subtraction / multiplication with the worked
               answer, as a grounding signal for digit-level arithmetic.
  verify       a chain with one step possibly corrupted, and a yes/no verdict. This forces the
               model to actually evaluate rather than pattern-match the continuation.

Everything is exact: the answers are computed, never sampled. Values are kept in 0..999 so
answers are at most three digits and the byte vocabulary stays small.

    uv run python tools/collect/gen_synth_math.py --gb 2 --out data/processed/synth_math.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RULES = [
    ("x+7", lambda x: x + 7),
    ("x+13", lambda x: x + 13),
    ("x+37", lambda x: x + 37),
    ("x-11", lambda x: x - 11),
    ("x*2", lambda x: x * 2),
    ("x*3", lambda x: x * 3),
    ("x*2+1", lambda x: x * 2 + 1),
    ("x*3-2", lambda x: x * 3 - 2),
    ("x*2+3", lambda x: x * 2 + 3),
    ("x*4+1", lambda x: x * 4 + 1),
]


def run(f, x: int, k: int, mod: int) -> int:
    for _ in range(k):
        x = f(x) % mod
    return x


def gen_chain(rng: random.Random, mod: int) -> str:
    name, f = RULES[rng.randrange(len(RULES))]
    k = rng.randint(2, 10)
    x = rng.randrange(mod)
    parts = [str(x)]
    for _ in range(k):
        x = f(x) % mod
        parts.append(str(x))
    head = rng.choice([
        f"rule: {name}\nsteps: ",
        f"apply {name} {k} times starting from {parts[0]}\n",
        f"chain with rule {name}\n",
    ])
    body = " -> ".join(parts)
    return head + body + "\n"


def gen_series(rng: random.Random, mod: int) -> str:
    name, f = RULES[rng.randrange(len(RULES))]
    n = rng.randint(3, 6)
    x = rng.randrange(mod)
    terms = [x]
    for _ in range(n):
        x = f(x) % mod
        terms.append(x)
    nxt = f(terms[-1]) % mod
    return (f"series with rule {name}\n" +
            ", ".join(str(t) for t in terms) + f"\nnext term: {nxt}\n")


def gen_arith(rng: random.Random) -> str:
    op = rng.choice(["+", "-", "*"])
    if op == "*":
        a, b = rng.randint(2, 99), rng.randint(2, 19)
    elif op == "-":
        a = rng.randint(100, 999)
        b = rng.randint(1, a)
    else:
        a, b = rng.randint(1, 999), rng.randint(1, 999)
    val = {"+": a + b, "-": a - b, "*": a * b}[op]
    return rng.choice([
        f"{a} {op} {b} = {val}\n",
        f"compute {a} {op} {b}\nanswer: {val}\n",
        f"{a} {op} {b}\n= {val}\n",
    ])


def gen_verify(rng: random.Random, mod: int) -> str:
    name, f = RULES[rng.randrange(len(RULES))]
    k = rng.randint(2, 8)
    x = rng.randrange(mod)
    parts = [x]
    for _ in range(k):
        x = f(x) % mod
        parts.append(x)
    shown = list(parts)
    ok = rng.random() < 0.5
    if not ok:
        i = rng.randrange(1, len(shown))
        shown[i] = (shown[i] + rng.choice([-3, -2, -1, 1, 2, 3, 7])) % mod
    verdict = "yes" if shown == parts else "no"
    return (f"rule: {name}\ncheck: " + " -> ".join(str(s) for s in shown) +
            f"\ncorrect: {verdict}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=2.0)
    ap.add_argument("--out", default=str(ROOT / "data/processed/synth_math.jsonl"))
    ap.add_argument("--mod", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    target = int(args.gb * 1e9)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gens = [(gen_chain, 0.40), (gen_series, 0.25), (gen_arith, 0.20), (gen_verify, 0.15)]
    total = 0
    n = 0
    with out.open("w", encoding="utf-8") as f:
        while total < target:
            r = rng.random()
            acc = 0.0
            for fn, w in gens:
                acc += w
                if r <= acc:
                    break
            doc = fn(rng, args.mod) if fn is not gen_arith else fn(rng)
            line = json.dumps({"id": f"s-{n:09d}", "text": doc, "source": "synth"})
            f.write(line + "\n")
            total += len(doc) + 1
            n += 1
            if n % 200000 == 0:
                print(f"  {total/1e9:.2f} GB, {n} docs", flush=True)
    print(f"wrote {out} {total/1e9:.2f} GB, {n} docs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())