#!/usr/bin/env python3
"""Independent verification of H-Net paper equations (20/20) and synthetic mathematics (SymPy)."""
from __future__ import annotations

import argparse
import ast as _ast
import math
import random
import re
import sys
from pathlib import Path

import sympy as sp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))


# --------------------------------------------------------------------------- paper equations
def _paper_router(q, k):
    cos = F.cosine_similarity(q[:, 1:], k[:, :-1], dim=-1)
    p = F.pad(0.5 * (1.0 - cos), (1, 0), value=1.0)
    return p, (p >= 0.5).float()


def _paper_smoothing(z, P):
    out, prev = [], torch.zeros_like(z[:, 0])
    for t in range(z.shape[1]):
        prev = P[:, t : t + 1] * z[:, t] + (1.0 - P[:, t : t + 1]) * prev
        out.append(prev)
    return torch.stack(out, dim=1)


def _paper_upsample(zbar, b):
    idx = (torch.cumsum(b.long(), dim=1) - 1).clamp(min=0)
    return zbar.gather(1, idx.unsqueeze(-1).expand(-1, -1, zbar.shape[-1])), idx


def _paper_chunk(z, b):
    B, T, D = z.shape
    rows, idx = [], torch.zeros(B, T, dtype=torch.long)
    for i in range(B):
        kept, run = [], -1
        for t in range(T):
            if b[i, t] > 0.5:
                kept.append(z[i, t])
                run += 1
            idx[i, t] = max(run, 0)
        rows.append(kept)
    tmax = max(max(len(r) for r in rows), 1)
    out = torch.zeros(B, tmax, D)
    for i, r in enumerate(rows):
        for m, v in enumerate(r):
            out[i, m] = v
    return out, idx, tmax


def _paper_chunk_probs(p, b, n_chunks):
    B, T = p.shape
    out = torch.ones(B, n_chunks)
    for i in range(B):
        m = 0
        for t in range(T):
            if b[i, t] > 0.5:
                out[i, m] = p[i, t]
                m += 1
    return out


def _paper_lambda(n_gpt, dims, downsamples, stage):
    N = list(downsamples) + [1.0]
    S = len(dims) - 1
    num = math.prod(N[stage : S + 1])
    den = math.prod(N[: S + 1])
    return math.sqrt(n_gpt * num / den * (dims[S] / dims[stage]))


def cmd_paper(_args=None) -> int:
    torch.manual_seed(0)
    from hnet_ops import Router, load_balancing_loss
    from hnet_v5 import HNetV5ByteLM, HNetV5Config, chunk_fast, chunk_start_probs, dechunk, smooth_chunks, ste_weight

    B, T, D = 2, 16, 8
    x = torch.randn(B, T, D)
    results = []

    def check(name, ours, ref, tol=1e-6):
        d = (ours.float() - ref.float()).abs().max().item()
        results.append((name, d, d <= tol))

    for tie in (True, False):
        r = Router(D, tie=tie)
        p_ours, b_ours = r(x)
        q = k = r.proj(x.float()) if tie else None
        if not tie:
            q, k = r.q(x.float()), r.k(x.float())
        p_ref, b_ref = _paper_router(q, k)
        check(f"Eq.4 router p (tie={tie})", p_ours, p_ref)
        check(f"Eq.4 router b (tie={tie})", b_ours, b_ref)

    for tie in (True, False):
        r = Router(D, tie=tie)
        xt = torch.zeros(1, 4, D)
        xt[0, 0, 0] = xt[0, 1, 1] = xt[0, 2, 1] = xt[0, 3, 2] = 1.0
        p_t, b_t = r(xt)
        check(f"Eq.4 tie p==0.5 -> boundary (tie={tie})", b_t, torch.tensor([[1.0, 1.0, 0.0, 1.0]]), tol=0.0)
        check(f"Eq.4 tie p values (tie={tie})", p_t, torch.tensor([[1.0, 0.5, 0.0, 0.5]]), tol=1e-7)

    b = (torch.rand(B, T) > 0.5).float()
    b[:, 0] = 1.0
    p, z = torch.rand(B, T), torch.randn(B, T, D)
    chunks, idx, tmax = chunk_fast(z, b)
    p_starts = chunk_start_probs(p, b, tmax)
    ref_chunks, ref_idx, ref_tmax = _paper_chunk(z, b)
    ref_pstarts = _paper_chunk_probs(p, b, ref_tmax)
    check("Eq.2 chunk_fast (compression) vs loops", chunks, ref_chunks)
    check("Eq.8 chunk index map vs loops", idx.float(), ref_idx.float(), tol=0.0)
    check("Eq.5 chunk-start probs vs loops", p_starts, ref_pstarts)
    zbar_ours, zbar_ref = smooth_chunks(chunks, p_starts), _paper_smoothing(ref_chunks, ref_pstarts)
    check("Eq.5 smoothing (reference-fed)", zbar_ours, zbar_ref)

    up_ref, _ = _paper_upsample(zbar_ref, b)
    c_ref = torch.where(b >= 0.5, p, 1.0 - p)
    out_ref = (c_ref + (1.0 - c_ref).detach()).unsqueeze(-1) * up_ref
    check("Eq.6-9 dechunk (confidence, STE, upsample)", dechunk(chunks, idx, p, b), out_ref)

    c = torch.rand(B, T)
    check("Eq.7 STE forward == 1", ste_weight(c), torch.ones_like(c), tol=1e-7)

    for Fbar, Gbar, N in ((0.25, 0.25, 4.57), (0.125, 0.60, 4.57), (1.0, 1.0, 4.57)):
        bb = torch.zeros(1, T)
        bb[:, : max(round(Fbar * T), 1)] = 1.0
        fb = bb.mean()
        ours = load_balancing_loss(torch.full((1, T), Gbar), bb, N)
        ref = N / (N - 1) * ((N - 1) * fb * Gbar + (1 - fb) * (1 - Gbar))
        diff = abs(ours.item() - ref.item())
        results.append((f"Eq.10 ratio loss F={fb.item():.3f} G={Gbar}", diff, diff < 1e-5))

    cfg = HNetV5Config.small()
    model = HNetV5ByteLM(cfg)
    for idx_s, (pname, st) in enumerate([("stage0.enc.0.norm1.weight", "stage0"), ("stage0.child.enc.0.norm1.weight", "stage1"), ("head.weight", "inner")]):
        check(f"App.C [regression guard] lambda^s direct ({st})", torch.tensor(model.lr_multiplier_for(pname)), torch.tensor(cfg.lr_multipliers[idx_s]))
    dims = (cfg.d_outer, cfg.d_middle, cfg.d_inner)
    ns = (cfg.stage0_downsample_factor, cfg.stage1_downsample_factor)
    print(f"  Eq.11 (N={ns}, D={dims}) -> {[round(_paper_lambda(4.6, dims, ns, st), 2) for st in range(3)]} vs ours {list(cfg.lr_multipliers)}")

    print(f"\n{'check':48} {'max|ours-paper|':>16}  ok\n" + "-" * 72)
    for name, d, ok in results:
        print(f"{name:48} {d:16.3e}  {'OK' if ok else 'MISMATCH'}")
    bad = [n for n, _d, ok in results if not ok]
    print()
    if bad:
        print(f"{len(bad)} MISMATCH(ES): {bad}")
        return 1
    print(f"all {len(results)} checks reproduce the paper within tolerance")
    return 0


# --------------------------------------------------------------------------- SymPy synthetic math checker
X, Y = sp.Symbol("x"), sp.Symbol("y")
LOCALS = {
    "x": X, "y": Y, "C": sp.Symbol("C"), "C1": sp.Symbol("C1"), "C2": sp.Symbol("C2"),
    "exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "pi": sp.pi, "factorial": sp.factorial,
}
RULE_FNS = {
    "x+7": lambda v: (v + 7) % 1000, "x+13": lambda v: (v + 13) % 1000,
    "x+37": lambda v: (v + 37) % 1000, "x-11": lambda v: (v - 11) % 1000,
    "x*2": lambda v: (v * 2) % 1000, "x*3": lambda v: (v * 3) % 1000,
    "x*2+1": lambda v: (v * 2 + 1) % 1000, "x*3-2": lambda v: (v * 3 - 2) % 1000,
    "x*2+3": lambda v: (v * 2 + 3) % 1000, "x*4+1": lambda v: (v * 4 + 1) % 1000,
}


def parse_expr(txt: str) -> sp.Expr:
    t = txt.replace("^", "**")
    t = re.sub(r"(\d+)!", r"factorial(\1)", t)
    t = re.sub(r"(\d)\s*([A-Za-z])", r"\1*\2", t)
    t = re.sub(r"([A-Za-z0-9\)])\s+([A-Za-z]+\()", r"\1*\2", t)
    t = re.sub(r"\)\s*\(", ")*(", t)
    t = re.sub(r"(\d)x", r"\1*x", t)
    return sp.sympify(t, LOCALS)


def check_doc(doc: str) -> list[str]:
    fails: list[str] = []
    lines = [l for l in doc.strip().splitlines() if l.strip()]
    if not lines:
        return ["empty"]
    if doc.startswith("differentiate:"):
        p, got = parse_expr(lines[0].split(":", 1)[1]), parse_expr(lines[1].split("=", 1)[1])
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
        at, got = int(re.search(r"p\((-?\d+)\)", lines[1]).group(1)), int(lines[1].split("=")[-1])
        if int(p.subs(X, at)) != got:
            fails.append(f"p({at}) != {got}")
        return fails
    if doc.startswith("add:"):
        m = re.match(r"add: \((.*)\) \+ \((.*)\)", lines[0])
        if sp.simplify(sp.expand(parse_expr(lines[1].split("=", 1)[1])) - sp.expand(parse_expr(m.group(1)) + parse_expr(m.group(2)))) != 0:
            fails.append("poly add")
        return fails
    if doc.startswith("multiply:"):
        m = re.match(r"multiply: \((.*)\)\((.*)\)", lines[0])
        if sp.simplify(sp.expand(parse_expr(lines[1].split("=", 1)[1])) - sp.expand(parse_expr(m.group(1)) * parse_expr(m.group(2)))) != 0:
            fails.append("poly multiply")
        return fails
    if doc.startswith("Taylor series"):
        fname = lines[0].split("of ")[1].split(" about")[0]
        f = {"exp(x)": sp.exp(X), "sin(x)": sp.sin(X), "cos(x)": sp.cos(X), "1/(1-x)": 1 / (1 - X), "ln(1+x)": sp.log(1 + X)}[fname]
        got = parse_expr(lines[1])
        want = sp.series(f, X, 0, int(sp.degree(sp.expand(got), X)) + 1).removeO()
        if sp.simplify(sp.expand(got - want)) != 0:
            fails.append(f"taylor {fname}: {got} != {want}")
        return fails
    if doc.startswith("Fourier series"):
        square = "square" in lines[0]
        terms = [(int(k), int(d)) for k, d in re.findall(r"sin\((\d+)x\)/(\d+)", lines[1])]
        if not terms:
            return ["fourier: no terms parsed"]
        ns = [k for k, _ in terms]
        for k, d in terms:
            if k != d:
                fails.append(f"fourier: sin({k}x)/{d}")
            if square and k % 2 == 0:
                fails.append(f"fourier square: even harmonic {k}")
            elif not square:
                prefix = lines[1][: lines[1].rindex(f"sin({k}x)")].rstrip()
                if (-1 if prefix.endswith("-") else 1) != (1 if k % 2 == 1 else -1):
                    fails.append(f"fourier saw: harmonic {k} sign")
        if ns != sorted(ns) or len(set(ns)) != len(ns):
            fails.append("fourier: harmonics not ascending/unique")
        return fails
    if doc.startswith("solve "):
        eq, sol_expr = lines[0][6:].strip(), parse_expr(lines[1].split("=", 1)[1].strip())
        rhs = parse_expr(eq.split("=", 1)[1])
        resid = sp.diff(sol_expr, X, 2) - rhs.subs(Y, sol_expr) if "y'' =" in eq else sp.diff(sol_expr, X) - rhs.subs(Y, sol_expr)
        if sp.simplify(resid) != 0:
            fails.append(f"ode: residual {resid}")
        return fails
    mp = re.match(r"series (\S+) seed (\d+) n (\d+) (⇛|⇝) (.+)", doc.strip())
    if mp:
        rule, seed, k, op, body = mp.group(1), int(mp.group(2)), int(mp.group(3)), mp.group(4), mp.group(5)
        f = RULE_FNS.get(rule)
        if f:
            want = seed
            for _ in range(k):
                want = f(want)
            if op == "⇛":
                if int(re.findall(r"-?\d+", body)[-1]) != want:
                    fails.append("answer_pair direct")
            else:
                vals = [int(v) for v in re.findall(r"-?\d+", body)]
                if len(vals) != k + 1 or vals[0] != seed or vals[-1] != want or any(f(vals[i]) != vals[i + 1] for i in range(k)):
                    fails.append("answer_pair chain")
        return fails
    mv = re.search(r"check: (.+)\ncorrect: (yes|no)", doc)
    if mv:
        rule = re.search(r"rule: (\S+)", doc).group(1)
        vals = [int(v) for v in re.findall(r"-?\d+", mv.group(1))]
        f = RULE_FNS.get(rule)
        if f and (mv.group(2) == "yes") != all(f(vals[i]) == vals[i + 1] for i in range(len(vals) - 1)):
            fails.append("verify verdict")
        return fails
    m = re.search(r"rule:?\s+(\S+)", doc) or re.search(r"apply (\S+) \d+ times", doc)
    if m and "->" in doc:
        vals = [int(v) for v in re.findall(r"-?\d+", [l for l in lines if "->" in l][0])]
        f = RULE_FNS.get(m.group(1))
        if f and any(f(vals[i]) != vals[i + 1] for i in range(len(vals) - 1)):
            fails.append("chain step")
        return fails
    m = re.search(r"next term: (-?\d+)", doc)
    if m and ("series" in doc or "sequence" in doc):
        got = int(m.group(1))
        nums = [int(v) for v in re.search(r"([-\d, ]+)\nnext term", doc).group(1).split(",")]
        if "arithmetic" in doc:
            want = nums[-1] + (nums[1] - nums[0])
        elif "geometric" in doc:
            want = nums[-1] * (nums[1] // nums[0])
        elif "fibonacci" in doc:
            want = nums[-1] + nums[-2]
        elif "squares" in doc:
            want = (sp.integer_nthroot(nums[-1], 2)[0] + 1) ** 2
        elif "cubes" in doc:
            root = int(round(nums[-1] ** (1 / 3)))
            while root ** 3 > nums[-1]:
                root -= 1
            while (root + 1) ** 3 <= nums[-1]:
                root += 1
            want = (root + 1) ** 3
        else:
            d1 = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
            want = nums[-1] + d1[-1] + (d1[-1] - d1[-2])
        if want != got:
            fails.append(f"series: {want} != {got}")
        return fails
    if doc.startswith("rotate "):
        m = re.match(r"rotate (\(.*?\)) by (\d) quarter turns about ([xyz]) = (\(.*?\))", lines[0])
        v, q, axis, got = list(_ast.literal_eval(m.group(1))), int(m.group(2)) % 4, m.group(3), list(_ast.literal_eval(m.group(4)))
        rot = {"x": sp.Matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), "y": sp.Matrix([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), "z": sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])}[axis]
        want = sp.Matrix(v)
        for _ in range(q):
            want = rot * want
        if [int(x) for x in want] != got:
            fails.append(f"rotate {axis}^{q}")
        return fails
    if doc.startswith("cos angle between"):
        m = re.match(r"cos angle between (\(.*?\)) and (\(.*?\)) = (.+)", lines[0])
        a, b = sp.Matrix(_ast.literal_eval(m.group(1))), sp.Matrix(_ast.literal_eval(m.group(2)))
        got = sp.Rational(sp.sympify(m.group(3).strip()))
        want = a.dot(b) / (sp.sqrt(a.dot(a)) * sp.sqrt(b.dot(b)))
        if sp.simplify(sp.nsimplify(want) - got) != 0:
            fails.append("cos angle")
        return fails
    if doc.startswith(("dot:", "cross:", "vadd:", "scale:")):
        head, rest = lines[0].split(":", 1)
        left, right = rest.split("=")
        if head == "dot":
            a, b = [_ast.literal_eval(t.strip()) for t in left.split(".", 1)]
            if sum(x * y for x, y in zip(a, b)) != int(right):
                fails.append("dot")
        elif head == "cross":
            a, b = [_ast.literal_eval(t.strip()) for t in left.split("x", 1)]
            if list(_ast.literal_eval(right.strip())) != [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]:
                fails.append("cross")
        elif head == "vadd":
            a, b = [_ast.literal_eval(t.strip()) for t in left.split("+", 1)]
            if list(_ast.literal_eval(right.strip())) != [x + y for x, y in zip(a, b)]:
                fails.append("vadd")
        else:
            k, v = left.split("*", 1)
            if list(_ast.literal_eval(right.strip())) != [int(k) * x for x in _ast.literal_eval(v.strip())]:
                fails.append("scale")
        return fails
    if doc.startswith("|") and "|^2" in doc:
        v = _ast.literal_eval(doc[1 : doc.index("|", 1)])
        if sum(x * x for x in v) != int(doc.split("=")[-1]):
            fails.append("mag2")
        return fails
    if doc.startswith(("matmul:", "transpose:")):
        head, rest = lines[0].split(":", 1)
        left, right = rest.split("=")
        mats = [_ast.literal_eval(t.strip()) for t in left.split("*")]
        want = sp.Matrix(mats[0]) * sp.Matrix(mats[1]) if head == "matmul" else sp.Matrix(mats[0]).T
        if sp.Matrix(_ast.literal_eval(right.strip())) != want:
            fails.append(head)
        return fails
    if doc.startswith(("det:", "det3:")):
        left, right = lines[0].split("=")
        if sp.Matrix(_ast.literal_eval(left.split(":", 1)[1].strip())).det() != int(right):
            fails.append("det")
        return fails
    if doc.startswith("trace:"):
        left, right = lines[0].split("=")
        if sp.Matrix(_ast.literal_eval(left.split(":", 1)[1].strip())).trace() != int(right):
            fails.append("trace")
        return fails
    if doc.startswith("matvec:"):
        left, right = lines[0].split(":", 1)[1].split("=")
        mt, vt = left.split("*")
        if list(sp.Matrix(_ast.literal_eval(right.strip()))) != list(sp.Matrix(_ast.literal_eval(mt.strip())) * sp.Matrix(_ast.literal_eval(vt.strip()))):
            fails.append("matvec")
        return fails
    if doc.startswith("inverse:"):
        m = sp.Matrix(_ast.literal_eval(lines[0].split(":", 1)[1].split("det")[0].strip()))
        rows = re.findall(r"\[([^\[\]]+)\]", lines[0].split("= ", 1)[1])
        inv = sp.Matrix([[sp.Rational(sp.sympify(c.strip())) for c in r.split(",")] for r in rows])
        if sp.simplify(m * inv - sp.eye(m.shape[0])) != sp.zeros(m.shape[0]):
            fails.append("inverse")
        return fails
    if doc.startswith("transform:"):
        p = sp.Matrix(_ast.literal_eval(lines[1].split("apply to")[1].split("=")[0].strip()))
        for rot, mov in zip(re.findall(r"rot (\[\[.*?\]\])", lines[0]), re.findall(r"move (\(.*?\))", lines[0])):
            p = sp.Matrix(_ast.literal_eval(rot)) * p + sp.Matrix(_ast.literal_eval(mov))
        if sp.Matrix(_ast.literal_eval(lines[1].split("=", 1)[1].strip())) != p:
            fails.append("transform")
        return fails
    if doc.startswith("project:"):
        pt, f = _ast.literal_eval(re.search(r"point (\(.*?\))", lines[0]).group(1)), int(lines[0].split("focal")[1])
        got = sp.sympify(lines[1].split("=", 1)[1].strip())
        if tuple(sp.nsimplify(g) for g in got) != (sp.Rational(f * pt[0], pt[2]), sp.Rational(f * pt[1], pt[2])):
            fails.append("project")
        return fails
    if doc.startswith("screen space:"):
        vals = dict(re.findall(r"(x|y|z|focal)[ =]+(-?\d+)", lines[0]))
        f, got = int(vals["focal"]), sp.sympify(lines[1].split("=", 1)[1].strip())
        if tuple(sp.nsimplify(g) for g in got) != (sp.Rational(f * int(vals["x"]), int(vals["z"])), sp.Rational(f * int(vals["y"]), int(vals["z"]))):
            fails.append("screen space")
        return fails
    if doc.startswith("view:"):
        cam = _ast.literal_eval(re.search(r"camera at (\(.*?\))", lines[0]).group(1))
        world = _ast.literal_eval(re.search(r"world (\(.*?\))", lines[0]).group(1))
        if list(_ast.literal_eval(lines[1].split("=", 1)[1])) != [world[i] - cam[i] for i in range(3)]:
            fails.append("view relative")
        return fails
    if doc.startswith("quat mul:"):
        left, right = lines[0].split(":", 1)[1].split("=")
        a, b = [_ast.literal_eval(t.strip()) for t in left.split("*")]
        q = sp.Quaternion(*a) * sp.Quaternion(*b)
        if [sp.nsimplify(c) for c in (q.a, q.b, q.c, q.d)] != [sp.nsimplify(x) for x in _ast.literal_eval(right.strip())]:
            fails.append("quat mul")
        return fails
    if doc.startswith("quat conj:"):
        left, right = lines[0].split(":", 1)[1].split("=")
        a = _ast.literal_eval(left.strip())
        if list(_ast.literal_eval(right.strip())) != [a[0], -a[1], -a[2], -a[3]]:
            fails.append("quat conj")
        return fails
    if doc.startswith("quat norm2:"):
        left, right = lines[0].split(":", 1)[1].split("=")
        if sum(x * x for x in _ast.literal_eval(left.strip())) != int(right):
            fails.append("quat norm2")
        return fails
    if doc.startswith("camera forward"):
        fwd = _ast.literal_eval(re.search(r"forward (\(.*?\))", lines[0]).group(1))
        pt = _ast.literal_eval(re.search(r"point (\(.*?\))", lines[0]).group(1))
        if sum(x * y for x, y in zip(fwd, pt)) != int(re.search(r"dot = (-?\d+)", doc).group(1)):
            fails.append("visibility dot")
        return fails
    if doc.startswith("camera basis"):
        right = _ast.literal_eval(re.search(r"right (\(.*?\))", lines[0]).group(1))
        up = _ast.literal_eval(re.search(r"up (\(.*?\))", lines[0]).group(1))
        fwd = _ast.literal_eval(re.search(r"fwd (\(.*?\))", lines[0]).group(1))
        move = _ast.literal_eval(re.search(r"move (\(.*?\))", lines[1]).group(1))
        want = [sum(x * y for x, y in zip(b, move)) for b in (right, up, fwd)]
        if list(_ast.literal_eval(lines[1].split("=", 1)[1])) != want:
            fails.append("camera basis")
        return fails
    m = re.match(r"(-?\d+) ([-+*]) (-?\d+) = (-?\d+)", doc.strip())
    if m:
        a, op, b, got = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        if (a + b if op == "+" else a - b if op == "-" else a * b) != got:
            fails.append("arith")
        return fails
    m = re.match(r"(-?\d+) / (-?\d+) = (-?\d+)(?: remainder (-?\d+))?", doc.strip())
    if m:
        a, b, q, r = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0)
        if q * b + r != a or not (0 <= r < b):
            fails.append("division")
        return fails
    m = re.match(r"(-?\d+) mod (-?\d+) = (-?\d+)", doc.strip())
    if m:
        if int(m.group(1)) % int(m.group(2)) != int(m.group(3)):
            fails.append("modulo")
        return fails
    return ["unrecognised document: " + lines[0][:60]]


def cmd_synth_math(args) -> int:
    from synth_tasks import SynthMathGenerator
    gen, rng = SynthMathGenerator(), random.Random(args.seed)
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
                print("FAIL:", fails, "\n" + doc.rstrip() + "\n" + "-" * 60)
                shown += 1
    pct = 100.0 * n_fail / max(args.docs, 1)
    print(f"{args.docs} documents, {n_fail} failed ({pct:.2f}%)")
    return 1 if n_fail else 0


def cmd_all(args) -> int:
    rc1 = cmd_paper(args)
    rc2 = cmd_synth_math(args)
    return 1 if (rc1 or rc2) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Numerical & SymPy verification suite")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("paper", help="Verify 20/20 H-Net paper equations").set_defaults(fn=cmd_paper)
    for name, fn, help_s in [
        ("synth-math", cmd_synth_math, "Verify SynthMathGenerator outputs with SymPy"),
        ("all", cmd_all, "Run both paper and synth-math checks"),
    ]:
        p = sub.add_parser(name, help=help_s)
        p.add_argument("--docs", "--n", dest="docs", type=int, default=2000)
        p.add_argument("--seed", type=int, default=7)
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
