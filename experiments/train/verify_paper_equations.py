#!/usr/bin/env python3
"""Check our dynamic-chunking implementation against the paper, equation by equation.

The reference is Hwang, Wang & Gu, *Dynamic Chunking for End-to-End Hierarchical Sequence
Modeling* (arXiv:2507.07955v2). The equations are re-implemented here **from the paper text**,
independently of our model code, and then compared numerically against ours.

Why this file exists: the project's transcription of these equations was checked against the
*repository* by eye, and three deviations survived that check (a compounded learning-rate
multiplier, a swapped q/k time index in the untied router, and a documented aux-loss weight the
paper does publish). An external reviewer found them by reading the paper. A runnable diff is
cheaper than an argument.

Every check prints max|ours - paper|. Anything above the tolerance is a transcription error.

Review 4 (T8) tightened three weaknesses of the first version:
  * Eq. 5 compared `smooth_chunks` against a second copy of the same loop, with BOTH fed by our
    own `chunk_fast` / `chunk_start_probs`. The chunking and the chunk-start probabilities now
    have independent pure-Python references (`paper_chunk`, `paper_chunk_probs`), checked on
    their own AND used to feed the smoothing reference.
  * "13/13 exact" could not see the Eq. 4 tie, because random inputs never hit p == 0.5. A
    constructed case (orthogonal q_t, k_{t-1}, so cos == 0 and p == 0.5 exactly) now asserts
    b == 1, i.e. the paper's `>=`.
  * `paper_lambda` (Eq. 11) was dead code with 4.57 hard-coded for every stage. It now takes
    the per-stage downsample factors and its values are PRINTED beside ours. Eq. 11 is the
    paper's heuristic, not a requirement, so it is informational. The Appendix C rows only
    guard against re-compounding the multiplier; they are not a check against the paper.

Usage:
    uv run python experiments/train/verify_paper_equations.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))


# ---------------------------------------------------------------- the paper, from scratch
def paper_router(q, k):
    """Eq. (4). p_t = 1/2 (1 - cos(q_t, k_{t-1})) in [0,1]; p_1 = 1; b_t = 1[p_t >= 0.5]."""
    T = q.shape[1]
    cos = F.cosine_similarity(q[:, 1:], k[:, :-1], dim=-1)      # cos(q_t, k_{t-1})
    p = 0.5 * (1.0 - cos)
    p = F.pad(p, (1, 0), value=1.0)                             # p_1 = 1
    return p, (p >= 0.5).float()


def paper_smoothing(z, P):
    """Eq. (5). zbar_t = P_t z_t + (1 - P_t) zbar_{t-1}, over the compressed sequence."""
    out, prev = [], torch.zeros_like(z[:, 0])
    for t in range(z.shape[1]):
        prev = P[:, t:t + 1] * z[:, t] + (1.0 - P[:, t:t + 1]) * prev
        out.append(prev)
    return torch.stack(out, dim=1)


def paper_confidence(p, b):
    """Eq. (6). c_t = p_t if b_t else 1 - p_t."""
    return torch.where(b >= 0.5, p, 1.0 - p)


def paper_ste(c):
    """Eq. (7). STE(c) = c + stop_gradient(1 - c)  =>  forward exactly 1, backward identity."""
    return c + (1.0 - c).detach()


def paper_upsample(zbar, b):
    """Eqs. (8)-(9). z_tilde_t = zbar_{sum_{k<=t} b_k}; out_t = STE(c_t) * z_tilde_t."""
    T = b.shape[1]
    idx = (torch.cumsum(b.long(), dim=1) - 1).clamp(min=0)      # 0-based form of the 1-based sum
    return zbar.gather(1, idx.unsqueeze(-1).expand(-1, -1, zbar.shape[-1])), idx


def paper_ratio_loss(Fbar, Gbar, N):
    """Eq. (10). L = N/(N-1) * ((N-1) FG + (1-F)(1-G))."""
    return N / (N - 1) * ((N - 1) * Fbar * Gbar + (1 - Fbar) * (1 - Gbar))


def paper_chunk(z, b):
    """Eq. (2) compression, written as explicit loops: keep z_t where b_t = 1, in order,
    zero-pad to the longest row. Also returns the 0-based chunk index of every position
    (`sum_{k<=t} b_k - 1`, clamped at 0 for a row that has not started a chunk yet)."""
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


def paper_chunk_probs(p, b, n_chunks):
    """P_m = the boundary probability of the m-th kept position (Eq. 5's P), padded with 1."""
    B, T = p.shape
    out = torch.ones(B, n_chunks)
    for i in range(B):
        m = 0
        for t in range(T):
            if b[i, t] > 0.5:
                out[i, m] = p[i, t]
                m += 1
    return out


def paper_lambda(n_gpt, dims, downsamples, stage):
    """Eq. (11): lambda^s = sqrt(N^GPT * prod_{i>=s} N^i / prod_{i>=0} N^i * D^S / D^s), with
    N^S = 1 for the innermost stage. `downsamples` are N^0 .. N^{S-1}."""
    import math
    N = list(downsamples) + [1.0]
    S = len(dims) - 1
    num = 1.0
    for i in range(stage, S + 1):
        num *= N[i]
    den = 1.0
    for i in range(0, S + 1):
        den *= N[i]
    return math.sqrt(n_gpt * num / den * (dims[S] / dims[stage]))


def main() -> int:
    torch.manual_seed(0)
    from hnet import Router, load_balancing_loss
    from hnet_v5 import (chunk_fast, chunk_start_probs, dechunk, smooth_chunks,
                         ste_weight)

    B, T, D = 2, 16, 8
    x = torch.randn(B, T, D)
    results = []

    def check(name, ours, ref, tol=1e-6):
        d = (ours.float() - ref.float()).abs().max().item()
        results.append((name, d, d <= tol))

    # --- Eq. (4), tied and untied routers
    for tie in (True, False):
        r = Router(D, tie=tie)
        p_ours, b_ours = r(x)
        if tie:
            z = r.proj(x.float()); q = k = z
        else:
            q, k = r.q(x.float()), r.k(x.float())
        p_ref, b_ref = paper_router(q, k)
        check(f"Eq.4 router p (tie={tie})", p_ours, p_ref)
        check(f"Eq.4 router b (tie={tie})", b_ours, b_ref)

    # --- Eq. (4) tie-break: p == 0.5 exactly must be a boundary (the paper's >=). Random inputs
    # never hit it, which is how `p > 0.5` survived a "13/13 exact" report.
    for tie in (True, False):
        r = Router(D, tie=tie)                        # identity projections
        xt = torch.zeros(1, 4, D)
        xt[0, 0, 0] = 1.0                             # e0
        xt[0, 1, 1] = 1.0                             # e1: orthogonal to e0 -> cos == 0
        xt[0, 2, 1] = 1.0                             # e1 again: cos == 1 -> p == 0 (no boundary)
        xt[0, 3, 2] = 1.0                             # e2: orthogonal -> p == 0.5 again
        p_t, b_t = r(xt)
        want = torch.tensor([[1.0, 1.0, 0.0, 1.0]])   # p_1 = 1; ties at t=1 and t=3 are boundaries
        check(f"Eq.4 tie p==0.5 -> boundary (tie={tie})", b_t, want, tol=0.0)
        check(f"Eq.4 tie p values (tie={tie})", p_t, torch.tensor([[1.0, 0.5, 0.0, 0.5]]), tol=1e-7)

    # --- Eqs. (5)-(9), the dechunk path
    b = (torch.rand(B, T) > 0.5).float()
    b[:, 0] = 1.0                                     # p_1 = 1 forces a boundary at 0
    p = torch.rand(B, T)
    z = torch.randn(B, T, D)

    _chunks, idx, tmax = chunk_fast(z, b)
    p_starts = chunk_start_probs(p, b, tmax)
    # independent references for the compression and the chunk-start probabilities, checked
    # on their own and then used to feed the smoothing reference (review 4)
    ref_chunks, ref_idx, ref_tmax = paper_chunk(z, b)
    ref_pstarts = paper_chunk_probs(p, b, ref_tmax)
    check("Eq.2 chunk_fast (compression) vs loops", _chunks, ref_chunks)
    check("Eq.8 chunk index map vs loops", idx.float(), ref_idx.float(), tol=0.0)
    check("Eq.5 chunk-start probs vs loops", p_starts, ref_pstarts)
    zbar_ours = smooth_chunks(_chunks, p_starts)
    zbar_ref = paper_smoothing(ref_chunks, ref_pstarts)      # fed ONLY by the references
    check("Eq.5 smoothing (reference-fed)", zbar_ours, zbar_ref)

    out_ours = dechunk(_chunks, idx, p, b)
    up_ref, _ = paper_upsample(zbar_ref, b)
    out_ref = paper_ste(paper_confidence(p, b)).unsqueeze(-1) * up_ref
    check("Eq.6-9 dechunk (confidence, STE, upsample)", out_ours, out_ref)

    # --- Eq. (7) in isolation: forward must be exactly 1.0
    c = torch.rand(B, T)
    check("Eq.7 STE forward == 1", ste_weight(c), torch.ones_like(c), tol=1e-7)

    # --- Eq. (10) ratio loss, at several rates
    for Fbar, Gbar, N in ((0.25, 0.25, 4.57), (0.125, 0.60, 4.57), (1.0, 1.0, 4.57)):
        # both sides must see the SAME b: ours takes the tensor, the paper form takes its mean
        n_keep = max(round(Fbar * T), 1)
        bb = torch.zeros(1, T); bb[:, :n_keep] = 1.0
        ours = load_balancing_loss(torch.full((1, T), Gbar), bb, N)
        ref = paper_ratio_loss(bb.mean(), torch.tensor(Gbar), N)
        results.append((f"Eq.10 ratio loss F={bb.mean().item():.3f} G={Gbar}",
                        abs(ours.item() - ref.item()),
                        abs(ours.item() - ref.item()) < 1e-5))

    # --- Appendix C: lambda^s is applied DIRECTLY, never compounded
    from hnet_v5 import HNetV5Config, HNetV5ByteLM
    cfg = HNetV5Config.small()
    model = HNetV5ByteLM(cfg)
    got = [model.lr_multiplier_for(n) for n in ("stage0.enc.0.norm1.weight",
                                                "stage0.child.enc.0.norm1.weight",
                                                "head.weight")]
    # REGRESSION GUARD only: these assert the multiplier is applied directly (not compounded),
    # i.e. f(name) == table[stage(name)]. They do not compare against the paper.
    check("App.C [regression guard] lambda^s direct (stage0)", torch.tensor(got[0]),
          torch.tensor(cfg.lr_multipliers[0]))
    check("App.C [regression guard] lambda^s direct (stage1)", torch.tensor(got[1]),
          torch.tensor(cfg.lr_multipliers[1]))
    check("App.C [regression guard] lambda^s direct (inner)", torch.tensor(got[2]),
          torch.tensor(cfg.lr_multipliers[2]))
    print(f"  lambda^s as implemented: stage0={got[0]}, stage1={got[1]}, inner={got[2]}"
          f"   (paper's example: 2.0, 1.5, 1.0 - outer highest)")
    # Eq. (11), informational: the paper calls its factors heuristics, so no pass/fail
    dims = (cfg.d_outer, cfg.d_middle, cfg.d_inner)
    ns = (cfg.stage0_downsample_factor, cfg.stage1_downsample_factor)
    eq11 = [paper_lambda(4.6, dims, ns, st) for st in range(3)]
    print(f"  Eq.11 (N={ns}, D={dims}, N^GPT=4.6) -> {[round(v, 2) for v in eq11]}"
          f"   vs ours {list(cfg.lr_multipliers)}   [informational: heuristic, not a check]")
    dims_v10 = (160, 288, 480)                      # the v9/v10/v11 width configuration
    eq11b = [paper_lambda(4.6, dims_v10, ns, st) for st in range(3)]
    print(f"  Eq.11 at the v10 widths D={dims_v10} -> {[round(v, 2) for v in eq11b]}"
          f"   vs the 3.0/1.7/0.9 they trained with   [informational]")

    # --- report
    print(f"\n{'check':48} {'max|ours-paper|':>16}  ok")
    print("-" * 72)
    for name, d, ok in results:
        print(f"{name:48} {d:16.3e}  {'OK' if ok else 'MISMATCH'}")
    bad = [n for n, _d, ok in results if not ok]
    print()
    if bad:
        print(f"{len(bad)} MISMATCH(ES): {bad}")
        return 1
    print(f"all {len(results)} checks reproduce the paper within tolerance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())