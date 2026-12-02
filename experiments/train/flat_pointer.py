#!/usr/bin/env python3
"""Review item B: is a loop load-bearing where the path and the compute cannot be separated?

Every loop result in this project is confounded, because the chunked path can be bypassed: the
decoder has a residual route that does not pass through the loop, and findings §19 shows it takes
it (deleting the loop, the whole upper hierarchy, costs 0.2% accuracy).

This is the control model. A **flat** model - no chunkers, no residual bypass - whose only trunk
is the shared block applied R times. Path and compute are the same thing here: if the block is
deleted there is no model left. The question is not whether an ablation shows the loop matters
(it trivially does) but whether **more passes buy accuracy**, which is what the premise claims.

The task is k-hop pointer chasing over a lookup table written in the prompt:

    a>c b>a c>e d>b e>d f>h g>f h>g
    s=a k=3 r=e

One hop is one attention lookup, so the number of hops needed is a direct read on the number of
sequential operations. `k` is drawn per document and the pass count is drawn per batch, so the
pass curve is measured **in distribution** rather than by ablation.

Review 4 additions (all optional; the defaults reproduce the 40,000-step run of findings §20):
  --prompt-format start_at_end   ends the prompt on the START letter itself ("... k=2 j" -> answer),
                                 which removes the layout offset the review identified (the answer
                                 position holds "=", so one attention op is needed just to fetch s).
  --eval-n N                     eval set size (default 4000; the first 400 documents are the
                                 original eval set, same seed)
  --eval-only CKPT               evaluate a checkpoint and write the diagnostics below
  every eval logs the per-pass gates and elapsed time; log.json carries the args and param count
  the final eval writes final_eval.json (per-(k,R) counts + Wilson, the R=1 echo rate, the error
  taxonomy by revisit/start letter/intermediate node) and final_preds.json (per document)

    uv run python experiments/train/flat_pointer.py --steps 40000
    uv run python experiments/train/flat_pointer.py --eval-only runs/flat-pointer/ckpt_040000.pt \
        --out runs/review4-checks/flat_pointer_40k
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NODES = "abcdefghijklmnop"          # 16 nodes, one letter each
NODE_IDX = {c: i for i, c in enumerate(NODES)}


# ---------------------------------------------------------------------------- the task
def make_doc(rng: random.Random, max_k: int = 4, fmt: str = "standard"):
    """A shuffled permutation table plus a start node and a hop count.

    The RNG is consumed in the same order as the original (shuffle, start, k) so seed 1337 and
    the seed-1234 eval set are unchanged. Returns
    (doc, prompt_len, answer_byte, meta) with meta = k, start, cycle_len, visited (the walk,
    start .. answer inclusive).
    """
    perm = list(NODES)
    rng.shuffle(perm)
    table = dict(zip(NODES, perm))
    start = rng.choice(NODES)
    k = rng.randint(1, max_k)
    cur = start
    visited = [start]
    for _ in range(k):
        cur = table[cur]
        visited.append(cur)
    # length of the cycle through `start` (a permutation: every node is on exactly one cycle)
    cyc, c = 1, table[start]
    while c != start:
        c = table[c]
        cyc += 1
    rules = " ".join(f"{a}>{table[a]}" for a in NODES)
    if fmt == "start_at_end":
        # the prompt ends ON the start letter: the byte that predicts the answer IS `s`
        doc = f"{rules}\nk={k} {start}{cur}\n"
        prompt = f"{rules}\nk={k} {start}"
    else:
        doc = f"{rules}\ns={start} k={k} r={cur}\n"
        prompt = f"{rules}\ns={start} k={k} r="
    meta = {"k": k, "start": start, "cycle_len": cyc, "visited": "".join(visited)}
    return doc, len(prompt), ord(cur), meta


def doc_bytes(rng: random.Random, max_k: int = 4, fmt: str = "standard"):
    doc, plen, ans, meta = make_doc(rng, max_k, fmt)
    return doc.encode(), plen, ans, meta


# ---------------------------------------------------------------------------- the model
class Block(nn.Module):
    """Pre-norm residual block: causal attention + MLP. The shared trunk of the flat model."""

    def __init__(self, d: int, heads: int, block: int):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.register_buffer("mask", torch.triu(torch.full((block, block), float("-inf")), 1),
                             persistent=False)

    def forward(self, x, block_size):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, attn_mask=self.mask[:block_size, :block_size], need_weights=False)
        x = x + a
        return x + self.mlp(self.n2(x))


class FlatLooped(nn.Module):
    """No chunkers, no bypass. `h <- h + gate[r] * block(norm(h))`, R times."""

    def __init__(self, vocab: int = 256, d: int = 256, heads: int = 4, block: int = 256,
                 max_passes: int = 6):
        super().__init__()
        self.block = block
        self.max_passes = max_passes
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.body = Block(d, heads, block)
        self.gate = nn.Parameter(torch.ones(max_passes))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, passes: int | None = None):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device)).unsqueeze(0)
        R = self.max_passes if passes is None else passes
        for r in range(R):
            x = x + self.gate[r] * self.body(self.norm(x), T)
        return self.head(self.norm(x))


# ---------------------------------------------------------------------------- batch + eval
def make_batch(rng: random.Random, batches: int, block: int, max_k: int, device,
               fmt: str = "standard", with_meta: bool = False):
    xs, ys, plens, metas = [], [], [], []
    for _ in range(batches):
        b, plen, ans, meta = doc_bytes(rng, max_k, fmt)
        assert len(b) <= block, (len(b), block)
        xs.append(list(b) + [10] * (block - len(b)))     # 10 = newline as pad
        ys.append(ans)
        plens.append(plen)
        metas.append(meta)
    x = torch.tensor(xs, dtype=torch.long, device=device)
    y = torch.tensor(ys, dtype=torch.long, device=device)
    p = torch.tensor(plens, dtype=torch.long, device=device)
    return (x, y, p, metas) if with_meta else (x, y, p)


def wilson(c: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    ph = c / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


@torch.no_grad()
def predict_all(model, device, block, max_k, n, seed, fmt, chunk=256):
    """Predictions at every pass count R for the fixed eval set. Returns (preds, y, metas)
    with preds[R] a numpy int array [n]."""
    model.eval()
    rng = random.Random(seed)
    x, y, p, metas = make_batch(rng, n, block, max_k, device, fmt, with_meta=True)
    preds = {}
    for R in range(1, model.max_passes + 1):
        out = []
        for i in range(0, n, chunk):
            xs, ps = x[i:i + chunk], p[i:i + chunk]
            logits = model(xs, passes=R)
            out.append(logits[torch.arange(len(xs), device=device), ps - 1].argmax(-1).cpu())
        preds[R] = torch.cat(out).numpy()
    model.train()
    return preds, y.cpu().numpy(), metas


def evaluate(model, device, block, max_k, n=4000, seed=1234, fmt="standard"):
    """Accuracy at the answer position, by pass count and by hop depth (k is read from the
    document's metadata, not parsed back out of the bytes)."""
    preds, y, metas = predict_all(model, device, block, max_k, n, seed, fmt)
    ks = np.array([m["k"] for m in metas])
    res = {}
    for R, pr in preds.items():
        hit = pr == y
        per_k, counts = {}, {}
        for k in range(1, max_k + 1):
            sel = ks == k
            if sel.any():
                per_k[k] = float(hit[sel].mean())
                counts[k] = [int(hit[sel].sum()), int(sel.sum())]
        res[R] = {"acc": float(hit.mean()), "per_k": per_k, "per_k_counts": counts}
    return res


def diagnostics(model, device, block, max_k, n, seed, fmt, out_dir: Path):
    """The review's T1 diagnostics at the checkpoint: counts + Wilson per (k, R), the R=1 echo
    rate, the error taxonomy at R >= k+1 (revisit documents, start letter, intermediate node),
    and every per-document prediction."""
    preds, y, metas = predict_all(model, device, block, max_k, n, seed, fmt)
    ks = np.array([m["k"] for m in metas])
    cyc = np.array([m["cycle_len"] for m in metas])
    starts = np.array([ord(m["start"]) for m in metas])
    revisit = cyc <= ks                      # the walk returns to a node it has already visited
    R_all = sorted(preds)
    cells = {}
    for R in R_all:
        hit = preds[R] == y
        for k in range(1, max_k + 1):
            sel = ks == k
            c, m = int(hit[sel].sum()), int(sel.sum())
            cells[f"k{k}_R{R}"] = {"correct": c, "n": m, "acc": c / max(m, 1),
                                   "wilson95": wilson(c, m)}
    echo = {}
    for k in range(1, max_k + 1):
        sel = ks == k
        echo[f"k{k}"] = {"echo_start": int((preds[1][sel] == starts[sel]).sum()),
                         "n": int(sel.sum()),
                         "frac": float((preds[1][sel] == starts[sel]).mean()),
                         "acc_at_R1": float((preds[1][sel] == y[sel]).mean())}
    tax = {}
    for k in range(1, max_k + 1):
        R = k + 1
        if R not in preds:
            continue
        sel = ks == k
        err = sel & (preds[R] != y)
        n_err = int(err.sum())
        by_start, by_mid = {}, {}
        for i in np.nonzero(err)[0]:
            by_start[chr(starts[i])] = by_start.get(chr(starts[i]), 0) + 1
            for node in metas[i]["visited"][1:-1]:
                by_mid[node] = by_mid.get(node, 0) + 1
        tax[f"k{k}_R{R}"] = {
            "errors": n_err, "n": int(sel.sum()),
            "errors_on_revisit_docs": int((err & revisit).sum()),
            "revisit_docs": int((sel & revisit).sum()),
            "frac_errors_on_revisit": (int((err & revisit).sum()) / n_err) if n_err else None,
            "errors_by_start_letter": dict(sorted(by_start.items())),
            "errors_by_intermediate_node": dict(sorted(by_mid.items()))}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_eval.json").write_text(json.dumps(
        {"n": n, "seed": seed, "prompt_format": fmt, "cells": cells, "r1_echo": echo,
         "taxonomy_at_R_eq_k_plus_1": tax}, indent=1) + "\n")
    docs = [{"i": i, "k": int(ks[i]), "start": metas[i]["start"], "walk": metas[i]["visited"],
             "answer": chr(int(y[i])), "cycle_len": int(cyc[i]), "revisit": bool(revisit[i]),
             "pred_by_R": {str(R): chr(int(preds[R][i])) for R in R_all}} for i in range(n)]
    (out_dir / "final_preds.json").write_text(json.dumps(docs) + "\n")
    print(f"  wrote {out_dir}/final_eval.json and final_preds.json")
    print("  R=1: fraction of predictions equal to the start letter, per k "
          "(accuracy at R=1 in brackets)")
    for k in range(1, max_k + 1):
        e = echo[f"k{k}"]
        print(f"    k={k}: echo {e['frac']:.3f}  [acc {e['acc_at_R1']:.3f}]  n={e['n']}")
    for key, t in tax.items():
        f = t["frac_errors_on_revisit"]
        print(f"    errors at {key}: {t['errors']}/{t['n']}; on revisit docs "
              f"{t['errors_on_revisit_docs']}" + (f" ({f:.0%})" if f is not None else ""))
    return cells


def _git_commit():
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def print_eval(ev, max_k, step):
    line = "  ".join(f"R{R}:{ev[R]['acc']:.2f}" for R in sorted(ev))
    print(f"  EVAL step {step}  {line}", flush=True)
    for k in range(1, max_k + 1):
        row = "  ".join(f"R{R}:{ev[R]['per_k'].get(k, float('nan')):.2f}" for R in sorted(ev))
        print(f"    k={k}  {row}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=160)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--max-passes", type=int, default=6)
    ap.add_argument("--max-k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-n", type=int, default=4000)
    ap.add_argument("--eval-seed", type=int, default=1234)
    ap.add_argument("--ckpt-every", type=int, default=50000,
                    help="checkpoint every N steps (the final step is always saved)")
    ap.add_argument("--prompt-format", choices=["standard", "start_at_end"], default="standard")
    ap.add_argument("--eval-only", default=None, help="checkpoint to evaluate; no training")
    ap.add_argument("--allow-format-override", action="store_true",
                    help="with --eval-only on a start_at_end checkpoint, permit asking it in "
                         "the standard layout (a different question; off by default)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/flat-pointer")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        fmt = ca.get("prompt_format", "standard")
        # The layout the arm trained under is a property of the checkpoint, not of the
        # command line. Evaluating a start_at_end checkpoint with `standard` asks it a
        # different question, so a mismatch must be explicit - overriding is allowed, but
        # only when the caller says so.
        if args.prompt_format != "standard" and args.prompt_format != fmt:
            if not args.allow_format_override:
                raise SystemExit(
                    f"checkpoint was trained with --prompt-format {fmt} but this command asks "
                    f"for {args.prompt_format}. Re-run without --prompt-format (it is taken "
                    f"from the checkpoint), or pass --allow-format-override deliberately.")
            print(f"WARNING: overriding the checkpoint's prompt format {fmt} -> "
                  f"{args.prompt_format}; this is a different question, not the same one "
                  f"asked differently", flush=True)
        print(f"eval-only format: {fmt}")
        model = FlatLooped(d=ca.get("d", args.d), heads=ca.get("heads", args.heads),
                           block=ca.get("block", args.block),
                           max_passes=ca.get("max_passes", args.max_passes)).to(dev)
        model.load_state_dict(ck["model"])
        max_k = ca.get("max_k", args.max_k)
        block = ca.get("block", args.block)
        print(f"eval-only {args.eval_only} (step {ck.get('step')}, format {fmt}), "
              f"n={args.eval_n}, seed {args.eval_seed}")
        print(f"  gates: {[round(g, 4) for g in model.gate.detach().cpu().tolist()]}")
        ev = evaluate(model, dev, block, max_k, args.eval_n, args.eval_seed, fmt)
        print_eval(ev, max_k, ck.get("step"))
        diagnostics(model, dev, block, max_k, args.eval_n, args.eval_seed, fmt, out)
        return 0

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = FlatLooped(d=args.d, heads=args.heads, block=args.block,
                       max_passes=args.max_passes).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"flat looped model: {n_par/1e6:.2f}M params ({n_par:,}), d={args.d}, "
          f"{args.max_passes} max passes, no chunkers, no bypass", flush=True)
    print(f"task: k-hop pointer chasing, k in 1..{args.max_k}, pass count drawn per batch 1.."
          f"{args.max_passes}, prompt format {args.prompt_format}\n", flush=True)

    # NOTE: the gates sit in the same parameter group as everything else, so they are under
    # weight decay 0.1. Kept as in the original run so seed 1337 stays comparable; logged below.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    meta = {"args": vars(args), "n_params": n_par, "git_commit": _git_commit()}
    log = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y, p = make_batch(rng, args.batch, args.block, args.max_k, dev, args.prompt_format)
        R = rng.randint(1, args.max_passes)                 # in-distribution pass curve
        logits = model(x, passes=R)
        loss = F.cross_entropy(logits[torch.arange(args.batch, device=dev), p - 1], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0:
            print(f"step {step:6d}/{args.steps} loss={loss.item():.4f} R={R} "
                  f"{step/(time.time()-t0):.1f} it/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, dev, args.block, args.max_k, args.eval_n, args.eval_seed,
                          args.prompt_format)
            gates = [float(g) for g in model.gate.detach().cpu().tolist()]
            log.append({"step": step, "eval": ev, "gates": gates,
                        "elapsed_s": round(time.time() - t0, 1)})
            print_eval(ev, args.max_k, step)
            print(f"    gates={[round(g, 3) for g in gates]}", flush=True)
            (out / "log.json").write_text(json.dumps({"meta": meta, "evals": log}, indent=1) + "\n")
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "step": step, "args": vars(args)},
                       out / f"ckpt_{step:06d}.pt")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    (out / "log.json").write_text(json.dumps({"meta": meta, "evals": log}, indent=1) + "\n")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min; wrote {out}/log.json")
    diagnostics(model, dev, args.block, args.max_k, args.eval_n, args.eval_seed,
                args.prompt_format, out)
    print("Read: if accuracy at k=3,4 rises with R, the loop is load-bearing where it cannot be")
    print("bypassed. If it is flat in R, that is the first clean negative on loops in this codebase.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
