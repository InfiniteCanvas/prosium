"""Trainer for the v4 retrofitted stack. Both arms, one script.

  uv run python experiments/train/train_retro.py --mode byte --out runs/v4-byte --steps 3000
  uv run python experiments/train/train_retro.py --mode token --out runs/v4-token --steps 3000

What is logged, from step 0 (v4-spec.md §6):
  - loss, bpb, bytes/s
  - keep0 / keep1        the two routers' hard chunk rates (byte mode)
  - gates                the per-loop |gate| means — THE instrument for whether R=4's
                         loops 3 and 4 earn their compute (spec §2)
  - scale                residual RMS at every boundary, via RetroStack.scale_trace —
                         the check that caught the 20-40x collapse (findings.md §9)
  - heldout bpb          regression check only, never the target

Corpus guard: refuses < 300 MB on the normal path (AGENTS.md "Smoke tests").

The token arm is the twin from spec §5: the donor's own tokenizer, no chunker. Its
batches are token ids, so its bpb is computed over the donor's token count — the two
arms' bpb are NOT directly comparable; recall and samples are (spec §6).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from data import ByteCorpus, get_batch, iter_sequential, bpb  # noqa: E402


class DotDict(dict):
    __getattr__ = dict.__getitem__


def lr_at(step, warmup, total, decay_frac):
    """WSD: linear warmup, constant, linear decay over the last `decay_frac` of the run."""
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    return max(0.0, (total - step) / max(total - decay_start, 1))


def token_batches(corpus_buf, tok, batch_size, block_tokens, rng, device):
    """Token-mode batches: decode a random byte window, re-encode to token ids.

    A window of block_tokens tokens is roughly block_tokens*4.5 bytes, so we sample a
    byte window of 2x that and trim the token ids to block_tokens+1. This keeps both
    arms reading the same corpus.
    """
    want = block_tokens + 1
    span = int(block_tokens * 4.5 * 2)
    n = len(corpus_buf) - span - 1
    xs, ys = [], []
    for _ in range(batch_size):
        s = rng.randrange(n)
        text = corpus_buf[s : s + span].tobytes().decode("utf-8", errors="ignore")
        ids = tok(text, return_tensors=None, add_special_tokens=False)["input_ids"]
        if len(ids) < want:
            continue
        ids = ids[:want]
        xs.append(ids[:-1])
        ys.append(ids[1:])
    if not xs:
        return None, None
    x = torch.tensor(xs, dtype=torch.long, device=device)
    y = torch.tensor(ys, dtype=torch.long, device=device)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["byte", "token"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=1024, help="bytes (byte) or tokens (token)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--corpus", default="data/processed/gutenberg_norm.jsonl")
    ap.add_argument("--split", default="data/processed/splits/gutenberg_split.json")
    ap.add_argument("--max-corpus-bytes", type=int, default=3_000_000_000)
    ap.add_argument("--allow-small-corpus", action="store_true")
    ap.add_argument("--n-loops", type=int, default=4)
    ap.add_argument("--loop-start", type=int, default=8)
    ap.add_argument("--loop-periods", type=int, default=4)
    ap.add_argument("--donor", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--aux-weight", type=float, default=0.02)
    ap.add_argument("--rate-weight", type=float, default=1.0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    # corpus guard (AGENTS.md). 300 MB minimum on the normal path.
    if args.max_corpus_bytes < 300_000_000 and not args.allow_small_corpus:
        sys.exit(f"refusing --max-corpus-bytes {args.max_corpus_bytes:,}: minimum 300 MB. "
                 "Shorten with --steps, not data.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    log_f = open(out / "log.jsonl", "a")

    device = "cuda"
    torch.manual_seed(0)
    rng = random.Random(0)

    from retro import RetroStack, RetroConfig
    cfg = RetroConfig(donor=args.donor, mode=args.mode, n_loops=args.n_loops,
                      loop_start=args.loop_start, loop_periods=args.loop_periods)
    model = RetroStack(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"mode={args.mode} donor={args.donor} params={n_params/1e6:.0f}M "
          f"R={args.n_loops} loop=[{args.loop_start},{args.loop_start+4*args.loop_periods})",
          flush=True)

    corpus = ByteCorpus(args.corpus, split_path=args.split, max_bytes=args.max_corpus_bytes)
    tok = None
    if args.mode == "token":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.donor)

    # per-stage LR: outer stages faster (the reference's compounded multipliers)
    def group_of(name):
        if name.startswith("stage0.") or name.startswith("tok_emb"):
            return 0
        if name.startswith("stage1."):
            return 1
        return 2
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if (name.endswith(".bias") or "norm" in name or "gate" in name) else 0.1
        mult = cfg.lr_multipliers[group_of(name)]
        key = (round(args.lr * mult, 10), wd)
        groups.setdefault(key, []).append(p)
    pgroups = [{"params": ps, "lr": lr, "weight_decay": wd, "_mult": lr / args.lr}
               for (lr, wd), ps in groups.items()]
    opt = torch.optim.AdamW(pgroups, betas=(0.9, 0.95))
    print(f"param groups: {[(round(g['lr']/args.lr,2), g['weight_decay'], len(g['params'])) for g in pgroups]}",
          flush=True)

    stop = {"flag": False}
    def on_sigint(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_sigint)

    warmup = int(args.steps * args.warmup_frac)
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"resumed at step {step}", flush=True)

    # the aux + rate losses, only meaningful in byte mode
    from hnet import load_balancing_loss, chunk_rate_loss
    target = cfg.target_rate

    def forward_loss(x, y):
        logits, loss, _ = model(x, y)
        if args.mode == "byte":
            al = 0.0
            for p, b in model.router_ios:
                al = al + args.aux_weight * load_balancing_loss(p, b, 1 / target)
                al = al + args.rate_weight * chunk_rate_loss(b.float().mean(), target)
            return loss + al, loss, al
        return loss, loss, 0.0

    acc = acc_lm = acc_aux = 0.0
    t0 = time.time()
    bps_per_step = args.batch_size * args.grad_accum * args.block_size
    while step < args.steps:
        lr = args.lr * lr_at(step, warmup, args.steps, args.decay_frac)
        for g in opt.param_groups:
            g["lr"] = lr * g["_mult"]
        opt.zero_grad()
        keeps = [[], []]
        for _ in range(args.grad_accum):
            if args.mode == "byte":
                x, y = get_batch(corpus.buf, args.batch_size, args.block_size, rng, device)
            else:
                x, y = token_batches(corpus.buf, tok, args.batch_size, args.block_size, rng, device)
                if x is None:
                    continue
            total, lm, aux = forward_loss(x, y)
            (total / args.grad_accum).backward()
            acc += lm.item() / args.grad_accum
            acc_aux += float(aux) / args.grad_accum
            if args.mode == "byte":
                for i, (p, b) in enumerate(model.router_ios):
                    keeps[i].append(b.float().mean().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1

        if step % args.log_every == 0:
            dt = time.time() - t0; t0 = time.time()
            rec = {"step": step, "loss": acc, "bpb": bpb(acc), "lr": lr,
                   "aux": acc_aux,
                   "gates": [round(v, 6) for v in model.loops.gate_means().tolist()],
                   "bytes_per_s": bps_per_step * args.log_every / dt}
            if args.mode == "byte":
                rec["keep0"] = round(float(np.mean(keeps[0])), 3)
                rec["keep1"] = round(float(np.mean(keeps[1])), 3)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            k = f" keep={rec.get('keep0')}/{rec.get('keep1')}" if args.mode == "byte" else ""
            print(f"step {step:5d}/{args.steps} loss={acc:.4f} bpb={bpb(acc):.4f} "
                  f"gates={rec['gates']}{k} {rec['bytes_per_s']/1e3:.1f} KB/s", flush=True)
            acc = acc_aux = 0.0

        if step % args.eval_every == 0 or stop["flag"]:
            model.eval(); tot = n = 0
            with torch.no_grad():
                if args.mode == "byte":
                    for i, (ex, ey) in enumerate(iter_sequential(
                            corpus.eval_buf, args.batch_size, args.block_size, device)):
                        _, el, _ = model(ex, ey); tot += el.item() * ey.numel(); n += ey.numel()
                        if i + 1 >= args.eval_batches: break
                else:
                    for i in range(args.eval_batches):
                        ex, ey = token_batches(corpus.eval_buf, tok, args.batch_size,
                                               args.block_size, rng, device)
                        if ex is None: continue
                        _, el, _ = model(ex, ey); tot += el.item() * ey.numel(); n += ey.numel()
                # scale trace on a real heldout batch
                sx = ex[:1] if args.mode == "byte" else ex[:1]
                sc = model.scale_trace(sx)
            model.train()
            ev = {"step": step, "heldout_bpb": bpb(tot / max(n, 1)),
                  "gates": [round(v, 6) for v in model.loops.gate_means().tolist()],
                  "scale": {k: round(v, 4) for k, v in sc.items()}}
            log_f.write(json.dumps(ev) + "\n"); log_f.flush()
            print(f"  EVAL step {step} heldout_bpb={ev['heldout_bpb']:.4f} "
                  f"gates={ev['gates']} scale={ev['scale']}", flush=True)

        if step % args.ckpt_every == 0 or stop["flag"] or step == args.steps:
            ck = out / f"ckpt_{step:07d}.pt"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "args": vars(args)}, ck)
            print(f"  saved {ck}", flush=True)
            if stop["flag"]:
                print("interrupted; checkpoint saved", flush=True)
                break

    print(f"done in {(time.time()-t0)/60:.1f} min of logging", flush=True)


if __name__ == "__main__":
    main()
