"""Train the 1-stage H-Net, and drive the consolidation metric during training.

Same data, same budget, same bpb metric as train.py so the two are comparable. The extra
thing this loop does is log the consolidation curve, because that - not bpb - is the
number that decides whether dynamic encoding earns its place (see training-harness.md).

The consolidation probe is expensive (it encodes 8 KB of context per document), so it runs
on a schedule rather than every step. A flat curve at the end means no consolidation; the
per-interval curve tells you whether it is emerging and when, which matters because a
name can only consolidate if the model has first learned something about it.

    uv run python experiments/train/train_hnet.py --steps 3000 --out runs/hnet-probe
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data import ByteCorpus, bpb, get_batch  # noqa: E402
from hnet import HNetByteLM, HNetConfig, chunk_rate_loss, load_balancing_loss  # noqa: E402
from train import lr_at, TrainConfig  # noqa: E402
import consolidation as C  # noqa: E402


def build_model(args, block_size: int) -> HNetByteLM:
    cfg = HNetConfig(
        d_encoder=args.d_encoder,
        d_model=args.d_model,
        n_encoder_layers=args.enc_layers,
        n_decoder_layers=args.dec_layers,
        n_main_layers=args.main_layers,
        n_heads_main=max(1, args.d_model // 64),
        downsample_factor=args.downsample_factor,
        aux_loss_weight=args.aux_weight,
    )
    # n_heads_main must divide d_model
    h = cfg.n_heads_main
    while cfg.d_model % h:
        h -= 1
    cfg.n_heads_main = h
    return HNetByteLM(cfg, n_loops_main=args.main_loops, block_size=block_size)


def probe_consolidation(model, docs, max_bytes, device) -> dict:
    """Run the Block C metric on `docs`. Returns the ladder summary only (cheap)."""
    model.eval()
    rng = random.Random(0)
    per_instance = []
    for doc in docs:
        name = rng.choice(C.LADDER["T1_plausible"])
        inst = C.build_instance(doc, name, max_bytes, rng)
        if inst is None:
            continue
        per_instance.append(C.chunks_per_mention(model, inst, device))
    model.train()
    return C.summarize(per_instance)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/gutenberg_norm.jsonl")
    ap.add_argument("--split", default="data/processed/splits/gutenberg_split.json")
    ap.add_argument("--out", default="runs/hnet-probe")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--d-encoder", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--main-layers", type=int, default=6)
    ap.add_argument("--main-loops", type=int, default=2)
    ap.add_argument("--downsample-factor", type=float, default=4.57,
                    help="N for the load-balancing loss; 4.57 matches BPE on English")
    ap.add_argument("--aux-weight", type=float, default=0.02)
    ap.add_argument("--rate-weight", type=float, default=1.0)
    ap.add_argument("--lr-scale", type=float, default=1.0,
                    help="multiplier on --lr")
    ap.add_argument("--probe-every", type=int, default=500)
    ap.add_argument("--probe-docs", type=int, default=8)
    ap.add_argument("--probe-bytes", type=int, default=4096)
    ap.add_argument("--max-corpus-bytes", type=int, default=1_000_000_000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    corpus = ByteCorpus(args.corpus, split_path=args.split, max_bytes=args.max_corpus_bytes)
    probe_docs = C.load_docs(args.corpus, args.probe_docs, args.probe_bytes * 3, seed=0)

    model = build_model(args, args.block_size).to(device)
    n_params = model.n_params()
    tok_per_step = args.batch_size * args.grad_accum * args.block_size
    print(
        f"device={device} params={n_params/1e6:.1f}M steps={args.steps} "
        f"bytes/step={tok_per_step} total={tok_per_step*args.steps/1e9:.2f}GB",
        flush=True,
    )
    if args.compile:
        model = torch.compile(model)

    raw = lambda m: m._orig_mod if hasattr(m, "_orig_mod") else m  # noqa: E731

    lr = args.lr * args.lr_scale
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    tcfg = TrainConfig(lr=lr, warmup_steps=max(10, args.steps // 20),
                       stable_steps=int(args.steps * 0.78), decay_steps=int(args.steps * 0.20))
    log_f = open(out / "log.jsonl", "a", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(
        {k: v for k, v in vars(args).items()}, indent=1))

    rng = random.Random(args.seed)
    use_amp = device == "cuda"
    t0 = last_t = time.time()
    model.train()

    for step in range(args.steps):
        lr = lr_at(step, tcfg)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        accum = 0.0
        aux_acc = 0.0
        chunk_stats = []
        for _ in range(args.grad_accum):
            x, y = get_batch(corpus.buf, args.batch_size, args.block_size, rng, device)
            with torch.autocast("cuda" if use_amp else "cpu",
                                dtype=torch.bfloat16 if use_amp else torch.float32,
                                enabled=use_amp):
                logits, loss = model(x, y)
            # the router trains END-TO-END: p,b come from the forward pass above and the
            # aux loss joins the LM loss in the same graph. No detached second pass.
            p, b = raw(model).router_io
            aux = load_balancing_loss(p, b, args.downsample_factor)
            rate = chunk_rate_loss(b.float().mean(), 1.0 / args.downsample_factor)
            total = loss + args.aux_weight * aux + args.rate_weight * rate
            (total / args.grad_accum).backward()
            accum += loss.item() / args.grad_accum
            aux_acc += (args.aux_weight * aux.item() + args.rate_weight * rate.item()) / args.grad_accum
            chunk_stats.append(float(b.mean().item()))

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.log_every == 0:
            now = time.time()
            dt = max(now - last_t, 1e-9)
            last_t = now
            rec = {
                "step": step, "loss": accum, "bpb": bpb(accum), "lr": lr,
                "keep": round(float(np.mean(chunk_stats)), 4),
                "aux": round(float(aux_acc), 4),
                "aux": round(float(aux_acc), 4),
                "bytes_per_s": round(tok_per_step * args.log_every / dt),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(
                f"step {step:5d}/{args.steps} loss={accum:.4f} bpb={bpb(accum):.4f} "
                f"keep={rec['keep']:.3f} aux={rec['aux']:.3f} "
                f"{rec['bytes_per_s']/1e3:.1f} KB/s",
                flush=True,
            )

        if step > 0 and step % args.probe_every == 0:
            sumry = probe_consolidation(raw(model), probe_docs, args.probe_bytes, device)
            rec = {"step": step, "probe": sumry}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if sumry.get("n", 0):
                print(
                    f"  PROBE step {step} chunks/mention first={sumry['chunks_first']:.2f} "
                    f"last={sumry['chunks_last']:.2f} curve={sumry['curve']}",
                    flush=True,
                )
            else:
                print(f"  PROBE step {step}: no instances built", flush=True)

    # final checkpoint + probe
    sd = raw(model).state_dict()
    torch.save({"model": sd, "hcfg": asdict(raw(model).cfg), "step": args.steps}, out / "final.pt")
    sumry = probe_consolidation(raw(model), probe_docs, args.probe_bytes, device)
    log_f.write(json.dumps({"step": args.steps, "probe_final": sumry}) + "\n")
    print(f"FINAL PROBE: {sumry}", flush=True)
    log_f.close()
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()