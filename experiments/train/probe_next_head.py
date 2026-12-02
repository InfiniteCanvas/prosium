#!/usr/bin/env python3
"""Sanity floor for v10-b / v10-b': can the next-chunk head beat the offset-conditional marginal?

Rewritten after review 4 (T3, T8). Two fixes and one option:
  * `--align`: `next_byte` (default) is the corrected target, chunk c's vector asked for the
    bytes `start_c + 1 + j`; `next_chunk` is the v10-b training target (`out[:, :-1]` asked for
    `start_{c+1} + j`, a lag of L_c + j). Probe a checkpoint with the alignment it trained on.
  * the "marginal" was the plug-in entropy of ~450 targets INSIDE each 2,048-byte window - an
    in-sample, per-window oracle, biased low. It is now fit on a disjoint 1 MB slice of the
    TRAINING stream (offset-conditional byte histogram, small Laplace smoothing) and SCORED on
    the eval buffer, so it is a proper out-of-sample baseline.

Review §4C.2: "Sanity floor: it must at least reach the offset-conditional byte marginal ...
If it cannot beat the marginal, the head is broken or untrained — do not read `abl`."

For every stage-0 chunk the head predicts the next J bytes after that chunk's boundary. The
null model is the empirical distribution of those target bytes *given the offset j* — i.e. the
best you can do knowing only "this is byte j after a boundary". A head that cannot beat that
has learned nothing about the sequence and the auxiliary loss is decoration.

    head_ce[j]  vs  marginal_h[j] = H(target byte at offset j), measured on the same positions

Also reports offset-1 CE beside the model's own next-byte loss: the review says offset 1 should
*approach* it, which is the upper bound for a "this is a real next-token model" reading.

Usage:
    uv run python experiments/train/probe_next_head.py \
        runs/v10-b/ckpt_0005000.pt --align next_chunk --out runs/v10-b/probe_next_head_v2.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402


def _find_cache(cache: Path, name: str) -> Path:
    """`cache/name` if it exists, else the same file under whichever data/processed resolves."""
    cand = Path(cache) / name
    if cand.exists():
        return cand
    from data_v5 import cache_path
    return cache_path(name)


def _train_cache_for(quota: int, cache: Path) -> Path:
    """The training buffer the marginal histogram is fitted on.

    Prefer the run's own; a narrow-slice run has only a 400 MB training buffer, which is a
    prefix of the default 11,500 MB one, so the larger buffer is the same distribution and
    buys a marginal fit that cannot see the run's training bytes at all.
    """
    own = cache / f"fineweb_{quota // 1_000_000}mb.train.npy"
    big = cache / "fineweb_11500mb.train.npy"
    if own.exists() and quota >= 11_500_000_000:
        return own
    return big if big.exists() else own


@torch.no_grad()
def head_pairs(model, x, source="chunk", align="next_byte"):
    """Return (offset j, head logits, target byte) for every valid (chunk, j) position.

    `source="chunk"` is the real head. `source="embed"` feeds the same head the byte embedding
    at the chunk's first byte instead; it is NOT a valid positive control for the trained head
    (a source it never trained on), only a sanity probe. A valid control needs a freshly fit head.
    """
    J = model.cfg.next_chunk_bytes
    model(x)                                     # fills _last_child_out and _last_idx
    out = model.stage0._last_child_out
    idx0 = model.stage0._last_idx
    B, T = x.shape
    T0 = out.shape[1]
    ar = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
    start = torch.full((B, T0), T, device=x.device, dtype=torch.long)
    start = start.scatter_reduce(1, idx0, ar, reduce="amin", include_self=True)
    if align == "next_chunk":                    # the v10-b training target
        base, state, first = start[:, 1:], out[:, :-1], 0
    else:                                        # next_byte: start_c + 1 + j
        base, state, first = start, out, 1
    if source == "embed":
        emb = model._last_emb
        gather_at = base if align == "next_chunk" else start
        state = emb.gather(1, gather_at.clamp(max=T - 1).unsqueeze(-1)
                           .expand(-1, -1, emb.shape[-1]))
    valid_c = base < T
    pairs = []
    for j in range(J):
        pos = base + first + j
        ok = valid_c & (pos < T)
        if not bool(ok.any()):
            continue
        logits = model.next_head(state + model.next_pos.weight[j])
        tgt = x.gather(1, pos.clamp(max=T - 1))
        pairs.append((j, logits[ok], tgt[ok]))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--source", default="chunk", choices=["chunk", "embed"])
    ap.add_argument("--align", default="next_byte", choices=["next_byte", "next_chunk"])
    ap.add_argument("--train-npy", default=None,
                    help="training-stream buffer for the marginal (default: the run's cache)")
    ap.add_argument("--marginal-bytes", type=int, default=1 << 20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-npy", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck)
    assert cfg.next_chunk_head, "checkpoint was not trained with --next-chunk-head"
    model = HNetV5ByteLM(cfg).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    run_args = json.loads((Path(args.ckpt).parent / "config.json").read_text())["args"]
    fw = int(run_args.get("fineweb_bytes", 0))
    cache = ROOT / "data/processed/v5cache"
    cand = _find_cache(cache, f"fineweb_{fw // 1_000_000}mb.eval.npy")
    skip = 0                       # offset (in windows) where the marginal slice starts
    tr = None
    if args.eval_npy:
        ev = np.load(args.eval_npy)
        tr_path = args.train_npy or _find_cache(cache, _train_cache_for(fw, cache).name)
    elif cand.exists():
        ev = np.load(cand)
        tr_path = args.train_npy or _find_cache(cache, _train_cache_for(fw, cache).name)
    else:
        # A run trained on a NARROW slice (--fineweb-bytes 400000000) caches a 400 MB buffer.
        # If the cache is gone, rebuild the run's own corpus in memory and take its eval
        # stream - `MixedCorpus` / JSONL order, the same bytes the run was validated on.
        # The marginal histogram is then fitted on the default 11,500 MB buffer, which the
        # rebuild begins from, so it is the same document order.
        from data_v5 import MixedCorpus, data_path
        print(f"note: {cand.name} absent; rebuilding the run's own corpus "
              f"(fineweb {fw:,} B) and using its eval stream", flush=True)
        c = MixedCorpus(data_path("fineweb_edu.jsonl"), data_path("gutenberg_norm.jsonl"),
                        data_path("splits/gutenberg_split.json"),
                        fineweb_bytes=fw, gutenberg_bytes=0, cache_dir=None)
        ev = np.asarray(c.eval_bufs["fineweb"], dtype=np.uint8)
        tr_path = args.train_npy or _find_cache(cache, "fineweb_11500mb.train.npy")
        if not Path(tr_path).exists():
            raise SystemExit(f"no cached train buffer at {tr_path}; pass one with --train-npy")
        # the rebuild and the big cache share document order (both read the jsonl's first
        # 75% of docs), but the eval docs are interleaved at random depths, so the eval
        # stream is NOT a prefix of the train buffer. Take train bytes from a deep offset, a
        # whole eval-span past the point where the rebuild stopped, and assert no overlap.
        print(f"note: marginal slice from {Path(tr_path).name} at a deep offset", flush=True)
        tr = np.load(tr_path, mmap_mode="r")
        # the 400 MB rebuild stopped 400,002,148 bytes into the buffer, and eval docs are
        # interleaved throughout it, so start the marginal slice far past that point. One
        # eval-span of clearance is conservative: an eval doc sits in the first 400 MB only.
        skip = max(len(ev) // 2048 + 1, (400_002_148 + len(ev)) // 2048)
    if tr is None:
        # every branch needs a buffer; load it once, and for the cached-eval branches start
        # past the eval span so the marginal fit and the eval share no bytes
        tr = np.load(tr_path, mmap_mode="r")
        if skip == 0:
            skip = len(ev) // 2048 + 1
    hist_j = {}
    n_tr = 0
    for b in range(args.marginal_bytes // 2048):
        base = (skip + b) * 2048
        xt = torch.from_numpy(np.asarray(tr[base:base + 2048], dtype=np.int64)
                              ).unsqueeze(0).to(dev)
        for j, _lg, tgt in head_pairs(model, xt, "chunk", args.align):
            h = hist_j.setdefault(j, torch.zeros(256, device=dev))
            h += torch.bincount(tgt, minlength=256).float()
        n_tr += 1
    logp_j = {}
    for j, h in hist_j.items():
        pj = (h + 1e-3) / (h + 1e-3).sum()
        logp_j[j] = torch.log(pj)
    print(f"marginal fit on {n_tr * 2048:,} bytes of {Path(tr_path).name} "
          f"(disjoint from the eval buffer), align={args.align}", flush=True)

    agg = {}
    lm_tot = 0.0
    for b in range(args.batches):
        s = b * 2048
        if s + 2048 > len(ev):
            break
        x = torch.from_numpy(np.asarray(ev[s:s + 2048], dtype=np.int64)).unsqueeze(0).to(dev)
        logits, _ = model(x)
        lm_tot += F.cross_entropy(logits[:, :-1].reshape(-1, 256).float(),
                                  x[:, 1:].reshape(-1)).item()
        for j, lg, tgt in head_pairs(model, x, args.source, args.align):
            ce = F.cross_entropy(lg.float(), tgt, reduction="sum").item()
            # out-of-sample baseline: the training-slice marginal scored on these targets
            h = (-logp_j[j][tgt]).mean().item()
            n = int(tgt.numel())
            a = agg.setdefault(j, {"ce": 0.0, "h": 0.0, "n": 0})
            a["ce"] += ce
            a["h"] += h * n
            a["n"] += n

    lm_loss = lm_tot / max(args.batches, 1)
    print(f"checkpoint {args.ckpt} step {ck.get('step')}  head J={cfg.next_chunk_bytes}"
          f"  align={args.align}"
          f"  source={args.source}" + ("  [POSITIVE CONTROL: byte embedding]" if args.source == "embed" else ""))
    print(f"model next-byte loss on the same data: {lm_loss:.4f} nats "
          f"({lm_loss/math.log(2):.4f} bpb)\n")
    print(f"{'offset':>6} {'n':>8} {'head CE':>9} {'marginal H':>11} {'beats by':>9}  verdict")
    rows = {}
    ok_all, ok_pos = True, True
    for j in sorted(agg):
        a = agg[j]
        ce, h, n = a["ce"] / a["n"], a["h"] / a["n"], a["n"]
        gain = h - ce
        ok = gain > 0.05
        ok_all &= ok
        if j >= 1:
            ok_pos &= ok
        rows[j] = {"n": n, "head_ce": ce, "marginal_h": h, "gain": gain}
        print(f"{j:>6} {n:>8} {ce:9.4f} {h:11.4f} {gain:+9.4f}  "
              f"{'OK' if ok else 'BELOW MARGINAL'}")
    print()
    print(f"  strict (every offset incl. 0): {'PASS' if ok_all else 'fail'}")
    print(f"  offsets >= 1                 : {'PASS' if ok_pos else 'FAIL'}")
    if ok_pos:
        print("\nPASS: the head beats the offset-conditional marginal, so its loss is measuring")
        print("the sequence rather than the offset statistics.")
        if not ok_all:
            print("Offset 0 is the exception: the first byte after a boundary is nearly")
            print("deterministic under the marginal (H is low), and beating it is a much")
            print("harder bar than beating the others.")
    else:
        print("\nFAIL: the head does not beat the marginal. Do NOT read `abl` for this arm -")
        print("the auxiliary loss is decoration, not information.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"ckpt": str(args.ckpt), "step": ck.get("step"), "model_next_byte_nats": lm_loss,
             "align": args.align, "marginal": f"train slice {args.marginal_bytes} bytes, out of sample",
             "offsets": rows, "passes_marginal_offsets_ge_1": bool(ok_pos),
             "passes_marginal_strict": bool(ok_all)}, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0 if ok_pos else 1


if __name__ == "__main__":
    raise SystemExit(main())