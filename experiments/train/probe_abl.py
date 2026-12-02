#!/usr/bin/env python3
"""Review item A1 + A4: the four ablations, done properly (rewritten after review 4).

The review's objections to the in-training ablations were (A1) they ran on a single batch of
2 x 2,048 bytes, where the noise is +-0.003 nats, and (A4) the existing instruments cannot
separate "the loop computes something" from "the path is connected".

This probe computes four deltas on a **fixed held-out buffer of at least 64 KB**, per window,
so every delta carries a paired standard error. All deltas are in **NATS** (differences of
F.cross_entropy), all with the same sign convention (**negative = the path helps**):

    abl        zero the inner output            -> deletes the chunked path
    gate_zero  zero the per-pass gates          -> keeps the path's shape and scale
    compute    replace the output with its input -> keeps the path, removes the arithmetic
    resample   rotate the output along the batch dimension, so each sequence receives another
               sequence's inner output. Removes the loop's *information* while keeping its
               output statistics intact - the distinction the review turns on.

Fixes since the first version (review 4, T8):
  * `--seed` was dead (an `rng` was built and never used) and the "held-out" buffer was the
    first bytes of the TRAINING stream. Prose checkpoints now read the run's own held-out
    FineWeb eval buffer (the one `train_v5.py` ablates on); curriculum checkpoints draw from
    the GATE partition at `--seed`.
  * forwards run under bf16 autocast on CUDA, as in training (fla kernels need it).
  * the "noise floor" printed np.std([0]); it is replaced by a per-window paired SEM.
  * every ablated loss is flagged if it is past the uniform floor ln(256) = 5.5452 nats - a
    reading past it means the decoder broke, not that compute was removed.
  * with R > 1, the pass curve is also measured on the 64 KB buffer (n_R - n_1, negative =
    extra passes help), with its paired SEM.

Usage:
    uv run python experiments/train/probe_abl.py runs/v10-a/ckpt_0005000.pt \
        --bytes 65536 --out runs/v10-a/probe_abl_64k.json

    # A run whose corpus was a NARROW slice (e.g. --fineweb-bytes 400000000) has no cached
    # 400 MB eval buffer on disk. Rebuild the run's actual corpus and take its eval stream:
    uv run python experiments/train/probe_abl.py runs/v10-a/ckpt_0005000.pt \
        --build-run-corpus --out runs/v10-a/probe_abl_64k.json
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

UNIFORM_FLOOR = math.log(256)


def _build_run_corpus(run_args: dict, args) -> np.ndarray:
    """Rebuild the run's own corpus and return its held-out eval stream.

    A run trained on `--fineweb-bytes 400000000` cached `fineweb_400mb.{train,eval}.npy`; if the
    cache is gone (or the data drive moved) `MixedCorpus` rebuilds it from the JSONL. The corpus
    constructor is the same one `train_v5.py` builds, so the eval stream is the run's own.
    """
    from data_v5 import MixedCorpus, data_path
    c = MixedCorpus(
        data_path("fineweb_edu.jsonl"),
        data_path("gutenberg_norm.jsonl"),
        data_path("splits/gutenberg_split.json"),
        fineweb_bytes=int(run_args.get("fineweb_bytes", 0)),
        gutenberg_bytes=int(run_args.get("gutenberg_bytes", 0)),
        # build in memory: writing a cache under a possibly-broken mount is exactly the
        # silent-SSD-fill AGENTS.md warns about, and the buffer is only 3 MB here.
        cache_dir=None)
    ev = c.eval_bufs["fineweb"]
    return np.asarray(ev, dtype=np.uint8)


def build_buffer(run_args: dict, args) -> tuple[np.ndarray, str]:
    """A held-out byte buffer matching the run's own distribution."""
    if args.eval_npy:
        return np.load(args.eval_npy), f"--eval-npy {args.eval_npy}"
    fw = int(run_args.get("fineweb_bytes", 0))
    gb = int(run_args.get("gutenberg_bytes", 0))
    if fw > 0:
        from data_v5 import cache_path
        try:
            cand = cache_path(f"fineweb_{fw // 1_000_000}mb.eval.npy")
        except FileNotFoundError:
            cand = ROOT / "data/processed/v5cache" / f"fineweb_{fw // 1_000_000}mb.eval.npy"
        if cand.exists():
            return np.load(cand), f"held-out FineWeb eval buffer {cand.name}"
        if args.build_run_corpus:
            return _build_run_corpus(run_args, args), \
                f"held-out FineWeb eval buffer rebuilt from the run's own corpus " \
                f"(fineweb {fw:,} B, gutenberg {gb:,} B); --seed {args.seed} does NOT seed " \
                f"this buffer: it is the corpus constructor's own deterministic eval stream"
        raise SystemExit(f"no cached eval buffer at {cand}; pass one with --eval-npy, "
                         f"or --build-run-corpus to rebuild the run's own corpus")
    if gb > 0:
        from data_v5 import cache_path
        try:
            cand = cache_path(f"gutenberg_{gb // 1_000_000}mb.eval.npy")
        except FileNotFoundError:
            cand = ROOT / "data/processed/v5cache" / f"gutenberg_{gb // 1_000_000}mb.eval.npy"
        if not cand.exists():
            raise SystemExit(f"no cached eval buffer at {cand}; pass one with --eval-npy")
        return np.load(cand), f"held-out Gutenberg eval buffer {cand.name}"
    if run_args.get("prog_task"):
        # fresh programs are novel by construction (support ~1e9); seed sets the draw
        from prog_curriculum import ProgSource
        from synth_prog import DEFAULT_MODULI
        src = ProgSource(form=run_args.get("prog_form", "direct"), moduli=DEFAULT_MODULI,
                         max_depth=run_args.get("prog_max_depth", 8), seed=args.seed)
        return np.asarray(src.sample_bytes(args.bytes), dtype=np.uint8), \
            f"fresh program draws, seed {args.seed}"
    if run_args.get("curriculum_stage", -1) >= 0:
        from curriculum import CurriculumGen, GATE_PARTITION, STAGES
        gen = CurriculumGen(STAGES[run_args["curriculum_stage"]], GATE_PARTITION, seed=args.seed)
        return np.asarray(gen.sample_bytes(args.bytes), dtype=np.uint8), \
            f"GATE-partition (held-out operands) documents of stage " \
            f"{run_args['curriculum_stage']}, seed {args.seed}"
    raise SystemExit("cannot infer a held-out buffer for this checkpoint; use --eval-npy")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--bytes", type=int, default=65536,
                    help="fixed eval buffer size; the review asks for >= 64 KB")
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2,
                    help="windows per forward; must be >= 2 so `resample` swaps across "
                         "distinct sequences")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=999_999,
                    help="draw seed for synthetic buffers (prose uses the run's eval buffer)")
    ap.add_argument("--eval-npy", default=None)
    ap.add_argument("--build-run-corpus", action="store_true",
                    help="if the run's cached eval buffer is absent, rebuild the run's own "
                         "corpus (same MixedCorpus the trainer used) and take its eval stream")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.batch < 2:
        raise SystemExit("--batch must be >= 2 (resample rotates along the batch dimension)")
    dev = args.device if torch.cuda.is_available() else "cpu"

    run_dir = Path(args.ckpt).parent
    run_args = json.loads((run_dir / "config.json").read_text())["args"]
    ev, buf_desc = build_buffer(run_args, args)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    inner = model.stage0.child.child
    n_gates = int(inner.gate.shape[0])

    n_win_total = min(int(args.bytes), len(ev)) // args.block
    n_win = (n_win_total // args.batch) * args.batch
    assert n_win >= args.batch, f"buffer too small: {len(ev)} bytes"
    buf = np.asarray(ev[: n_win * args.block], dtype=np.int64)
    batches = [torch.from_numpy(buf[w * args.block:(w + args.batch) * args.block]
                                .reshape(args.batch, args.block)).to(dev)
               for w in range(0, n_win, args.batch)]
    print(f"checkpoint {args.ckpt} step {ck.get('step')}  gates={n_gates}")
    print(f"buffer: {buf_desc}; {n_win * args.block} bytes -> {n_win} windows of "
          f"{args.block} ({len(batches)} batches of {args.batch})\n")

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" \
        else __import__("contextlib").nullcontext()

    def per_window(model_for=None) -> np.ndarray:
        """Mean cross-entropy (nats) of each window."""
        m = model_for or model
        out = []
        with torch.no_grad(), amp:
            for x in batches:
                logits, _ = m(x)
                ce = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), x[:, 1:],
                                     reduction="none").mean(dim=1)
                out.extend(ce.float().cpu().tolist())
        return np.asarray(out)

    full = per_window()

    # 1. abl: replace out_norm so the inner contribution is exactly zero (as in training)
    class _Zero(torch.nn.Module):
        def forward(self, t):  # noqa: D102
            return torch.zeros_like(t)

    orig = inner.out_norm
    inner.out_norm = _Zero()
    try:
        abl = per_window()
    finally:
        inner.out_norm = orig

    # 2. gate_zero
    saved = inner.gate.detach().clone()
    with torch.no_grad():
        inner.gate.zero_()
    try:
        gz = per_window()
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved)

    # 3. compute: output := its input
    h = inner.register_forward_hook(lambda _m, inp, _o: inp[0])
    try:
        comp = per_window()
    finally:
        h.remove()

    # 4. resample: each sequence receives another sequence's inner output
    bs = args.batch
    h = inner.register_forward_hook(
        lambda _m, _i, o: o.roll(shifts=1, dims=0) if o.shape[0] == bs else o)
    try:
        res = per_window()
    finally:
        h.remove()

    def stats(vec: np.ndarray) -> dict:
        d = full - vec                                  # paired, per window; negative = helps
        sd = float(np.std(d, ddof=1))
        return {"loss": float(vec.mean()), "past_uniform_floor": bool(vec.mean() > UNIFORM_FLOOR),
                "delta_mean": float(d.mean()), "delta_std": sd,
                "delta_sem": sd / math.sqrt(len(d))}

    results = {"abl": stats(abl), "gate_zero": stats(gz), "compute": stats(comp),
               "resample": stats(res)}
    print(f"full model: {full.mean():.4f} nats ({full.mean() / math.log(2):.4f} bpb), "
          f"{n_win} windows; uniform floor {UNIFORM_FLOOR:.4f}\n")
    print(f"{'instrument':34} {'ablated loss':>13} {'delta (nats)':>13} {'SEM':>8}  note")
    names = {"abl": "abl      (zero inner output)", "gate_zero": "gate_zero(per-pass gates = 0)",
             "compute": "compute  (output := its input)", "resample": "resample (batch-rotated output)"}
    for k, v in results.items():
        note = "PAST UNIFORM FLOOR: decoder broke, not readable" if v["past_uniform_floor"] else ""
        print(f"{names[k]:34} {v['loss']:13.4f} {v['delta_mean']:+13.4f} "
              f"{v['delta_sem']:8.4f}  {note}")

    passes = None
    if n_gates > 1:
        curve = []
        for n in range(1, n_gates + 1):
            with torch.no_grad():
                inner.gate.zero_()
                inner.gate[:n].copy_(saved[:n])
            curve.append(per_window())
        with torch.no_grad():
            inner.gate.copy_(saved)
        passes = {"loss_by_n": {f"n{n + 1}": float(c.mean()) for n, c in enumerate(curve)},
                  "delta_vs_n1": {}}
        print("\npass curve on the fixed buffer (negative delta = extra passes help):")
        for n in range(1, n_gates):
            d = curve[n] - curve[0]
            sd = float(np.std(d, ddof=1))
            passes["delta_vs_n1"][f"n{n + 1}-n1"] = {
                "mean": float(d.mean()), "sem": sd / math.sqrt(len(d))}
            print(f"  n{n + 1} - n1 = {d.mean():+.5f} +- {sd / math.sqrt(len(d)):.5f} nats")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "ckpt": str(args.ckpt), "step": ck.get("step"), "buffer": buf_desc,
            "buffer_bytes": n_win * args.block, "n_windows": n_win, "units": "nats",
            "sign": "negative = the path helps", "seed": args.seed,
            "full_loss": float(full.mean()), "full_bpb": float(full.mean() / math.log(2)),
            "uniform_floor": UNIFORM_FLOOR, "results": results, "pass_curve": passes,
        }, indent=1) + "\n")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
