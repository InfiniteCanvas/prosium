#!/usr/bin/env python3
"""v11 (external review §4D): extend a trained R=1 checkpoint to R passes, exactly.

The review's point about how to add passes: "copy `gate[0]` and `loop_pos[0]` from the
checkpoint, zero-init `gate[1:]` ... Assert the loss at the first resumed step equals the
checkpoint's - the new passes are an exact no-op by construction, so any difference is a bug."

That assertion is the whole instrument. If it holds, the added passes can only *open* if they
pay, which is why the zero-gate problem (gate 0.02 -> 2% gradient, measured earlier) does not
recur here: pass 1 keeps its full gradient and the new passes start as an exact identity.

This performs the surgery and verifies the no-op. Training is then resumed with
`--random-passes 1,N` so the pass curve is an in-distribution measurement rather than an
ablation.

Usage:
    .venv/bin/python experiments/train/extend_passes.py \
        runs/v10-a/ckpt_0005000.pt --passes 3 --out runs/v11/ckpt_r3_init.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    old_cfg = build_cfg(ck)
    R_old = int(old_cfg.inner_loops)
    if args.passes <= R_old:
        raise SystemExit(f"checkpoint already has R={R_old}; nothing to extend")

    old = HNetV5ByteLM(old_cfg).to(dev)
    old.load_state_dict(ck["model"], strict=False)
    old.eval()

    new_cfg = replace(old_cfg, inner_loops=args.passes)
    new = HNetV5ByteLM(new_cfg).to(dev)
    # gate and loop_pos are sized by the pass count, so they cannot load by shape into the
    # wider loop - they are copied slot by slot below. Everything else must load exactly.
    sd = {k: v for k, v in ck["model"].items()
          if not (k.endswith("gate") or k.endswith("loop_pos"))}
    missing, unexpected = new.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not (k.endswith("gate") or k.endswith("loop_pos"))]
    print(f"R {R_old} -> {args.passes}; loading the checkpoint into the wider loop")
    print(f"  missing apart from the per-pass buffers: {missing or 'none'}")
    print(f"  unexpected: {list(unexpected) or 'none'}")
    if missing:
        raise SystemExit(f"unexpected missing weights: {missing}")

    inner_new = new.stage0.child.child
    inner_old = old.stage0.child.child
    with torch.no_grad():
        # passes 1..R_old keep exactly what they trained with
        inner_new.gate[:R_old].copy_(inner_old.gate[:R_old])
        inner_new.loop_pos[:R_old].copy_(inner_old.loop_pos[:R_old])
        # the new passes start as an exact no-op
        inner_new.gate[R_old:].zero_()
    print(f"  gate[0:{R_old}] copied = {inner_new.gate[:R_old].tolist()}")
    print(f"  gate[{R_old}:] zeroed  = {inner_new.gate[R_old:].tolist()}")

    # ---- the assertion the review asks for
    run_args = json.loads((Path(args.ckpt).parent / "config.json").read_text())["args"]
    fw = int(run_args.get("fineweb_bytes", 0))
    cand = ROOT / "data/processed/v5cache" / f"fineweb_{fw // 1_000_000}mb.eval.npy"
    ev = np.load(cand)
    x = torch.from_numpy(np.asarray(ev[:2048], dtype=np.int64)).unsqueeze(0).to(dev)

    def loss_at(model, R):
        """Loss with exactly R passes; the remaining gates masked to zero, so a wider loop
        can be compared against a narrower one on identical weights."""
        model.eval()
        inner = model.stage0.child.child
        save = inner.gate.data.clone()
        inner.gate.data = torch.cat([save[:R], torch.zeros_like(save[R:])])
        try:
            with torch.no_grad():
                lg, _ = model(x)
        finally:
            inner.gate.data = save
        return F.cross_entropy(lg[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)).item()

    l_old = loss_at(old, R_old)
    l_new = loss_at(new, args.passes)
    d = abs(l_new - l_old)
    print(f"\n  loss at R={R_old} (original checkpoint) : {l_old:.8f}")
    print(f"  loss at R={args.passes} (extended, gates zero) : {l_new:.8f}")
    print(f"  |difference| = {d:.3e}")
    # review 4: the no-op output used to exist only in a doc; archive it. Note the check is
    # near-tautological (m + 0 * delta): it would catch a mis-copied gate[0] larger than the
    # tolerance, but not a wrong loop_pos[0] (a fixed-seed buffer, identical by construction).
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    (Path(args.out).parent / "noop_check.json").write_text(json.dumps(
        {"source_ckpt": str(args.ckpt), "R_old": R_old, "R_new": args.passes,
         "loss_old": l_old, "loss_new": l_new, "abs_diff": d, "tolerance": 1e-4,
         "passed": d <= 1e-4, "window": "first 2048 bytes of the eval buffer"}, indent=1) + "\n")
    if d > 1e-4:
        print("\nFAIL: adding zero-gated passes changed the loss. That is a bug - a zero gate")
        print("must be an exact no-op. Do not train this checkpoint.")
        return 1
    print("\nPASS: the new passes are an exact no-op. They can only open if they pay.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # review 4: also write hcfg, so build_cfg(ck) works, and say plainly what is NOT carried
    # over: the optimiser moments (a resume starts AdamW from zero) and the RNG states.
    torch.save({"model": new.state_dict(), "step": ck.get("step"), "args": ck.get("args"),
                "hcfg": asdict(new_cfg),
                "extended_from": str(args.ckpt), "R_before": R_old}, args.out)
    (Path(args.out).parent / "config.json").write_text(json.dumps(
        {"args": {**run_args, "inner_loops": args.passes,
                        "random_passes": f"1,{args.passes}"}}, indent=1))
    print(f"\nwrote {args.out}")
    print(f"resume with: --resume {args.out} --random-passes 1,{args.passes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())