#!/usr/bin/env python3
"""Work Package 1 zero-training diagnostics for 1-stage v13/v14 checkpoints.

Part A: Full per-pass curve (R = 1..R_max) on Arm D using the fixed 64 KB FineWeb
eval buffer, paired with `probe_pass_norms.measure_pass_norms` and gate telemetry.

Part B: 1-stage novel entity handling on A-wn, D, and B:
  1. Paired `probes_v5.name_split` (word_stage0 vs name_stage0) + boundary dumps.
  2. `probes_v5.recall_probe` at distances (200, 500, 1000) under bf16 autocast.
  3. §5c mention 1..5 surprise curve + continuation re-emission (6 seeds/name, n=18/cat).

Usage:
    uv run python experiments/train/probe_v13_diag.py --out-dir runs/v13-step3/wp1
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402
from probe_pass_norms import measure_pass_norms  # noqa: E402
from probes_v5 import CAP9, FACTS, name_split, recall_probe  # noqa: E402

UNIFORM_FLOOR = math.log(256)
LN2 = math.log(2)

NAMES = {
    "familiar": [b"Elizabeth", b"Jonathan", b"Charlotte"],
    "invented": [b"Vaelthorn", b"Mirielle", b"Kaelen"],
    "nonsense": [b"Kvrnnthq", b"Zhaaqel", b"Pxbmvtr"],
}

MENTION_TPL = (
    b"The stranger called himself %s. %s had come from the north, and %s was "
    b"afraid. Nobody had heard of %s before, yet %s spoke as though we knew him. "
)
REEMIT_TPL = (
    b"%s said that %s would arrive before dawn, and %s waited all night for %s "
    b"to come."
)


def load_strict_model(ckpt_path: str, device: str) -> tuple[HNetV5ByteLM, dict]:
    """Load an HNetV5ByteLM checkpoint with strict=True verification."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, ck


@torch.no_grad()
def run_arm_d_pass_curve(
    ckpt_d: str, eval_npy: Path, out_path: Path, device: str,
    n_bytes: int = 65536, block: int = 2048, batch: int = 2,
) -> dict:
    """Measure per-pass NLL/bpb, adjacent/cumulative deltas, and pass norms on Arm D."""
    model, ck = load_strict_model(ckpt_d, device)
    inner = model.inner
    r_max = int(inner.gate.shape[0])
    ev = np.load(eval_npy, mmap_mode="r")
    n_win_total = min(n_bytes, len(ev)) // block
    n_win = (n_win_total // batch) * batch
    buf = np.asarray(ev[: n_win * block], dtype=np.int64)
    batches = [
        torch.from_numpy(buf[w * block : (w + batch) * block].reshape(batch, block)).to(device)
        for w in range(0, n_win, batch)
    ]

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    per_pass_wins: dict[int, np.ndarray] = {}
    try:
        for r in range(1, r_max + 1):
            inner._passes_override = r
            wins = []
            with amp:
                for xb in batches:
                    logits, _ = model(xb)
                    ce = F.cross_entropy(
                        logits[:, :-1].float().transpose(1, 2),
                        xb[:, 1:],
                        reduction="none",
                    ).mean(dim=1)
                    wins.extend(ce.float().cpu().tolist())
            per_pass_wins[r] = np.asarray(wins, dtype=np.float64)
    finally:
        inner._passes_override = None

    # Sanity check against committed probe_abl_64k.json full_loss
    ref_abl_path = Path(ckpt_d).parent / "probe_abl_64k.json"
    ref_full_loss = None
    if ref_abl_path.exists():
        ref_full_loss = float(json.loads(ref_abl_path.read_text())["full_loss"])
        diff = abs(float(per_pass_wins[r_max].mean()) - ref_full_loss)
        assert diff <= 5e-4, f"R={r_max} loss {per_pass_wins[r_max].mean():.6f} != ref {ref_full_loss:.6f} (diff={diff:.6f})"

    pass_norms = measure_pass_norms(model, batches[0], device)
    loop_inst = model.loop_instrument()
    norm_by_pass = {p["pass"]: p for p in pass_norms["passes"]}

    passes_summary = []
    for r in range(1, r_max + 1):
        arr = per_pass_wins[r]
        mean_nats = float(arr.mean())
        sem_nats = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
        row = {
            "pass": r,
            "loss_nats": round(mean_nats, 6),
            "bpb": round(mean_nats / LN2, 6),
            "sem_nats": round(sem_nats, 6),
            "gate_abs_mean": loop_inst["gate_means"][r - 1],
            "gate_corr_vs_0": 1.0 if r == 1 else loop_inst["gate_corr_vs_0"][r - 2],
            **{k: norm_by_pass[r][k] for k in ("step_rms", "m_rms", "cos_prev", "cos_step", "rel_move")},
        }
        if r > 1:
            adj = per_pass_wins[r] - per_pass_wins[r - 1]
            adj_mean = float(adj.mean())
            adj_sem = float(np.std(adj, ddof=1) / math.sqrt(len(adj)))
            cum = per_pass_wins[r] - per_pass_wins[1]
            cum_mean = float(cum.mean())
            cum_sem = float(np.std(cum, ddof=1) / math.sqrt(len(cum)))
            row.update({
                "adj_delta_nats": round(adj_mean, 6),
                "adj_delta_sem": round(adj_sem, 6),
                "adj_z": round(adj_mean / max(adj_sem, 1e-12), 2),
                "adj_delta_bpb": round(adj_mean / LN2, 6),
                "cum_delta_nats": round(cum_mean, 6),
                "cum_delta_sem": round(cum_sem, 6),
            })
        passes_summary.append(row)

    payload = {
        "ckpt": ckpt_d,
        "step": ck.get("step"),
        "buffer": str(eval_npy),
        "buffer_bytes": n_win * block,
        "n_windows": n_win,
        "uniform_floor": UNIFORM_FLOOR,
        "ref_probe_abl_full_loss": ref_full_loss,
        "init_rms": pass_norms["init_rms"],
        "loop_pos_rms": loop_inst["loop_pos_rms"],
        "caveat": (
            f"Fixed-R={r_max} truncation via inner._passes_override: early exit mixes lost "
            f"pass compute with readout distribution mismatch relative to R={r_max} training."
        ),
        "passes": passes_summary,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


@torch.no_grad()
def mention_surprise_curve(model: HNetV5ByteLM, name: bytes, device: str) -> list[float]:
    """Mean per-byte surprise (bytes 1..len-1) across mentions 1..5 under bf16 autocast."""
    p = MENTION_TPL.replace(b"%s", name)
    ids = torch.tensor(list(p), dtype=torch.long, device=device)[None]
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    with amp:
        logits, _ = model(ids)
    lp = F.log_softmax(logits.float(), -1)[0]
    pos, start = [], 0
    while True:
        i = p.find(name, start)
        if i < 0:
            break
        pos.append(i)
        start = i + len(name)
    return [
        float(np.mean([-lp[q + j - 1, p[q + j]].item() for j in range(1, len(name))]))
        for q in pos
    ]


@torch.no_grad()
def reemission_eval(
    model: HNetV5ByteLM, name: bytes, device: str, n_seeds: int = 6,
    n_bytes: int = 160, temp: float = 0.8, top_p: float = 0.95,
) -> tuple[int, int, list[dict]]:
    """Sample continuations via full-forward bf16 autocast and count exact name re-emissions."""
    p = REEMIT_TPL.replace(b"%s", name)
    ids = torch.tensor(list(p), dtype=torch.long, device=device)[None]
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    hits = 0
    samples = []
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        out = ids.clone()
        for _ in range(n_bytes):
            ctx = out[:, -1024:]
            with amp:
                logits, _ = model(ctx)
            lg = logits[:, -1, :].float() / temp
            pr = torch.softmax(lg, -1)
            sp, si = torch.sort(pr, descending=True, dim=-1)
            c = torch.cumsum(sp, -1)
            keep = (c - sp) < top_p
            keep[..., 0] = True
            pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
            pr = pr / pr.sum(-1, keepdim=True)
            out = torch.cat([out, torch.multinomial(pr, 1)], 1)
        gen = out[0, ids.shape[1]:].to(torch.uint8).cpu().numpy().tobytes()
        hit = name in gen
        hits += int(hit)
        samples.append({
            "seed": seed,
            "hit": hit,
            "continuation": gen.decode("utf-8", "replace"),
        })
    return hits, n_seeds, samples


@torch.no_grad()
def boundary_dumps(
    model: HNetV5ByteLM, docs: list[bytes], device: str, n_dumps: int = 2
) -> list[dict]:
    """Dump Stage-0 boundary strings (`|` before boundary bytes) around substituted Vaelthorn."""
    dumps = []
    for d in docs:
        w = d[:1024]
        matches = list(CAP9.finditer(w))
        if not matches:
            continue
        p = matches[0].start()
        if w[p : p + 9] == b"Vaelthorn":
            continue
        mod = w[:p] + b"Vaelthorn" + w[p + 9 :]
        x = torch.tensor([list(w), list(mod)], dtype=torch.long, device=device)
        b0, _ = model.chunk_boundaries(x)
        b0 = b0.cpu().tolist()
        lo = max(0, p - 30)
        hi = min(len(w), p + 9 + 30)

        def _render(seq: bytes, bmask: list[float]) -> str:
            return "".join(
                ("|" + chr(c) if (bmask[idx] > 0.5 and 32 <= c < 127)
                 else (chr(c) if 32 <= c < 127 else f"\\x{c:02x}"))
                for idx, c in zip(range(lo, hi), seq[lo:hi])
            )

        dumps.append({
            "orig_word": w[p : p + 9].decode("ascii", "replace"),
            "orig_marked": _render(w, b0[0]),
            "vaelthorn_marked": _render(mod, b0[1]),
        })
        if len(dumps) >= n_dumps:
            break
    return dumps


def run_entity_diagnostics(
    ckpts: dict[str, str], eval_npy: Path, out_path: Path, device: str
) -> dict:
    """Run Stage-0 name split, recall probe, mention 1..5 curve, and re-emission across arms."""
    ev = np.load(eval_npy, mmap_mode="r")
    raw_2mb = bytes(np.asarray(ev[: 2 * 1024 * 1024], dtype=np.uint8).tolist())
    docs = [raw_2mb[i : i + 4096] for i in range(0, len(raw_2mb) - 4096 + 1, 4096)]
    filler = bytes(np.asarray(ev[:2000], dtype=np.uint8).tolist())

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    arms_out = {}
    for arm, ckpt_path in ckpts.items():
        model, ck = load_strict_model(ckpt_path, device)
        ns = name_split(model, docs, device, n_windows=32, window=1024, max_subs=4, seed=0)
        dumps = boundary_dumps(model, docs, device, n_dumps=2)
        with amp:
            rec = recall_probe(model, filler, device, facts=FACTS, distances=(200, 500, 1000))

        mention = {}
        vaelthorn_curve = None
        for kind, names in NAMES.items():
            curves = [mention_surprise_curve(model, nm, device) for nm in names]
            arr = np.asarray(curves, dtype=np.float64)
            mean = arr.mean(axis=0)
            mention[kind] = {
                "curve": [round(float(v), 4) for v in mean],
                "first": round(float(mean[0]), 4),
                "fifth": round(float(mean[4]), 4),
                "fall_x": round(float(mean[0] / max(mean[4], 1e-9)), 2),
            }
            if kind == "invented":
                vaelthorn_curve = [round(float(v), 4) for v in curves[0]]
        mention["vaelthorn_only"] = {
            "curve": vaelthorn_curve,
            "first": vaelthorn_curve[0],
            "fifth": vaelthorn_curve[4],
        }

        reemit = {}
        vaelthorn_samples = []
        for kind, names in NAMES.items():
            tot_h = tot_n = 0
            per_name = {}
            for nm in names:
                h, n, smp = reemission_eval(model, nm, device, n_seeds=6, n_bytes=160, temp=0.8, top_p=0.95)
                tot_h += h
                tot_n += n
                per_name[nm.decode("ascii")] = {"hits": h, "n": n}
                if nm == b"Vaelthorn":
                    vaelthorn_samples = smp[:3]
            reemit[kind] = {
                "hits": tot_h,
                "n": tot_n,
                "rate": round(tot_h / max(tot_n, 1), 4),
                "per_name": per_name,
            }

        arms_out[arm] = {
            "ckpt": ckpt_path,
            "step": ck.get("step"),
            "n_params": model.n_params(),
            "name_split": ns,
            "boundary_dumps": dumps,
            "recall_probe": rec,
            "mention_1_to_5": mention,
            "re_emission": reemit,
            "vaelthorn_raw_continuations": vaelthorn_samples,
        }
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "eval_npy": str(eval_npy),
        "mention_template": MENTION_TPL.decode("ascii"),
        "reemission_template": REEMIT_TPL.decode("ascii"),
        "arms": arms_out,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-awn", default="runs/v13-ov-d384-L1-R1-wnorm/ckpt_0015000.pt")
    ap.add_argument("--ckpt-d", default="runs/v13-ov-d384-L1-R6-wnorm/ckpt_0015000.pt")
    ap.add_argument("--ckpt-b", default="runs/v13-ov-d384-L6-R1/ckpt_0015000.pt")
    ap.add_argument("--eval-npy", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    ap.add_argument("--out-dir", default="runs/v13-step3/wp1")
    ap.add_argument("--pass-curve-only", action="store_true")
    ap.add_argument("--entity-only", action="store_true")
    ap.add_argument("--entity-ckpts", nargs="+", default=None, help="label=path pairs for --entity-only")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    eval_npy = Path(args.eval_npy)

    if args.entity_only:
        if not args.entity_ckpts or not args.out:
            raise SystemExit("--entity-only requires --entity-ckpts and --out")
        ckpts = {}
        for spec in args.entity_ckpts:
            if "=" not in spec:
                raise SystemExit(f"expected label=path in --entity-ckpts, got {spec!r}")
            lbl, path = spec.split("=", 1)
            ckpts[lbl.strip()] = path.strip()
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"=== Single-corpus entity diagnostics ({eval_npy}) ===")
        ent = run_entity_diagnostics(ckpts, eval_npy, out_path, dev)
        for arm, d in ent["arms"].items():
            ns = d["name_split"]
            rec500 = d["recall_probe"]["500"]
            inv_m = d["mention_1_to_5"]["invented"]
            re_inv = d["re_emission"]["invented"]
            vt_hits = re_inv["per_name"]["Vaelthorn"]
            print(
                f"  {arm:8s}: word0={ns['word_stage0']:.3f} name0={ns['name_stage0']:.3f} (n={ns['n']}) | "
                f"recall500={rec500['margin']:+.4f} | inv m1->m5={inv_m['first']:.3f}->{inv_m['fifth']:.3f} | "
                f"reemit_inv={re_inv['hits']}/{re_inv['n']} (Vaelthorn={vt_hits['hits']}/{vt_hits['n']})"
            )
        print(f"Saved entity diagnostics to {out_path}")
        return 0

    if args.pass_curve_only:
        if not args.ckpt or not args.out:
            raise SystemExit("--pass-curve-only requires --ckpt and --out")
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"=== Single-checkpoint per-pass curve: {args.ckpt} ===")
        pc = run_arm_d_pass_curve(args.ckpt, eval_npy, out_path, dev)
        for row in pc["passes"]:
            adj = (f"  adj={row['adj_delta_nats']:+.5f}+-{row['adj_delta_sem']:.5f} (z={row['adj_z']:+.1f})"
                   if "adj_delta_nats" in row else "  (baseline pass 1)")
            print(
                f"  R={row['pass']}: {row['loss_nats']:.5f} nats ({row['bpb']:.5f} bpb) | "
                f"step_rms={row['step_rms']:.3f} m_rms={row['m_rms']:.3f} cos_prev={row['cos_prev']:.4f}{adj}"
            )
        print(f"Saved pass curve to {out_path}")
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Part A: Arm D per-pass curve (R = 1..6) ===")
    pc = run_arm_d_pass_curve(args.ckpt_d, eval_npy, out_dir / "arm_d_pass_curve.json", dev)
    for row in pc["passes"]:
        adj = (f"  adj={row['adj_delta_nats']:+.5f}+-{row['adj_delta_sem']:.5f} (z={row['adj_z']:+.1f})"
               if "adj_delta_nats" in row else "  (baseline pass 1)")
        print(
            f"  R={row['pass']}: {row['loss_nats']:.5f} nats ({row['bpb']:.5f} bpb) | "
            f"step_rms={row['step_rms']:.3f} m_rms={row['m_rms']:.3f} cos_prev={row['cos_prev']:.4f}{adj}"
        )

    print("\n=== Part B: 1-stage novel entity handling (A-wn, D, B) ===")
    ent = run_entity_diagnostics(
        {"A-wn": args.ckpt_awn, "D": args.ckpt_d, "B": args.ckpt_b},
        eval_npy,
        out_dir / "entity_handling.json",
        dev,
    )
    for arm, d in ent["arms"].items():
        ns = d["name_split"]
        rec500 = d["recall_probe"]["500"]
        inv_m = d["mention_1_to_5"]["invented"]
        re_inv = d["re_emission"]["invented"]
        vt_hits = re_inv["per_name"]["Vaelthorn"]
        print(
            f"  {arm:4s}: word0={ns['word_stage0']:.3f} name0={ns['name_stage0']:.3f} (n={ns['n']}) | "
            f"recall500={rec500['margin']:+.4f} | inv m1->m5={inv_m['first']:.3f}->{inv_m['fifth']:.3f} | "
            f"reemit_inv={re_inv['hits']}/{re_inv['n']} (Vaelthorn={vt_hits['hits']}/{vt_hits['n']})"
        )
    print(f"\nSaved WP1 outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
