#!/usr/bin/env python3
"""Ambient NPC SFT trainer for 1-stage HNetV5ByteLM checkpoints.

Masks LM cross-entropy strictly to `completion + "\\n\\n"` bytes (using `\\n\\n`
as a uniform EOS terminator so multi-turn single `\\n` stays inside completions)
and masks router losses strictly to unpadded `doc_mask` bytes. Supports optional
FineWeb replay and dual held-out evaluation (`--eval-data` and `--gold-eval-data`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from moe import collect_moe_aux_loss  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402

LN2 = math.log(2)
EOS_SUFFIX = "\n\n"


def lr_at(step: int, total: int, warmup: int) -> float:
    if step <= warmup:
        return step / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode_ambient_row(row: dict) -> tuple[bytes, int, int, bytes, dict]:
    """Encode an ambient SFT row into (full_bytes, prompt_len, comp_len, comp_bytes, row)."""
    assert EOS_SUFFIX not in row["completion"], f"EOS delimiter {EOS_SUFFIX!r} found inside completion of {row['id']}"
    prompt_b = row["prompt"].encode("ascii")
    comp_b = (row["completion"] + EOS_SUFFIX).encode("ascii")
    full_b = prompt_b + comp_b
    return full_b, len(prompt_b), len(comp_b), comp_b, row


def collate_batch(
    items: list[tuple[bytes, int, int, bytes, dict]],
    block_size: int,
    device: torch.device,
    verify_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x[0]) for x in items)
    assert max_len <= block_size, f"row length {max_len} > block_size {block_size}"
    B = len(items)
    xs = torch.full((B, max_len), 10, dtype=torch.long)
    comp_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
    doc_mask = torch.zeros((B, max_len), dtype=torch.bool)

    for j, (full_b, p_len, c_len, _, _) in enumerate(items):
        n = len(full_b)
        xs[j, :n] = torch.tensor(list(full_b), dtype=torch.long)
        doc_mask[j, :n] = True
        comp_mask[j, p_len - 1 : p_len + c_len - 1] = True

    if verify_first:
        decoded0 = bytes(xs[0, 1:][comp_mask[0]].tolist())
        assert decoded0 == items[0][3], f"completion mask mismatch: {decoded0!r} != {items[0][3]!r}"

    return xs.to(device), comp_mask.to(device), doc_mask.to(device)


def build_eval_batches(
    rows: list[dict], batch_size: int, block_size: int, device: torch.device
) -> list[dict]:
    encoded = [encode_ambient_row(r) for r in rows]
    batches = []
    for i0 in range(0, len(encoded), batch_size):
        sub = encoded[i0 : i0 + batch_size]
        xs, cmask, dmask = collate_batch(sub, block_size, device, verify_first=(i0 == 0))
        batches.append({
            "xs": xs,
            "comp_mask": cmask,
            "doc_mask": dmask,
            "comp_lens": [x[2] for x in sub],
            "modes": [x[4]["mode"] for x in sub],
            "biomes": [x[4]["biome"] for x in sub],
        })
    return batches


@torch.no_grad()
def eval_ambient_nll(model: HNetV5ByteLM, batches: list[dict], dev_type: str) -> dict:
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev_type == "cuda" else nullcontext()
    row_nats: list[float] = []
    row_lens: list[int] = []
    row_modes: list[str] = []

    for b in batches:
        xs = b["xs"]
        with amp:
            logits, _ = model(xs)
        ce = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, 256),
            xs[:, 1:].reshape(-1),
            reduction="none",
        ).view(xs.shape[0], xs.shape[1] - 1)
        cm = b["comp_mask"]
        sums = (ce * cm).sum(dim=1)
        cnts = cm.sum(dim=1).clamp(min=1)
        row_nats.extend((sums / cnts).cpu().tolist())
        row_lens.extend(b["comp_lens"])
        row_modes.extend(b["modes"])

    nats = np.asarray(row_nats, dtype=np.float64)
    lens = np.asarray(row_lens, dtype=np.float64)
    wbpb = float(np.sum(nats * lens) / np.sum(lens) / LN2)
    mbpb = float(nats.mean() / LN2)
    sem_bpb = float(np.std(nats, ddof=1) / math.sqrt(len(nats)) / LN2) if len(nats) > 1 else 0.0

    by_mode_idx: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(row_modes):
        by_mode_idx[m].append(i)
    by_mode = {}
    for m, idxs in sorted(by_mode_idx.items()):
        mn = nats[idxs]
        ml = lens[idxs]
        by_mode[m] = {
            "n": len(idxs),
            "weighted_bpb": round(float(np.sum(mn * ml) / np.sum(ml) / LN2), 5),
            "mean_bpb": round(float(mn.mean() / LN2), 5),
        }

    return {
        "n": len(row_nats),
        "weighted_bpb": round(wbpb, 5),
        "mean_bpb": round(mbpb, 5),
        "sem_bpb": round(sem_bpb, 5),
        "by_mode": by_mode,
    }


def _fmt_modes(ev: dict) -> str:
    return " ".join(f"{m[:2]}={v['weighted_bpb']:.4f}" for m, v in sorted(ev["by_mode"].items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--gold-eval-data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--lr-mults", default="1.0,1.0,1.0")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--replay-frac", type=float, default=0.15)
    ap.add_argument("--replay-npy", default="data/processed/v5cache/fineweb_11500mb.train.npy")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-flex", action="store_true", help="Disable flex_attention/flex_kv_sharing for variable-length SFT")
    args = ap.parse_args()
    assert 0.0 <= args.replay_frac < 1.0, f"replay-frac must be in [0, 1), got {args.replay_frac}"

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    data_rng = random.Random(args.seed)
    replay_arr = None
    replay_rng = None
    if args.replay_frac > 0.0:
        replay_arr = np.load(args.replay_npy, mmap_mode="r")
        replay_rng = np.random.default_rng(args.seed + 7919)

    ck_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck_init)
    if args.no_flex:
        cfg.flex_attention = False
        cfg.flex_kv_sharing = False
    cfg.block_size = args.block_size
    cfg.lr_multipliers = tuple(float(x) for x in args.lr_mults.split(","))
    model = HNetV5ByteLM(cfg).to(dev)
    model.load_state_dict(ck_init["model"], strict=True)

    train_rows = load_jsonl(Path(args.train_data))
    eval_rows = load_jsonl(Path(args.eval_data))
    gold_rows = load_jsonl(Path(args.gold_eval_data)) if args.gold_eval_data else []

    encoded_train = [encode_ambient_row(r) for r in train_rows]
    eval_batches = build_eval_batches(eval_rows, args.eval_batch_size, args.block_size, dev)
    gold_batches = build_eval_batches(gold_rows, args.eval_batch_size, args.block_size, dev) if gold_rows else []

    n_par = model.n_params()
    config_rec = {
        "args": vars(args),
        "hcfg": asdict(cfg),
        "n_params": n_par,
        "init_from": args.init_from,
        "init_step": ck_init.get("step"),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "gold_eval_rows": len(gold_rows),
        "eos_suffix": EOS_SUFFIX,
        "git_commit": _git_commit(),
    }
    (out / "config.json").write_text(json.dumps(config_rec, indent=2) + "\n")
    print(
        f"sft_ambient: init={args.init_from} ({n_par/1e6:.2f}M params, L={cfg.inner_layers}, "
        f"R={cfg.inner_loops}, train={len(train_rows)}, eval={len(eval_rows)}, gold={len(gold_rows)}) -> {out}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        model.param_groups(args.lr, args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    for g in opt.param_groups:
        g["_mult"] = g["lr"] / args.lr

    warmup = int(args.steps * args.warmup_frac)
    use_amp = dev.type == "cuda"
    log_f = (out / "log.jsonl").open("w")

    indices: list[int] = []
    pos = 0

    def next_batch_items(n_items: int):
        nonlocal indices, pos
        out_items = []
        while len(out_items) < n_items:
            if pos >= len(indices):
                indices = list(range(len(encoded_train)))
                data_rng.shuffle(indices)
                pos = 0
            take = min(n_items - len(out_items), len(indices) - pos)
            out_items.extend(encoded_train[i] for i in indices[pos : pos + take])
            pos += take
        return out_items

    def run_all_evals() -> tuple[dict, dict | None]:
        model.eval()
        ev_gen = eval_ambient_nll(model, eval_batches, dev.type)
        ev_gold = eval_ambient_nll(model, gold_batches, dev.type) if gold_batches else None
        model.train()
        return ev_gen, ev_gold

    ev_gen0, ev_gold0 = run_all_evals()
    gold_msg = f" | gold_bpb={ev_gold0['weighted_bpb']:.5f} ({_fmt_modes(ev_gold0)})" if ev_gold0 else ""
    print(
        f"  step      0 eval_gen_bpb={ev_gen0['weighted_bpb']:.5f} ({_fmt_modes(ev_gen0)}){gold_msg}",
        flush=True,
    )
    log_f.write(json.dumps({"step": 0, "eval_gen": ev_gen0, "eval_gold": ev_gold0}) + "\n")
    log_f.flush()

    best_bpb = ev_gen0["weighted_bpb"]
    best_step = 0
    best_ckpt = out / "ckpt_best.pt"
    torch.save({
        "model": model.state_dict(),
        "step": 0,
        "eval_gen_bpb": best_bpb,
        "eval_gold_bpb": ev_gold0["weighted_bpb"] if ev_gold0 else None,
        "hcfg": asdict(cfg),
        "args": vars(args),
        "n_params": n_par,
    }, best_ckpt)

    t0 = time.time()
    last_t = t0
    acc_lm = acc_rt = acc_fw = 0.0
    n_fw_steps = 0
    keeps: list[float] = []
    last_ev_gen = ev_gen0
    last_ev_gold = ev_gold0

    model.train()
    for step in range(1, args.steps + 1):
        lr = args.lr * lr_at(step, args.steps, warmup)
        for g in opt.param_groups:
            g["lr"] = lr * g["_mult"]

        k_replay = 0
        if replay_arr is not None:
            exact_k = args.batch_size * args.replay_frac
            k_replay = int(exact_k) + (1 if replay_rng.random() < (exact_k - int(exact_k)) else 0)
            k_replay = min(k_replay, args.batch_size - 1)
        n_sft = args.batch_size - k_replay
        batch_items = next_batch_items(n_sft)
        xs_sft, cmask_sft, dmask_sft = collate_batch(
            batch_items, args.block_size, dev, verify_first=(step == 1)
        )

        if k_replay > 0:
            max_len = xs_sft.shape[1]
            starts = replay_rng.integers(0, len(replay_arr) - max_len, size=k_replay)
            fw_np = np.stack([replay_arr[int(s) : int(s) + max_len] for s in starts], axis=0).astype(np.int64)
            xs_fw = torch.from_numpy(fw_np).to(dev)
            dmask_fw = torch.ones((k_replay, max_len), dtype=torch.bool, device=dev)
            xs = torch.cat([xs_sft, xs_fw], dim=0)
            dmask = torch.cat([dmask_sft, dmask_fw], dim=0)
        else:
            xs = xs_sft
            dmask = dmask_sft

        with torch.autocast("cuda" if use_amp else "cpu",
                            dtype=torch.bfloat16 if use_amp else torch.float32,
                            enabled=use_amp):
            logits, _ = model(xs)

        ce = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, 256),
            xs[:, 1:].reshape(-1),
            reduction="none",
        ).view(args.batch_size, xs.shape[1] - 1)
        loss_sft = ce[:n_sft][cmask_sft].mean()
        if k_replay > 0:
            loss_fw = ce[n_sft:].mean()
            loss_lm = (1.0 - args.replay_frac) * loss_sft + args.replay_frac * loss_fw
            acc_fw += float(loss_fw.item())
            n_fw_steps += 1
        else:
            loss_lm = loss_sft

        p0, b0 = model.router_ios[0]
        p0_v = p0[dmask]
        b0_v = b0[dmask]
        b_ste_v = b0_v.detach() + p0_v - p0_v.detach()
        loss_rt = (
            cfg.ratio_loss_weight * load_balancing_loss(
                p0_v.unsqueeze(0), b0_v.unsqueeze(0), cfg.stage0_downsample_factor
            )
            + 0.5 * chunk_rate_loss(b_ste_v.mean(), 1.0 / cfg.stage0_downsample_factor)
        )
        total = loss_lm + loss_rt
        moe_aux = collect_moe_aux_loss(model)
        if moe_aux is not None:
            total = total + moe_aux
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc_lm += float(loss_sft.item())
        acc_rt += float(loss_rt.item())
        keeps.append(float(b0_v.float().mean().item()))

        if step % args.log_every == 0 or step == args.steps:
            dt = max(time.time() - last_t, 1e-9)
            last_t = time.time()
            n_win = args.log_every if step % args.log_every == 0 else (step % args.log_every)
            rec = {
                "step": step,
                "train_ambient_bpb": round((acc_lm / n_win) / LN2, 5),
                "loss_router": round(acc_rt / n_win, 4),
                "keep0": round(float(np.mean(keeps)), 4),
                "lr": lr,
                "it_per_s": round(n_win / dt, 2),
            }
            if n_fw_steps > 0:
                rec["train_replay_bpb"] = round((acc_fw / n_fw_steps) / LN2, 5)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            rep_s = f" replay_bpb={rec['train_replay_bpb']:.4f}" if "train_replay_bpb" in rec else ""
            print(
                f"step {step:5d}/{args.steps} train_bpb={rec['train_ambient_bpb']:.4f}{rep_s} "
                f"keep0={rec['keep0']:.3f} lr={lr:.2e} {rec['it_per_s']:.2f} it/s",
                flush=True,
            )
            acc_lm = acc_rt = acc_fw = 0.0
            n_fw_steps = 0
            keeps.clear()

        if step % args.eval_every == 0 or step == args.steps:
            last_ev_gen, last_ev_gold = run_all_evals()
            wbpb = last_ev_gen["weighted_bpb"]
            improved = wbpb < best_bpb
            if improved:
                best_bpb = wbpb
                best_step = step
                torch.save({
                    "model": model.state_dict(),
                    "step": step,
                    "eval_gen_bpb": best_bpb,
                    "eval_gold_bpb": last_ev_gold["weighted_bpb"] if last_ev_gold else None,
                    "hcfg": asdict(cfg),
                    "args": vars(args),
                    "n_params": n_par,
                }, best_ckpt)
            ev_rec = {
                "step": step,
                "eval_gen": last_ev_gen,
                "eval_gold": last_ev_gold,
                "best_bpb": best_bpb,
                "best_step": best_step,
            }
            log_f.write(json.dumps(ev_rec) + "\n")
            log_f.flush()
            mark = " *BEST*" if improved else ""
            g_str = (
                f" | gold={last_ev_gold['weighted_bpb']:.5f} ({_fmt_modes(last_ev_gold)})"
                if last_ev_gold
                else ""
            )
            print(
                f"  EVAL step {step:5d}: gen={wbpb:.5f} ({_fmt_modes(last_ev_gen)}){g_str} "
                f"best={best_bpb:.5f}@{best_step}{mark}",
                flush=True,
            )

    final_ckpt = out / "ckpt_final.pt"
    torch.save({
        "model": model.state_dict(),
        "step": args.steps,
        "eval_gen_bpb": last_ev_gen["weighted_bpb"],
        "eval_gold_bpb": last_ev_gold["weighted_bpb"] if last_ev_gold else None,
        "best_bpb": best_bpb,
        "best_step": best_step,
        "hcfg": asdict(cfg),
        "args": vars(args),
        "n_params": n_par,
    }, final_ckpt)
    log_f.close()
    print(f"\nDone in {(time.time() - t0)/60:.1f} min -> {out} (best={best_bpb:.5f} at step {best_step})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
