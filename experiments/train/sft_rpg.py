#!/usr/bin/env python3
"""Matched-budget RPG NPC SFT trainer for 1-stage HNetV5ByteLM checkpoints.

Masks LM cross-entropy strictly to every turn's `reply + "\\n"` bytes and router
losses strictly to unpadded `doc_mask` bytes. Evaluates held-out bark-only bpb on
all 540 eval rows every `--eval-every` steps and saves `ckpt_best.pt`.

Usage:
    uv run python experiments/train/sft_rpg.py \
        --init-from runs/v13-ov-d384-L1-R6-wnorm/ckpt_0015000.pt \
        --train-data runs/v13-step3/rpg_data/rpg_train.jsonl \
        --eval-data runs/v13-step3/rpg_data/rpg_eval.jsonl \
        --out runs/v13-step3/sft-D
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from eval_rpg_barks import encode_eval_batches, eval_nll_pass, load_jsonl  # noqa: E402
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from moe import collect_moe_aux_loss  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402

LN2 = math.log(2)


def lr_at(step: int, total: int, warmup: int) -> float:
    if step <= warmup:
        return step / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def encode_train_row(row: dict) -> tuple[bytes, list[tuple[int, int]], bytes]:
    """Encode a training row into (full_bytes, reply_byte_spans, expected_concat_replies)."""
    header_lines = [f"### role: {row['role']}", f"### voice: {', '.join(row['traits'])}"]
    for line in row["prompt"].splitlines():
        if line.startswith("### said: "):
            header_lines.append(line)
    buf = bytearray(("\n".join(header_lines) + "\n").encode("ascii"))
    spans: list[tuple[int, int]] = []
    expected_replies = bytearray()
    for t in row["turns"]:
        turn_prompt = (
            f"### player: {t['player']}\n"
            f"### intent: {t['intent']}\n"
            f"### facts: {t['facts']}\n"
            f"### reply: "
        ).encode("ascii")
        buf.extend(turn_prompt)
        start = len(buf)
        turn_reply = (t["reply"] + "\n").encode("ascii")
        buf.extend(turn_reply)
        end = len(buf)
        spans.append((start, end))
        expected_replies.extend(turn_reply)
    full_b = bytes(buf)
    assert full_b.decode("ascii") == row["text"], "encoded text mismatch"
    return full_b, spans, bytes(expected_replies)


def collate_train_batch(
    items: list[tuple[bytes, list[tuple[int, int]], bytes]],
    block_size: int, device: torch.device, verify_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(b) for b, _, _ in items)
    assert max_len <= block_size, f"row length {max_len} > block_size {block_size}"
    B = len(items)
    xs = torch.full((B, max_len), 10, dtype=torch.long)
    reply_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
    doc_mask = torch.zeros((B, max_len), dtype=torch.bool)

    for j, (full_b, spans, _) in enumerate(items):
        n = len(full_b)
        xs[j, :n] = torch.tensor(list(full_b), dtype=torch.long)
        doc_mask[j, :n] = True
        for s, e in spans:
            reply_mask[j, s - 1 : e - 1] = True

    if verify_first:
        decoded0 = bytes(xs[0, 1:][reply_mask[0]].tolist())
        assert decoded0 == items[0][2], f"reply mask mismatch: {decoded0!r} != {items[0][2]!r}"

    return xs.to(device), reply_mask.to(device), doc_mask.to(device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--train-data", default="runs/v13-step3/rpg_data/rpg_train.jsonl")
    ap.add_argument("--eval-data", default="runs/v13-step3/rpg_data/rpg_eval.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2250)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=18)
    ap.add_argument("--block-size", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lr-mults", default="1.0,1.0,1.0")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--replay-frac", type=float, default=0.0)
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
    encoded_train = [encode_train_row(r) for r in train_rows]
    eval_batches = encode_eval_batches(eval_rows, args.eval_batch_size, str(dev.type))
    eval_target_lens = np.asarray([len(r["target"].encode("ascii")) + 1 for r in eval_rows], dtype=np.float64)

    n_par = model.n_params()
    config_rec = {
        "args": vars(args),
        "hcfg": asdict(cfg),
        "n_params": n_par,
        "init_from": args.init_from,
        "init_step": ck_init.get("step"),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "git_commit": _git_commit(),
    }
    (out / "config.json").write_text(json.dumps(config_rec, indent=2) + "\n")
    print(
        f"sft_rpg: init={args.init_from} ({n_par/1e6:.2f}M params, L={cfg.inner_layers}, "
        f"R={cfg.inner_loops}, write_norm={cfg.inner_write_norm}) -> {out}",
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

    # Epoch-shuffled index stream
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

    def run_eval() -> tuple[float, float, float]:
        model.eval()
        b_nats, _ = eval_nll_pass(model, eval_batches, str(dev.type))
        w_nats = float(np.sum(b_nats * eval_target_lens) / np.sum(eval_target_lens))
        m_nats = float(b_nats.mean())
        sem_bpb = float(np.std(b_nats, ddof=1) / math.sqrt(len(b_nats)) / LN2)
        model.train()
        return round(w_nats / LN2, 5), round(m_nats / LN2, 5), round(sem_bpb, 5)

    init_wbpb, init_mbpb, init_sem = run_eval()
    print(f"  step      0 eval bark_bpb={init_wbpb:.5f} (mean={init_mbpb:.5f}+-{init_sem:.5f})", flush=True)
    log_f.write(json.dumps({"step": 0, "eval_bark_bpb": init_wbpb, "eval_mean_bpb": init_mbpb, "eval_sem_bpb": init_sem}) + "\n")
    log_f.flush()

    best_bpb = init_wbpb
    best_step = 0
    best_ckpt = out / "ckpt_best.pt"
    torch.save({
        "model": model.state_dict(),
        "step": 0,
        "eval_bark_bpb": best_bpb,
        "hcfg": asdict(cfg),
        "args": vars(args),
        "n_params": n_par,
    }, best_ckpt)

    t0 = time.time()
    last_t = t0
    acc_lm = acc_rt = acc_fw = 0.0
    n_fw_steps = 0
    keeps: list[float] = []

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
        n_rpg = args.batch_size - k_replay
        batch_items = next_batch_items(n_rpg)
        xs_rpg, rmask_rpg, dmask_rpg = collate_train_batch(
            batch_items, args.block_size, dev, verify_first=(step == 1)
        )
        if k_replay > 0:
            max_len = xs_rpg.shape[1]
            starts = replay_rng.integers(0, len(replay_arr) - max_len, size=k_replay)
            fw_np = np.stack([replay_arr[int(s) : int(s) + max_len] for s in starts], axis=0).astype(np.int64)
            xs_fw = torch.from_numpy(fw_np).to(dev)
            dmask_fw = torch.ones((k_replay, max_len), dtype=torch.bool, device=dev)
            xs = torch.cat([xs_rpg, xs_fw], dim=0)
            dmask = torch.cat([dmask_rpg, dmask_fw], dim=0)
        else:
            xs = xs_rpg
            dmask = dmask_rpg

        with torch.autocast("cuda" if use_amp else "cpu",
                            dtype=torch.bfloat16 if use_amp else torch.float32,
                            enabled=use_amp):
            logits, _ = model(xs)

        ce = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, 256),
            xs[:, 1:].reshape(-1),
            reduction="none",
        ).view(args.batch_size, xs.shape[1] - 1)
        loss_rpg = ce[:n_rpg][rmask_rpg].mean()
        if k_replay > 0:
            loss_fw = ce[n_rpg:].mean()
            loss_lm = (1.0 - args.replay_frac) * loss_rpg + args.replay_frac * loss_fw
            acc_fw += float(loss_fw.item())
            n_fw_steps += 1
        else:
            loss_lm = loss_rpg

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

        acc_lm += float(loss_rpg.item())
        acc_rt += float(loss_rt.item())
        keeps.append(float(b0_v.float().mean().item()))

        if step % args.log_every == 0 or step == args.steps:
            dt = max(time.time() - last_t, 1e-9)
            last_t = time.time()
            n_win = min(step, args.log_every)
            if step == args.steps and step % args.log_every != 0:
                n_win = step % args.log_every
            rec = {
                "step": step,
                "train_bark_bpb": round((acc_lm / n_win) / LN2, 5),
                "loss_router": round(acc_rt / n_win, 4),
                "keep0": round(float(np.mean(keeps)), 4),
                "lr": lr,
                "it_per_s": round(n_win / dt, 1),
            }
            if n_fw_steps > 0:
                rec["train_replay_bpb"] = round((acc_fw / n_fw_steps) / LN2, 5)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            rep_s = f" replay_bpb={rec['train_replay_bpb']:.4f}" if "train_replay_bpb" in rec else ""
            print(
                f"step {step:5d}/{args.steps} train_bpb={rec['train_bark_bpb']:.4f}{rep_s} "
                f"keep0={rec['keep0']:.3f} lr={lr:.2e} {rec['it_per_s']:.1f} it/s",
                flush=True,
            )
            acc_lm = acc_rt = acc_fw = 0.0
            n_fw_steps = 0
            keeps.clear()

        if step % args.eval_every == 0 or step == args.steps:
            wbpb, mbpb, sem = run_eval()
            improved = wbpb < best_bpb
            if improved:
                best_bpb = wbpb
                best_step = step
                torch.save({
                    "model": model.state_dict(),
                    "step": step,
                    "eval_bark_bpb": best_bpb,
                    "hcfg": asdict(cfg),
                    "args": vars(args),
                    "n_params": n_par,
                }, best_ckpt)
            ev_rec = {
                "step": step,
                "eval_bark_bpb": wbpb,
                "eval_mean_bpb": mbpb,
                "eval_sem_bpb": sem,
                "best_bpb": best_bpb,
                "best_step": best_step,
            }
            log_f.write(json.dumps(ev_rec) + "\n")
            log_f.flush()
            mark = " *BEST*" if improved else ""
            print(
                f"  EVAL step {step:5d}: bark_bpb={wbpb:.5f} (mean={mbpb:.5f}+-{sem:.5f}) "
                f"best={best_bpb:.5f}@{best_step}{mark}",
                flush=True,
            )

    final_ckpt = out / "ckpt_final.pt"
    torch.save({
        "model": model.state_dict(),
        "step": args.steps,
        "eval_bark_bpb": wbpb,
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
