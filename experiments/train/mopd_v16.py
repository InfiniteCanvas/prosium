#!/usr/bin/env python3
"""3-Teacher On-Policy Multi-Teacher Distillation (Mini-MOPD) for Prosium v16.

Consolidates three specialized byte-level v16 checkpoints into one model initialized
from `runs/v16-cool/ckpt_0072000.pt`:
  - T_rpg  (0.35): runs/v16-sft-rpg/ckpt_best.pt
  - T_amb  (0.45): runs/v16-dpo-ambient/ckpt_best.pt (or fallback sft-ambient)
  - T_base (0.20): runs/v16-cool/ckpt_0072000.pt

Uses symmetric completion JSD on mixed ground-truth + student on-policy rollouts
(via StaticV16Decoder cudagraph) for RPG/Ambient, and forward KL + CE on
FineWeb/LN-EPUB replay for base prose retention.
"""
from __future__ import annotations

import argparse
import json
import math
import random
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

from eval_ambient import generate_until_eos  # noqa: E402
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from incremental_graph import StaticV16Decoder  # noqa: E402
from moe import collect_moe_aux_loss  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402
from sft_ambient import (  # noqa: E402
    EOS_SUFFIX as AMB_EOS,
    build_eval_batches as build_amb_eval_batches,
    collate_batch,
    encode_ambient_row,
    eval_ambient_nll,
    load_jsonl,
    lr_at,
)

LN2 = math.log(2.0)


def encode_rpg_row(r: dict) -> tuple[bytes, int, int, bytes, dict]:
    pb = r["prompt"].encode("ascii")
    cb = (r["target"] + "\n").encode("ascii")
    return pb + cb, len(pb), len(cb), cb, r


def _load_frozen_teacher(ckpt_path: str, block_size: int, dev: torch.device) -> HNetV5ByteLM:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck)
    cfg.flex_attention = False
    cfg.flex_kv_sharing = False
    cfg.block_size = block_size
    m = HNetV5ByteLM(cfg).to(dev).eval()
    m.load_state_dict(ck["model"], strict=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _router_aux_loss(model: HNetV5ByteLM, cfg, dmask: torch.Tensor | None) -> tuple[torch.Tensor, float]:
    p0, b0 = model.router_ios[0]
    if dmask is not None:
        p0_v = p0[dmask]
        b0_v = b0[dmask]
        b_ste_v = b0_v.detach() + p0_v - p0_v.detach()
        loss_rt = (
            cfg.ratio_loss_weight
            * load_balancing_loss(p0_v.unsqueeze(0), b0_v.unsqueeze(0), cfg.stage0_downsample_factor)
            + 0.5 * chunk_rate_loss(b_ste_v.mean(), 1.0 / cfg.stage0_downsample_factor)
        )
        keep0 = float(b0_v.float().mean().item())
    else:
        b_ste = b0.detach() + p0 - p0.detach()
        loss_rt = (
            cfg.ratio_loss_weight * load_balancing_loss(p0, b0, cfg.stage0_downsample_factor)
            + 0.5 * chunk_rate_loss(b_ste.mean(), 1.0 / cfg.stage0_downsample_factor)
        )
        keep0 = float(b0.float().mean().item())
    return loss_rt, keep0


def _refresh_rollouts(
    student: HNetV5ByteLM,
    rpg_rows: list[dict],
    amb_rows: list[dict],
    n_per_domain: int,
    block_size: int,
    seed: int,
    dev: torch.device,
) -> tuple[list[tuple], list[tuple]]:
    rng = random.Random(seed)
    rpg_sample = [rpg_rows[rng.randrange(len(rpg_rows))] for _ in range(n_per_domain)]
    amb_sample = [amb_rows[rng.randrange(len(amb_rows))] for _ in range(n_per_domain)]

    was_training = student.training
    student.eval()
    t0 = time.perf_counter()
    dec = StaticV16Decoder(student, max_bytes=1536, mode="cudagraph", device=dev)

    rpg_buf: list[tuple] = []
    for i, r in enumerate(rpg_sample):
        pb = r["prompt"].encode("ascii")
        if len(pb) >= block_size - 32:
            continue
        txt, _, _, _ = generate_until_eos(
            dec,
            pb,
            max_new_bytes=min(220, block_size - len(pb) - 4),
            temperature=0.72,
            min_p=0.06,
            dry_mult=0.8,
            dry_min_len=10,
            seed=seed + i * 31,
            stop_seq=b"\n",
        )
        comp = txt.split("\n", 1)[0].strip()
        if len(comp) < 4:
            continue
        try:
            cb = (comp + "\n").encode("ascii")
        except UnicodeEncodeError:
            continue
        if len(pb) + len(cb) <= block_size:
            rpg_buf.append((pb + cb, len(pb), len(cb), cb, r))

    amb_buf: list[tuple] = []
    for i, r in enumerate(amb_sample):
        pb = r["prompt"].encode("ascii")
        if len(pb) >= block_size - 32:
            continue
        mx = 640 if r["mode"] == "ambient_scene" else 220
        txt, _, _, _ = generate_until_eos(
            dec,
            pb,
            max_new_bytes=min(mx, block_size - len(pb) - 4),
            temperature=0.72,
            min_p=0.06,
            dry_mult=0.8,
            dry_min_len=10,
            seed=seed + 10000 + i * 37,
            stop_seq=b"\n\n",
        )
        comp = txt.replace(AMB_EOS, "\n").rstrip()
        if len(comp.strip()) < 6:
            continue
        try:
            cb = (comp + AMB_EOS).encode("ascii")
        except UnicodeEncodeError:
            continue
        if len(pb) + len(cb) <= block_size:
            amb_buf.append((pb + cb, len(pb), len(cb), cb, r))

    del dec
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if was_training:
        student.train()
    print(
        f"  refreshed on-policy buffers in {time.perf_counter()-t0:.1f}s: "
        f"rpg={len(rpg_buf)}/{n_per_domain}, amb={len(amb_buf)}/{n_per_domain}",
        flush=True,
    )
    return rpg_buf, amb_buf


@torch.no_grad()
def _eval_rpg_nll(model: HNetV5ByteLM, batches: list[dict], dev_type: str) -> float:
    return float(eval_ambient_nll(model, batches, dev_type)["weighted_bpb"])


@torch.no_grad()
def _eval_slice_bpb(model: HNetV5ByteLM, eval_slice: np.ndarray, block_size: int, dev: torch.device) -> float:
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
    n_tok = 0
    tot_nats = 0.0
    n_chunks = len(eval_slice) // (block_size + 1)
    for ci in range(0, n_chunks, 8):
        seqs = [
            eval_slice[j * (block_size + 1) : (j + 1) * (block_size + 1)]
            for j in range(ci, min(ci + 8, n_chunks))
        ]
        arr = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev)
        with amp:
            _, loss = model(arr[:, :-1].contiguous(), arr[:, 1:].contiguous())
        cnt = arr[:, 1:].numel()
        tot_nats += float(loss.item()) * cnt
        n_tok += cnt
    return round(tot_nats / max(n_tok, 1) / LN2, 5)


def _distill_dialogue_step(
    student: HNetV5ByteLM,
    teacher: HNetV5ByteLM,
    cfg,
    gt_items: list[tuple],
    on_buf: list[tuple],
    n_gt: int,
    n_on: int,
    domain_weight: float,
    anchor_alpha: float,
    block_size: int,
    rng: random.Random,
    dev: torch.device,
    amp,
) -> dict:
    chosen = [gt_items[rng.randrange(len(gt_items))] for _ in range(n_gt)]
    is_gt = [True] * n_gt
    for _ in range(n_on):
        if on_buf:
            chosen.append(on_buf[rng.randrange(len(on_buf))])
            is_gt.append(False)
        else:
            chosen.append(gt_items[rng.randrange(len(gt_items))])
            is_gt.append(True)

    xs, cmask, dmask = collate_batch(chosen, block_size, dev)
    gt_mask = torch.tensor(is_gt, dtype=torch.bool, device=dev)

    with amp:
        s_logits, _ = student(xs)
    with torch.no_grad(), amp:
        t_logits, _ = teacher(xs)

    s_lp = F.log_softmax(s_logits[:, :-1].float(), dim=-1)
    t_lp = F.log_softmax(t_logits[:, :-1].float(), dim=-1)
    kl_st = F.kl_div(t_lp, s_lp, log_target=True, reduction="none").sum(dim=-1)
    kl_ts = F.kl_div(s_lp, t_lp, log_target=True, reduction="none").sum(dim=-1)
    jsd_loss = (0.5 * (kl_st + kl_ts))[cmask].mean()

    nll_tok = -s_lp.gather(-1, xs[:, 1:].unsqueeze(-1)).squeeze(-1)
    gt_cm = cmask & gt_mask.unsqueeze(1)
    anchor_ce = nll_tok[gt_cm].mean() if gt_cm.any() else nll_tok[cmask].mean()

    rt_loss, keep0 = _router_aux_loss(student, cfg, dmask)
    moe_aux = collect_moe_aux_loss(student)
    loss = domain_weight * (jsd_loss + anchor_alpha * anchor_ce + rt_loss + (moe_aux if moe_aux is not None else 0.0))
    loss.backward()
    return {
        "jsd": float(jsd_loss.item()),
        "ce_bpb": float(anchor_ce.item()) / LN2,
        "keep0": keep0,
    }


def _distill_prose_step(
    student: HNetV5ByteLM,
    teacher: HNetV5ByteLM,
    cfg,
    fw_arr: np.ndarray,
    ep_arr: np.ndarray,
    bs: int,
    domain_weight: float,
    block_size: int,
    np_rng: np.random.Generator,
    dev: torch.device,
    amp,
) -> dict:
    seqs = []
    for k in range(bs):
        arr = fw_arr if (k % 2 == 0) else ep_arr
        s = int(np_rng.integers(0, len(arr) - block_size - 2))
        seqs.append(arr[s : s + block_size + 1])
    arr_t = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev)
    xs = arr_t[:, :-1].contiguous()
    ys = arr_t[:, 1:].contiguous()

    with amp:
        s_logits, ce_loss = student(xs, ys)
    with torch.no_grad(), amp:
        t_logits, _ = teacher(xs)

    s_lp = F.log_softmax(s_logits.float(), dim=-1)
    t_lp = F.log_softmax(t_logits.float(), dim=-1)
    fkl = F.kl_div(s_lp, t_lp, log_target=True, reduction="none").sum(dim=-1).mean()
    rt_loss, keep0 = _router_aux_loss(student, cfg, None)
    moe_aux = collect_moe_aux_loss(student)

    loss = domain_weight * (fkl + 0.20 * ce_loss + rt_loss + (moe_aux if moe_aux is not None else 0.0))
    loss.backward()
    return {
        "fkl": float(fkl.item()),
        "ce_bpb": float(ce_loss.item()) / LN2,
        "keep0": keep0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-init", default="runs/v16-cool/ckpt_0072000.pt")
    ap.add_argument("--t-rpg", default="runs/v16-sft-rpg/ckpt_best.pt")
    ap.add_argument("--t-amb", default="runs/v16-dpo-ambient/ckpt_best.pt")
    ap.add_argument("--t-base", default="runs/v16-cool/ckpt_0072000.pt")
    ap.add_argument("--rpg-train", default="runs/v13-step3/rpg_data/rpg_train.jsonl")
    ap.add_argument("--rpg-eval", default="runs/v13-step3/rpg_data/rpg_eval.jsonl")
    ap.add_argument("--amb-train", default="data/processed/sft/ambient_npc_2500_train.jsonl")
    ap.add_argument("--amb-eval", default="data/processed/sft/ambient_npc_2500_eval.jsonl")
    ap.add_argument("--amb-gold", default="data/processed/sft/ambient_npc_gold_eval.jsonl")
    ap.add_argument("--fw-train", default="data/processed/v5cache/fineweb_11500mb.train.npy")
    ap.add_argument("--fw-eval", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    ap.add_argument("--epub-train", default="data/processed/v5cache/ln_epub_train.npy")
    ap.add_argument("--out", default="runs/v16-mopd")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--block-size", type=int, default=2048)
    ap.add_argument("--prose-len", type=int, default=1024)
    ap.add_argument("--rollout-every", type=int, default=200)
    ap.add_argument("--rollout-count", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed + 7919)

    ck_init = torch.load(args.student_init, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck_init)
    cfg.flex_attention = False
    cfg.flex_kv_sharing = False
    cfg.block_size = args.block_size
    cfg.lr_multipliers = (1.0, 1.0, 1.0)

    student = HNetV5ByteLM(cfg).to(dev)
    student.load_state_dict(ck_init["model"], strict=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "hcfg": asdict(cfg)}, indent=2) + "\n")

    print("Loading 3 frozen BF16 teachers...", flush=True)
    t_rpg = _load_frozen_teacher(args.t_rpg, args.block_size, dev)
    t_amb = _load_frozen_teacher(args.t_amb, args.block_size, dev)
    t_base = _load_frozen_teacher(args.t_base, args.block_size, dev)

    rpg_rows = load_jsonl(Path(args.rpg_train))
    rpg_eval_rows = load_jsonl(Path(args.rpg_eval))[:128]
    amb_rows = load_jsonl(Path(args.amb_train))
    amb_eval_rows = load_jsonl(Path(args.amb_eval))
    amb_gold_rows = load_jsonl(Path(args.amb_gold))

    rpg_gt = [encode_rpg_row(r) for r in rpg_rows]
    amb_gt = [encode_ambient_row(r) for r in amb_rows]

    # Build eval batches matching eval_ambient format cleanly
    rpg_eval_batches = []
    for i0 in range(0, len(rpg_eval_rows), 16):
        sub = [encode_rpg_row(r) for r in rpg_eval_rows[i0 : i0 + 16]]
        xs, cm, dm = collate_batch(sub, args.block_size, dev, verify_first=(i0 == 0))
        rpg_eval_batches.append({
            "xs": xs,
            "comp_mask": cm,
            "doc_mask": dm,
            "comp_lens": [x[2] for x in sub],
            "modes": [x[4]["mode"] for x in sub],
            "biomes": ["rpg"] * len(sub),
        })
    amb_eval_batches = build_amb_eval_batches(amb_eval_rows, 16, args.block_size, dev)
    amb_gold_batches = build_amb_eval_batches(amb_gold_rows, 16, args.block_size, dev)

    fw_train = np.load(args.fw_train, mmap_mode="r")
    ep_train = np.load(args.epub_train, mmap_mode="r")
    fw_eval = np.load(args.fw_eval, mmap_mode="r")[:65536]

    opt = torch.optim.AdamW(
        student.param_groups(args.lr, args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )
    for g in opt.param_groups:
        g["_mult"] = g["lr"] / args.lr

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
    warmup = max(1, int(args.steps * args.warmup_frac))

    def _run_eval(step: int) -> dict:
        student.eval()
        r_bpb = _eval_rpg_nll(student, rpg_eval_batches, dev.type)
        a_gen = eval_ambient_nll(student, amb_eval_batches, dev.type)["weighted_bpb"]
        a_gold = eval_ambient_nll(student, amb_gold_batches, dev.type)["weighted_bpb"]
        f_bpb = _eval_slice_bpb(student, fw_eval, args.block_size, dev)
        score = round((r_bpb + 0.5 * (a_gen + a_gold) + f_bpb) / 3.0, 5)
        rec = {
            "step": step,
            "rpg_bpb": round(r_bpb, 5),
            "amb_gen_bpb": round(a_gen, 5),
            "amb_gold_bpb": round(a_gold, 5),
            "fw_64k_bpb": f_bpb,
            "score": score,
        }
        student.train()
        return rec

    ev0 = _run_eval(0)
    print(f"mopd step=0 {ev0}", flush=True)
    best_score = ev0["score"]
    best_path = out / "ckpt_best.pt"
    torch.save({"step": 0, "model": student.state_dict(), "hcfg": asdict(cfg), "args": vars(args), **ev0}, best_path)

    rpg_on: list[tuple] = []
    amb_on: list[tuple] = []
    log_path = out / "log.jsonl"
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(json.dumps(ev0) + "\n")
        lf.flush()

        t_win = time.perf_counter()
        for step in range(1, args.steps + 1):
            if step == 1 or (args.rollout_every > 0 and (step - 1) % args.rollout_every == 0):
                rpg_on, amb_on = _refresh_rollouts(
                    student, rpg_rows, amb_rows, args.rollout_count, args.block_size, args.seed + step, dev
                )

            student.train()
            lr = args.lr * lr_at(step, args.steps, warmup)
            for g in opt.param_groups:
                g["lr"] = lr * g["_mult"]

            opt.zero_grad(set_to_none=True)
            s_rpg = _distill_dialogue_step(
                student, t_rpg, cfg, rpg_gt, rpg_on, 3, 3, 0.35, 0.10, args.block_size, rng, dev, amp
            )
            s_amb = _distill_dialogue_step(
                student, t_amb, cfg, amb_gt, amb_on, 4, 3, 0.45, 0.10, args.block_size, rng, dev, amp
            )
            s_base = _distill_prose_step(
                student, t_base, cfg, fw_train, ep_train, 3, 0.20, args.prose_len, np_rng, dev, amp
            )
            gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
            opt.step()

            if step % args.log_every == 0 or step == args.steps:
                dt = max(time.perf_counter() - t_win, 1e-6)
                t_win = time.perf_counter()
                rec = {
                    "step": step,
                    "rpg_jsd": round(s_rpg["jsd"], 4),
                    "amb_jsd": round(s_amb["jsd"], 4),
                    "base_fkl": round(s_base["fkl"], 4),
                    "rpg_ce_bpb": round(s_rpg["ce_bpb"], 4),
                    "amb_ce_bpb": round(s_amb["ce_bpb"], 4),
                    "fw_ce_bpb": round(s_base["ce_bpb"], 4),
                    "keep0": round((s_rpg["keep0"] + s_amb["keep0"] + s_base["keep0"]) / 3.0, 4),
                    "gn": round(gn, 3),
                    "it_s": round(args.log_every / dt, 2),
                }
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                print(
                    f"  step {step:4d}/{args.steps} rpg_jsd={rec['rpg_jsd']:.3f} amb_jsd={rec['amb_jsd']:.3f} "
                    f"base_fkl={rec['base_fkl']:.3f} ce=({rec['rpg_ce_bpb']:.3f},{rec['amb_ce_bpb']:.3f},{rec['fw_ce_bpb']:.3f}) "
                    f"keep0={rec['keep0']:.3f} gn={rec['gn']:.2f} {rec['it_s']:.2f}it/s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                ev = _run_eval(step)
                lf.write(json.dumps(ev) + "\n")
                lf.flush()
                print(f"  EVAL step {step:4d} {ev}", flush=True)
                if ev["score"] < best_score:
                    best_score = ev["score"]
                    torch.save(
                        {"step": step, "model": student.state_dict(), "hcfg": asdict(cfg), "args": vars(args), **ev},
                        best_path,
                    )
                    print(f"    -> saved {best_path} (score={best_score:.5f})", flush=True)

    torch.save({"step": args.steps, "model": student.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}, out / "ckpt_last.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
