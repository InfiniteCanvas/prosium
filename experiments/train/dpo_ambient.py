#!/usr/bin/env python3
"""On-policy rollout sampling, hybrid programmatic + qwen4-max judging, and DPO for Ambient NPCs.

Three stages (run together via `--run-all` or individually):
  1. `build-pairs`: sample K=4 on-policy rollouts/prompt from `sft-ambient` via
     `StaticV16Decoder(cudagraph)`, score with programmatic anti-bleed/price/format
     checks + blind `qwen4-max` coherence judge, and export clear-margin DPO pairs.
  2. `train-dpo`: length-normalized DPO + 0.1 RPO NLL anchor + 0.15 FineWeb replay
     (`--no-flex`) from `runs/v16-sft-ambient/ckpt_best.pt`.
  3. `judge-eval`: blind A/B `qwen4-max` coherence judge on 40 held-out prompts + live demos.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
sys.path.insert(0, str(ROOT / "tools" / "sft"))

from eval_ambient import LIVE_SCENES, generate_until_eos  # noqa: E402
from gen_prosium_ambient import (  # noqa: E402
    call_teacher,
    extract_cast_from_prompt,
    find_soft_warnings,
    validate_dialogue,
)
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from incremental_graph import StaticV16Decoder  # noqa: E402
from moe import collect_moe_aux_loss  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402
from sample_panel import _diversity_stats  # noqa: E402
from sft_ambient import (  # noqa: E402
    EOS_SUFFIX,
    build_eval_batches,
    collate_batch,
    encode_ambient_row,
    eval_ambient_nll,
    load_jsonl,
    lr_at,
)

LN2 = math.log(2.0)
DEFAULT_BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_JUDGE_MODEL = "qwen4-max"

GLUE_TYPO_RE = re.compile(r"[a-z]{2,}[A-Z][a-z]{1,}")
BLEED_WORDS_RE = re.compile(
    r"\b(?:British|French|American|German|Chinese|European|posttest|argon|condom|software|website|railway)\b",
    re.I,
)
PRICE_RE = re.compile(r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty)\s+(silver|silvers|copper|coppers|gold|crown|crowns)\b", re.I)


def prog_score_rollout(row: dict, text: str, hit_eos: bool) -> tuple[float, dict]:
    """Programmatic verifier returning (score_delta, detail_dict)."""
    card = {
        "biome": row["biome"],
        "mode": row["mode"],
        "mood": row["mood"],
        "cast": extract_cast_from_prompt(row["prompt"]),
        "prompt": row["prompt"],
    }
    ok, reason, clean_comp = validate_dialogue(card, text)
    sw = find_soft_warnings(clean_comp if ok else text)
    div = _diversity_stats([text])
    rep3 = float(div["rep_3_rate"])
    glued = len(GLUE_TYPO_RE.findall(text))
    bleed = len(BLEED_WORDS_RE.findall(text))

    # Mild price sanity check for market haggling multi-line scenes
    price_warn = 0
    if row["biome"] == "market_haggling":
        lines = [ln for ln in text.splitlines() if ":" in ln]
        if len(lines) >= 2:
            # Check if two consecutive offers repeat identical nonsense or absurdly jump out of bounds
            nums = [m.group(1).lower() for m in PRICE_RE.finditer(text)]
            if len(nums) >= 4 and len(set(nums)) == 1:
                price_warn += 1

    score = 0.0
    score += 0.6 if ok else -2.0
    score += 0.25 if hit_eos else -1.0
    score -= 0.25 * len(sw)
    score -= 1.0 * glued
    score -= 1.5 * bleed
    score -= 1.5 * rep3
    score -= 0.5 * price_warn

    return round(score, 4), {
        "ok": ok,
        "reason": reason,
        "hit_eos": hit_eos,
        "soft_warns": len(sw),
        "glued": glued,
        "bleed": bleed,
        "rep3": round(rep3, 4),
        "price_warn": price_warn,
    }


def _call_judge_with_retry(
    base_url: str,
    api_key: str,
    model: str,
    prompt_msg: str,
    max_tokens: int = 180,
) -> str:
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a strict semantic coherence and RPG dialogue quality judge. "
                "Output ONLY valid JSON matching the requested schema."
            ),
        },
        {"role": "user", "content": prompt_msg},
    ]
    last_err = None
    for attempt in range(6):
        try:
            return call_teacher(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=msgs,
                temperature=0.0,
                max_tokens=max_tokens,
                timeout=45,
                no_thinking=True,
            )
        except Exception as e:
            last_err = e
            wait_s = min(30.0, 3.0 * (2 ** attempt))
            time.sleep(wait_s)
    raise RuntimeError(f"Judge API failed after retries: {last_err}")


def judge_four_candidates(
    base_url: str,
    api_key: str,
    model: str,
    prompt_text: str,
    candidates: list[str],
) -> list[float]:
    c_block = "\n\n".join(f"[Candidate {i+1}]\n{c}" for i, c in enumerate(candidates))
    msg = (
        f"Scene prompt:\n{prompt_text}\n\n"
        f"Rate each candidate continuation 1 to 5 on SEMANTIC COHERENCE and WORLD LOGIC "
        f"(5 = completely logical, grounded in the scene/topic/prices, natural English; "
        f"3 = understandable minor flaw; 1 = semantically jumbled, nonsensical, contradictory numbers, or modern world bleed).\n\n"
        f"{c_block}\n\n"
        f'Return ONLY JSON: {{"scores": [s1, s2, s3, s4]}}'
    )
    raw = _call_judge_with_retry(base_url, api_key, model, msg, max_tokens=120)
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            sc = data.get("scores", [])
            if isinstance(sc, list) and len(sc) == len(candidates):
                return [float(max(1.0, min(5.0, float(v)))) for v in sc]
        except Exception:
            pass
    nums = re.findall(r"\b([1-5](?:\.\d+)?)\b", raw)
    if len(nums) >= len(candidates):
        return [float(nums[i]) for i in range(len(candidates))]
    return [3.0] * len(candidates)


def stratified_sample_prompts(rows: list[dict], n_target: int, seed: int = 1337) -> list[dict]:
    rng = random.Random(seed)
    # Prioritize market_haggling & multi-turn scenes alongside next_turn and single_bark
    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        buckets.setdefault((r["mode"], r["biome"]), []).append(r)
    for v in buckets.values():
        rng.shuffle(v)

    chosen: list[dict] = []
    seen_ids: set[str] = set()
    # First ensure market_haggling gets strong representation
    for (m, b), items in sorted(buckets.items()):
        if b == "market_haggling":
            take = min(len(items), max(8, n_target // 12))
            for r in items[:take]:
                if r["id"] not in seen_ids:
                    chosen.append(r)
                    seen_ids.add(r["id"])
    # Round-robin across all (mode, biome) buckets
    idx_map = {k: 0 for k in buckets}
    keys = sorted(buckets.keys())
    while len(chosen) < n_target:
        progressed = False
        for k in keys:
            items = buckets[k]
            while idx_map[k] < len(items) and items[idx_map[k]]["id"] in seen_ids:
                idx_map[k] += 1
            if idx_map[k] < len(items):
                r = items[idx_map[k]]
                idx_map[k] += 1
                chosen.append(r)
                seen_ids.add(r["id"])
                progressed = True
                if len(chosen) >= n_target:
                    break
        if not progressed:
            break
    rng.shuffle(chosen)
    return chosen


def cmd_build_pairs(args) -> list[dict]:
    pairs_out = Path(args.pairs_out)
    if not args.rebuild_pairs and pairs_out.exists() and pairs_out.stat().st_size > 0:
        existing = load_jsonl(pairs_out)
        print(f"build-pairs: reusing {len(existing)} existing pairs from {pairs_out}", flush=True)
        return existing

    api_key = os.environ.get("QWEN_TOKEN_PLAN_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("QWEN_TOKEN_PLAN_API_KEY environment variable is required")

    rows = load_jsonl(Path(args.train_data))
    prompts = stratified_sample_prompts(rows, args.num_prompts, seed=args.seed)
    print(f"build-pairs: sampled {len(prompts)} prompts across modes: "
          f"{dict(Counter(r['mode'] for r in prompts))}", flush=True)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck)
    cfg.block_size = 2048
    model = HNetV5ByteLM(cfg).to(dev).eval()
    model.load_state_dict(ck["model"], strict=True)

    dec = StaticV16Decoder(model, max_bytes=1536, mode="cudagraph")
    t0 = time.perf_counter()
    rollouts_per_prompt: list[list[dict]] = []
    tot_bytes = 0

    for pi, row in enumerate(prompts):
        pb = row["prompt"].encode("ascii")
        max_new = 760 if row["mode"] == "ambient_scene" else 220
        cands = []
        for k in range(args.k_rollouts):
            txt, hit_eos, nb, _ = generate_until_eos(
                dec,
                pb,
                max_new_bytes=max_new,
                temperature=args.rollout_temp,
                min_p=args.rollout_min_p,
                dry_mult=0.8,
                dry_min_len=10,
                seed=args.seed + pi * 97 + k * 1009,
            )
            tot_bytes += nb
            pscore, pdet = prog_score_rollout(row, txt, hit_eos)
            cands.append({
                "text": txt,
                "hit_eos": hit_eos,
                "prog_score": pscore,
                "prog_detail": pdet,
            })
        rollouts_per_prompt.append(cands)
        if (pi + 1) % 50 == 0 or (pi + 1) == len(prompts):
            dt = time.perf_counter() - t0
            print(
                f"  rolled out {pi+1}/{len(prompts)} prompts ({(pi+1)*args.k_rollouts} samples, "
                f"{tot_bytes/max(dt,1e-6):.1f} B/s, {dt:.1f}s)",
                flush=True,
            )

    del dec, model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Parallel judge scoring with qwen4-max
    print(f"Scoring {len(prompts)} x {args.k_rollouts} rollouts with {args.judge_model}...", flush=True)
    tj0 = time.perf_counter()
    judge_scores_all: list[list[float]] = [[3.0] * args.k_rollouts for _ in prompts]
    judge_errs = 0

    def _job(idx: int) -> tuple[int, list[float], bool]:
        c_txts = [c["text"] for c in rollouts_per_prompt[idx]]
        try:
            sc = judge_four_candidates(
                args.judge_base_url, api_key, args.judge_model, prompts[idx]["prompt"], c_txts
            )
            return idx, sc, False
        except Exception:
            return idx, [3.0] * args.k_rollouts, True

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
        for idx, sc, err in ex.map(_job, range(len(prompts))):
            judge_scores_all[idx] = sc
            if err:
                judge_errs += 1

    print(f"Judge scoring finished in {time.perf_counter()-tj0:.1f}s (errors={judge_errs})", flush=True)

    pairs = []
    all_judge_vals = []
    for row, cands, jscores in zip(prompts, rollouts_per_prompt, judge_scores_all):
        for c, js in zip(cands, jscores):
            c["judge_score"] = js
            c["total_score"] = round(js + c["prog_score"], 4)
            all_judge_vals.append(js)

        ranked = sorted(cands, key=lambda d: d["total_score"], reverse=True)
        best, worst = ranked[0], ranked[-1]
        margin = best["total_score"] - worst["total_score"]
        if (
            best["prog_detail"]["ok"]
            and best["hit_eos"]
            and best["text"].strip() != worst["text"].strip()
            and margin >= args.min_margin
            and best["judge_score"] >= 3.0
        ):
            # Also assert EOS delimiter doesn't exist inside chosen/rejected completions
            ch = best["text"].replace(EOS_SUFFIX, "\n").rstrip()
            rj = worst["text"].replace(EOS_SUFFIX, "\n").rstrip()
            if len(ch) >= 12 and len(rj) >= 4 and len(row["prompt"].encode("ascii")) + max(len(ch), len(rj)) + 4 <= 2048:
                pairs.append({
                    "id": row["id"],
                    "biome": row["biome"],
                    "mode": row["mode"],
                    "mood": row["mood"],
                    "prompt": row["prompt"],
                    "chosen": ch,
                    "rejected": rj,
                    "chosen_score": best["total_score"],
                    "rejected_score": worst["total_score"],
                    "chosen_judge": best["judge_score"],
                    "rejected_judge": worst["judge_score"],
                    "margin": round(margin, 4),
                })

    pairs_out = Path(args.pairs_out)
    pairs_out.parent.mkdir(parents=True, exist_ok=True)
    with open(pairs_out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=True) + "\n")

    mean_all_j = float(np.mean(all_judge_vals)) if all_judge_vals else 0.0
    mean_ch_j = float(np.mean([p["chosen_judge"] for p in pairs])) if pairs else 0.0
    mean_rj_j = float(np.mean([p["rejected_judge"] for p in pairs])) if pairs else 0.0
    print(
        f"Built {len(pairs)} DPO pairs from {len(prompts)} prompts "
        f"(mean judge={mean_all_j:.2f}, mean chosen_judge={mean_ch_j:.2f} "
        f"vs rejected={mean_rj_j:.2f}) -> {pairs_out}",
        flush=True,
    )
    return pairs


def _encode_pair_side(prompt: str, completion: str) -> tuple[bytes, int, int, bytes, dict]:
    pb = prompt.encode("utf-8")
    cb = (completion + EOS_SUFFIX).encode("utf-8")
    return pb + cb, len(pb), len(cb), cb, {}


def _seq_mean_logp(model: HNetV5ByteLM, xs: torch.Tensor, cmask: torch.Tensor, amp) -> tuple[torch.Tensor, list]:
    with amp:
        logits, _ = model(xs)
    lp_all = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tok_lp = lp_all.gather(-1, xs[:, 1:].unsqueeze(-1)).squeeze(-1)
    cm_f = cmask.float()
    mean_lp = (tok_lp * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
    return mean_lp, model.router_ios


@torch.no_grad()
def _eval_dpo_val(
    policy: HNetV5ByteLM,
    ref_model: HNetV5ByteLM,
    val_pairs: list[dict],
    batch_size: int,
    block_size: int,
    beta: float,
    dev: torch.device,
    amp,
) -> dict:
    losses, accs, margins = [], [], []
    for i0 in range(0, len(val_pairs), batch_size):
        sub = val_pairs[i0 : i0 + batch_size]
        ch_items = [_encode_pair_side(p["prompt"], p["chosen"]) for p in sub]
        rj_items = [_encode_pair_side(p["prompt"], p["rejected"]) for p in sub]
        xs_ch, cm_ch, _ = collate_batch(ch_items, block_size, dev)
        xs_rj, cm_rj, _ = collate_batch(rj_items, block_size, dev)
        lp_ch, _ = _seq_mean_logp(policy, xs_ch, cm_ch, amp)
        lp_rj, _ = _seq_mean_logp(policy, xs_rj, cm_rj, amp)
        ref_ch, _ = _seq_mean_logp(ref_model, xs_ch, cm_ch, amp)
        ref_rj, _ = _seq_mean_logp(ref_model, xs_rj, cm_rj, amp)
        ld = (lp_ch - ref_ch) - (lp_rj - ref_rj)
        losses.extend((-F.logsigmoid(beta * ld)).cpu().tolist())
        accs.extend((ld > 0).float().cpu().tolist())
        margins.extend((beta * ld).cpu().tolist())
    return {
        "val_dpo_loss": round(float(np.mean(losses)), 5),
        "val_pair_acc": round(float(np.mean(accs)), 4),
        "val_margin": round(float(np.mean(margins)), 5),
    }


def cmd_train_dpo(args) -> str:
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    pairs = load_jsonl(Path(args.pairs_out))
    assert len(pairs) >= 16, f"Too few DPO pairs ({len(pairs)}) to train safely"

    split_rng = random.Random(args.seed + 101)
    idxs = list(range(len(pairs)))
    split_rng.shuffle(idxs)
    n_val = max(16, int(round(0.10 * len(pairs)))) if len(pairs) >= 40 else max(4, len(pairs) // 5)
    val_pairs = [pairs[i] for i in idxs[:n_val]]
    train_pairs = [pairs[i] for i in idxs[n_val:]]

    eval_rows = load_jsonl(Path(args.eval_data))
    gold_rows = load_jsonl(Path(args.gold_eval_data)) if args.gold_eval_data else []
    eval_batches = build_eval_batches(eval_rows, 16, args.block_size, dev)
    gold_batches = build_eval_batches(gold_rows, 16, args.block_size, dev) if gold_rows else []

    replay_arr = np.load(args.replay_npy, mmap_mode="r")
    replay_rng = np.random.default_rng(args.seed + 7919)

    ck_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck_init)
    if args.no_flex:
        cfg.flex_attention = False
        cfg.flex_kv_sharing = False
    cfg.block_size = args.block_size
    cfg.lr_multipliers = (1.0, 1.0, 1.0)

    policy = HNetV5ByteLM(cfg).to(dev)
    policy.load_state_dict(ck_init["model"], strict=True)
    ref_model = HNetV5ByteLM(cfg).to(dev).eval()
    ref_model.load_state_dict(ck_init["model"], strict=True)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        policy.param_groups(args.lr, args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )
    for g in opt.param_groups:
        g["_mult"] = g["lr"] / args.lr

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
    policy.eval()
    ev0 = eval_ambient_nll(policy, eval_batches, dev.type)
    gd0 = eval_ambient_nll(policy, gold_batches, dev.type) if gold_batches else ev0
    dv0 = _eval_dpo_val(policy, ref_model, val_pairs, args.batch_size, args.block_size, args.beta, dev, amp)
    gold_limit = gd0["weighted_bpb"] + 0.12
    print(
        f"dpo_ambient step=0 eval_gen={ev0['weighted_bpb']:.4f} eval_gold={gd0['weighted_bpb']:.4f} "
        f"val_dpo={dv0['val_dpo_loss']:.4f} (train={len(train_pairs)}, val={len(val_pairs)}, gold_limit={gold_limit:.4f})",
        flush=True,
    )

    best_guarded = dv0["val_dpo_loss"]
    best_fallback = dv0["val_dpo_loss"]
    best_path = out / "ckpt_best.pt"
    fallback_path = out / "ckpt_fallback.pt"
    init_payload = {"step": 0, "model": policy.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}
    torch.save(init_payload, best_path)
    torch.save(init_payload, fallback_path)
    saved_guarded = False

    log_path = out / "log.jsonl"
    warmup = max(1, int(args.steps * 0.08))

    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(json.dumps({
            "step": 0,
            "eval_gen_bpb": ev0["weighted_bpb"],
            "eval_gold_bpb": gd0["weighted_bpb"],
            **dv0,
        }) + "\n")
        lf.flush()

        for step in range(1, args.steps + 1):
            policy.train()
            lr = args.lr * lr_at(step, args.steps, warmup)
            for g in opt.param_groups:
                g["lr"] = lr * g["_mult"]

            batch_pairs = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(args.batch_size)]
            ch_items = [_encode_pair_side(p["prompt"], p["chosen"]) for p in batch_pairs]
            rj_items = [_encode_pair_side(p["prompt"], p["rejected"]) for p in batch_pairs]

            xs_ch, cm_ch, dm_ch = collate_batch(ch_items, args.block_size, dev)
            xs_rj, cm_rj, _ = collate_batch(rj_items, args.block_size, dev)

            opt.zero_grad(set_to_none=True)
            lp_ch, ios_ch = _seq_mean_logp(policy, xs_ch, cm_ch, amp)
            lp_rj, _ = _seq_mean_logp(policy, xs_rj, cm_rj, amp)
            aux_dpo = collect_moe_aux_loss(policy)
            with torch.no_grad():
                ref_ch, _ = _seq_mean_logp(ref_model, xs_ch, cm_ch, amp)
                ref_rj, _ = _seq_mean_logp(ref_model, xs_rj, cm_rj, amp)

            logits_diff = (lp_ch - ref_ch) - (lp_rj - ref_rj)
            dpo_loss = -F.logsigmoid(args.beta * logits_diff).mean()
            rpo_nll = -lp_ch.mean()

            # Router ratio + chunk-rate loss on chosen completions (masked to doc_mask)
            p0, b0 = ios_ch[0]
            p0_v, b0_v = p0[dm_ch], b0[dm_ch]
            b_ste_v = b0_v.detach() + p0_v - p0_v.detach()
            al = (
                cfg.ratio_loss_weight * load_balancing_loss(p0_v.unsqueeze(0), b0_v.unsqueeze(0), cfg.stage0_downsample_factor)
                + 0.5 * chunk_rate_loss(b_ste_v.mean(), 1.0 / cfg.stage0_downsample_factor)
            )
            keep0 = float(b0_v.float().mean().item())

            # FineWeb replay regularization
            rep_loss = torch.tensor(0.0, device=dev)
            if args.replay_frac > 0.0:
                rb = max(1, args.batch_size // 4)
                hi = len(replay_arr) - args.block_size - 2
                starts = replay_rng.integers(0, hi, size=rb)
                seqs = np.stack([replay_arr[s : s + args.block_size + 1] for s in starts]).astype(np.int64)
                rx = torch.from_numpy(seqs[:, :-1]).to(dev)
                ry = torch.from_numpy(seqs[:, 1:]).to(dev)
                with amp:
                    _, rep_ce = policy(rx, ry)
                aux_rep = collect_moe_aux_loss(policy)
                rp, rbk = policy.router_ios[0]
                rb_ste = rbk.detach() + rp - rp.detach()
                ral = (
                    cfg.ratio_loss_weight * load_balancing_loss(rp, rbk, cfg.stage0_downsample_factor)
                    + 0.5 * chunk_rate_loss(rb_ste.mean(), 1.0 / cfg.stage0_downsample_factor)
                )
                rep_loss = rep_ce + 1.0 * ral + (aux_rep if aux_rep is not None else 0.0)

            dpo_term = dpo_loss + args.rpo_alpha * rpo_nll + 1.0 * al + (aux_dpo if aux_dpo is not None else 0.0)
            loss = (1.0 - args.replay_frac) * dpo_term + args.replay_frac * rep_loss
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
            opt.step()

            if step % args.log_every == 0 or step == args.steps:
                acc_pair = float((logits_diff.detach() > 0).float().mean().item())
                rec = {
                    "step": step,
                    "dpo_loss": round(float(dpo_loss.detach().item()), 5),
                    "rpo_nll_bpb": round(float(rpo_nll.detach().item()) / LN2, 5),
                    "pair_acc": round(acc_pair, 4),
                    "reward_margin": round(float((args.beta * logits_diff.detach().mean()).item()), 5),
                    "replay_bpb": round(float(rep_loss.detach().item()) / LN2, 5),
                    "keep0": round(keep0, 4),
                    "gn": round(gn, 3),
                }
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                print(
                    f"  step {step:4d}/{args.steps} dpo={rec['dpo_loss']:.4f} "
                    f"pair_acc={rec['pair_acc']:.3f} margin={rec['reward_margin']:+.3f} "
                    f"nll={rec['rpo_nll_bpb']:.4f} replay={rec['replay_bpb']:.4f} keep0={rec['keep0']:.3f}",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                policy.eval()
                ev = eval_ambient_nll(policy, eval_batches, dev.type)
                gd = eval_ambient_nll(policy, gold_batches, dev.type) if gold_batches else ev
                dv = _eval_dpo_val(policy, ref_model, val_pairs, args.batch_size, args.block_size, args.beta, dev, amp)
                ev_rec = {
                    "step": step,
                    "eval_gen_bpb": ev["weighted_bpb"],
                    "eval_gold_bpb": gd["weighted_bpb"],
                    **dv,
                }
                lf.write(json.dumps(ev_rec) + "\n")
                lf.flush()
                print(
                    f"  EVAL step {step:4d} eval_gen={ev['weighted_bpb']:.4f} eval_gold={gd['weighted_bpb']:.4f} "
                    f"val_dpo={dv['val_dpo_loss']:.4f} val_acc={dv['val_pair_acc']:.3f} val_margin={dv['val_margin']:+.3f}",
                    flush=True,
                )
                payload = {"step": step, "model": policy.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}
                if dv["val_dpo_loss"] < best_fallback:
                    best_fallback = dv["val_dpo_loss"]
                    torch.save(payload, fallback_path)
                if gd["weighted_bpb"] <= gold_limit and dv["val_dpo_loss"] < best_guarded:
                    best_guarded = dv["val_dpo_loss"]
                    saved_guarded = True
                    torch.save(payload, best_path)
                    print(f"    -> saved {best_path} (val_dpo={best_guarded:.5f})", flush=True)

    if not saved_guarded:
        fallback_ck = torch.load(fallback_path, map_location="cpu", weights_only=False)
        torch.save(fallback_ck, best_path)
        print(f"No guarded ckpt beat step 0; fell back to {fallback_path} -> {best_path}", flush=True)

    torch.save({"step": args.steps, "model": policy.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}, out / "ckpt_last.pt")
    return str(best_path)


def cmd_judge_eval(args) -> dict:
    api_key = os.environ.get("QWEN_TOKEN_PLAN_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("QWEN_TOKEN_PLAN_API_KEY required for judge-eval")

    base_ckpt = args.init_from
    dpo_ckpt = str(Path(args.out) / "ckpt_best.pt")

    eval_rows = load_jsonl(Path(args.eval_data))
    gold_rows = load_jsonl(Path(args.gold_eval_data)) if args.gold_eval_data else []
    rng = random.Random(args.seed + 42)
    sample_gen = stratified_sample_prompts(eval_rows, 20, seed=args.seed + 1)
    sample_gold = stratified_sample_prompts(gold_rows, min(20, len(gold_rows)), seed=args.seed + 2) if gold_rows else []
    test_rows = sample_gen + sample_gold

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    def _gen_for_ckpt(ckpt_p: str) -> dict[str, str]:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        m = HNetV5ByteLM(build_cfg(ck)).to(dev).eval()
        m.load_state_dict(ck["model"], strict=True)
        dec = StaticV16Decoder(m, max_bytes=1536, mode="cudagraph")
        out_map = {}
        for idx, r in enumerate(test_rows):
            mx = 760 if r["mode"] == "ambient_scene" else 220
            txt, _, _, _ = generate_until_eos(
                dec, r["prompt"].encode("ascii"), max_new_bytes=mx,
                temperature=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10, seed=args.seed + idx
            )
            out_map[r["id"]] = txt
        for si, sc in enumerate(LIVE_SCENES):
            hist: list[str] = []
            for ti in range(sc["turns"]):
                spk = sc["speakers"][ti % len(sc["speakers"])]
                tp = sc["prompt"] + ("\n".join(hist) + "\n" if hist else "") + f"{spk}:"
                turn_t, _, _, _ = generate_until_eos(
                    dec, tp.encode("utf-8"), max_new_bytes=220,
                    temperature=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10,
                    seed=args.seed + 500 + si * 20 + ti, stop_seq=b"\n",
                )
                fl = turn_t.splitlines()[0].rstrip() if turn_t.splitlines() else turn_t
                if not fl.startswith(" "):
                    fl = " " + fl.lstrip()
                hist.append(f"{spk}:{fl}")
            out_map[sc["id"]] = "\n".join(hist)
        del dec, m
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return out_map

    print(f"Generating blind judge samples from {base_ckpt} and {dpo_ckpt}...", flush=True)
    base_gens = _gen_for_ckpt(base_ckpt)
    dpo_gens = _gen_for_ckpt(dpo_ckpt)

    all_items = [(r["id"], r["prompt"]) for r in test_rows] + [(sc["id"], sc["prompt"]) for sc in LIVE_SCENES]
    flips = [rng.random() < 0.5 for _ in all_items]

    def _judge_pair(i: int) -> tuple[str, float, float]:
        item_id, ptxt = all_items[i]
        tb, td = base_gens[item_id], dpo_gens[item_id]
        cands = [td, tb] if flips[i] else [tb, td]
        c_block = f"[Candidate 1]\n{cands[0]}\n\n[Candidate 2]\n{cands[1]}"
        msg = (
            f"Scene prompt:\n{ptxt}\n\n"
            f"Rate Candidate 1 and Candidate 2 independently (1..5) on semantic coherence, physical/world plausibility, and grounded RPG speech.\n\n"
            f"{c_block}\n\n"
            f'Return ONLY JSON: {{"scores": [s1, s2]}}'
        )
        if args.judge_workers <= 1:
            time.sleep(1.5)
        raw = _call_judge_with_retry(args.judge_base_url, api_key, args.judge_model, msg, max_tokens=80)
        s1, s2 = 3.0, 3.0
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                sc = json.loads(m.group(0)).get("scores", [3.0, 3.0])
                s1, s2 = float(sc[0]), float(sc[1])
            except Exception:
                pass
        return (item_id, s1, s2) if flips[i] else (item_id, s2, s1)

    dpo_scores, base_scores, details = [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
        for item_id, sd, sb in ex.map(_judge_pair, range(len(all_items))):
            dpo_scores.append(sd)
            base_scores.append(sb)
            details.append({"id": item_id, "dpo_score": sd, "base_score": sb})

    wins = sum(1 for d, b in zip(dpo_scores, base_scores) if d > b)
    ties = sum(1 for d, b in zip(dpo_scores, base_scores) if d == b)
    losses = sum(1 for d, b in zip(dpo_scores, base_scores) if d < b)
    rep = {
        "n_items": len(all_items),
        "base_mean_coherence": round(float(np.mean(base_scores)), 4),
        "dpo_mean_coherence": round(float(np.mean(dpo_scores)), 4),
        "delta": round(float(np.mean(dpo_scores) - np.mean(base_scores)), 4),
        "dpo_wins": wins,
        "ties": ties,
        "dpo_losses": losses,
        "details": details,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "blind_judge.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("Blind qwen4-max coherence:", {k: v for k, v in rep.items() if k != "details"}, flush=True)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--stage", choices=["build-pairs", "train-dpo", "judge-eval"], default=None)
    ap.add_argument("--init-from", default="runs/v16-sft-ambient/ckpt_best.pt")
    ap.add_argument("--train-data", default="data/processed/sft/ambient_npc_2500_train.jsonl")
    ap.add_argument("--eval-data", default="data/processed/sft/ambient_npc_2500_eval.jsonl")
    ap.add_argument("--gold-eval-data", default="data/processed/sft/ambient_npc_gold_eval.jsonl")
    ap.add_argument("--pairs-out", default="data/processed/sft/ambient_dpo_pairs.jsonl")
    ap.add_argument("--out", default="runs/v16-dpo-ambient")
    ap.add_argument("--num-prompts", type=int, default=400)
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--rollout-temp", type=float, default=0.75)
    ap.add_argument("--rollout-min-p", type=float, default=0.06)
    ap.add_argument("--min-margin", type=float, default=1.5)
    ap.add_argument("--judge-base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--judge-workers", type=int, default=10)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--rpo-alpha", type=float, default=0.25)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--replay-frac", type=float, default=0.25)
    ap.add_argument("--replay-npy", default="data/processed/v5cache/fineweb_11500mb.train.npy")
    ap.add_argument("--log-every", type=int, default=15)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--no-flex", action="store_true")
    ap.add_argument("--rebuild-pairs", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.run_all or args.stage == "build-pairs":
        cmd_build_pairs(args)
    if args.run_all or args.stage == "train-dpo":
        cmd_train_dpo(args)
    if args.run_all or args.stage == "judge-eval":
        cmd_judge_eval(args)
    if not args.run_all and args.stage is None:
        ap.error("Pass --run-all or --stage ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
