#!/usr/bin/env python3
"""Unified post-training CLI: SFT (ambient/RPG), on-policy DPO, and 3-teacher Mini-MOPD."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
sys.path.insert(0, str(ROOT / "tools" / "sft"))

from common import (  # noqa: E402
    LN2, amp_ctx, build_cfg, cosine_lr as lr_at, git_commit,
    load_ckpt_model, load_jsonl, masked_router_loss,
)
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from moe import collect_moe_aux_loss  # noqa: E402

EOS_SUFFIX = "\n\n"
DEFAULT_BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_JUDGE_MODEL = "qwen4-max"
GLUE_TYPO_RE = re.compile(r"[a-z]{2,}[A-Z][a-z]{1,}")
BLEED_WORDS_RE = re.compile(
    r"\b(?:British|French|American|German|Chinese|European|posttest|argon|condom|software|website|railway)\b", re.I
)
PRICE_RE = re.compile(
    r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty)\s+(silver|silvers|copper|coppers|gold|crown|crowns)\b",
    re.I,
)


def encode_ambient_row(row: dict) -> tuple[bytes, int, int, bytes, dict]:
    assert EOS_SUFFIX not in row["completion"], f"EOS delimiter found inside completion of {row['id']}"
    pb = row["prompt"].encode("ascii")
    cb = (row["completion"] + EOS_SUFFIX).encode("ascii")
    return pb + cb, len(pb), len(cb), cb, row


def encode_rpg_row(r: dict) -> tuple[bytes, int, int, bytes, dict]:
    pb = r["prompt"].encode("ascii")
    cb = (r["target"] + "\n").encode("ascii")
    return pb + cb, len(pb), len(cb), cb, r


def encode_rpg_train_row(row: dict) -> tuple[bytes, list[tuple[int, int]], bytes]:
    header = [f"### role: {row['role']}", f"### voice: {', '.join(row['traits'])}"]
    header.extend(ln for ln in row["prompt"].splitlines() if ln.startswith("### said: "))
    buf = bytearray(("\n".join(header) + "\n").encode("ascii"))
    spans: list[tuple[int, int]] = []
    exp = bytearray()
    for t in row["turns"]:
        buf.extend((f"### player: {t['player']}\n### intent: {t['intent']}\n### facts: {t['facts']}\n### reply: ").encode("ascii"))
        s = len(buf)
        tr = (t["reply"] + "\n").encode("ascii")
        buf.extend(tr)
        spans.append((s, len(buf)))
        exp.extend(tr)
    full_b = bytes(buf)
    assert full_b.decode("ascii") == row["text"], "encoded text mismatch"
    return full_b, spans, bytes(exp)


def collate_batch(
    items: list[tuple[bytes, int | list[tuple[int, int]], ...]],
    block_size: int, device: torch.device, verify_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x[0]) for x in items)
    assert max_len <= block_size, f"row length {max_len} > block_size {block_size}"
    B = len(items)
    xs = torch.full((B, max_len), 10, dtype=torch.long)
    comp_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
    doc_mask = torch.zeros((B, max_len), dtype=torch.bool)
    for j, it in enumerate(items):
        full_b = it[0]
        n = len(full_b)
        xs[j, :n] = torch.tensor(list(full_b), dtype=torch.long)
        doc_mask[j, :n] = True
        if isinstance(it[1], list):
            for s, e in it[1]:
                comp_mask[j, s - 1 : e - 1] = True
        else:
            p_len, c_len = int(it[1]), int(it[2])
            comp_mask[j, p_len - 1 : p_len + c_len - 1] = True
    if verify_first:
        exp = items[0][2] if isinstance(items[0][1], list) else items[0][3]
        decoded0 = bytes(xs[0, 1:][comp_mask[0]].tolist())
        assert decoded0 == exp, f"completion mask mismatch: {decoded0!r} != {exp!r}"
    return xs.to(device), comp_mask.to(device), doc_mask.to(device)


def build_eval_batches(rows: list[dict], batch_size: int, block_size: int, device: torch.device) -> list[dict]:
    encoded = [encode_ambient_row(r) for r in rows]
    batches = []
    for i0 in range(0, len(encoded), batch_size):
        sub = encoded[i0 : i0 + batch_size]
        xs, cmask, dmask = collate_batch(sub, block_size, device, verify_first=(i0 == 0))
        batches.append({
            "xs": xs, "comp_mask": cmask, "doc_mask": dmask,
            "comp_lens": [x[2] for x in sub],
            "modes": [x[4]["mode"] for x in sub],
            "biomes": [x[4].get("biome", "rpg") for x in sub],
        })
    return batches


@torch.no_grad()
def eval_ambient_nll(model: HNetV5ByteLM, batches: list[dict], dev_type: str) -> dict:
    row_nats, row_lens, row_modes = [], [], []
    amp = amp_ctx(dev_type)
    for b in batches:
        xs = b["xs"]
        with amp:
            logits, _ = model(xs)
        ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, 256), xs[:, 1:].reshape(-1), reduction="none").view(xs.shape[0], xs.shape[1] - 1)
        cm = b["comp_mask"]
        row_nats.extend(((ce * cm).sum(dim=1) / cm.sum(dim=1).clamp(min=1)).cpu().tolist())
        row_lens.extend(b["comp_lens"])
        row_modes.extend(b["modes"])
    nats, lens = np.asarray(row_nats, dtype=np.float64), np.asarray(row_lens, dtype=np.float64)
    wbpb = float(np.sum(nats * lens) / np.sum(lens) / LN2)
    mbpb = float(nats.mean() / LN2)
    sem_bpb = float(np.std(nats, ddof=1) / math.sqrt(len(nats)) / LN2) if len(nats) > 1 else 0.0
    by_mode_idx: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(row_modes):
        by_mode_idx[m].append(i)
    by_mode = {
        m: {"n": len(idxs), "weighted_bpb": round(float(np.sum(nats[idxs] * lens[idxs]) / np.sum(lens[idxs]) / LN2), 5),
            "mean_bpb": round(float(nats[idxs].mean() / LN2), 5)}
        for m, idxs in sorted(by_mode_idx.items())
    }
    return {"n": len(row_nats), "weighted_bpb": round(wbpb, 5), "mean_bpb": round(mbpb, 5), "sem_bpb": round(sem_bpb, 5), "by_mode": by_mode}


def _fmt_modes(ev: dict) -> str:
    return " ".join(f"{m[:2]}={v['weighted_bpb']:.4f}" for m, v in sorted(ev["by_mode"].items()))


def _make_adamw(model: HNetV5ByteLM, lr: float, wd: float, fused: bool = False):
    opt = torch.optim.AdamW(model.param_groups(lr, wd), lr=lr, weight_decay=wd, betas=(0.9, 0.95), fused=fused)
    for g in opt.param_groups:
        g["_mult"] = g["lr"] / lr
    return opt


def _run_sft(args, kind: str) -> int:
    assert 0.0 <= args.replay_frac < 1.0
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    data_rng = random.Random(args.seed)
    replay_arr = np.load(args.replay_npy, mmap_mode="r") if args.replay_frac > 0.0 else None
    replay_rng = np.random.default_rng(args.seed + 7919) if replay_arr is not None else None

    lrm = tuple(float(x) for x in args.lr_mults.split(","))
    model, cfg, ck_init = load_ckpt_model(
        args.init_from, dev, block_size=args.block_size, no_flex=args.no_flex, lr_multipliers=lrm, eval_mode=False
    )
    train_rows, eval_rows = load_jsonl(Path(args.train_data)), load_jsonl(Path(args.eval_data))
    gold_rows = load_jsonl(Path(args.gold_eval_data)) if getattr(args, "gold_eval_data", None) else []

    if kind == "ambient":
        encoded_train = [encode_ambient_row(r) for r in train_rows]
        eval_batches = build_eval_batches(eval_rows, args.eval_batch_size, args.block_size, dev)
        gold_batches = build_eval_batches(gold_rows, args.eval_batch_size, args.block_size, dev) if gold_rows else []
        def do_eval():
            model.eval()
            ev_g = eval_ambient_nll(model, eval_batches, dev.type)
            ev_au = eval_ambient_nll(model, gold_batches, dev.type) if gold_batches else None
            model.train()
            return ev_g["weighted_bpb"], {"eval_gen": ev_g, "eval_gold": ev_au}
    else:
        from eval_suite import encode_rpg_eval_batches, eval_rpg_nll_pass
        encoded_train = [encode_rpg_train_row(r) for r in train_rows]
        eval_batches = encode_rpg_eval_batches(eval_rows, args.eval_batch_size, str(dev.type))
        eval_lens = np.asarray([len(r["target"].encode("ascii")) + 1 for r in eval_rows], dtype=np.float64)
        def do_eval():
            model.eval()
            bn, _ = eval_rpg_nll_pass(model, eval_batches, str(dev.type))
            wb = round(float(np.sum(bn * eval_lens) / np.sum(eval_lens)) / LN2, 5)
            mb = round(float(bn.mean()) / LN2, 5)
            sem = round(float(np.std(bn, ddof=1) / math.sqrt(len(bn)) / LN2), 5)
            model.train()
            return wb, {"eval_bark_bpb": wb, "eval_mean_bpb": mb, "eval_sem_bpb": sem}

    n_par = model.n_params()
    (out / "config.json").write_text(json.dumps({
        "args": vars(args), "hcfg": asdict(cfg), "n_params": n_par,
        "init_from": args.init_from, "init_step": ck_init.get("step"),
        "train_rows": len(train_rows), "eval_rows": len(eval_rows), "git_commit": git_commit(),
    }, indent=2) + "\n")
    opt = _make_adamw(model, args.lr, args.weight_decay)
    warmup, amp = int(args.steps * args.warmup_frac), amp_ctx(dev)
    log_f = (out / "log.jsonl").open("w")
    indices, pos = [], 0

    def next_items(n_items: int):
        nonlocal indices, pos
        res = []
        while len(res) < n_items:
            if pos >= len(indices):
                indices = list(range(len(encoded_train)))
                data_rng.shuffle(indices)
                pos = 0
            take = min(n_items - len(res), len(indices) - pos)
            res.extend(encoded_train[i] for i in indices[pos : pos + take])
            pos += take
        return res

    best_bpb, best_info = do_eval()
    best_step = 0
    best_ckpt = out / "ckpt_best.pt"
    torch.save({"model": model.state_dict(), "step": 0, "best_bpb": best_bpb, "hcfg": asdict(cfg), "args": vars(args), "n_params": n_par}, best_ckpt)
    log_f.write(json.dumps({"step": 0, **best_info}) + "\n")
    log_f.flush()
    print(f"sft_{kind} step=0 bpb={best_bpb:.5f} -> {out}", flush=True)

    t0 = last_t = time.time()
    acc_lm = acc_rt = acc_fw = 0.0
    n_fw_steps, keeps = 0, []
    last_bpb = best_bpb
    model.train()

    for step in range(1, args.steps + 1):
        lr = args.lr * lr_at(step, args.steps, warmup)
        for g in opt.param_groups:
            g["lr"] = lr * g["_mult"]
        k_replay = 0
        if replay_arr is not None:
            ex = args.batch_size * args.replay_frac
            k_replay = min(args.batch_size - 1, int(ex) + (1 if replay_rng.random() < (ex - int(ex)) else 0))
        n_sft = args.batch_size - k_replay
        xs_sft, cmask, dmask_sft = collate_batch(next_items(n_sft), args.block_size, dev, verify_first=(step == 1))
        if k_replay > 0:
            ml = xs_sft.shape[1]
            starts = replay_rng.integers(0, len(replay_arr) - ml, size=k_replay)
            xs_fw = torch.from_numpy(np.stack([replay_arr[int(s) : int(s) + ml] for s in starts]).astype(np.int64)).to(dev)
            xs = torch.cat([xs_sft, xs_fw], dim=0)
            dmask = torch.cat([dmask_sft, torch.ones((k_replay, ml), dtype=torch.bool, device=dev)], dim=0)
        else:
            xs, dmask = xs_sft, dmask_sft

        with amp:
            logits, _ = model(xs)
        ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, 256), xs[:, 1:].reshape(-1), reduction="none").view(args.batch_size, xs.shape[1] - 1)
        loss_sft = ce[:n_sft][cmask].mean()
        if k_replay > 0:
            loss_fw = ce[n_sft:].mean()
            loss_lm = (1.0 - args.replay_frac) * loss_sft + args.replay_frac * loss_fw
            acc_fw += float(loss_fw.item())
            n_fw_steps += 1
        else:
            loss_lm = loss_sft

        loss_rt = masked_router_loss(model.router_ios, dmask, cfg)
        moe_aux = collect_moe_aux_loss(model)
        total = loss_lm + loss_rt + (moe_aux if moe_aux is not None else 0.0)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc_lm += float(loss_sft.item())
        acc_rt += float(loss_rt.item())
        keeps.append(float(model.router_ios[0][1][dmask].float().mean().item()))

        if step % args.log_every == 0 or step == args.steps:
            dt = max(time.time() - last_t, 1e-9)
            last_t = time.time()
            n_win = args.log_every if step % args.log_every == 0 else (step % args.log_every)
            rec = {"step": step, "train_bpb": round((acc_lm / n_win) / LN2, 5), "loss_router": round(acc_rt / n_win, 4),
                   "keep0": round(float(np.mean(keeps)), 4), "lr": lr, "it_per_s": round(n_win / dt, 2)}
            if n_fw_steps > 0:
                rec["train_replay_bpb"] = round((acc_fw / n_fw_steps) / LN2, 5)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(f"step {step:5d}/{args.steps} train_bpb={rec['train_bpb']:.4f} keep0={rec['keep0']:.3f} lr={lr:.2e} {rec['it_per_s']:.1f} it/s", flush=True)
            acc_lm = acc_rt = acc_fw = 0.0
            n_fw_steps = 0
            keeps.clear()

        if step % args.eval_every == 0 or step == args.steps:
            last_bpb, info = do_eval()
            if last_bpb < best_bpb:
                best_bpb, best_step = last_bpb, step
                torch.save({"model": model.state_dict(), "step": step, "best_bpb": best_bpb, "hcfg": asdict(cfg), "args": vars(args), "n_params": n_par}, best_ckpt)
            log_f.write(json.dumps({"step": step, **info, "best_bpb": best_bpb, "best_step": best_step}) + "\n")
            log_f.flush()
            print(f"  EVAL step {step:5d}: bpb={last_bpb:.5f} best={best_bpb:.5f}@{best_step}", flush=True)

    torch.save({"model": model.state_dict(), "step": args.steps, "last_bpb": last_bpb, "best_bpb": best_bpb, "best_step": best_step, "hcfg": asdict(cfg), "args": vars(args), "n_params": n_par}, out / "ckpt_final.pt")
    log_f.close()
    print(f"Done in {(time.time() - t0)/60:.1f} min -> {out} (best={best_bpb:.5f} at step {best_step})")
    return 0


# ---- DPO ---------------------------------------------------------------------

def prog_score_rollout(row: dict, text: str, hit_eos: bool) -> tuple[float, dict]:
    from eval_suite import _diversity_stats
    from gen_prosium_ambient import extract_cast_from_prompt, find_soft_warnings, validate_dialogue
    card = {"biome": row["biome"], "mode": row["mode"], "mood": row["mood"], "cast": extract_cast_from_prompt(row["prompt"]), "prompt": row["prompt"]}
    ok, reason, clean_comp = validate_dialogue(card, text)
    sw = find_soft_warnings(clean_comp if ok else text)
    rep3 = float(_diversity_stats([text])["rep_3_rate"])
    glued, bleed = len(GLUE_TYPO_RE.findall(text)), len(BLEED_WORDS_RE.findall(text))
    price_warn = 0
    if row["biome"] == "market_haggling" and len([ln for ln in text.splitlines() if ":" in ln]) >= 2:
        nums = [m.group(1).lower() for m in PRICE_RE.finditer(text)]
        if len(nums) >= 4 and len(set(nums)) == 1:
            price_warn += 1
    score = (0.6 if ok else -2.0) + (0.25 if hit_eos else -1.0) - 0.25 * len(sw) - glued - 1.5 * bleed - 1.5 * rep3 - 0.5 * price_warn
    return round(score, 4), {"ok": ok, "reason": reason, "hit_eos": hit_eos, "soft_warns": len(sw), "glued": glued, "bleed": bleed, "rep3": round(rep3, 4), "price_warn": price_warn}


def _call_judge_with_retry(base_url: str, api_key: str, model: str, prompt_msg: str, max_tokens: int = 180) -> str:
    from gen_prosium_ambient import call_teacher
    msgs = [
        {"role": "system", "content": "You are a strict semantic coherence and RPG dialogue quality judge. Output ONLY valid JSON matching the requested schema."},
        {"role": "user", "content": prompt_msg},
    ]
    last_err = None
    for attempt in range(6):
        try:
            return call_teacher(base_url=base_url, api_key=api_key, model=model, messages=msgs, temperature=0.0, max_tokens=max_tokens, timeout=45, no_thinking=True)
        except Exception as e:
            last_err = e
            time.sleep(min(30.0, 3.0 * (2 ** attempt)))
    raise RuntimeError(f"Judge API failed after retries: {last_err}")


def stratified_sample_prompts(rows: list[dict], n_target: int, seed: int = 1337) -> list[dict]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        buckets.setdefault((r["mode"], r["biome"]), []).append(r)
    for v in buckets.values():
        rng.shuffle(v)
    chosen, seen = [], set()
    for (_m, b), items in sorted(buckets.items()):
        if b == "market_haggling":
            for r in items[: min(len(items), max(8, n_target // 12))]:
                if r["id"] not in seen:
                    chosen.append(r)
                    seen.add(r["id"])
    idx_map = {k: 0 for k in buckets}
    while len(chosen) < n_target:
        progressed = False
        for k in sorted(buckets):
            items = buckets[k]
            while idx_map[k] < len(items) and items[idx_map[k]]["id"] in seen:
                idx_map[k] += 1
            if idx_map[k] < len(items):
                r = items[idx_map[k]]
                idx_map[k] += 1
                chosen.append(r)
                seen.add(r["id"])
                progressed = True
                if len(chosen) >= n_target:
                    break
        if not progressed:
            break
    rng.shuffle(chosen)
    return chosen


def cmd_build_pairs(args) -> list[dict]:
    from eval_suite import generate_until_eos
    from incremental import StaticV16Decoder
    pairs_out = Path(args.pairs_out)
    if not args.rebuild_pairs and pairs_out.exists() and pairs_out.stat().st_size > 0:
        return load_jsonl(pairs_out)
    api_key = os.environ.get("QWEN_TOKEN_PLAN_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("QWEN_TOKEN_PLAN_API_KEY is required")
    prompts = stratified_sample_prompts(load_jsonl(Path(args.train_data)), args.num_prompts, seed=args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _, _ = load_ckpt_model(args.init_from, dev, block_size=2048)
    dec = StaticV16Decoder(model, max_bytes=1536, mode="cudagraph")
    rollouts = []
    for pi, row in enumerate(prompts):
        pb, mx = row["prompt"].encode("ascii"), (760 if row["mode"] == "ambient_scene" else 220)
        cands = []
        for k in range(args.k_rollouts):
            txt, hit_eos, _, _ = generate_until_eos(dec, pb, max_new_bytes=mx, temperature=args.rollout_temp, min_p=args.rollout_min_p, dry_mult=0.8, dry_min_len=10, seed=args.seed + pi * 97 + k * 1009)
            pscore, pdet = prog_score_rollout(row, txt, hit_eos)
            cands.append({"text": txt, "hit_eos": hit_eos, "prog_score": pscore, "prog_detail": pdet})
        rollouts.append(cands)
    del dec, model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    judge_scores = [[3.0] * args.k_rollouts for _ in prompts]
    def _job(idx: int):
        c_blk = "\n\n".join(f"[Candidate {i+1}]\n{c['text']}" for i, c in enumerate(rollouts[idx]))
        msg = f"Scene prompt:\n{prompts[idx]['prompt']}\n\nRate each candidate 1..5 on semantic coherence and world logic.\n\n{c_blk}\n\nReturn ONLY JSON: {{\"scores\": [s1, s2, s3, s4]}}"
        try:
            raw = _call_judge_with_retry(args.judge_base_url, api_key, args.judge_model, msg, max_tokens=120)
            m = re.search(r"\{.*\}", raw, re.S)
            sc = json.loads(m.group(0)).get("scores", []) if m else []
            if isinstance(sc, list) and len(sc) == args.k_rollouts:
                return idx, [float(max(1.0, min(5.0, float(v)))) for v in sc]
        except Exception:
            pass
        return idx, [3.0] * args.k_rollouts

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
        for idx, sc in ex.map(_job, range(len(prompts))):
            judge_scores[idx] = sc

    pairs = []
    for row, cands, jscores in zip(prompts, rollouts, judge_scores):
        for c, js in zip(cands, jscores):
            c["judge_score"], c["total_score"] = js, round(js + c["prog_score"], 4)
        ranked = sorted(cands, key=lambda d: d["total_score"], reverse=True)
        best, worst = ranked[0], ranked[-1]
        margin = best["total_score"] - worst["total_score"]
        if best["prog_detail"]["ok"] and best["hit_eos"] and best["text"].strip() != worst["text"].strip() and margin >= args.min_margin and best["judge_score"] >= 3.0:
            ch, rj = best["text"].replace(EOS_SUFFIX, "\n").rstrip(), worst["text"].replace(EOS_SUFFIX, "\n").rstrip()
            if len(ch) >= 12 and len(rj) >= 4 and len(row["prompt"].encode("ascii")) + max(len(ch), len(rj)) + 4 <= 2048:
                pairs.append({
                    "id": row["id"], "biome": row["biome"], "mode": row["mode"], "mood": row["mood"],
                    "prompt": row["prompt"], "chosen": ch, "rejected": rj,
                    "chosen_score": best["total_score"], "rejected_score": worst["total_score"],
                    "chosen_judge": best["judge_score"], "rejected_judge": worst["judge_score"], "margin": round(margin, 4),
                })
    pairs_out.parent.mkdir(parents=True, exist_ok=True)
    pairs_out.write_text("".join(json.dumps(p, ensure_ascii=True) + "\n" for p in pairs), encoding="utf-8")
    print(f"Built {len(pairs)} DPO pairs -> {pairs_out}", flush=True)
    return pairs


def _encode_pair_side(prompt: str, completion: str):
    pb, cb = prompt.encode("utf-8"), (completion + EOS_SUFFIX).encode("utf-8")
    return pb + cb, len(pb), len(cb), cb, {}


def _seq_mean_logp(model: HNetV5ByteLM, xs: torch.Tensor, cmask: torch.Tensor, amp):
    with amp:
        logits, _ = model(xs)
    tok_lp = F.log_softmax(logits[:, :-1].float(), dim=-1).gather(-1, xs[:, 1:].unsqueeze(-1)).squeeze(-1)
    cm_f = cmask.float()
    return (tok_lp * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0), model.router_ios


@torch.no_grad()
def _eval_dpo_val(policy, ref_model, val_pairs, batch_size, block_size, beta, dev, amp) -> dict:
    losses, accs, margins = [], [], []
    for i0 in range(0, len(val_pairs), batch_size):
        sub = val_pairs[i0 : i0 + batch_size]
        xs_ch, cm_ch, _ = collate_batch([_encode_pair_side(p["prompt"], p["chosen"]) for p in sub], block_size, dev)
        xs_rj, cm_rj, _ = collate_batch([_encode_pair_side(p["prompt"], p["rejected"]) for p in sub], block_size, dev)
        lp_ch, _ = _seq_mean_logp(policy, xs_ch, cm_ch, amp)
        lp_rj, _ = _seq_mean_logp(policy, xs_rj, cm_rj, amp)
        ref_ch, _ = _seq_mean_logp(ref_model, xs_ch, cm_ch, amp)
        ref_rj, _ = _seq_mean_logp(ref_model, xs_rj, cm_rj, amp)
        ld = (lp_ch - ref_ch) - (lp_rj - ref_rj)
        losses.extend((-F.logsigmoid(beta * ld)).cpu().tolist())
        accs.extend((ld > 0).float().cpu().tolist())
        margins.extend((beta * ld).cpu().tolist())
    return {"val_dpo_loss": round(float(np.mean(losses)), 5), "val_pair_acc": round(float(np.mean(accs)), 4), "val_margin": round(float(np.mean(margins)), 5)}


def cmd_train_dpo(args) -> str:
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    pairs = load_jsonl(Path(args.pairs_out))
    assert len(pairs) >= 16
    idxs = list(range(len(pairs)))
    random.Random(args.seed + 101).shuffle(idxs)
    n_val = max(16, int(round(0.10 * len(pairs)))) if len(pairs) >= 40 else max(4, len(pairs) // 5)
    val_pairs, train_pairs = [pairs[i] for i in idxs[:n_val]], [pairs[i] for i in idxs[n_val:]]

    eval_batches = build_eval_batches(load_jsonl(Path(args.eval_data)), 16, args.block_size, dev)
    gold_batches = build_eval_batches(load_jsonl(Path(args.gold_eval_data)), 16, args.block_size, dev) if args.gold_eval_data else []
    replay_arr = np.load(args.replay_npy, mmap_mode="r")
    replay_rng = np.random.default_rng(args.seed + 7919)

    policy, cfg, ck_init = load_ckpt_model(args.init_from, dev, block_size=args.block_size, no_flex=args.no_flex, lr_multipliers=(1.0, 1.0, 1.0), eval_mode=False)
    ref_model = HNetV5ByteLM(cfg).to(dev).eval()
    ref_model.load_state_dict(ck_init["model"], strict=True)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    opt = _make_adamw(policy, args.lr, args.weight_decay, fused=(dev.type == "cuda"))
    amp = amp_ctx(dev)

    policy.eval()
    ev0 = eval_ambient_nll(policy, eval_batches, dev.type)
    gd0 = eval_ambient_nll(policy, gold_batches, dev.type) if gold_batches else ev0
    dv0 = _eval_dpo_val(policy, ref_model, val_pairs, args.batch_size, args.block_size, args.beta, dev, amp)
    gold_limit = gd0["weighted_bpb"] + 0.12
    best_guarded = best_fallback = dv0["val_dpo_loss"]
    best_path, fallback_path = out / "ckpt_best.pt", out / "ckpt_fallback.pt"
    init_pay = {"step": 0, "model": policy.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}
    torch.save(init_pay, best_path)
    torch.save(init_pay, fallback_path)
    saved_guarded, warmup = False, max(1, int(args.steps * 0.08))

    with open(out / "log.jsonl", "w", encoding="utf-8") as lf:
        lf.write(json.dumps({"step": 0, "eval_gen_bpb": ev0["weighted_bpb"], "eval_gold_bpb": gd0["weighted_bpb"], **dv0}) + "\n")
        for step in range(1, args.steps + 1):
            policy.train()
            lr = args.lr * lr_at(step, args.steps, warmup)
            for g in opt.param_groups:
                g["lr"] = lr * g["_mult"]
            batch_pairs = [train_pairs[rng.randrange(len(train_pairs))] for _ in range(args.batch_size)]
            xs_ch, cm_ch, dm_ch = collate_batch([_encode_pair_side(p["prompt"], p["chosen"]) for p in batch_pairs], args.block_size, dev)
            xs_rj, cm_rj, _ = collate_batch([_encode_pair_side(p["prompt"], p["rejected"]) for p in batch_pairs], args.block_size, dev)
            opt.zero_grad(set_to_none=True)
            lp_ch, ios_ch = _seq_mean_logp(policy, xs_ch, cm_ch, amp)
            lp_rj, _ = _seq_mean_logp(policy, xs_rj, cm_rj, amp)
            aux_dpo = collect_moe_aux_loss(policy)
            with torch.no_grad():
                ref_ch, _ = _seq_mean_logp(ref_model, xs_ch, cm_ch, amp)
                ref_rj, _ = _seq_mean_logp(ref_model, xs_rj, cm_rj, amp)
            ld = (lp_ch - ref_ch) - (lp_rj - ref_rj)
            dpo_loss, rpo_nll = -F.logsigmoid(args.beta * ld).mean(), -lp_ch.mean()
            al = masked_router_loss(ios_ch, dm_ch, cfg)
            keep0 = float(ios_ch[0][1][dm_ch].float().mean().item())
            rep_loss = torch.tensor(0.0, device=dev)
            if args.replay_frac > 0.0:
                rb = max(1, args.batch_size // 4)
                starts = replay_rng.integers(0, len(replay_arr) - args.block_size - 2, size=rb)
                seqs = np.stack([replay_arr[s : s + args.block_size + 1] for s in starts]).astype(np.int64)
                with amp:
                    _, rep_ce = policy(torch.from_numpy(seqs[:, :-1]).to(dev), torch.from_numpy(seqs[:, 1:]).to(dev))
                aux_rep = collect_moe_aux_loss(policy)
                ral = masked_router_loss(policy.router_ios, torch.ones((rb, args.block_size), dtype=torch.bool, device=dev), cfg)
                rep_loss = rep_ce + ral + (aux_rep if aux_rep is not None else 0.0)
            loss = (1.0 - args.replay_frac) * (dpo_loss + args.rpo_alpha * rpo_nll + al + (aux_dpo if aux_dpo is not None else 0.0)) + args.replay_frac * rep_loss
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
            opt.step()
            if step % args.log_every == 0 or step == args.steps:
                rec = {"step": step, "dpo_loss": round(float(dpo_loss.item()), 5), "rpo_nll_bpb": round(float(rpo_nll.item()) / LN2, 5),
                       "pair_acc": round(float((ld.detach() > 0).float().mean().item()), 4),
                       "reward_margin": round(float((args.beta * ld.detach().mean()).item()), 5),
                       "replay_bpb": round(float(rep_loss.detach().item()) / LN2, 5), "keep0": round(keep0, 4), "gn": round(gn, 3)}
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                print(f"  step {step:4d}/{args.steps} dpo={rec['dpo_loss']:.4f} acc={rec['pair_acc']:.3f} margin={rec['reward_margin']:+.3f}", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                policy.eval()
                ev = eval_ambient_nll(policy, eval_batches, dev.type)
                gd = eval_ambient_nll(policy, gold_batches, dev.type) if gold_batches else ev
                dv = _eval_dpo_val(policy, ref_model, val_pairs, args.batch_size, args.block_size, args.beta, dev, amp)
                lf.write(json.dumps({"step": step, "eval_gen_bpb": ev["weighted_bpb"], "eval_gold_bpb": gd["weighted_bpb"], **dv}) + "\n")
                lf.flush()
                pay = {"step": step, "model": policy.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}
                if dv["val_dpo_loss"] < best_fallback:
                    best_fallback = dv["val_dpo_loss"]
                    torch.save(pay, fallback_path)
                if gd["weighted_bpb"] <= gold_limit and dv["val_dpo_loss"] < best_guarded:
                    best_guarded, saved_guarded = dv["val_dpo_loss"], True
                    torch.save(pay, best_path)
    if not saved_guarded:
        torch.save(torch.load(fallback_path, map_location="cpu", weights_only=False), best_path)
    torch.save({"step": args.steps, "model": policy.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}, out / "ckpt_last.pt")
    return str(best_path)


def cmd_judge_eval(args) -> dict:
    from eval_suite import LIVE_SCENES, generate_until_eos
    from incremental import StaticV16Decoder
    api_key = os.environ.get("QWEN_TOKEN_PLAN_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("QWEN_TOKEN_PLAN_API_KEY required")
    rng = random.Random(args.seed + 42)
    s_gen = stratified_sample_prompts(load_jsonl(Path(args.eval_data)), 20, seed=args.seed + 1)
    gold_rows = load_jsonl(Path(args.gold_eval_data)) if args.gold_eval_data else []
    s_gold = stratified_sample_prompts(gold_rows, min(20, len(gold_rows)), seed=args.seed + 2) if gold_rows else []
    test_rows = s_gen + s_gold
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    def _gen(ckpt_p: str) -> dict[str, str]:
        m, _, _ = load_ckpt_model(ckpt_p, dev)
        dec = StaticV16Decoder(m, max_bytes=1536, mode="cudagraph")
        out_map = {}
        for idx, r in enumerate(test_rows):
            mx = 760 if r["mode"] == "ambient_scene" else 220
            out_map[r["id"]] = generate_until_eos(dec, r["prompt"].encode("ascii"), max_new_bytes=mx, temperature=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10, seed=args.seed + idx)[0]
        for si, sc in enumerate(LIVE_SCENES):
            hist: list[str] = []
            for ti in range(sc["turns"]):
                spk = sc["speakers"][ti % len(sc["speakers"])]
                tp = sc["prompt"] + ("\n".join(hist) + "\n" if hist else "") + f"{spk}:"
                tt, _, _, _ = generate_until_eos(dec, tp.encode("utf-8"), max_new_bytes=220, temperature=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10, seed=args.seed + 500 + si * 20 + ti, stop_seq=b"\n")
                fl = tt.splitlines()[0].rstrip() if tt.splitlines() else tt
                hist.append(f"{spk}: {fl.lstrip()}")
            out_map[sc["id"]] = "\n".join(hist)
        del dec, m
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return out_map

    base_gens, dpo_gens = _gen(args.init_from), _gen(str(Path(args.out) / "ckpt_best.pt"))
    all_items = [(r["id"], r["prompt"]) for r in test_rows] + [(sc["id"], sc["prompt"]) for sc in LIVE_SCENES]
    flips = [rng.random() < 0.5 for _ in all_items]

    def _judge_pair(i: int):
        iid, ptxt = all_items[i]
        tb, td = base_gens[iid], dpo_gens[iid]
        cands = [td, tb] if flips[i] else [tb, td]
        msg = f"Scene prompt:\n{ptxt}\n\nRate Candidate 1 and Candidate 2 independently (1..5) on semantic coherence and grounded RPG speech.\n\n[Candidate 1]\n{cands[0]}\n\n[Candidate 2]\n{cands[1]}\n\nReturn ONLY JSON: {{\"scores\": [s1, s2]}}"
        if args.judge_workers <= 1:
            time.sleep(1.5)
        s1, s2 = 3.0, 3.0
        try:
            raw = _call_judge_with_retry(args.judge_base_url, api_key, args.judge_model, msg, max_tokens=80)
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                sc = json.loads(m.group(0)).get("scores", [3.0, 3.0])
                s1, s2 = float(sc[0]), float(sc[1])
        except Exception:
            pass
        return (iid, s1, s2) if flips[i] else (iid, s2, s1)

    dpo_s, base_s, details = [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
        for iid, sd, sb in ex.map(_judge_pair, range(len(all_items))):
            dpo_s.append(sd)
            base_s.append(sb)
            details.append({"id": iid, "dpo_score": sd, "base_score": sb})
    rep = {
        "n_items": len(all_items), "base_mean_coherence": round(float(np.mean(base_s)), 4),
        "dpo_mean_coherence": round(float(np.mean(dpo_s)), 4), "delta": round(float(np.mean(dpo_s) - np.mean(base_s)), 4),
        "dpo_wins": sum(d > b for d, b in zip(dpo_s, base_s)), "ties": sum(d == b for d, b in zip(dpo_s, base_s)),
        "dpo_losses": sum(d < b for d, b in zip(dpo_s, base_s)), "details": details,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "blind_judge.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("Blind coherence:", {k: v for k, v in rep.items() if k != "details"}, flush=True)
    return rep


# ---- Mini-MOPD ---------------------------------------------------------------

def _load_frozen_teacher(ckpt_path: str, block_size: int, dev: torch.device) -> HNetV5ByteLM:
    m, _, _ = load_ckpt_model(ckpt_path, dev, block_size=block_size, no_flex=True, eval_mode=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _refresh_rollouts(student, rpg_rows, amb_rows, n_per_domain, block_size, seed, dev):
    from eval_suite import generate_until_eos
    from incremental import StaticV16Decoder
    rng = random.Random(seed)
    was_training = student.training
    student.eval()
    dec = StaticV16Decoder(student, max_bytes=1536, mode="cudagraph", device=dev)
    rpg_buf, amb_buf = [], []
    for buf, rows, is_amb in ((rpg_buf, rpg_rows, False), (amb_buf, amb_rows, True)):
        for i in range(n_per_domain):
            r = rows[rng.randrange(len(rows))]
            pb = r["prompt"].encode("ascii")
            if len(pb) >= block_size - 32:
                continue
            mx = (640 if r["mode"] == "ambient_scene" else 220) if is_amb else 220
            txt, _, _, _ = generate_until_eos(
                dec, pb, max_new_bytes=min(mx, block_size - len(pb) - 4), temperature=0.72, min_p=0.06,
                dry_mult=0.8, dry_min_len=10, seed=seed + (10000 if is_amb else 0) + i * 37,
                stop_seq=(b"\n\n" if is_amb else b"\n"),
            )
            comp = txt.replace(EOS_SUFFIX, "\n").rstrip() if is_amb else txt.split("\n", 1)[0].strip()
            if len(comp.strip()) < (6 if is_amb else 4):
                continue
            try:
                cb = (comp + (EOS_SUFFIX if is_amb else "\n")).encode("ascii")
            except UnicodeEncodeError:
                continue
            if len(pb) + len(cb) <= block_size:
                buf.append((pb + cb, len(pb), len(cb), cb, r))
    del dec
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    student.train(was_training)
    return rpg_buf, amb_buf


@torch.no_grad()
def _eval_slice_bpb(model: HNetV5ByteLM, eval_slice: np.ndarray, block_size: int, dev: torch.device) -> float:
    amp, n_tok, tot_nats = amp_ctx(dev), 0, 0.0
    n_chunks = len(eval_slice) // (block_size + 1)
    for ci in range(0, n_chunks, 8):
        seqs = [eval_slice[j * (block_size + 1) : (j + 1) * (block_size + 1)] for j in range(ci, min(ci + 8, n_chunks))]
        arr = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev)
        with amp:
            _, loss = model(arr[:, :-1].contiguous(), arr[:, 1:].contiguous())
        cnt = arr[:, 1:].numel()
        tot_nats += float(loss.item()) * cnt
        n_tok += cnt
    return round(tot_nats / max(n_tok, 1) / LN2, 5)


def _distill_dialogue_step(student, teacher, cfg, gt_items, on_buf, n_gt, n_on, weight, alpha, block_size, rng, dev, amp):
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
    s_lp, t_lp = F.log_softmax(s_logits[:, :-1].float(), dim=-1), F.log_softmax(t_logits[:, :-1].float(), dim=-1)
    jsd = (0.5 * (F.kl_div(t_lp, s_lp, log_target=True, reduction="none").sum(-1) + F.kl_div(s_lp, t_lp, log_target=True, reduction="none").sum(-1)))[cmask].mean()
    nll_tok = -s_lp.gather(-1, xs[:, 1:].unsqueeze(-1)).squeeze(-1)
    gt_cm = cmask & gt_mask.unsqueeze(1)
    anchor_ce = nll_tok[gt_cm].mean() if gt_cm.any() else nll_tok[cmask].mean()
    rt_loss = masked_router_loss(student.router_ios, dmask, cfg)
    moe_aux = collect_moe_aux_loss(student)
    (weight * (jsd + alpha * anchor_ce + rt_loss + (moe_aux if moe_aux is not None else 0.0))).backward()
    return {"jsd": float(jsd.item()), "ce_bpb": float(anchor_ce.item()) / LN2, "keep0": float(student.router_ios[0][1][dmask].float().mean().item())}


def _distill_prose_step(student, teacher, cfg, fw_arr, ep_arr, bs, weight, block_size, np_rng, dev, amp):
    seqs = []
    for k in range(bs):
        arr = fw_arr if (k % 2 == 0) else ep_arr
        s = int(np_rng.integers(0, len(arr) - block_size - 2))
        seqs.append(arr[s : s + block_size + 1])
    arr_t = torch.from_numpy(np.stack(seqs).astype(np.int64)).to(dev)
    xs, ys = arr_t[:, :-1].contiguous(), arr_t[:, 1:].contiguous()
    with amp:
        s_logits, ce_loss = student(xs, ys)
    with torch.no_grad(), amp:
        t_logits, _ = teacher(xs)
    fkl = F.kl_div(F.log_softmax(s_logits.float(), dim=-1), F.log_softmax(t_logits.float(), dim=-1), log_target=True, reduction="none").sum(-1).mean()
    rt_loss = masked_router_loss(student.router_ios, torch.ones_like(xs, dtype=torch.bool), cfg)
    moe_aux = collect_moe_aux_loss(student)
    (weight * (fkl + 0.20 * ce_loss + rt_loss + (moe_aux if moe_aux is not None else 0.0))).backward()
    return {"fkl": float(fkl.item()), "ce_bpb": float(ce_loss.item()) / LN2, "keep0": float(student.router_ios[0][1].float().mean().item())}


def cmd_mopd(args) -> int:
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng, np_rng = random.Random(args.seed), np.random.default_rng(args.seed + 7919)
    student, cfg, _ = load_ckpt_model(args.student_init, dev, block_size=args.block_size, no_flex=True, lr_multipliers=(1.0, 1.0, 1.0), eval_mode=False)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "hcfg": asdict(cfg)}, indent=2) + "\n")
    t_rpg, t_amb, t_base = (_load_frozen_teacher(p, args.block_size, dev) for p in (args.t_rpg, args.t_amb, args.t_base))

    rpg_rows, rpg_eval_rows = load_jsonl(Path(args.rpg_train)), load_jsonl(Path(args.rpg_eval))[:128]
    amb_rows, amb_eval_rows, amb_gold_rows = load_jsonl(Path(args.amb_train)), load_jsonl(Path(args.amb_eval)), load_jsonl(Path(args.amb_gold))
    rpg_gt, amb_gt = [encode_rpg_row(r) for r in rpg_rows], [encode_ambient_row(r) for r in amb_rows]
    rpg_eval_batches = []
    for i0 in range(0, len(rpg_eval_rows), 16):
        sub = [encode_rpg_row(r) for r in rpg_eval_rows[i0 : i0 + 16]]
        xs, cm, dm = collate_batch(sub, args.block_size, dev, verify_first=(i0 == 0))
        rpg_eval_batches.append({"xs": xs, "comp_mask": cm, "doc_mask": dm, "comp_lens": [x[2] for x in sub], "modes": [x[4]["mode"] for x in sub], "biomes": ["rpg"] * len(sub)})
    amb_eval_batches = build_eval_batches(amb_eval_rows, 16, args.block_size, dev)
    amb_gold_batches = build_eval_batches(amb_gold_rows, 16, args.block_size, dev)
    fw_train, ep_train = np.load(args.fw_train, mmap_mode="r"), np.load(args.epub_train, mmap_mode="r")
    fw_eval = np.load(args.fw_eval, mmap_mode="r")[:65536]
    opt = _make_adamw(student, args.lr, args.weight_decay, fused=(dev.type == "cuda"))
    amp, warmup = amp_ctx(dev), max(1, int(args.steps * args.warmup_frac))

    def _run_eval(step: int) -> dict:
        student.eval()
        r_bpb = float(eval_ambient_nll(student, rpg_eval_batches, dev.type)["weighted_bpb"])
        a_gen = eval_ambient_nll(student, amb_eval_batches, dev.type)["weighted_bpb"]
        a_gold = eval_ambient_nll(student, amb_gold_batches, dev.type)["weighted_bpb"]
        f_bpb = _eval_slice_bpb(student, fw_eval, args.block_size, dev)
        student.train()
        return {"step": step, "rpg_bpb": round(r_bpb, 5), "amb_gen_bpb": round(a_gen, 5), "amb_gold_bpb": round(a_gold, 5),
                "fw_64k_bpb": f_bpb, "score": round((r_bpb + 0.5 * (a_gen + a_gold) + f_bpb) / 3.0, 5)}

    ev0 = _run_eval(0)
    best_score, best_path = ev0["score"], out / "ckpt_best.pt"
    torch.save({"step": 0, "model": student.state_dict(), "hcfg": asdict(cfg), "args": vars(args), **ev0}, best_path)
    rpg_on, amb_on = [], []
    with open(out / "log.jsonl", "w", encoding="utf-8") as lf:
        lf.write(json.dumps(ev0) + "\n")
        t_win = time.perf_counter()
        for step in range(1, args.steps + 1):
            if step == 1 or (args.rollout_every > 0 and (step - 1) % args.rollout_every == 0):
                rpg_on, amb_on = _refresh_rollouts(student, rpg_rows, amb_rows, args.rollout_count, args.block_size, args.seed + step, dev)
            student.train()
            lr = args.lr * lr_at(step, args.steps, warmup)
            for g in opt.param_groups:
                g["lr"] = lr * g["_mult"]
            opt.zero_grad(set_to_none=True)
            sr = _distill_dialogue_step(student, t_rpg, cfg, rpg_gt, rpg_on, 3, 3, 0.35, 0.10, args.block_size, rng, dev, amp)
            sa = _distill_dialogue_step(student, t_amb, cfg, amb_gt, amb_on, 4, 3, 0.45, 0.10, args.block_size, rng, dev, amp)
            sb = _distill_prose_step(student, t_base, cfg, fw_train, ep_train, 3, 0.20, args.prose_len, np_rng, dev, amp)
            gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
            opt.step()
            if step % args.log_every == 0 or step == args.steps:
                dt = max(time.perf_counter() - t_win, 1e-6)
                t_win = time.perf_counter()
                rec = {"step": step, "rpg_jsd": round(sr["jsd"], 4), "amb_jsd": round(sa["jsd"], 4), "base_fkl": round(sb["fkl"], 4),
                       "rpg_ce_bpb": round(sr["ce_bpb"], 4), "amb_ce_bpb": round(sa["ce_bpb"], 4), "fw_ce_bpb": round(sb["ce_bpb"], 4),
                       "keep0": round((sr["keep0"] + sa["keep0"] + sb["keep0"]) / 3.0, 4), "gn": round(gn, 3), "it_s": round(args.log_every / dt, 2)}
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                print(f"  step {step:4d}/{args.steps} jsd=({rec['rpg_jsd']:.3f},{rec['amb_jsd']:.3f}) fkl={rec['base_fkl']:.3f}", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                ev = _run_eval(step)
                lf.write(json.dumps(ev) + "\n")
                lf.flush()
                print(f"  EVAL step {step:4d} {ev}", flush=True)
                if ev["score"] < best_score:
                    best_score = ev["score"]
                    torch.save({"step": step, "model": student.state_dict(), "hcfg": asdict(cfg), "args": vars(args), **ev}, best_path)
    torch.save({"step": args.steps, "model": student.state_dict(), "hcfg": asdict(cfg), "args": vars(args)}, out / "ckpt_last.pt")
    return 0


def _add_sft_args(p: argparse.ArgumentParser, is_ambient: bool):
    p.add_argument("--init-from", required=True)
    p.add_argument("--train-data", required=is_ambient, default=None if is_ambient else "runs/v13-step3/rpg_data/rpg_train.jsonl")
    p.add_argument("--eval-data", required=is_ambient, default=None if is_ambient else "runs/v13-step3/rpg_data/rpg_eval.jsonl")
    if is_ambient:
        p.add_argument("--gold-eval-data", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=2400 if is_ambient else 2250)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=16 if is_ambient else 18)
    p.add_argument("--block-size", type=int, default=2048 if is_ambient else 1536)
    p.add_argument("--lr", type=float, default=6e-5 if is_ambient else 1.5e-4)
    p.add_argument("--lr-mults", default="1.0,1.0,1.0")
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=150 if is_ambient else 250)
    p.add_argument("--replay-frac", type=float, default=0.15 if is_ambient else 0.0)
    p.add_argument("--replay-npy", default="data/processed/v5cache/fineweb_11500mb.train.npy")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-flex", action="store_true")


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-training CLI: sft-ambient, sft-rpg, dpo, mopd")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add_sft_args(sub.add_parser("sft-ambient"), True)
    _add_sft_args(sub.add_parser("sft-rpg"), False)

    dp = sub.add_parser("dpo")
    dp.add_argument("--run-all", action="store_true")
    dp.add_argument("--stage", choices=["build-pairs", "train-dpo", "judge-eval"], default=None)
    dp.add_argument("--init-from", default="runs/v16-sft-ambient/ckpt_best.pt")
    dp.add_argument("--train-data", default="data/processed/sft/ambient_npc_2500_train.jsonl")
    dp.add_argument("--eval-data", default="data/processed/sft/ambient_npc_2500_eval.jsonl")
    dp.add_argument("--gold-eval-data", default="data/processed/sft/ambient_npc_gold_eval.jsonl")
    dp.add_argument("--pairs-out", default="data/processed/sft/ambient_dpo_pairs.jsonl")
    dp.add_argument("--out", default="runs/v16-dpo-ambient")
    dp.add_argument("--num-prompts", type=int, default=400)
    dp.add_argument("--k-rollouts", type=int, default=4)
    dp.add_argument("--rollout-temp", type=float, default=0.75)
    dp.add_argument("--rollout-min-p", type=float, default=0.06)
    dp.add_argument("--min-margin", type=float, default=1.5)
    dp.add_argument("--judge-base-url", default=DEFAULT_BASE_URL)
    dp.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    dp.add_argument("--judge-workers", type=int, default=10)
    dp.add_argument("--steps", type=int, default=60)
    dp.add_argument("--batch-size", type=int, default=8)
    dp.add_argument("--block-size", type=int, default=2048)
    dp.add_argument("--lr", type=float, default=4e-6)
    dp.add_argument("--beta", type=float, default=0.5)
    dp.add_argument("--rpo-alpha", type=float, default=0.25)
    dp.add_argument("--weight-decay", type=float, default=0.1)
    dp.add_argument("--replay-frac", type=float, default=0.25)
    dp.add_argument("--replay-npy", default="data/processed/v5cache/fineweb_11500mb.train.npy")
    dp.add_argument("--log-every", type=int, default=15)
    dp.add_argument("--eval-every", type=int, default=15)
    dp.add_argument("--no-flex", action="store_true")
    dp.add_argument("--rebuild-pairs", action="store_true")
    dp.add_argument("--seed", type=int, default=1337)
    dp.add_argument("--device", default="cuda")

    mp = sub.add_parser("mopd")
    mp.add_argument("--student-init", default="runs/v16-cool/ckpt_0072000.pt")
    mp.add_argument("--t-rpg", default="runs/v16-sft-rpg/ckpt_best.pt")
    mp.add_argument("--t-amb", default="runs/v16-dpo-ambient/ckpt_best.pt")
    mp.add_argument("--t-base", default="runs/v16-cool/ckpt_0072000.pt")
    mp.add_argument("--rpg-train", default="runs/v13-step3/rpg_data/rpg_train.jsonl")
    mp.add_argument("--rpg-eval", default="runs/v13-step3/rpg_data/rpg_eval.jsonl")
    mp.add_argument("--amb-train", default="data/processed/sft/ambient_npc_2500_train.jsonl")
    mp.add_argument("--amb-eval", default="data/processed/sft/ambient_npc_2500_eval.jsonl")
    mp.add_argument("--amb-gold", default="data/processed/sft/ambient_npc_gold_eval.jsonl")
    mp.add_argument("--fw-train", default="data/processed/v5cache/fineweb_11500mb.train.npy")
    mp.add_argument("--fw-eval", default="data/processed/v5cache/fineweb_11500mb.eval.npy")
    mp.add_argument("--epub-train", default="data/processed/v5cache/ln_epub_train.npy")
    mp.add_argument("--out", default="runs/v16-mopd")
    mp.add_argument("--steps", type=int, default=1200)
    mp.add_argument("--lr", type=float, default=5e-5)
    mp.add_argument("--warmup-frac", type=float, default=0.05)
    mp.add_argument("--weight-decay", type=float, default=0.1)
    mp.add_argument("--block-size", type=int, default=2048)
    mp.add_argument("--prose-len", type=int, default=1024)
    mp.add_argument("--rollout-every", type=int, default=200)
    mp.add_argument("--rollout-count", type=int, default=128)
    mp.add_argument("--eval-every", type=int, default=200)
    mp.add_argument("--log-every", type=int, default=50)
    mp.add_argument("--seed", type=int, default=1337)
    mp.add_argument("--device", default="cuda")

    args = ap.parse_args()
    if args.cmd in ("sft-ambient", "sft-rpg"):
        return _run_sft(args, "ambient" if args.cmd == "sft-ambient" else "rpg")
    if args.cmd == "dpo":
        if not args.run_all and args.stage is None:
            ap.error("Pass --run-all or --stage ...")
        if args.run_all or args.stage == "build-pairs":
            cmd_build_pairs(args)
        if args.run_all or args.stage == "train-dpo":
            cmd_train_dpo(args)
        if args.run_all or args.stage == "judge-eval":
            cmd_judge_eval(args)
        return 0
    return cmd_mopd(args)


if __name__ == "__main__":
    raise SystemExit(main())
