#!/usr/bin/env python3
"""Pointer-chasing benchmarks for looped depth (`flat`, `chunked`, `summarize-flat`)."""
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))

from common import build_cfg, cosine_lr, git_commit, wilson as _wilson  # noqa: E402
from hnet_ops import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402
from probes import measure_pass_norms  # noqa: E402

CONSONANTS = "bcdfghjklmnprstvz"
VOWELS = "aeiou"
ENTITY_SPLIT_SEED = 778899
N_ENTITIES_TOTAL = 2000
TRAIN_FRAC = 0.80
N_NODES = 12
FIXED_12_ENTITIES = [
    "vael", "vakorn", "mira", "milox", "kela", "koren",
    "zora", "zelix", "tali", "torin", "saba", "solen",
]
FLAT_NODES = "abcdefghijklmnop"
THRESHOLDS = {
    "necessary": "at 200k, acc(k, R=k) < 0.50 for k = 2,3,4 AND acc(k, R=k+1) >= 0.85, in >= 4 of 5 seeds",
    "compiled": "acc(4, R=4) >= 0.85 in >= 3 of 5 seeds; then report acc(4, R=3) (>= 0.85 => depth is log k)",
    "offset": "start_at_end arm: acc(1, R=1) >= 0.95 confirms the layout explanation; < 0.50 kills it",
    "taxonomy": ">= 80% of errors at R >= k+1 on revisit documents explains the ceiling",
    "echo": "R=1 fraction of predictions equal to s, per k; >= 0.8 for k >= 2 confirms the echo reading",
}


def _wilson_ci(c: int, n: int, digits: int | None = None) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    _, lo, hi = _wilson(c, n)
    return [round(lo, digits), round(hi, digits)] if digits is not None else [lo, hi]


def _walk(rng: random.Random, pool: list[str], n_nodes: int, max_k: int):
    chosen = rng.sample(pool, n_nodes) if len(pool) > n_nodes else list(pool)
    perm = list(chosen)
    rng.shuffle(perm)
    table = dict(zip(chosen, perm))
    start = rng.choice(chosen)
    k = rng.randint(1, max_k)
    cur, visited = start, [start]
    for _ in range(k):
        cur = table[cur]
        visited.append(cur)
    return chosen, table, start, k, cur, visited


# --------------------------------------------------------------------------- chunked pointer
def build_entity_pools(seed: int = ENTITY_SPLIT_SEED, mode: str = "fixed12") -> tuple[list[str], list[str]]:
    """Return (train_entities, eval_entities) for the requested mode."""
    if mode == "fixed12":
        return list(FIXED_12_ENTITIES), list(FIXED_12_ENTITIES)
    rng = random.Random(seed)
    seen, pool = set(), []
    while len(pool) < N_ENTITIES_TOTAL:
        pat = rng.choice(("CVCV", "CVCVC", "CVCVCV"))
        name = "".join(rng.choice(CONSONANTS if ch == "C" else VOWELS) for ch in pat)
        if name not in seen:
            seen.add(name)
            pool.append(name)
    rng.shuffle(pool)
    cut = int(len(pool) * TRAIN_FRAC)
    return pool[:cut], pool[cut:]


def make_chunked_doc(rng: random.Random, entities: list[str], max_k: int = 4):
    chosen, table, start, k, cur, visited = _walk(rng, entities, N_NODES, max_k)
    rules = " ".join(f"{a}>{table[a]}" for a in chosen)
    prompt = f"{rules}\nk={k} {start}:"
    doc = f"{prompt}{cur}\n"
    spans, pos = [], 0
    for a in chosen:
        b = table[a]
        spans.append((pos, pos + len(a)))
        pos += len(a) + 1
        spans.append((pos, pos + len(b)))
        pos += len(b) + 1
    q_start = len(rules) + 1 + len(f"k={k} ")
    spans.append((q_start, q_start + len(start)))
    meta = {
        "k": k, "start": start, "ans": cur, "prompt": prompt,
        "plen": len(prompt), "spans": spans, "visited": visited,
    }
    return doc.encode("ascii"), meta


def make_chunked_batch(rng: random.Random, entities: list[str], batch: int, block: int,
                       max_k: int, device: torch.device):
    xs = torch.full((batch, block), 10, dtype=torch.long)
    plens, metas = [], []
    ans_masks = torch.zeros((batch, block - 1), dtype=torch.bool)
    prompt_masks = torch.zeros((batch, block - 1), dtype=torch.bool)
    doc_mask = torch.zeros((batch, block), dtype=torch.bool)
    for i in range(batch):
        b, meta = make_chunked_doc(rng, entities, max_k)
        assert len(b) <= block, (len(b), block)
        n, plen = len(b), meta["plen"]
        xs[i, :n] = torch.tensor(list(b), dtype=torch.long)
        doc_mask[i, :n] = True
        plens.append(plen)
        prompt_masks[i, : plen - 1] = True
        ans_masks[i, plen - 1 : n - 1] = True
        metas.append(meta)
    return xs.to(device), ans_masks.to(device), prompt_masks.to(device), doc_mask.to(device), plens, metas


def _eval_chunked_subset(model: HNetV5ByteLM, docs: list[tuple[bytes, dict]], block: int,
                         device: torch.device, batch_eval: int, amp_ctx,
                         use_resample: bool = False):
    hook = None
    if use_resample:
        def _rot(_mod, _inp, out):
            return torch.roll(out, shifts=1, dims=0) if out.shape[0] > 1 else out
        hook = model.inner.register_forward_hook(_rot)
    try:
        exact_all, first_all, ks_all = [], [], []
        ce_sum, tok_sum = 0.0, 0
        gens: list[str] = []
        for i0 in range(0, len(docs), batch_eval):
            sub = docs[i0 : i0 + batch_eval]
            B = len(sub)
            xs = torch.full((B, block), 10, dtype=torch.long, device=device)
            am = torch.zeros((B, block - 1), dtype=torch.bool, device=device)
            for j, (b, meta) in enumerate(sub):
                xs[j, : len(b)] = torch.tensor(list(b), dtype=torch.long, device=device)
                am[j, meta["plen"] - 1 : len(b) - 1] = True
            with amp_ctx:
                logits, _ = model(xs)
            ce = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, 256), xs[:, 1:].reshape(-1), reduction="none",
            ).view(B, block - 1)
            ce_sum += float(ce[am].sum().item())
            tok_sum += int(am.sum().item())

            max_p = max(m["plen"] for _, m in sub)
            cur = torch.full((B, max_p + 10), 10, dtype=torch.long, device=device)
            pos = torch.tensor([m["plen"] for _, m in sub], dtype=torch.long, device=device)
            for j, (b, meta) in enumerate(sub):
                cur[j, : meta["plen"]] = torch.tensor(list(b[: meta["plen"]]), dtype=torch.long, device=device)
            gen_b = [[] for _ in range(B)]
            done = [False] * B
            for _ in range(10):
                sl = int(pos.max().item())
                with amp_ctx:
                    lg, _ = model(cur[:, :sl])
                nt = lg[torch.arange(B, device=device), pos - 1].argmax(-1)
                for j in range(B):
                    if done[j]:
                        continue
                    tk = int(nt[j].item())
                    if tk == 10:
                        done[j] = True
                    else:
                        gen_b[j].append(tk)
                        cur[j, int(pos[j].item())] = tk
                        pos[j] += 1
                if all(done):
                    break
            for j, (_b, meta) in enumerate(sub):
                pred = bytes(gen_b[j]).decode("ascii", "replace")
                ans = meta["ans"]
                gens.append(pred)
                exact_all.append(int(pred == ans))
                first_all.append(int(len(pred) > 0 and pred[0] == ans[0]))
                ks_all.append(meta["k"])
        return exact_all, first_all, ks_all, ce_sum / max(tok_sum, 1), gens
    finally:
        if hook is not None:
            hook.remove()


@torch.no_grad()
def evaluate_chunked(model: HNetV5ByteLM, device: torch.device, entities: list[str],
                     block: int, max_k: int, max_passes: int, n: int, seed: int,
                     batch_eval: int = 64, print_samples: bool = False,
                     eval_passes: list[int] | None = None, abl_n: int = 512):
    model.eval()
    rng = random.Random(seed)
    docs = [make_chunked_doc(rng, entities, max_k) for _ in range(n)]
    use_amp = device.type == "cuda"
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    passes_to_eval = eval_passes or list(range(1, max_passes + 1))

    results, sample_gens = {}, {}
    for R in passes_to_eval:
        model.inner._passes_override = R if max_passes > 1 else None
        ex_list, f_list, ks_list, ans_ce, gens = _eval_chunked_subset(model, docs, block, device, batch_eval, amp_ctx)
        if print_samples and R in (passes_to_eval[0], passes_to_eval[-1]):
            sample_gens[R] = [
                {"k": m["k"], "start": m["start"], "want": m["ans"], "got": gens[j], "tail": m["prompt"].splitlines()[-1]}
                for j, (_b, m) in enumerate(docs[:5])
            ]
        ks_arr, ex_arr, f_arr = np.asarray(ks_list), np.asarray(ex_list), np.asarray(f_list)
        per_k = {}
        for k in range(1, max_k + 1):
            sel = ks_arr == k
            cnt, cor = int(sel.sum()), int(ex_arr[sel].sum())
            per_k[k] = {
                "acc": round(cor / max(cnt, 1), 4),
                "first_byte": round(float(f_arr[sel].mean()), 4),
                "n": cnt, "correct": cor, "ci95": _wilson_ci(cor, cnt, 4),
            }
        tot_cor = int(ex_arr.sum())
        results[R] = {
            "acc": round(tot_cor / max(n, 1), 4),
            "first_byte": round(float(f_arr.mean()), 4),
            "ans_ce": round(ans_ce, 4),
            "ci95": _wilson_ci(tot_cor, n, 4),
            "per_k": per_k,
        }
    model.inner._passes_override = None

    # Boundary diagnostics at native max_passes
    model.inner._passes_override = max_passes if max_passes > 1 else None
    p0_means, p0_stds, p0_thrs, keep0s = [], [], [], []
    res_sq_sum, res_count, ent_splits, ent_total, colon_hits = 0.0, 0, 0, 0, 0
    boundary_sample = None
    _res_holder: dict[str, torch.Tensor | None] = {"val": None}

    def _capture_s0_res(_mod, _inp, out):
        r0 = model.stage0.residual_of(out)
        if r0 is not None:
            _res_holder["val"] = r0.detach().float()

    res_hook = model.stage0.enc_norm.register_forward_hook(_capture_s0_res)
    try:
        for i0 in range(0, min(n, 256), batch_eval):
            chunk_docs = docs[i0 : i0 + batch_eval]
            xs = torch.full((len(chunk_docs), block), 10, dtype=torch.long, device=device)
            for j, (b, _) in enumerate(chunk_docs):
                xs[j, : len(b)] = torch.tensor(list(b), dtype=torch.long, device=device)
            _res_holder["val"] = None
            with amp_ctx:
                model(xs)
            r0_val = _res_holder["val"]
            p0, b0 = model.stage0._last_ios
            p0_f, b0_f = p0.float(), b0.float()
            for j, (b, meta) in enumerate(chunk_docs):
                plen = meta["plen"]
                pj, bj = p0_f[j, :plen], b0_f[j, :plen]
                if r0_val is not None:
                    rj = r0_val[j, : len(b)]
                    res_sq_sum += float(rj.pow(2).sum().item())
                    res_count += int(rj.numel())
                if boundary_sample is None:
                    doc_s = b.decode("ascii", "replace")
                    b_doc = b0_f[j, : len(b)].tolist()
                    boundary_sample = "".join(("|" + ch if b_doc[idx] > 0.5 else ch) for idx, ch in enumerate(doc_s))
                p0_means.append(float(pj.mean().item()))
                p0_stds.append(float(pj.std().item()))
                p0_thrs.append(float(((pj > 0.45) & (pj < 0.55)).float().mean().item()))
                keep0s.append(float(bj.mean().item()))
                for s, e in meta["spans"]:
                    ent_total += 1
                    if bj[s + 1 : e].sum().item() > 0:
                        ent_splits += 1
                if bj[max(0, plen - 2) : plen].sum().item() > 0:
                    colon_hits += 1
    finally:
        res_hook.remove()
    model.inner._passes_override = None

    boundary_stats = {
        "keep0": round(float(np.mean(keep0s)), 4),
        "p0_mean": round(float(np.mean(p0_means)), 4),
        "p0_std": round(float(np.mean(p0_stds)), 4),
        "p0_thr": round(float(np.mean(p0_thrs)), 4),
        "s0_res_rms": round(math.sqrt(res_sq_sum / max(res_count, 1)), 5) if res_count > 0 else None,
        "entity_internal_split": round(ent_splits / max(ent_total, 1), 4),
        "colon_boundary_hit": round(colon_hits / max(min(n, 256), 1), 4),
        "boundary_sample": boundary_sample,
    }

    ablations = {}
    if print_samples:
        abl_n_eff = min(n, abl_n)
        abl_docs = docs[:abl_n_eff]
        model.inner._passes_override = max_passes if max_passes > 1 else None
        abl_bs = max(2, batch_eval)

        def _ablate(use_resample: bool = False):
            ex, _f, _ks, ce, _g = _eval_chunked_subset(model, abl_docs, block, device, abl_bs, amp_ctx, use_resample)
            ace = round(ce, 4)
            return {"acc": round(float(np.mean(ex)), 4), "ans_ce": ace, "past_uniform_floor": bool(ace > math.log(256))}

        base_sub = _ablate(False)
        saved_g = model.inner.gate.detach().clone()
        model.inner.gate.zero_()
        gz_sub = _ablate(False)
        model.inner.gate.copy_(saved_g)
        rs_sub = _ablate(True)
        model.inner._passes_override = None
        for sub in (gz_sub, rs_sub):
            sub["delta_ce"] = round(base_sub["ans_ce"] - sub["ans_ce"], 4)
            sub["delta_acc"] = round(base_sub["acc"] - sub["acc"], 4)
        ablations = {
            "n": abl_n_eff, "uniform_byte_floor": round(math.log(256), 4),
            "baseline": base_sub, "gate_zero": gz_sub, "resample": rs_sub,
        }

    model.train()
    return results, boundary_stats, ablations, sample_gens


def measure_cp_gshare(model: HNetV5ByteLM, entities: list[str], block: int, max_k: int,
                      eval_seed: int, prompt_weight: float, device: torch.device, batch_n: int = 32) -> float:
    rng = random.Random(eval_seed + 99)
    xs, amask, pmask, _dm, _pl, _m = make_chunked_batch(rng, entities, batch_n, block, max_k, device)
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    use_amp = device.type == "cuda"
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    with amp_ctx:
        logits, _ = model(xs)
    ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, 256), xs[:, 1:].reshape(-1), reduction="none").view(batch_n, block - 1)
    loss = ce[amask].mean() + (prompt_weight * ce[pmask].mean() if prompt_weight > 0 else 0.0)
    loss.backward()

    def _gn(mod) -> float:
        return sum(float(p.grad.detach().float().pow(2).sum().item()) for p in mod.parameters() if p.grad is not None) ** 0.5

    gi, go = _gn(model.inner), _gn(model.stage0)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return round(gi / max(gi + go, 1e-12) * 100.0, 2)


def cmd_chunked(args) -> int:
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_ents, eval_ents = build_entity_pools(ENTITY_SPLIT_SEED, args.entity_mode)
    if args.entity_mode == "disjoint2000":
        assert set(train_ents).isdisjoint(set(eval_ents))
    torch.manual_seed(args.seed)
    data_rng, pass_rng = random.Random(args.seed), random.Random(args.seed + 100003)

    init_step = None
    if args.init_from:
        ck_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = build_cfg(ck_init)
        cfg.block_size = args.block
        cfg.lr_multipliers = tuple(float(x) for x in args.lr_mults.split(","))
        if args.downsample > 0:
            cfg.stage0_downsample_factor = args.downsample
        downsample = cfg.stage0_downsample_factor
        args.max_passes = cfg.inner_loops
        init_step = ck_init.get("step")
        model = HNetV5ByteLM(cfg).to(dev)
        model.load_state_dict(ck_init["model"], strict=True)
        print(f"Warm-started strictly from {args.init_from} (step={init_step}, L={cfg.inner_layers}, "
              f"R={cfg.inner_loops}, write_norm={cfg.inner_write_norm}, tie_outer={cfg.router_tie_outer})", flush=True)
    else:
        downsample = args.downsample if args.downsample > 0 else (5.58 if args.entity_mode == "fixed12" else 5.5)
        cfg = HNetV5Config(
            n_stages=1, d_outer=args.d_outer, d_middle=args.d_outer, d_inner=args.d_inner,
            stage0_encoder_layers=2, stage0_decoder_layers=2, stage0_pattern="A", stage0_window=16,
            router_tie_outer=args.router_tie_outer, inner_layers=args.inner_layers, inner_pattern="A",
            inner_loops=args.max_passes, inner_gate_init=1.0, inner_pre_blocks=0, inner_post_blocks=0,
            inner_orthogonal_write=False, inner_write_norm=False,
            stage0_downsample_factor=downsample, ratio_loss_weight=0.03,
            block_size=args.block, ffn_mult=2.5, residual_fp32=True,
            lr_multipliers=tuple(float(x) for x in args.lr_mults.split(",")),
        )
        model = HNetV5ByteLM(cfg).to(dev)

    _oracle_tokens = {"idx": None}
    if args.oracle_delims:
        model.register_forward_pre_hook(lambda _m, a: _oracle_tokens.__setitem__("idx", a[0]))

        def _oracle_router_hook(_mod, _inp, _out):
            toks = _oracle_tokens["idx"]
            B, T = toks.shape
            b_or = torch.zeros((B, T), device=toks.device, dtype=torch.float32)
            b_or[:, 0] = 1.0
            if T > 1:
                is_d = (toks[:, 1:] == 32) | (toks[:, 1:] == 62) | (toks[:, 1:] == 58) | (toks[:, 1:] == 10)
                b_or[:, 1:] = (is_d & (toks[:, :-1] != 10)).float()
            return b_or, b_or

        model.stage0.router.register_forward_hook(_oracle_router_hook)

    if args.print_prompts > 0:
        for label, ents, sd in [("TRAIN", train_ents, args.seed), ("EVAL ", eval_ents, args.eval_seed)]:
            print(f"--- RAW {label} PROMPTS (n={args.print_prompts}, seed={sd}) ---")
            pr = random.Random(sd)
            for idx_p in range(args.print_prompts):
                b, meta = make_chunked_doc(pr, ents, args.max_k)
                print(f"[{idx_p}] k={meta['k']} ans={meta['ans']!r} len={len(b)}B\n{b.decode('ascii')!r}")

    mean_ans_bytes = float(np.mean([len(e) + 1 for e in eval_ents]))
    uniform_ent_floor = round(math.log(len(eval_ents)) / mean_ans_bytes, 4) if args.entity_mode == "fixed12" else None
    norm_xs, *_ = make_chunked_batch(random.Random(args.eval_seed + 7), eval_ents, 16, args.block, args.max_k, dev)
    init_pass_norms = None
    if cfg.inner_loops > 1:
        model.eval()
        init_pass_norms = measure_pass_norms(model, norm_xs, str(dev.type))
        model.train()

    n_par = model.n_params()
    config_rec = {
        "args": vars(args), "hcfg": asdict(cfg), "n_params": n_par, "entity_mode": args.entity_mode,
        "train_entities": len(train_ents), "eval_entities": len(eval_ents),
        "init_from": args.init_from, "init_step": init_step,
        "uniform_entity_floor_nats": uniform_ent_floor, "git_commit": git_commit(),
    }
    (out / "config.json").write_text(json.dumps(config_rec, indent=2) + "\n")
    pass_desc = f"fixed R={cfg.inner_loops}" if args.pass_mode == "fixed" else f"random R=1..{args.max_passes}"
    print(f"chunked_pointer ({args.entity_mode}): {n_par/1e6:.2f}M params ({n_par:,}), {pass_desc}, downsample={downsample}", flush=True)

    opt = torch.optim.AdamW(model.param_groups(args.lr, 0.1), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    for g in opt.param_groups:
        g["_mult"] = g["lr"] / args.lr
    warmup = int(args.steps * args.warmup_frac)
    use_amp = dev.type == "cuda"
    log_f = (out / "log.jsonl").open("w")
    t0 = last_t = time.time()
    acc_ans = acc_pr = acc_rt = 0.0
    keeps: list[float] = []

    for step in range(1, args.steps + 1):
        lr = args.lr * cosine_lr(step, args.steps, warmup, 0.1)
        for g in opt.param_groups:
            g["lr"] = lr * g["_mult"]
        xs, amask, pmask, doc_mask, _pl, _m = make_chunked_batch(data_rng, train_ents, args.batch, args.block, args.max_k, dev)
        model.inner._passes_override = pass_rng.randint(1, args.max_passes) if (args.pass_mode == "random" and args.max_passes > 1) else None
        with torch.autocast("cuda" if use_amp else "cpu", dtype=torch.bfloat16 if use_amp else torch.float32, enabled=use_amp):
            logits, _ = model(xs)
        model.inner._passes_override = None

        ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, 256), xs[:, 1:].reshape(-1), reduction="none").view(args.batch, args.block - 1)
        loss_ans, loss_prompt = ce[amask].mean(), ce[pmask].mean()
        p0, b0 = model.router_ios[0]
        p0_v, b0_v = p0[doc_mask], b0[doc_mask]
        if args.oracle_delims:
            loss_router = logits.new_zeros(())
        else:
            b_ste_v = b0_v.detach() + p0_v - p0_v.detach()
            loss_router = (
                cfg.ratio_loss_weight * load_balancing_loss(p0_v.unsqueeze(0), b0_v.unsqueeze(0), cfg.stage0_downsample_factor)
                + 0.5 * chunk_rate_loss(b_ste_v.mean(), 1.0 / cfg.stage0_downsample_factor)
            )
        total = loss_ans + loss_router + (args.prompt_weight * loss_prompt if args.prompt_weight > 0.0 else 0.0)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc_ans += float(loss_ans.item())
        acc_pr += float(loss_prompt.item())
        acc_rt += float(loss_router.item())
        keeps.append(float(b0_v.float().mean().item()))

        if step % args.log_every == 0 or step == args.steps:
            dt = max(time.time() - last_t, 1e-9)
            last_t = time.time()
            n_win = step % args.log_every if (step == args.steps and step % args.log_every != 0) else min(step, args.log_every)
            gates = [round(float(v), 3) for v in model.inner.gate.abs().mean(-1).tolist()]
            rec = {
                "step": step, "loss_ans": round(acc_ans / n_win, 4), "loss_prompt": round(acc_pr / n_win, 4),
                "loss_router": round(acc_rt / n_win, 4), "keep0": round(float(np.mean(keeps)), 4),
                "lr": lr, "gates": gates, "it_per_s": round(n_win / dt, 1),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(f"step {step:6d}/{args.steps} ans={rec['loss_ans']:.4f} pr={rec['loss_prompt']:.4f} keep0={rec['keep0']:.3f} gates={gates} {rec['it_per_s']:.1f} it/s", flush=True)
            acc_ans = acc_pr = acc_rt = 0.0
            keeps.clear()

        if step % args.eval_every == 0 or step == args.steps:
            is_final = step == args.steps
            ev_n = args.eval_n if is_final else min(args.periodic_eval_n, args.eval_n)
            eval_passes = [cfg.inner_loops] if (args.pass_mode == "fixed" and not is_final) else list(range(1, args.max_passes + 1))
            ev, bstats, abl, samples = evaluate_chunked(
                model, dev, eval_ents, args.block, args.max_k, args.max_passes,
                ev_n, args.eval_seed, print_samples=is_final, eval_passes=eval_passes, abl_n=args.abl_n,
            )
            r_lo, r_hi = min(ev), max(ev)
            line = "  ".join(f"R{R}:{ev[R]['acc']:.2f}" for R in sorted(ev))
            print(f"  EVAL step {step} (n={ev_n}) {line} | ce(R{r_lo}/R{r_hi})={ev[r_lo]['ans_ce']:.3f}/{ev[r_hi]['ans_ce']:.3f} "
                  f"keep0={bstats['keep0']:.3f} ent_split={bstats['entity_internal_split']:.3f}", flush=True)
            for k in range(1, args.max_k + 1):
                print(f"    k={k}  " + "  ".join(f"R{R}:{ev[R]['per_k'][k]['acc']:.2f}" for R in sorted(ev)), flush=True)
            log_f.write(json.dumps({"step": step, "eval": ev, "boundary": bstats}) + "\n")
            log_f.flush()
            if is_final:
                gshare = measure_cp_gshare(model, eval_ents, args.block, args.max_k, args.eval_seed, args.prompt_weight, dev)
                final_pass_norms = None
                if cfg.inner_loops > 1:
                    model.eval()
                    final_pass_norms = measure_pass_norms(model, norm_xs, str(dev.type))
                    model.train()
                sc_trace = None
                if not (cfg.inner_write_norm or cfg.inner_orthogonal_write or cfg.inner_pre_blocks or cfg.inner_post_blocks):
                    trace_doc, _ = make_chunked_doc(random.Random(args.eval_seed), eval_ents, args.max_k)
                    trace_x = torch.tensor([list(trace_doc)], dtype=torch.long, device=dev)
                    if args.oracle_delims:
                        _oracle_tokens["idx"] = trace_x
                    sc_trace = model.scale_trace(trace_x)
                print(f"  GSHARE: {gshare:.2f}% | S0_RES_RMS: {bstats.get('s0_res_rms')} | ABL baseline={abl['baseline']['acc']:.4f} "
                      f"gate_zero={abl['gate_zero']['acc']:.4f} resample={abl['resample']['acc']:.4f}", flush=True)
                (out / "final_eval.json").write_text(json.dumps({
                    "step": step, "n": ev_n, "eval_seed": args.eval_seed, "entity_split_seed": ENTITY_SPLIT_SEED,
                    "init_from": args.init_from, "init_step": init_step, "pass_mode": args.pass_mode,
                    "uniform_entity_floor_nats": uniform_ent_floor, "gshare": gshare, "eval": ev, "boundary": bstats,
                    "scale_trace": sc_trace, "init_pass_norms": init_pass_norms, "final_pass_norms": final_pass_norms,
                    "ablations": abl, "samples": samples,
                    "gates": [round(float(v), 5) for v in model.inner.gate.abs().mean(-1).tolist()],
                    "elapsed_s": round(time.time() - t0, 1),
                }, indent=2) + "\n")

    torch.save({"model": model.state_dict(), "step": args.steps, "hcfg": asdict(cfg), "args": vars(args), "n_params": n_par}, out / "ckpt_final.pt")
    log_f.close()
    print(f"\nDone in {(time.time() - t0)/60:.1f} min -> {out}")
    return 0


# --------------------------------------------------------------------------- flat pointer
def make_flat_doc(rng: random.Random, max_k: int = 4, fmt: str = "standard"):
    chosen, table, start, k, cur, visited = _walk(rng, list(FLAT_NODES), len(FLAT_NODES), max_k)
    # Note: keep canonical order `FLAT_NODES` in rules like the original
    cyc, c = 1, table[start]
    while c != start:
        c = table[c]
        cyc += 1
    rules = " ".join(f"{a}>{table[a]}" for a in FLAT_NODES)
    if fmt == "start_at_end":
        doc, prompt = f"{rules}\nk={k} {start}{cur}\n", f"{rules}\nk={k} {start}"
    else:
        doc, prompt = f"{rules}\ns={start} k={k} r={cur}\n", f"{rules}\ns={start} k={k} r="
    return doc, len(prompt), ord(cur), {"k": k, "start": start, "cycle_len": cyc, "visited": "".join(visited)}


class _FlatBlock(nn.Module):
    def __init__(self, d: int, heads: int, block: int):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.register_buffer("mask", torch.triu(torch.full((block, block), float("-inf")), 1), persistent=False)

    def forward(self, x, block_size):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, attn_mask=self.mask[:block_size, :block_size], need_weights=False)
        x = x + a
        return x + self.mlp(self.n2(x))


class FlatLooped(nn.Module):
    """Bypass-free flat looped transformer: `h <- h + gate[r] * block(norm(h))`, R times."""

    def __init__(self, vocab: int = 256, d: int = 256, heads: int = 4, block: int = 256, max_passes: int = 6):
        super().__init__()
        self.block, self.max_passes = block, max_passes
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.body = _FlatBlock(d, heads, block)
        self.gate = nn.Parameter(torch.ones(max_passes))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, passes: int | None = None):
        _B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device)).unsqueeze(0)
        for r in range(self.max_passes if passes is None else passes):
            x = x + self.gate[r] * self.body(self.norm(x), T)
        return self.head(self.norm(x))


def make_flat_batch(rng: random.Random, batches: int, block: int, max_k: int, device, fmt: str = "standard", with_meta: bool = False):
    xs, ys, plens, metas = [], [], [], []
    for _ in range(batches):
        doc, plen, ans, meta = make_flat_doc(rng, max_k, fmt)
        b = doc.encode()
        assert len(b) <= block, (len(b), block)
        xs.append(list(b) + [10] * (block - len(b)))
        ys.append(ans)
        plens.append(plen)
        metas.append(meta)
    x = torch.tensor(xs, dtype=torch.long, device=device)
    y = torch.tensor(ys, dtype=torch.long, device=device)
    p = torch.tensor(plens, dtype=torch.long, device=device)
    return (x, y, p, metas) if with_meta else (x, y, p)


@torch.no_grad()
def predict_flat_all(model, device, block, max_k, n, seed, fmt, chunk=256):
    model.eval()
    x, y, p, metas = make_flat_batch(random.Random(seed), n, block, max_k, device, fmt, with_meta=True)
    preds = {}
    for R in range(1, model.max_passes + 1):
        out = []
        for i in range(0, n, chunk):
            xs, ps = x[i : i + chunk], p[i : i + chunk]
            out.append(model(xs, passes=R)[torch.arange(len(xs), device=device), ps - 1].argmax(-1).cpu())
        preds[R] = torch.cat(out).numpy()
    model.train()
    return preds, y.cpu().numpy(), metas


def evaluate_flat(model, device, block, max_k, n=4000, seed=1234, fmt="standard"):
    preds, y, metas = predict_flat_all(model, device, block, max_k, n, seed, fmt)
    ks = np.array([m["k"] for m in metas])
    res = {}
    for R, pr in preds.items():
        hit = pr == y
        per_k, counts = {}, {}
        for k in range(1, max_k + 1):
            sel = ks == k
            if sel.any():
                per_k[k] = float(hit[sel].mean())
                counts[k] = [int(hit[sel].sum()), int(sel.sum())]
        res[R] = {"acc": float(hit.mean()), "per_k": per_k, "per_k_counts": counts}
    return res


def flat_diagnostics(model, device, block, max_k, n, seed, fmt, out_dir: Path):
    preds, y, metas = predict_flat_all(model, device, block, max_k, n, seed, fmt)
    ks = np.array([m["k"] for m in metas])
    cyc = np.array([m["cycle_len"] for m in metas])
    starts = np.array([ord(m["start"]) for m in metas])
    revisit = cyc <= ks
    R_all = sorted(preds)
    cells, echo, tax = {}, {}, {}
    for R in R_all:
        hit = preds[R] == y
        for k in range(1, max_k + 1):
            sel = ks == k
            c, m = int(hit[sel].sum()), int(sel.sum())
            cells[f"k{k}_R{R}"] = {"correct": c, "n": m, "acc": c / max(m, 1), "wilson95": _wilson_ci(c, m)}
    for k in range(1, max_k + 1):
        sel = ks == k
        echo[f"k{k}"] = {
            "echo_start": int((preds[1][sel] == starts[sel]).sum()), "n": int(sel.sum()),
            "frac": float((preds[1][sel] == starts[sel]).mean()), "acc_at_R1": float((preds[1][sel] == y[sel]).mean()),
        }
        R = k + 1
        if R in preds:
            err = sel & (preds[R] != y)
            n_err = int(err.sum())
            by_start, by_mid = {}, {}
            for i in np.nonzero(err)[0]:
                by_start[chr(starts[i])] = by_start.get(chr(starts[i]), 0) + 1
                for node in metas[i]["visited"][1:-1]:
                    by_mid[node] = by_mid.get(node, 0) + 1
            tax[f"k{k}_R{R}"] = {
                "errors": n_err, "n": int(sel.sum()),
                "errors_on_revisit_docs": int((err & revisit).sum()), "revisit_docs": int((sel & revisit).sum()),
                "frac_errors_on_revisit": (int((err & revisit).sum()) / n_err) if n_err else None,
                "errors_by_start_letter": dict(sorted(by_start.items())),
                "errors_by_intermediate_node": dict(sorted(by_mid.items())),
            }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_eval.json").write_text(json.dumps({"n": n, "seed": seed, "prompt_format": fmt, "cells": cells, "r1_echo": echo, "taxonomy_at_R_eq_k_plus_1": tax}, indent=1) + "\n")
    docs = [{"i": i, "k": int(ks[i]), "start": metas[i]["start"], "walk": metas[i]["visited"],
             "answer": chr(int(y[i])), "cycle_len": int(cyc[i]), "revisit": bool(revisit[i]),
             "pred_by_R": {str(R): chr(int(preds[R][i])) for R in R_all}} for i in range(n)]
    (out_dir / "final_preds.json").write_text(json.dumps(docs) + "\n")
    print(f"  wrote {out_dir}/final_eval.json and final_preds.json")
    return cells


def _print_flat_eval(ev, max_k, step):
    print(f"  EVAL step {step}  " + "  ".join(f"R{R}:{ev[R]['acc']:.2f}" for R in sorted(ev)), flush=True)
    for k in range(1, max_k + 1):
        print(f"    k={k}  " + "  ".join(f"R{R}:{ev[R]['per_k'].get(k, float('nan')):.2f}" for R in sorted(ev)), flush=True)


def cmd_flat(args) -> int:
    dev = args.device if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        ca = ck.get("args", {})
        fmt = ca.get("prompt_format", "standard")
        if args.prompt_format != "standard" and args.prompt_format != fmt and not args.allow_format_override:
            raise SystemExit(f"checkpoint trained with --prompt-format {fmt}; pass --allow-format-override to override")
        model = FlatLooped(d=ca.get("d", args.d), heads=ca.get("heads", args.heads), block=ca.get("block", args.block), max_passes=ca.get("max_passes", args.max_passes)).to(dev)
        model.load_state_dict(ck["model"])
        max_k, block = ca.get("max_k", args.max_k), ca.get("block", args.block)
        ev = evaluate_flat(model, dev, block, max_k, args.eval_n, args.eval_seed, fmt)
        _print_flat_eval(ev, max_k, ck.get("step"))
        flat_diagnostics(model, dev, block, max_k, args.eval_n, args.eval_seed, fmt, out)
        return 0

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = FlatLooped(d=args.d, heads=args.heads, block=args.block, max_passes=args.max_passes).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    meta, log, t0 = {"args": vars(args), "n_params": n_par, "git_commit": git_commit()}, [], time.time()
    for step in range(1, args.steps + 1):
        x, y, p = make_flat_batch(rng, args.batch, args.block, args.max_k, dev, args.prompt_format)
        R = rng.randint(1, args.max_passes)
        loss = F.cross_entropy(model(x, passes=R)[torch.arange(args.batch, device=dev), p - 1], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0:
            print(f"step {step:6d}/{args.steps} loss={loss.item():.4f} R={R} {step/(time.time()-t0):.1f} it/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_flat(model, dev, args.block, args.max_k, args.eval_n, args.eval_seed, args.prompt_format)
            gates = [float(g) for g in model.gate.detach().cpu().tolist()]
            log.append({"step": step, "eval": ev, "gates": gates, "elapsed_s": round(time.time() - t0, 1)})
            _print_flat_eval(ev, args.max_k, step)
            (out / "log.json").write_text(json.dumps({"meta": meta, "evals": log}, indent=1) + "\n")
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "step": step, "args": vars(args)}, out / f"ckpt_{step:06d}.pt")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    (out / "log.json").write_text(json.dumps({"meta": meta, "evals": log}, indent=1) + "\n")
    flat_diagnostics(model, dev, args.block, args.max_k, args.eval_n, args.eval_seed, args.prompt_format, out)
    return 0


# --------------------------------------------------------------------------- summarize flat
def cmd_summarize_flat(args) -> int:
    root = Path(args.root)
    seeds = sorted(p for p in root.glob("seed-*") if (p / "final_eval.json").exists())
    out: dict = {"thresholds": THRESHOLDS, "seeds": {}}
    print(f"{len(seeds)} finished seeds: {[p.name for p in seeds]}\n")
    cell = lambda fe, k, R: fe["cells"][f"k{k}_R{R}"]["acc"]
    necessary = compiled = 0
    comp_r3 = []
    for d in seeds:
        fe = json.loads((d / "final_eval.json").read_text())
        j = json.loads((d / "log.json").read_text())
        evals, meta = (j["evals"], j.get("meta", {})) if isinstance(j, dict) else (j, {})
        one_short = {k: cell(fe, k, k) for k in (2, 3, 4)}
        solved = {k: cell(fe, k, k + 1) for k in (2, 3, 4)}
        is_nec = all(one_short[k] < 0.5 for k in (2, 3, 4)) and all(solved[k] >= 0.85 for k in (2, 3, 4))
        is_comp = cell(fe, 4, 4) >= 0.85
        necessary += is_nec
        compiled += is_comp
        comp_r3.append(cell(fe, 4, 3))
        tax = fe["taxonomy_at_R_eq_k_plus_1"]
        echo = {k: v["frac"] for k, v in fe["r1_echo"].items()}
        traj = {str(e["step"]): {f"k{k}R{k}": e["eval"].get(str(k), {}).get("per_k", {}).get(str(k)) for k in (1, 2, 3, 4)} for e in evals}
        out["seeds"][d.name] = {
            "acc_R_eq_k": one_short, "acc_R_eq_k_plus_1": solved, "necessary": is_nec,
            "acc_4_R4_ge_085": is_comp, "acc_4_R3": cell(fe, 4, 3),
            "frac_errors_on_revisit": {k: t["frac_errors_on_revisit"] for k, t in tax.items()},
            "r1_echo_frac": echo, "final_gates": evals[-1].get("gates"), "elapsed_s": meta.get("elapsed_s"),
            "one_short_trajectory": traj,
        }
        print(f"{d.name}: R=k ({one_short[2]:.2f},{one_short[3]:.2f},{one_short[4]:.2f}) | "
              f"R=k+1 ({solved[2]:.2f},{solved[3]:.2f},{solved[4]:.2f}) | acc(4,R=3) {cell(fe, 4, 3):.2f}")

    n = len(seeds)
    out["verdict"] = {
        "n_seeds": n,
        "passes_stay_necessary": f"{necessary}/{n} seeds (need >= 4 of 5)",
        "passes_compiled_into_fewer": f"{compiled}/{n} seeds with acc(4,R=4) >= 0.85 (need >= 3 of 5)",
        "acc_4_R3_per_seed": comp_r3,
    }
    for k, v in out["verdict"].items():
        print(f"  {k}: {v}")
    sae = root / "start-at-end-s1337" / "final_eval.json"
    if sae.exists():
        fe = json.loads(sae.read_text())
        a = cell(fe, 1, 1)
        out["start_at_end"] = {
            "acc_k1_R1": a, "echo": fe["r1_echo"],
            "reading": "confirms layout" if a >= 0.95 else "kills layout" if a < 0.5 else "in between",
        }
        print(f"  start_at_end acc(1, R=1) = {a:.3f} -> {out['start_at_end']['reading']}")
    (root / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pointer-chasing harnesses & summarizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("chunked", help="Chunked entity pointer-chasing trainer + eval")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--d-outer", type=int, default=128)
    p.add_argument("--d-inner", type=int, default=256)
    p.add_argument("--inner-layers", type=int, default=1)
    p.add_argument("--max-passes", type=int, default=6)
    p.add_argument("--pass-mode", choices=["random", "fixed"], default="random")
    p.add_argument("--max-k", type=int, default=4)
    p.add_argument("--entity-mode", choices=["fixed12", "disjoint2000"], default="fixed12")
    p.add_argument("--prompt-weight", type=float, default=1.0)
    p.add_argument("--router-tie-outer", action="store_true")
    p.add_argument("--oracle-delims", action="store_true")
    p.add_argument("--init-from", default=None)
    p.add_argument("--downsample", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-mults", default="1.0,1.0,1.0")
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=3000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-n", type=int, default=1000)
    p.add_argument("--periodic-eval-n", type=int, default=400)
    p.add_argument("--abl-n", type=int, default=512)
    p.add_argument("--print-prompts", type=int, default=5)
    p.add_argument("--eval-seed", type=int, default=1234)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="runs/step1b-chunked-pointer-12ent")
    p.set_defaults(fn=cmd_chunked)

    p = sub.add_parser("flat", help="Bypass-free flat looped pointer trainer/eval")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--block", type=int, default=160)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--max-passes", type=int, default=6)
    p.add_argument("--max-k", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-n", type=int, default=4000)
    p.add_argument("--eval-seed", type=int, default=1234)
    p.add_argument("--ckpt-every", type=int, default=50000)
    p.add_argument("--prompt-format", choices=["standard", "start_at_end"], default="standard")
    p.add_argument("--eval-only", default=None)
    p.add_argument("--allow-format-override", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="runs/flat-pointer")
    p.set_defaults(fn=cmd_flat)

    p = sub.add_parser("summarize-flat", help="Summarize extended flat-pointer runs against thresholds")
    p.add_argument("--root", default="runs/flat-pointer-ext")
    p.set_defaults(fn=cmd_summarize_flat)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
