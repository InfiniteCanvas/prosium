#!/usr/bin/env python3
"""Milestone 1 (Step 1): Synthetic Joint Proof — Chunked Pointer Chasing.

Combines the v10-a local byte codec (n_stages=1, stage0 window=16 attn, tied router)
with the flat-pointer shallow looped core (L=1 global attention, R=1..6 drawn per batch,
gate init 1.0, pre=0, post=0, no write_norm, no orthogonal_write).

Nodes are pronounceable variable-length (4-6 byte) entity names drawn from strictly
disjoint train (1,600) and held-out eval (400) pools (frozen seed 778899).

    bako>mira mira>velon ... zoru>bako
    k=2 bako:velon\n

A 16-byte stage-0 codec cannot chase pointers across the ~155-180 byte table, so:
  1. Stage 0 must dynamically chunk around entity names & delimiters.
  2. The looped core must spend R passes to traverse k entity hops.

Usage:
    uv run python experiments/train/chunked_pointer.py --steps 25000 \
        --out runs/step1-chunked-pointer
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
from hnet import chunk_rate_loss, load_balancing_loss  # noqa: E402
from hnet_v5 import HNetV5ByteLM, HNetV5Config  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402
from probe_pass_norms import measure_pass_norms  # noqa: E402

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


def build_entity_pools(seed: int = ENTITY_SPLIT_SEED, mode: str = "fixed12") -> tuple[list[str], list[str]]:
    """Return (train_entities, eval_entities) for the requested mode."""
    if mode == "fixed12":
        return list(FIXED_12_ENTITIES), list(FIXED_12_ENTITIES)
    rng = random.Random(seed)
    seen = set()
    pool: list[str] = []
    while len(pool) < N_ENTITIES_TOTAL:
        pat = rng.choice(("CVCV", "CVCVC", "CVCVCV"))
        name = "".join(rng.choice(CONSONANTS if ch == "C" else VOWELS) for ch in pat)
        if name not in seen:
            seen.add(name)
            pool.append(name)
    rng.shuffle(pool)
    cut = int(len(pool) * TRAIN_FRAC)
    return pool[:cut], pool[cut:]


def make_doc(rng: random.Random, entities: list[str], max_k: int = 4):
    """Sample a 12-node entity permutation table, start node, and k hops."""
    chosen = rng.sample(entities, N_NODES)
    perm = list(chosen)
    rng.shuffle(perm)
    table = dict(zip(chosen, perm))
    start = rng.choice(chosen)
    k = rng.randint(1, max_k)
    cur = start
    visited = [start]
    for _ in range(k):
        cur = table[cur]
        visited.append(cur)
    rules = " ".join(f"{a}>{table[a]}" for a in chosen)
    prompt = f"{rules}\nk={k} {start}:"
    doc = f"{prompt}{cur}\n"
    # Byte spans of all entity occurrences in the prompt (for split-rate diagnostic)
    spans: list[tuple[int, int]] = []
    pos = 0
    for a in chosen:
        b = table[a]
        spans.append((pos, pos + len(a)))
        pos += len(a) + 1
        spans.append((pos, pos + len(b)))
        pos += len(b) + 1
    # Last occurrence is the query start entity after "k={k} "
    q_start = len(rules) + 1 + len(f"k={k} ")
    spans.append((q_start, q_start + len(start)))
    meta = {
        "k": k,
        "start": start,
        "ans": cur,
        "prompt": prompt,
        "plen": len(prompt),
        "spans": spans,
        "visited": visited,
    }
    return doc.encode("ascii"), meta


def make_batch(rng: random.Random, entities: list[str], batch: int, block: int,
               max_k: int, device: torch.device):
    xs = torch.full((batch, block), 10, dtype=torch.long)  # pad=10 ('\n')
    plens: list[int] = []
    ans_masks = torch.zeros((batch, block - 1), dtype=torch.bool)
    prompt_masks = torch.zeros((batch, block - 1), dtype=torch.bool)
    doc_mask = torch.zeros((batch, block), dtype=torch.bool)
    metas = []
    for i in range(batch):
        b, meta = make_doc(rng, entities, max_k)
        assert len(b) <= block, (len(b), block)
        n = len(b)
        xs[i, :n] = torch.tensor(list(b), dtype=torch.long)
        doc_mask[i, :n] = True
        plen = meta["plen"]
        plens.append(plen)
        # targets are xs[:, 1:], so position t predicts byte t+1.
        # prompt bytes are 0..plen-1 -> targets at 0..plen-2
        prompt_masks[i, : plen - 1] = True
        # answer bytes (+ '\n') are plen..n-1 -> targets at plen-1..n-2
        ans_masks[i, plen - 1 : n - 1] = True
        metas.append(meta)
    return xs.to(device), ans_masks.to(device), prompt_masks.to(device), doc_mask.to(device), plens, metas


def wilson(c: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    ph = c / n
    den = 1.0 + z * z / n
    ctr = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt((ph * (1 - ph) + z * z / (4 * n)) / n) / den
    return [round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)]


def lr_at(step: int, total: int, warmup: int) -> float:
    if step <= warmup:
        return step / max(warmup, 1)
    # cosine decay down to 10%
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


@torch.no_grad()
def evaluate(model: HNetV5ByteLM, device: torch.device, entities: list[str],
             block: int, max_k: int, max_passes: int, n: int, seed: int,
             batch_eval: int = 64, print_samples: bool = False,
             eval_passes: list[int] | None = None, abl_n: int = 512):
    model.eval()
    rng = random.Random(seed)
    docs = [make_doc(rng, entities, max_k) for _ in range(n)]
    use_amp = device.type == "cuda"
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    passes_to_eval = eval_passes or list(range(1, max_passes + 1))

    results = {}
    sample_gens: dict[int, list[dict]] = {}
    for R in passes_to_eval:
        model.inner._passes_override = R if max_passes > 1 else None
        exact_all = []
        first_all = []
        ks_all = []
        loss_ans_sum = 0.0
        n_ans_tok = 0
        for i0 in range(0, n, batch_eval):
            chunk_docs = docs[i0 : i0 + batch_eval]
            B = len(chunk_docs)
            xs = torch.full((B, block), 10, dtype=torch.long, device=device)
            amask = torch.zeros((B, block - 1), dtype=torch.bool, device=device)
            for j, (b, meta) in enumerate(chunk_docs):
                xs[j, : len(b)] = torch.tensor(list(b), dtype=torch.long, device=device)
                amask[j, meta["plen"] - 1 : len(b) - 1] = True
            with amp_ctx:
                logits, _ = model(xs)
            ce = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, 256),
                xs[:, 1:].reshape(-1),
                reduction="none",
            ).view(B, block - 1)
            loss_ans_sum += float(ce[amask].sum().item())
            n_ans_tok += int(amask.sum().item())

            max_p = max(m["plen"] for _, m in chunk_docs)
            cur = torch.full((B, max_p + 10), 10, dtype=torch.long, device=device)
            pos = torch.tensor([m["plen"] for _, m in chunk_docs], dtype=torch.long, device=device)
            for j, (b, meta) in enumerate(chunk_docs):
                pbytes = list(b[: meta["plen"]])
                cur[j, : meta["plen"]] = torch.tensor(pbytes, dtype=torch.long, device=device)
            gen_bytes = [[] for _ in range(B)]
            done = [False] * B
            for _step in range(10):
                seq_len = int(pos.max().item())
                with amp_ctx:
                    lg, _ = model(cur[:, :seq_len])
                next_tok = lg[torch.arange(B, device=device), pos - 1].argmax(-1)
                for j in range(B):
                    if done[j]:
                        continue
                    tok = int(next_tok[j].item())
                    if tok == 10:
                        done[j] = True
                    else:
                        gen_bytes[j].append(tok)
                        cur[j, int(pos[j].item())] = tok
                        pos[j] += 1
                if all(done):
                    break
            for j, (_b, meta) in enumerate(chunk_docs):
                pred = bytes(gen_bytes[j]).decode("ascii", "replace")
                ans = meta["ans"]
                exact_all.append(int(pred == ans))
                first_all.append(int(len(pred) > 0 and pred[0] == ans[0]))
                ks_all.append(meta["k"])
                if print_samples and R in (passes_to_eval[0], passes_to_eval[-1]) and len(sample_gens.get(R, [])) < 5:
                    sample_gens.setdefault(R, []).append({
                        "k": meta["k"],
                        "start": meta["start"],
                        "want": ans,
                        "got": pred,
                        "tail": meta["prompt"].splitlines()[-1],
                    })

        ks_arr = np.asarray(ks_all)
        ex_arr = np.asarray(exact_all)
        f_arr = np.asarray(first_all)
        per_k = {}
        for k in range(1, max_k + 1):
            sel = ks_arr == k
            cnt = int(sel.sum())
            cor = int(ex_arr[sel].sum())
            per_k[k] = {
                "acc": round(cor / max(cnt, 1), 4),
                "first_byte": round(float(f_arr[sel].mean()), 4),
                "n": cnt,
                "correct": cor,
                "ci95": wilson(cor, cnt),
            }
        tot_cor = int(ex_arr.sum())
        results[R] = {
            "acc": round(tot_cor / max(n, 1), 4),
            "first_byte": round(float(f_arr.mean()), 4),
            "ans_ce": round(loss_ans_sum / max(n_ans_tok, 1), 4),
            "ci95": wilson(tot_cor, n),
            "per_k": per_k,
        }
    model.inner._passes_override = None

    # Boundary diagnostics at native max_passes (and s0_res RMS on real forward)
    model.inner._passes_override = max_passes if max_passes > 1 else None
    p0_means, p0_stds, p0_thrs, keep0s = [], [], [], []
    res_sq_sum, res_count = 0.0, 0
    ent_splits = 0
    ent_total = 0
    colon_hits = 0
    boundary_sample = None

    def _capture_s0_res(_mod, _inp, out):
        r0 = model.stage0.residual_of(out)
        if r0 is not None:
            _res_holder["val"] = r0.detach().float()

    _res_holder: dict[str, torch.Tensor | None] = {"val": None}
    res_hook = model.stage0.enc_norm.register_forward_hook(_capture_s0_res)
    try:
        for i0 in range(0, min(n, 256), batch_eval):
            chunk_docs = docs[i0 : i0 + batch_eval]
            B = len(chunk_docs)
            xs = torch.full((B, block), 10, dtype=torch.long, device=device)
            for j, (b, _) in enumerate(chunk_docs):
                xs[j, : len(b)] = torch.tensor(list(b), dtype=torch.long, device=device)
            _res_holder["val"] = None
            with amp_ctx:
                model(xs)
            r0_val = _res_holder["val"]
            p0, b0 = model.stage0._last_ios
            p0_f = p0.float()
            b0_f = b0.float()
            for j, (b, meta) in enumerate(chunk_docs):
                plen = meta["plen"]
                pj = p0_f[j, :plen]
                bj = b0_f[j, :plen]
                if r0_val is not None:
                    rj = r0_val[j, : len(b)]
                    res_sq_sum += float(rj.pow(2).sum().item())
                    res_count += int(rj.numel())
                if boundary_sample is None:
                    doc_s = b.decode("ascii", "replace")
                    b_doc = b0_f[j, : len(b)].tolist()
                    boundary_sample = "".join(
                        ("|" + ch if b_doc[idx] > 0.5 else ch) for idx, ch in enumerate(doc_s)
                    )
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

    # Ablations at native max_passes: gate_zero and resample
    ablations = {}
    if print_samples:
        abl_n_eff = min(n, abl_n)
        abl_docs = docs[:abl_n_eff]
        model.inner._passes_override = max_passes if max_passes > 1 else None
        abl_bs = max(2, batch_eval)

        def eval_subset(use_resample: bool = False):
            hook = None
            if use_resample:
                def _rot(_mod, _inp, out):
                    if out.shape[0] > 1:
                        return torch.roll(out, shifts=1, dims=0)
                    return out
                hook = model.inner.register_forward_hook(_rot)
            try:
                cor_list, ce_sum, tok_sum = [], 0.0, 0
                for i0 in range(0, abl_n_eff, abl_bs):
                    sub = abl_docs[i0 : i0 + abl_bs]
                    B = len(sub)
                    xs = torch.full((B, block), 10, dtype=torch.long, device=device)
                    am = torch.zeros((B, block - 1), dtype=torch.bool, device=device)
                    for j, (b, meta) in enumerate(sub):
                        xs[j, : len(b)] = torch.tensor(list(b), dtype=torch.long, device=device)
                        am[j, meta["plen"] - 1 : len(b) - 1] = True
                    with amp_ctx:
                        lg, _ = model(xs)
                    ce = F.cross_entropy(
                        lg[:, :-1].float().reshape(-1, 256),
                        xs[:, 1:].reshape(-1),
                        reduction="none",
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
                            glg, _ = model(cur[:, :sl])
                        nt = glg[torch.arange(B, device=device), pos - 1].argmax(-1)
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
                    for j, (_, meta) in enumerate(sub):
                        cor_list.append(int(bytes(gen_b[j]).decode("ascii", "replace") == meta["ans"]))
                ans_ce = round(ce_sum / max(tok_sum, 1), 4)
                return {
                    "acc": round(float(np.mean(cor_list)), 4),
                    "ans_ce": ans_ce,
                    "past_uniform_floor": bool(ans_ce > math.log(256)),
                }
            finally:
                if hook is not None:
                    hook.remove()

        base_sub = eval_subset(False)
        saved_g = model.inner.gate.detach().clone()
        model.inner.gate.zero_()
        gz_sub = eval_subset(False)
        model.inner.gate.copy_(saved_g)
        rs_sub = eval_subset(True)
        model.inner._passes_override = None
        gz_sub["delta_ce"] = round(base_sub["ans_ce"] - gz_sub["ans_ce"], 4)
        gz_sub["delta_acc"] = round(base_sub["acc"] - gz_sub["acc"], 4)
        rs_sub["delta_ce"] = round(base_sub["ans_ce"] - rs_sub["ans_ce"], 4)
        rs_sub["delta_acc"] = round(base_sub["acc"] - rs_sub["acc"], 4)
        ablations = {
            "n": abl_n_eff,
            "uniform_byte_floor": round(math.log(256), 4),
            "baseline": base_sub,
            "gate_zero": gz_sub,
            "resample": rs_sub,
        }

    model.train()
    return results, boundary_stats, ablations, sample_gens


def measure_cp_gshare(
    model: HNetV5ByteLM, entities: list[str], block: int, max_k: int,
    eval_seed: int, prompt_weight: float, device: torch.device, batch_n: int = 32,
) -> float:
    """Measure inner vs stage-0 gradient share (%) on a held-out pointer batch."""
    rng = random.Random(eval_seed + 99)
    xs, amask, pmask, _dmask, _plens, _metas = make_batch(
        rng, entities, batch_n, block, max_k, device
    )
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    use_amp = device.type == "cuda"
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    with amp_ctx:
        logits, _ = model(xs)
    ce = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, 256),
        xs[:, 1:].reshape(-1),
        reduction="none",
    ).view(batch_n, block - 1)
    loss = ce[amask].mean()
    if prompt_weight > 0.0:
        loss = loss + prompt_weight * ce[pmask].mean()
    loss.backward()

    def norm_of(mod) -> float:
        tot = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                tot += float(p.grad.detach().float().pow(2).sum().item())
        return tot ** 0.5

    gi = norm_of(model.inner)
    go = norm_of(model.stage0)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return round(gi / max(gi + go, 1e-12) * 100.0, 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--d-outer", type=int, default=128)
    ap.add_argument("--d-inner", type=int, default=256)
    ap.add_argument("--inner-layers", type=int, default=1)
    ap.add_argument("--max-passes", type=int, default=6)
    ap.add_argument("--pass-mode", choices=["random", "fixed"], default="random")
    ap.add_argument("--max-k", type=int, default=4)
    ap.add_argument("--entity-mode", choices=["fixed12", "disjoint2000"], default="fixed12")
    ap.add_argument("--prompt-weight", type=float, default=1.0)
    ap.add_argument("--router-tie-outer", action="store_true")
    ap.add_argument("--oracle-delims", action="store_true")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--downsample", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-mults", default="1.0,1.0,1.0")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--periodic-eval-n", type=int, default=400)
    ap.add_argument("--abl-n", type=int, default=512)
    ap.add_argument("--print-prompts", type=int, default=5)
    ap.add_argument("--eval-seed", type=int, default=1234)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/step1b-chunked-pointer-12ent")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ents, eval_ents = build_entity_pools(ENTITY_SPLIT_SEED, args.entity_mode)
    if args.entity_mode == "disjoint2000":
        assert set(train_ents).isdisjoint(set(eval_ents))

    torch.manual_seed(args.seed)
    data_rng = random.Random(args.seed)
    pass_rng = random.Random(args.seed + 100003)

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
        print(f"Warm-started strictly from {args.init_from} (step={init_step}, "
              f"L={cfg.inner_layers}, R={cfg.inner_loops}, write_norm={cfg.inner_write_norm}, "
              f"tie_outer={cfg.router_tie_outer})", flush=True)
    else:
        downsample = args.downsample if args.downsample > 0 else (5.58 if args.entity_mode == "fixed12" else 5.5)
        cfg = HNetV5Config(
            n_stages=1,
            d_outer=args.d_outer,
            d_middle=args.d_outer,
            d_inner=args.d_inner,
            stage0_encoder_layers=2,
            stage0_decoder_layers=2,
            stage0_pattern="A",
            stage0_window=16,
            router_tie_outer=args.router_tie_outer,
            inner_layers=args.inner_layers,
            inner_pattern="A",
            inner_loops=args.max_passes,
            inner_gate_init=1.0,
            inner_pre_blocks=0,
            inner_post_blocks=0,
            inner_orthogonal_write=False,
            inner_write_norm=False,
            stage0_downsample_factor=downsample,
            ratio_loss_weight=0.03,
            block_size=args.block,
            ffn_mult=2.5,
            residual_fp32=True,
            lr_multipliers=tuple(float(x) for x in args.lr_mults.split(",")),
        )
        model = HNetV5ByteLM(cfg).to(dev)

    if args.oracle_delims:
        _oracle_tokens = {"idx": None}

        def _capture_tokens(_mod, mod_args):
            _oracle_tokens["idx"] = mod_args[0]

        def _oracle_router_hook(_mod, _inp, _out):
            toks = _oracle_tokens["idx"]
            assert toks is not None
            B, T = toks.shape
            b_or = torch.zeros((B, T), device=toks.device, dtype=torch.float32)
            b_or[:, 0] = 1.0
            if T > 1:
                is_delim = (toks[:, 1:] == 32) | (toks[:, 1:] == 62) | (toks[:, 1:] == 58) | (toks[:, 1:] == 10)
                not_pad = toks[:, :-1] != 10
                b_or[:, 1:] = (is_delim & not_pad).float()
            return b_or, b_or

        model.register_forward_pre_hook(_capture_tokens)
        model.stage0.router.register_forward_hook(_oracle_router_hook)

    if args.print_prompts > 0:
        print(f"\n--- RAW TRAIN PROMPTS (n={args.print_prompts}, seed={args.seed}) ---")
        pr_tr = random.Random(args.seed)
        for idx_p in range(args.print_prompts):
            b, meta = make_doc(pr_tr, train_ents, args.max_k)
            print(f"[train {idx_p}] k={meta['k']} ans={meta['ans']!r} len={len(b)}B\n{b.decode('ascii')!r}")
        print(f"--- RAW EVAL PROMPTS (n={args.print_prompts}, seed={args.eval_seed}) ---")
        pr_ev = random.Random(args.eval_seed)
        for idx_p in range(args.print_prompts):
            b, meta = make_doc(pr_ev, eval_ents, args.max_k)
            print(f"[eval  {idx_p}] k={meta['k']} ans={meta['ans']!r} len={len(b)}B\n{b.decode('ascii')!r}")
        print("", flush=True)

    mean_ans_bytes = float(np.mean([len(e) + 1 for e in eval_ents]))
    uniform_ent_floor = round(math.log(len(eval_ents)) / mean_ans_bytes, 4) if args.entity_mode == "fixed12" else None

    norm_xs, *_ = make_batch(random.Random(args.eval_seed + 7), eval_ents, 16, args.block, args.max_k, dev)
    init_pass_norms = None
    if cfg.inner_loops > 1:
        model.eval()
        init_pass_norms = measure_pass_norms(model, norm_xs, str(dev.type))
        model.train()

    n_par = model.n_params()
    config_rec = {
        "args": vars(args),
        "hcfg": asdict(cfg),
        "n_params": n_par,
        "entity_mode": args.entity_mode,
        "train_entities": len(train_ents),
        "eval_entities": len(eval_ents),
        "init_from": args.init_from,
        "init_step": init_step,
        "uniform_entity_floor_nats": uniform_ent_floor,
        "git_commit": _git_commit(),
    }
    (out / "config.json").write_text(json.dumps(config_rec, indent=2) + "\n")
    pass_desc = f"fixed R={cfg.inner_loops}" if args.pass_mode == "fixed" else f"random R=1..{args.max_passes}"
    print(f"chunked_pointer ({args.entity_mode}): {n_par/1e6:.2f}M params ({n_par:,}), n_stages=1, "
          f"d_outer={cfg.d_outer}, d_inner={cfg.d_inner}, L={cfg.inner_layers}, {pass_desc}, "
          f"downsample={downsample}, prompt_w={args.prompt_weight}, ent_floor={uniform_ent_floor}")
    print(f"entity pools: {len(train_ents)} train / {len(eval_ents)} eval", flush=True)

    opt = torch.optim.AdamW(
        model.param_groups(args.lr, 0.1), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95)
    )
    for g in opt.param_groups:
        g["_mult"] = g["lr"] / args.lr

    warmup = int(args.steps * args.warmup_frac)
    use_amp = dev.type == "cuda"
    log_f = (out / "log.jsonl").open("w")
    t0 = time.time()
    last_t = t0
    acc_ans = acc_pr = acc_rt = 0.0
    keeps: list[float] = []

    for step in range(1, args.steps + 1):
        lr = args.lr * lr_at(step, args.steps, warmup)
        for g in opt.param_groups:
            g["lr"] = lr * g["_mult"]

        xs, amask, pmask, doc_mask, _plens, _metas = make_batch(
            data_rng, train_ents, args.batch, args.block, args.max_k, dev
        )
        if args.pass_mode == "random" and args.max_passes > 1:
            R = pass_rng.randint(1, args.max_passes)
            model.inner._passes_override = R
        else:
            model.inner._passes_override = None
        with torch.autocast("cuda" if use_amp else "cpu",
                            dtype=torch.bfloat16 if use_amp else torch.float32,
                            enabled=use_amp):
            logits, _ = model(xs)
        model.inner._passes_override = None

        ce = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, 256),
            xs[:, 1:].reshape(-1),
            reduction="none",
        ).view(args.batch, args.block - 1)
        loss_ans = ce[amask].mean()
        loss_prompt = ce[pmask].mean()
        p0, b0 = model.router_ios[0]
        p0_v = p0[doc_mask]
        b0_v = b0[doc_mask]
        if args.oracle_delims:
            loss_router = logits.new_zeros(())
        else:
            b_ste_v = b0_v.detach() + p0_v - p0_v.detach()
            loss_router = (
                cfg.ratio_loss_weight * load_balancing_loss(
                    p0_v.unsqueeze(0), b0_v.unsqueeze(0), cfg.stage0_downsample_factor
                )
                + 0.5 * chunk_rate_loss(b_ste_v.mean(), 1.0 / cfg.stage0_downsample_factor)
            )
        total = loss_ans + loss_router
        if args.prompt_weight > 0.0:
            total = total + args.prompt_weight * loss_prompt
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
            n_win = min(step, args.log_every)
            if step == args.steps and step % args.log_every != 0:
                n_win = step % args.log_every
            gates = [round(float(v), 3) for v in model.inner.gate.abs().mean(-1).tolist()]
            rec = {
                "step": step,
                "loss_ans": round(acc_ans / n_win, 4),
                "loss_prompt": round(acc_pr / n_win, 4),
                "loss_router": round(acc_rt / n_win, 4),
                "keep0": round(float(np.mean(keeps)), 4),
                "lr": lr,
                "gates": gates,
                "it_per_s": round(n_win / dt, 1),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(f"step {step:6d}/{args.steps} ans={rec['loss_ans']:.4f} "
                  f"pr={rec['loss_prompt']:.4f} keep0={rec['keep0']:.3f} "
                  f"gates={gates} {rec['it_per_s']:.1f} it/s", flush=True)
            acc_ans = acc_pr = acc_rt = 0.0
            keeps.clear()

        if step % args.eval_every == 0 or step == args.steps:
            is_final = step == args.steps
            ev_n = args.eval_n if is_final else min(args.periodic_eval_n, args.eval_n)
            if args.pass_mode == "fixed" and not is_final:
                eval_passes = [cfg.inner_loops]
            else:
                eval_passes = list(range(1, args.max_passes + 1))
            ev, bstats, abl, samples = evaluate(
                model, dev, eval_ents, args.block, args.max_k, args.max_passes,
                ev_n, args.eval_seed, print_samples=is_final,
                eval_passes=eval_passes, abl_n=args.abl_n,
            )
            r_lo, r_hi = min(ev), max(ev)
            line = "  ".join(f"R{R}:{ev[R]['acc']:.2f}" for R in sorted(ev))
            print(f"  EVAL step {step} (n={ev_n}) {line} | ce(R{r_lo}/R{r_hi})={ev[r_lo]['ans_ce']:.3f}/{ev[r_hi]['ans_ce']:.3f} "
                  f"keep0={bstats['keep0']:.3f} p0_std={bstats['p0_std']:.3f} p0_thr={bstats['p0_thr']:.3f} "
                  f"s0_res={bstats['s0_res_rms']} ent_split={bstats['entity_internal_split']:.3f} "
                  f"colon_hit={bstats['colon_boundary_hit']:.3f}", flush=True)
            for k in range(1, args.max_k + 1):
                row = "  ".join(f"R{R}:{ev[R]['per_k'][k]['acc']:.2f}" for R in sorted(ev))
                print(f"    k={k}  {row}", flush=True)
            ev_rec = {"step": step, "eval": ev, "boundary": bstats}
            log_f.write(json.dumps(ev_rec) + "\n")
            log_f.flush()
            if is_final:
                gshare = measure_cp_gshare(
                    model, eval_ents, args.block, args.max_k, args.eval_seed, args.prompt_weight, dev
                )
                final_pass_norms = None
                if cfg.inner_loops > 1:
                    model.eval()
                    final_pass_norms = measure_pass_norms(model, norm_xs, str(dev.type))
                    model.train()

                sc_trace = None
                if not (cfg.inner_write_norm or cfg.inner_orthogonal_write or cfg.inner_pre_blocks or cfg.inner_post_blocks):
                    trace_rng = random.Random(args.eval_seed)
                    trace_doc, _ = make_doc(trace_rng, eval_ents, args.max_k)
                    trace_x = torch.tensor([list(trace_doc)], dtype=torch.long, device=dev)
                    if args.oracle_delims:
                        _oracle_tokens["idx"] = trace_x
                    sc_trace = model.scale_trace(trace_x)
                print(f"\n  BOUNDARY SAMPLE:\n    {bstats.get('boundary_sample')}", flush=True)
                print(f"  GSHARE: {gshare:.2f}% | S0_RES_RMS: {bstats.get('s0_res_rms')}", flush=True)
                if sc_trace is not None:
                    print(f"  SCALE TRACE: {sc_trace}", flush=True)
                print(f"\n  ABLATIONS (R={args.max_passes}, n={abl['n']}):")
                print(f"    baseline : acc={abl['baseline']['acc']:.4f} ce={abl['baseline']['ans_ce']:.4f}")
                print(f"    gate_zero: acc={abl['gate_zero']['acc']:.4f} ce={abl['gate_zero']['ans_ce']:.4f} (d_ce={abl['gate_zero']['delta_ce']:+.4f})")
                print(f"    resample : acc={abl['resample']['acc']:.4f} ce={abl['resample']['ans_ce']:.4f} (d_ce={abl['resample']['delta_ce']:+.4f})")
                print("\n  RAW SAMPLES:")
                for R_s, rows in sorted(samples.items()):
                    for sm in rows:
                        print(f"    R={R_s} k={sm['k']} want={sm['want']!r} got={sm['got']!r} | {sm['tail']}")
                final_payload = {
                    "step": step,
                    "n": ev_n,
                    "eval_seed": args.eval_seed,
                    "entity_split_seed": ENTITY_SPLIT_SEED,
                    "init_from": args.init_from,
                    "init_step": init_step,
                    "pass_mode": args.pass_mode,
                    "uniform_entity_floor_nats": uniform_ent_floor,
                    "gshare": gshare,
                    "eval": ev,
                    "boundary": bstats,
                    "scale_trace": sc_trace,
                    "init_pass_norms": init_pass_norms,
                    "final_pass_norms": final_pass_norms,
                    "ablations": abl,
                    "samples": samples,
                    "gates": [round(float(v), 5) for v in model.inner.gate.abs().mean(-1).tolist()],
                    "elapsed_s": round(time.time() - t0, 1),
                }
                (out / "final_eval.json").write_text(json.dumps(final_payload, indent=2) + "\n")

    ckpt_path = out / "ckpt_final.pt"
    torch.save({
        "model": model.state_dict(),
        "step": args.steps,
        "hcfg": asdict(cfg),
        "args": vars(args),
        "n_params": n_par,
    }, ckpt_path)
    log_f.close()
    print(f"\nDone in {(time.time() - t0)/60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
