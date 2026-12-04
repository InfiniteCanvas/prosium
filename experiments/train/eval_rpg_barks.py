#!/usr/bin/env python3
"""Reusable RPG NPC bark evaluation harness for v13/v14 checkpoints.

Measures:
  1. Masked bark-only NLL / bpb (with SEM over rows) + fact-token NLL / bpb,
     plus breakdowns by intent, mode (slot/paraphrase), fact-bearing, and turns.
  2. Inner-loop ablations on the RPG bark eval set (gate_zero, resample, gshare,
     and full R=1..R_max pass curve when R_max > 1).
  3. Batched full-forward generation (greedy + sampled) over all eval rows:
     - Format adherence (clean EOS, no ### leak, ASCII/no digits, 1-3 sentences <=40w)
     - Grounding (required fact/slot/paraphrase/multi-fact rumor, zero confabulation,
       zero 6-gram example echo, full strict pass with Wilson 95% CIs)
     - Accented-role orthographic marker rates vs eval ground-truth reference
     - Diversity & degeneracy guards (distinct-1/2/3, rep-3/4, length, unique barks,
       verbatim train-reply overlap split by fact-bearing vs factless, >50ch LCS)
     - 20-prompt qualitative panel dump

Usage:
    uv run python experiments/train/eval_rpg_barks.py \
        --ckpt runs/v13-step3/sft-D/ckpt_best.pt \
        --eval-data runs/v13-step3/rpg_data/rpg_eval.jsonl \
        --train-data runs/v13-step3/rpg_data/rpg_train.jsonl \
        --panel-ids runs/v13-step3/rpg_data/panel_ids.json \
        --out runs/v13-step3/rpg_eval/sft_D.json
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
sys.path.insert(0, str(ROOT / "tools" / "sft"))
import gen_rpg_sft as gen  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402

UNIFORM_FLOOR = math.log(256)
LN2 = math.log(2)

ACCENT_REGEXES = {
    "fisher": re.compile(r"(?:\w+in'(?!\w)|\bnowt\b|'tis|\bdivil\b|\baye\b)", re.I),
    "beggar": re.compile(r"(?:ain't|'cos|\byer\b|\bmate\b|\w+in'(?!\w)|nothin')", re.I),
    "child": re.compile(r"\b[a-z]{1,2}-[a-z]{1,2}-", re.I),
    "priest": re.compile(r"\b(?:thou|thee|thy|thine|wouldst|dost|hast|anon|'tis)\b", re.I),
    "scholar": re.compile(r"\b(?:thou|thee|thy|thine|betwixt|anon|whence|wherefore)\b", re.I),
    "sailor": re.compile(
        r"\b(?:tide|berth|anchor|sail|quay|harbour|harbor|stern|bow|galley|hull|port|deck|moor|flood|ebb|rope|rigging|cargo)\b",
        re.I,
    ),
}


def wilson(c: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    ph = c / n
    den = 1.0 + z * z / n
    ctr = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt((ph * (1 - ph) + z * z / (4 * n)) / n) / den
    return [round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def encode_eval_batches(rows: list[dict], batch_size: int, device: str) -> list[dict]:
    """Pack eval rows into padded tensors with byte-accurate bark and fact masks."""
    batches = []
    for i0 in range(0, len(rows), batch_size):
        sub = rows[i0 : i0 + batch_size]
        B = len(sub)
        prompts_b = [r["prompt"].encode("ascii") for r in sub]
        targets_b = [(r["target"] + "\n").encode("ascii") for r in sub]
        fulls_b = [p + t for p, t in zip(prompts_b, targets_b)]
        max_len = max(len(x) for x in fulls_b)
        xs = torch.full((B, max_len), 10, dtype=torch.long)
        bark_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
        fact_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
        target_lens = []
        fact_lens = []

        for j, (r, pb, tb, fb) in enumerate(zip(sub, prompts_b, targets_b, fulls_b)):
            P = len(pb)
            R = len(tb)
            xs[j, : len(fb)] = torch.tensor(list(fb), dtype=torch.long)
            bark_mask[j, P - 1 : P + R - 1] = True
            target_lens.append(R)
            req = r["turns"][-1].get("required", [])
            t_str = r["target"]
            t_low = t_str.lower()
            fcnt = 0
            for _slot, val in req:
                if val.startswith("{{"):
                    pos = t_str.find(val)
                else:
                    pos = t_low.find(val.lower())
                if pos >= 0:
                    for off in range(pos, pos + len(val)):
                        if not fact_mask[j, P - 1 + off]:
                            fact_mask[j, P - 1 + off] = True
                            fcnt += 1
            fact_lens.append(fcnt)

        if i0 == 0:
            decoded0 = bytes(xs[0, 1:][bark_mask[0]].tolist())
            assert decoded0 == targets_b[0], f"mask mismatch: {decoded0!r} != {targets_b[0]!r}"

        batches.append({
            "rows": sub,
            "xs": xs.to(device),
            "bark_mask": bark_mask.to(device),
            "fact_mask": fact_mask.to(device),
            "prompts_b": prompts_b,
            "target_lens": target_lens,
            "fact_lens": fact_lens,
        })
    return batches


@torch.no_grad()
def eval_nll_pass(model: HNetV5ByteLM, batches: list[dict], device: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (per_row_bark_nats [N], per_row_fact_nats [N_with_nan])."""
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    bark_nats = []
    fact_nats = []
    for b in batches:
        xs = b["xs"]
        with amp:
            logits, _ = model(xs)
        ce = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, 256),
            xs[:, 1:].reshape(-1),
            reduction="none",
        ).view(xs.shape[0], xs.shape[1] - 1)
        bm = b["bark_mask"]
        fm = b["fact_mask"]
        row_b_sum = (ce * bm).sum(dim=1)
        row_b_cnt = bm.sum(dim=1).clamp(min=1)
        bark_nats.extend((row_b_sum / row_b_cnt).cpu().tolist())

        row_f_sum = (ce * fm).sum(dim=1)
        row_f_cnt = fm.sum(dim=1)
        for j in range(xs.shape[0]):
            if row_f_cnt[j] > 0:
                fact_nats.append(float((row_f_sum[j] / row_f_cnt[j]).item()))
            else:
                fact_nats.append(float("nan"))
    return np.asarray(bark_nats, dtype=np.float64), np.asarray(fact_nats, dtype=np.float64)


def compute_loss_metrics(rows: list[dict], batches: list[dict], model: HNetV5ByteLM, device: str) -> dict:
    """Compute bark-only NLL/bpb, fact-token NLL/bpb, breakdowns, ablations, gshare, and pass curve."""
    base_b, base_f = eval_nll_pass(model, batches, device)
    t_lens = np.asarray([len(r["target"].encode("ascii")) + 1 for r in rows], dtype=np.float64)
    weighted_nats = float(np.sum(base_b * t_lens) / np.sum(t_lens))
    mean_nats = float(base_b.mean())
    sem_nats = float(np.std(base_b, ddof=1) / math.sqrt(len(base_b)))

    f_valid = base_f[~np.isnan(base_f)]
    f_lens = np.asarray(
        [cnt for b in batches for cnt in b["fact_lens"] if cnt > 0],
        dtype=np.float64,
    )
    fact_weighted_nats = float(np.sum(f_valid * f_lens) / np.sum(f_lens)) if len(f_valid) else float("nan")
    fact_mean_nats = float(f_valid.mean()) if len(f_valid) else float("nan")
    fact_sem_nats = float(np.std(f_valid, ddof=1) / math.sqrt(len(f_valid))) if len(f_valid) > 1 else 0.0

    def _group(pred_fn) -> dict:
        idx = [i for i, r in enumerate(rows) if pred_fn(r)]
        if not idx:
            return {"n": 0}
        vals = base_b[idx]
        m = float(vals.mean())
        s = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return {
            "n": len(idx),
            "nats": round(m, 5),
            "bpb": round(m / LN2, 5),
            "sem_bpb": round(s / LN2, 5),
        }

    breakdowns = {
        "by_mode": {
            m: _group(lambda r, mm=m: r["mode"] == mm)
            for m in ("slot", "paraphrase")
        },
        "fact_bearing": _group(lambda r: r["intent"] in gen.FACT_INTENTS),
        "factless": _group(lambda r: r["intent"] not in gen.FACT_INTENTS),
        "single_turn": _group(lambda r: r["n_turns"] == 1),
        "multi_turn": _group(lambda r: r["n_turns"] > 1),
        "by_intent": {
            it: _group(lambda r, ii=it: r["intent"] == ii)
            for it in gen.INTENTS
        },
    }

    # Ablations: gate_zero and resample
    inner = model.inner
    saved_g = inner.gate.detach().clone()
    with torch.no_grad():
        inner.gate.zero_()
    try:
        gz_b, _ = eval_nll_pass(model, batches, device)
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved_g)

    h = inner.register_forward_hook(
        lambda _m, _i, o: o.roll(shifts=1, dims=0) if o.shape[0] > 1 else o
    )
    try:
        rs_b, _ = eval_nll_pass(model, batches, device)
    finally:
        h.remove()

    def _abl_stat(vec: np.ndarray) -> dict:
        d = base_b - vec
        sd = float(np.std(d, ddof=1))
        sem = sd / math.sqrt(len(d))
        loss_m = float(vec.mean())
        return {
            "ablated_nats": round(loss_m, 5),
            "ablated_bpb": round(loss_m / LN2, 5),
            "past_uniform_floor": bool(loss_m > UNIFORM_FLOOR),
            "delta_nats": round(float(d.mean()), 5),
            "delta_sem_nats": round(sem, 5),
            "delta_bpb": round(float(d.mean()) / LN2, 5),
        }

    ablations = {
        "n": len(rows),
        "uniform_floor": UNIFORM_FLOOR,
        "gate_zero": _abl_stat(gz_b),
        "resample": _abl_stat(rs_b),
    }

    # gshare on batch 0
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    b0 = batches[0]
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    with amp:
        lg0, _ = model(b0["xs"])
    ce0 = F.cross_entropy(
        lg0[:, :-1].float().reshape(-1, 256),
        b0["xs"][:, 1:].reshape(-1),
        reduction="none",
    ).view(b0["xs"].shape[0], b0["xs"].shape[1] - 1)
    loss0 = ce0[b0["bark_mask"]].mean()
    loss0.backward()
    gi = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.inner.parameters() if p.grad is not None) ** 0.5
    go = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.stage0.parameters() if p.grad is not None) ** 0.5
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    gshare = round(gi / max(gi + go, 1e-12) * 100.0, 2)

    # Pass curve if R > 1
    pass_curve = None
    r_max = int(inner.gate.shape[0])
    if r_max > 1:
        curve = []
        try:
            for r in range(1, r_max + 1):
                inner._passes_override = r
                c_b, _ = eval_nll_pass(model, batches, device)
                curve.append(c_b)
        finally:
            inner._passes_override = None
        pass_curve = []
        for idx in range(r_max):
            arr = curve[idx]
            row_pc = {
                "pass": idx + 1,
                "nats": round(float(arr.mean()), 5),
                "bpb": round(float(arr.mean()) / LN2, 5),
            }
            if idx > 0:
                adj = arr - curve[idx - 1]
                cum = arr - curve[0]
                row_pc["adj_delta_nats"] = round(float(adj.mean()), 5)
                row_pc["adj_delta_sem"] = round(float(np.std(adj, ddof=1) / math.sqrt(len(adj))), 5)
                row_pc["cum_delta_nats"] = round(float(cum.mean()), 5)
                row_pc["cum_delta_sem"] = round(float(np.std(cum, ddof=1) / math.sqrt(len(cum))), 5)
            pass_curve.append(row_pc)

    return {
        "n_rows": len(rows),
        "bark_weighted_nats": round(weighted_nats, 5),
        "bark_weighted_bpb": round(weighted_nats / LN2, 5),
        "bark_mean_nats": round(mean_nats, 5),
        "bark_mean_bpb": round(mean_nats / LN2, 5),
        "bark_sem_nats": round(sem_nats, 5),
        "bark_sem_bpb": round(sem_nats / LN2, 5),
        "fact_n_rows": int(len(f_valid)),
        "fact_weighted_nats": round(fact_weighted_nats, 5) if not math.isnan(fact_weighted_nats) else None,
        "fact_weighted_bpb": round(fact_weighted_nats / LN2, 5) if not math.isnan(fact_weighted_nats) else None,
        "fact_mean_bpb": round(fact_mean_nats / LN2, 5) if not math.isnan(fact_mean_nats) else None,
        "fact_sem_bpb": round(fact_sem_nats / LN2, 5) if len(f_valid) > 1 else None,
        "gshare_pct": gshare,
        "breakdowns": breakdowns,
        "ablations": ablations,
        "pass_curve": pass_curve,
    }


@torch.no_grad()
def generate_barks(
    model: HNetV5ByteLM, batches: list[dict], device: str, max_new_bytes: int,
    temperature: float, top_p: float, gen_seed: int,
) -> list[dict]:
    """Batched full-forward generation from each row's prompt ending in '### reply: '."""
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    outputs = []
    for b_idx, b in enumerate(batches):
        prompts_b = b["prompts_b"]
        B = len(prompts_b)
        max_p = max(len(p) for p in prompts_b)
        cur = torch.full((B, max_p + max_new_bytes), 10, dtype=torch.long, device=device)
        pos = torch.tensor([len(p) for p in prompts_b], dtype=torch.long, device=device)
        for j, pb in enumerate(prompts_b):
            cur[j, : len(pb)] = torch.tensor(list(pb), dtype=torch.long, device=device)

        gen_bytes = [[] for _ in range(B)]
        done = [False] * B
        clean_eos = [False] * B
        rng_g = torch.Generator(device=device).manual_seed(gen_seed + b_idx)

        for _step in range(max_new_bytes):
            seq_len = int(pos.max().item())
            with amp:
                lg, _ = model(cur[:, :seq_len])
            next_lg = lg[torch.arange(B, device=device), pos - 1].float()
            if temperature <= 0.0:
                next_tok = next_lg.argmax(dim=-1)
            else:
                pr = torch.softmax(next_lg / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(pr, descending=True, dim=-1)
                    cs = torch.cumsum(sp, dim=-1)
                    keep = (cs - sp) < top_p
                    keep[..., 0] = True
                    pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
                    pr = pr / pr.sum(dim=-1, keepdim=True)
                next_tok = torch.multinomial(pr, 1, generator=rng_g).squeeze(-1)

            for j in range(B):
                if done[j]:
                    continue
                tk = int(next_tok[j].item())
                if tk == 10:
                    done[j] = True
                    clean_eos[j] = True
                else:
                    gen_bytes[j].append(tk)
                    cur[j, int(pos[j].item())] = tk
                    pos[j] += 1
            if all(done):
                break

        for j in range(B):
            reply = bytes(gen_bytes[j]).decode("utf-8", "replace")
            outputs.append({
                "reply": reply,
                "clean_eos": clean_eos[j],
            })
    return outputs


def _shots_from_prompt(prompt: str) -> list[str]:
    shots = []
    for line in prompt.splitlines():
        if line.startswith("### said: "):
            shots.append(line[len("### said: "):].strip('"'))
    return shots


def check_single_bark(row: dict, reply: str, clean_eos: bool) -> dict:
    """Evaluate format, grounding, confabulation, echo, and accent checks on one bark."""
    intent = row["intent"]
    mode = row["mode"]
    role = row["role"]
    req = row["turns"][-1].get("required", [])
    shots = _shots_from_prompt(row["prompt"])
    allow_names = set(gen.ROLE_NAMES.get(role, "").split())

    no_header_leak = "###" not in reply
    ascii_only = reply.isascii()
    no_digits = not bool(re.search(r"\d", reply))
    no_unfilled_slot = not bool(gen.SLOT_RE.search(gen.strip_tokens(reply)))
    sents = gen.sentences(reply) if reply.strip() else []
    words = reply.split()
    n_sents_ok = 1 <= len(sents) <= 3
    n_words_ok = 1 <= len(words) <= 40
    lead_cap = bool(reply) and (
        reply.startswith("{{") or next((c for c in reply if c.isalpha()), "").isupper()
    )
    term_punct = bool(reply) and reply[-1] in ".!?"
    sent_caps = bool(sents) and all(s[0].isupper() or s.startswith("{{") for s in sents)
    format_pass = bool(
        clean_eos and no_header_leak and ascii_only and no_digits
        and no_unfilled_slot and n_sents_ok and n_words_ok and lead_cap
        and term_punct and sent_caps
    )

    # Fact grounding
    low_reply = reply.lower()
    fact_bearing = len(req) > 0
    if fact_bearing:
        req_ok = True
        for _slot, val in req:
            if val.startswith("{{"):
                if reply.count(val) < 1:
                    req_ok = False
                    break
            else:
                if val.lower() not in low_reply:
                    req_ok = False
                    break
        # Reject stray unfilled {{tokens}} not in required
        expected_tokens = {v for _, v in req if v.startswith("{{")}
        found_tokens = set(gen.TOKEN_RE.findall(reply))
        if not found_tokens.issubset(expected_tokens):
            req_ok = False
    else:
        req_ok = True

    # No confabulation on factless intents
    no_confab = True
    if intent not in gen.FACT_INTENTS:
        for place, _ in gen.PLACES:
            if place.lower() in low_reply:
                no_confab = False
                break
        if no_confab:
            for ent, _ in gen.RUMORS:
                if ent.lower() in low_reply:
                    no_confab = False
                    break
        if no_confab:
            for item, _ in gen.ITEMS:
                if item.lower() in low_reply:
                    no_confab = False
                    break
        if no_confab:
            for w in gen.proper_nouns(reply):
                if w not in allow_names and w.lower() not in gen.ALLOWED_CAPS:
                    no_confab = False
                    break

    # 6-gram example echo check
    reply_words = [w.lower().strip(".,!?\"'") for w in words]
    no_echo = True
    for ex in shots:
        ex_words = [w.lower().strip(".,!?\"'") for w in ex.split()]
        if gen.ngrams(reply_words, 6) & gen.ngrams(ex_words, 6):
            no_echo = False
            break

    grounding_pass = (req_ok if fact_bearing else no_confab) and no_echo
    full_strict_pass = format_pass and grounding_pass

    accent_hit = None
    if role in ACCENT_REGEXES:
        accent_hit = bool(ACCENT_REGEXES[role].search(reply))

    return {
        "clean_eos": clean_eos,
        "no_header_leak": no_header_leak,
        "ascii_no_digits": ascii_only and no_digits,
        "valid_sentences": n_sents_ok and n_words_ok and lead_cap and term_punct and sent_caps,
        "format_pass": format_pass,
        "fact_bearing": fact_bearing,
        "fact_required_pass": req_ok if fact_bearing else None,
        "no_confabulation": no_confab if intent not in gen.FACT_INTENTS else None,
        "no_example_echo": no_echo,
        "grounding_pass": grounding_pass,
        "full_strict_pass": full_strict_pass,
        "accent_hit": accent_hit,
        "mode": mode,
        "intent": intent,
        "n_req": len(req),
        "n_words": len(words),
        "n_bytes": len(reply.encode("utf-8", "replace")),
    }


def _distinct_and_rep(texts: list[str]) -> dict:
    """Compute distinct-1/2/3, intra-reply rep-3/rep-4, unique fraction, and length stats."""
    unigrams, bigrams, trigrams = [], [], []
    rep3_hits = rep4_hits = 0
    word_lens = []
    byte_lens = []
    for t in texts:
        ws = [w.lower().strip(".,!?;:\"'") for w in t.split() if w.strip(".,!?;:\"'")]
        word_lens.append(len(t.split()))
        byte_lens.append(len(t.encode("utf-8", "replace")))
        unigrams.extend(ws)
        bg = [tuple(ws[i : i + 2]) for i in range(max(0, len(ws) - 1))]
        tg = [tuple(ws[i : i + 3]) for i in range(max(0, len(ws) - 2))]
        fg = [tuple(ws[i : i + 4]) for i in range(max(0, len(ws) - 3))]
        bigrams.extend(bg)
        trigrams.extend(tg)
        if len(tg) > len(set(tg)):
            rep3_hits += 1
        if len(fg) > len(set(fg)):
            rep4_hits += 1

    n = max(len(texts), 1)
    return {
        "distinct_1": round(len(set(unigrams)) / max(len(unigrams), 1), 4),
        "distinct_2": round(len(set(bigrams)) / max(len(bigrams), 1), 4),
        "distinct_3": round(len(set(trigrams)) / max(len(trigrams), 1), 4),
        "rep_3_rate": round(rep3_hits / n, 4),
        "rep_4_rate": round(rep4_hits / n, 4),
        "unique_bark_frac": round(len(set(texts)) / n, 4),
        "mean_words": round(float(np.mean(word_lens)), 2),
        "p95_words": int(np.percentile(word_lens, 95)),
        "mean_bytes": round(float(np.mean(byte_lens)), 2),
    }


def _longest_common_substr_gt50(text: str, train_texts: list[str]) -> bool:
    if len(text) <= 50:
        return False
    # Fast 51-char sliding window set check? Better: check 51-char chunks step 1 or 51-gram set!
    # Wait: building a 51-char set over train replies is tiny (~350 KB total)!
    return False


def summarize_generations(
    rows: list[dict], gens: list[dict], train_rows: list[dict] | None
) -> tuple[dict, list[dict]]:
    checks = [check_single_bark(r, g["reply"], g["clean_eos"]) for r, g in zip(rows, gens)]
    n = len(checks)

    def _rate(mask: list[bool]) -> dict:
        cnt = len(mask)
        cor = sum(1 for v in mask if v)
        return {
            "rate": round(cor / max(cnt, 1), 4),
            "correct": cor,
            "n": cnt,
            "ci95": wilson(cor, cnt),
        }

    fb_idx = [i for i, c in enumerate(checks) if c["fact_bearing"]]
    fl_idx = [i for i, c in enumerate(checks) if c["intent"] not in gen.FACT_INTENTS]
    slot_idx = [i for i, c in enumerate(checks) if c["fact_bearing"] and c["mode"] == "slot"]
    para_idx = [i for i, c in enumerate(checks) if c["fact_bearing"] and c["mode"] == "paraphrase"]
    rumor_idx = [i for i, c in enumerate(checks) if c["intent"] in ("rumor", "gossip") and c["n_req"] >= 2]

    accent_summary = {}
    for role in sorted(ACCENT_REGEXES):
        r_idx = [i for i, r in enumerate(rows) if r["role"] == role]
        gen_hits = sum(1 for i in r_idx if checks[i]["accent_hit"])
        ref_hits = sum(1 for i in r_idx if ACCENT_REGEXES[role].search(rows[i]["target"]))
        accent_summary[role] = {
            "n": len(r_idx),
            "gen_rate": round(gen_hits / max(len(r_idx), 1), 4),
            "ref_rate": round(ref_hits / max(len(r_idx), 1), 4),
        }
    acc_all_idx = [i for i, c in enumerate(checks) if c["accent_hit"] is not None]
    acc_gen_all = sum(1 for i in acc_all_idx if checks[i]["accent_hit"])
    acc_ref_all = sum(1 for i in acc_all_idx if ACCENT_REGEXES[rows[i]["role"]].search(rows[i]["target"]))

    gen_texts = [g["reply"] for g in gens]
    diversity = _distinct_and_rep(gen_texts)

    memorization = None
    if train_rows is not None:
        tr_all_replies = {t["reply"] for tr in train_rows for t in tr["turns"]}
        tr_51grams: set[str] = set()
        for rep in tr_all_replies:
            if len(rep) > 50:
                for k in range(0, len(rep) - 50):
                    tr_51grams.add(rep[k : k + 51])

        exact_fb = sum(1 for i in fb_idx if gens[i]["reply"] in tr_all_replies)
        exact_fl = sum(1 for i in fl_idx if gens[i]["reply"] in tr_all_replies)
        sub50 = 0
        for t in gen_texts:
            if len(t) > 50 and any(t[k : k + 51] in tr_51grams for k in range(len(t) - 50)):
                sub50 += 1
        memorization = {
            "exact_train_match_fact_bearing": round(exact_fb / max(len(fb_idx), 1), 4),
            "exact_train_match_factless": round(exact_fl / max(len(fl_idx), 1), 4),
            "substr_gt50_train_rate": round(sub50 / max(n, 1), 4),
        }

    summary = {
        "n": n,
        "format": {
            "clean_eos": _rate([c["clean_eos"] for c in checks]),
            "no_header_leak": _rate([c["no_header_leak"] for c in checks]),
            "ascii_no_digits": _rate([c["ascii_no_digits"] for c in checks]),
            "valid_sentences": _rate([c["valid_sentences"] for c in checks]),
            "format_pass": _rate([c["format_pass"] for c in checks]),
        },
        "grounding": {
            "fact_required_all": _rate([bool(checks[i]["fact_required_pass"]) for i in fb_idx]),
            "slot_token_pass": _rate([bool(checks[i]["fact_required_pass"]) for i in slot_idx]),
            "paraphrase_entity_pass": _rate([bool(checks[i]["fact_required_pass"]) for i in para_idx]),
            "multifact_rumor_pass": _rate([bool(checks[i]["fact_required_pass"]) for i in rumor_idx]),
            "no_confabulation_factless": _rate([bool(checks[i]["no_confabulation"]) for i in fl_idx]),
            "no_example_echo": _rate([c["no_example_echo"] for c in checks]),
            "grounding_pass": _rate([c["grounding_pass"] for c in checks]),
            "full_strict_pass": _rate([c["full_strict_pass"] for c in checks]),
        },
        "accent_markers": {
            "overall_gen_rate": round(acc_gen_all / max(len(acc_all_idx), 1), 4),
            "overall_ref_rate": round(acc_ref_all / max(len(acc_all_idx), 1), 4),
            "by_role": accent_summary,
        },
        "diversity": diversity,
        "memorization": memorization,
    }
    return summary, checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--train-data", default=None)
    ap.add_argument("--panel-ids", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=18)
    ap.add_argument("--gen-seed", type=int, default=1234)
    ap.add_argument("--max-new-bytes", type=int, default=220)
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.batch_size < 2:
        raise SystemExit("--batch-size must be >= 2 for resample ablation")
    dev = args.device if torch.cuda.is_available() else "cpu"

    eval_rows = load_jsonl(Path(args.eval_data))
    train_rows = load_jsonl(Path(args.train_data)) if args.train_data else None
    panel_ids = (
        json.loads(Path(args.panel_ids).read_text())["panel_ids"]
        if args.panel_ids
        else [r["id"] for r in eval_rows[:20]]
    )

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    batches = encode_eval_batches(eval_rows, args.batch_size, dev)
    loss_metrics = compute_loss_metrics(eval_rows, batches, model, dev)

    ref_diversity = _distinct_and_rep([r["target"] for r in eval_rows])
    gen_modes = {}
    panel_dump = []
    if not args.skip_gen:
        greedy_gens = generate_barks(model, batches, dev, args.max_new_bytes, 0.0, 1.0, args.gen_seed)
        greedy_sum, greedy_chk = summarize_generations(eval_rows, greedy_gens, train_rows)

        sampled_gens = generate_barks(model, batches, dev, args.max_new_bytes, 0.7, 0.9, args.gen_seed)
        sampled_sum, sampled_chk = summarize_generations(eval_rows, sampled_gens, train_rows)
        gen_modes = {
            "greedy": greedy_sum,
            "sampled_t0.7_p0.9": sampled_sum,
        }

        id_to_idx = {r["id"]: idx for idx, r in enumerate(eval_rows)}
        for pid in panel_ids:
            idx = id_to_idx[pid]
            r = eval_rows[idx]
            panel_dump.append({
                "id": pid,
                "role": r["role"],
                "intent": r["intent"],
                "mode": r["mode"],
                "n_turns": r["n_turns"],
                "prompt": r["prompt"],
                "reference": r["target"],
                "required": r["turns"][-1]["required"],
                "greedy": {
                    "reply": greedy_gens[idx]["reply"],
                    "format_pass": greedy_chk[idx]["format_pass"],
                    "grounding_pass": greedy_chk[idx]["grounding_pass"],
                    "full_strict_pass": greedy_chk[idx]["full_strict_pass"],
                },
                "sampled": {
                    "reply": sampled_gens[idx]["reply"],
                    "format_pass": sampled_chk[idx]["format_pass"],
                    "grounding_pass": sampled_chk[idx]["grounding_pass"],
                    "full_strict_pass": sampled_chk[idx]["full_strict_pass"],
                },
            })

    payload = {
        "ckpt": args.ckpt,
        "step": ck.get("step"),
        "n_params": model.n_params(),
        "eval_data": args.eval_data,
        "gen_seed": args.gen_seed,
        "loss_metrics": loss_metrics,
        "reference_diversity": ref_diversity,
        "generation": gen_modes,
        "panel_samples": panel_dump,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n")

    print(
        f"eval_rpg_barks ({args.ckpt}): bark_bpb={loss_metrics['bark_weighted_bpb']:.4f} "
        f"(mean={loss_metrics['bark_mean_bpb']:.4f}+-{loss_metrics['bark_sem_bpb']:.4f}) | "
        f"fact_bpb={loss_metrics['fact_weighted_bpb']} | "
        f"gz={loss_metrics['ablations']['gate_zero']['delta_nats']:+.4f} "
        f"rs={loss_metrics['ablations']['resample']['delta_nats']:+.4f} "
        f"gshare={loss_metrics['gshare_pct']}%"
    )
    if gen_modes:
        for mname, mres in gen_modes.items():
            fmt = mres["format"]["format_pass"]["rate"]
            grd = mres["grounding"]["grounding_pass"]["rate"]
            st = mres["grounding"]["full_strict_pass"]["rate"]
            d2 = mres["diversity"]["distinct_2"]
            print(f"  [{mname}] format={fmt:.3f} ground={grd:.3f} strict={st:.3f} d2={d2:.3f}")
    print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
