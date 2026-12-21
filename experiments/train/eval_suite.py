#!/usr/bin/env python3
"""Unified evaluation & sampling CLI: ambient, rpg-barks, rpg-split, rpg-html, sample-panel."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
sys.path.insert(0, str(ROOT / "tools" / "sft"))
sys.path.insert(0, str(ROOT / "tools" / "collect"))

from common import LN2, amp_ctx, load_ckpt_model, load_jsonl, parse_ckpt_specs, wilson  # noqa: E402
from hnet_v5 import HNetV5ByteLM  # noqa: E402

UNIFORM_FLOOR = math.log(256)
SPLIT_SEED, TRAIN_SEED, EVAL_SEED = 778899, 1337, 4242

LIVE_SCENES = [
    {
        "id": "live_market_haggle", "biome": "market_haggling", "turns": 6, "speakers": ["Garrick", "Sera"],
        "prompt": "Scene: Crowded lantern-lit canvas stall beside the weigh-house, wet cobbles, dusk bell tolling.\nMood: shrewd, impatient\nTopic: Secondhand brass astrolabe with a hairline crack on the horizon ring; seller asking 24 silvers, buyer offering 16 plus a waxed wolfskin.\nCast:\n- Garrick (tinker, shrewd, hurried)\n- Sera (surveyor, blunt, thrifty)\nDialogue:\n",
    },
    {
        "id": "live_tavern_gossip", "biome": "tavern_gossip", "turns": 6, "speakers": ["Bram", "Mirek"],
        "prompt": "Scene: Low-beamed taproom near the dry-dock gate, peat smoke stinging the eyes, rain on shutters.\nMood: guarded, gossipy\nTopic: Customs barge anchored since midnight with shuttered lantern ports and armed toll-clerks on the jetty.\nCast:\n- Bram (caulker, observant, wary)\n- Mirek (carter, restless, blunt)\nDialogue:\n",
    },
    {
        "id": "live_guard_post", "biome": "guard_post", "turns": 6, "speakers": ["Sergeant Hale", "Otta"],
        "prompt": "Scene: North gatehouse archway under dripping arrow-slits, brazier crusted in grey ash, curfew horn faded.\nMood: weary, suspicious\nTopic: Two peat-carts queued outside the portcullis with forged salt-ward stamps on mismatched hides.\nCast:\n- Sergeant Hale (watch officer, blunt, cynical)\n- Otta (pikeman, nervous, dutiful)\nDialogue:\n",
    },
    {
        "id": "live_mage_immaterial", "biome": "mage_immaterial", "turns": 6, "speakers": ["Vesper", "Kael"],
        "prompt": "Scene: Chalk-scored cellar vault under the bell-foundry, copper condensers sweating, frost on the cistern rim.\nMood: dry, focused\nTopic: Whether a humming cold-silver ward-pin is bleeding resonance from a buried conduit or simply mis-grounded.\nCast:\n- Vesper (ward-wright, methodical, skeptical)\n- Kael (apprentice, eager, superstitious)\nDialogue:\n",
    },
]

LIVE_BARKS = [
    {"id": "bark_market", "biome": "market_haggling", "speaker": "Yorik",
     "prompt": "Scene: Rain-slicked spice stall by the canal steps, awnings sagging with puddle weight.\nMood: annoyed, blunt\nTopic: Short ambient bark scolding browsers for handling dry saffron bags with wet gloves.\nCast:\n- Yorik (merchant, testy, stingy)\nDialogue:\n"},
    {"id": "bark_blacksmith", "biome": "blacksmith", "speaker": "Dora",
     "prompt": "Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.\nMood: tired, grumpy\nTopic: Short overheard grumble while straightening a bent wagon-tire in bad light.\nCast:\n- Dora (farrier, blunt, weary)\nDialogue:\n"},
    {"id": "bark_guard", "biome": "guard_post", "speaker": "Rulf",
     "prompt": "Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.\nMood: cold, suspicious\nTopic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.\nCast:\n- Rulf (toll-guard, dry, watchful)\nDialogue:\n"},
    {"id": "bark_bandits", "biome": "road_bandits", "speaker": "Tarn",
     "prompt": "Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.\nMood: tense, irritable\nTopic: Short ambient bark complaining about damp bowstrings and late scouts.\nCast:\n- Tarn (highwayman, impatient, sharp)\nDialogue:\n"},
]

ACCENT_REGEXES = {
    "fisher": re.compile(r"(?:\w+in'(?!\w)|\bnowt\b|'tis|\bdivil\b|\baye\b)", re.I),
    "beggar": re.compile(r"(?:ain't|'cos|\byer\b|\bmate\b|\w+in'(?!\w)|nothin')", re.I),
    "child": re.compile(r"\b[a-z]{1,2}-[a-z]{1,2}-", re.I),
    "priest": re.compile(r"\b(?:thou|thee|thy|thine|wouldst|dost|hast|anon|'tis)\b", re.I),
    "scholar": re.compile(r"\b(?:thou|thee|thy|thine|betwixt|anon|whence|wherefore)\b", re.I),
    "sailor": re.compile(r"\b(?:tide|berth|anchor|sail|quay|harbour|harbor|stern|bow|galley|hull|port|deck|moor|flood|ebb|rope|rigging|cargo)\b", re.I),
}


# ---- Shared Sampling, DRY Penalty & Diversity Stats --------------------------

def _apply_dry_penalty(lg: torch.Tensor, hist: bytearray, dry_mult: float, dry_base: float, dry_min_len: int, dry_window: int) -> torch.Tensor:
    if dry_mult <= 0.0 or len(hist) < dry_min_len:
        return lg
    w, m = bytes(hist[-dry_window:]), dry_min_len - 1
    if m <= 0 or len(w) <= m:
        return lg
    tail, max_l, pos, limit = w[-m:], {}, 0, len(w) - 1
    while True:
        idx = w.find(tail, pos)
        if idx < 0 or idx + m >= len(w):
            break
        b, ext, tail_start = w[idx + m], 0, len(w) - m
        while ext < 48 and (idx - ext - 1) >= 0 and (tail_start - ext - 1) >= 0 and w[idx - ext - 1] == w[tail_start - ext - 1]:
            ext += 1
        cand_l = m + 1 + ext
        if cand_l > max_l.get(b, 0):
            max_l[b] = cand_l
        pos = idx + 1
        if pos >= limit:
            break
    if not max_l:
        return lg
    out_lg = lg.clone()
    for b, ml in max_l.items():
        out_lg[b] = out_lg[b] - min(20.0, dry_mult * (dry_base ** (ml - dry_min_len)))
    return out_lg


def _sample_next_byte(logits: torch.Tensor, hist: bytearray, rng: torch.Generator | None,
                      temperature: float, min_p: float, top_p: float,
                      dry_mult: float, dry_base: float, dry_min_len: int, dry_window: int) -> int:
    lg = _apply_dry_penalty(logits.float(), hist, dry_mult, dry_base, dry_min_len, dry_window)
    if temperature <= 0.0:
        return int(lg.argmax().item())
    pr = torch.softmax(lg / max(temperature, 1e-6), dim=-1)
    if min_p > 0.0:
        keep = pr >= (min_p * pr.max())
        keep[int(pr.argmax().item())] = True
        pr = pr * keep
        pr = pr / pr.sum(dim=-1, keepdim=True)
    if 0.0 < top_p < 1.0:
        sp, si = torch.sort(pr, descending=True, dim=-1)
        keep = (torch.cumsum(sp, dim=-1) - sp) < top_p
        keep[0] = True
        pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
        pr = pr / pr.sum(dim=-1, keepdim=True)
    return int(torch.multinomial(pr, 1, generator=rng).item())


@torch.no_grad()
def sample_full_forward(
    model: HNetV5ByteLM, prompt_bytes: bytes, n_bytes: int, temperature: float = 0.8,
    top_p: float = 0.92, seed: int = 1337, device: str | torch.device = "cuda",
    min_p: float = 0.0, dry_mult: float = 0.0, dry_base: float = 1.75,
    dry_min_len: int = 14, dry_window: int = 384,
) -> bytes:
    was_training = model.training
    model.eval()
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    amp, max_ctx = amp_ctx(dev), int(getattr(model.cfg, "block_size", 1024))
    ids = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed) if temperature > 0.0 else None
    hist, out = bytearray(prompt_bytes), bytearray()
    try:
        for _ in range(n_bytes):
            with amp:
                logits, _ = model(ids[:, -max_ctx:])
            nxt = _sample_next_byte(
                logits[0, -1, :], hist, g, temperature, min_p, top_p, dry_mult, dry_base, dry_min_len, dry_window
            )
            out.append(nxt)
            hist.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    finally:
        model.train(was_training)
    return bytes(out)


@torch.no_grad()
def generate_until_eos(
    decoder, prompt_bytes: bytes, max_new_bytes: int, temperature: float = 0.0,
    min_p: float = 0.06, top_p: float = 1.0, dry_mult: float = 0.8, dry_base: float = 1.75,
    dry_min_len: int = 10, dry_window: int = 384, seed: int = 1337, stop_seq: bytes = b"\n\n",
) -> tuple[str, bool, int, float]:
    budget = max(1, min(max_new_bytes, decoder.max_bytes - len(prompt_bytes) - 2))
    prompt_ids = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=decoder.dev)
    t0 = time.perf_counter()
    logits = decoder.prefill(prompt_ids)
    rng = torch.Generator(device=decoder.dev).manual_seed(seed) if temperature > 0.0 else None
    hist, out, hit_eos = bytearray(prompt_bytes), bytearray(), False
    for _ in range(budget):
        nxt = _sample_next_byte(
            logits, hist, rng, temperature, min_p, top_p,
            dry_mult if temperature > 0.0 else 0.0, dry_base, dry_min_len, dry_window,
        )
        out.append(nxt)
        hist.append(nxt)
        if out.endswith(stop_seq):
            hit_eos = True
            break
        logits = decoder.decode_step(nxt)
    dt = time.perf_counter() - t0
    raw_bytes = bytes(out[:-len(stop_seq)] if hit_eos else out)
    return raw_bytes.decode("ascii", errors="replace"), hit_eos, len(out), dt


def _diversity_stats(texts: list[str], extended: bool = False) -> dict:
    unigrams, bigrams, trigrams, word_lens, byte_lens = [], [], [], [], []
    rep3_hits = rep4_hits = 0
    for t in texts:
        ws = [w.lower().strip(".,!?;:\"'") for w in t.split() if w.strip(".,!?;:\"'")]
        word_lens.append(len(t.split()))
        byte_lens.append(len(t.encode("utf-8", "replace")))
        unigrams.extend(ws)
        bigrams.extend(tuple(ws[i : i + 2]) for i in range(max(0, len(ws) - 1)))
        tg = [tuple(ws[i : i + 3]) for i in range(max(0, len(ws) - 2))]
        fg = [tuple(ws[i : i + 4]) for i in range(max(0, len(ws) - 3))]
        trigrams.extend(tg)
        if len(tg) > len(set(tg)):
            rep3_hits += 1
        if len(fg) > len(set(fg)):
            rep4_hits += 1
    n = max(len(texts), 1)
    out = {
        "distinct_1": round(len(set(unigrams)) / max(len(unigrams), 1), 4),
        "distinct_2": round(len(set(bigrams)) / max(len(bigrams), 1), 4),
        "rep_3_rate": round(rep3_hits / n, 4),
    }
    if extended:
        out.update({
            "distinct_3": round(len(set(trigrams)) / max(len(trigrams), 1), 4),
            "rep_4_rate": round(rep4_hits / n, 4),
            "unique_bark_frac": round(len(set(texts)) / n, 4),
            "mean_words": round(float(np.mean(word_lens)), 2),
            "p95_words": int(np.percentile(word_lens, 95)),
            "mean_bytes": round(float(np.mean(byte_lens)), 2),
        })
    return out


# ---- Ambient Eval ------------------------------------------------------------

def eval_generation_set(decoder, rows: list[dict], tag: str, temperature: float, min_p: float,
                        dry_mult: float, dry_min_len: int, seed_base: int) -> tuple[dict, list[dict]]:
    from gen_prosium_ambient import extract_cast_from_prompt, find_soft_warnings, validate_dialogue
    mode_counts, mode_pass, failures, soft_warns = Counter(), Counter(), Counter(), Counter()
    eos_hits = total_bytes = 0
    total_dt, line_counts, texts_for_div, entries = 0.0, [], [], []
    for i, r in enumerate(rows):
        max_new = 900 if r["mode"] == "ambient_scene" else 240
        comp, hit_eos, n_gen_b, dt = generate_until_eos(
            decoder, r["prompt"].encode("ascii"), max_new_bytes=max_new,
            temperature=temperature, min_p=min_p, dry_mult=dry_mult, dry_min_len=dry_min_len, seed=seed_base + i,
        )
        total_bytes += n_gen_b
        total_dt += dt
        eos_hits += int(hit_eos)
        card = {"biome": r["biome"], "mode": r["mode"], "mood": r["mood"], "cast": extract_cast_from_prompt(r["prompt"]), "prompt": r["prompt"]}
        ok, reason, clean_comp = validate_dialogue(card, comp)
        sw = find_soft_warnings(clean_comp if ok else comp)
        for w in sw:
            soft_warns[w] += 1
        mode_counts[r["mode"]] += 1
        if ok:
            mode_pass[r["mode"]] += 1
        else:
            failures[reason] += 1
        if r["mode"] == "ambient_scene":
            line_counts.append(len([ln for ln in comp.splitlines() if ln.strip()]))
        texts_for_div.append(comp)
        entries.append({
            "id": r["id"], "biome": r["biome"], "mode": r["mode"], "mood": r["mood"],
            "prompt": r["prompt"], "reference": r["completion"], "generated": comp,
            "ok": ok, "reason": reason, "hit_eos": hit_eos, "soft_warnings": sw, "n_bytes": n_gen_b,
        })
    n, total_pass = len(rows), sum(mode_pass.values())
    by_mode = {m: {"pass": mode_pass[m], "total": mode_counts[m], "rate": round(mode_pass[m] / max(mode_counts[m], 1), 4)} for m in sorted(mode_counts)}
    summary = {
        "tag": tag, "n": n, "temperature": temperature, "strict_pass": total_pass,
        "strict_rate": round(total_pass / max(n, 1), 4), "by_mode": by_mode,
        "eos_rate": round(eos_hits / max(n, 1), 4),
        "avg_scene_lines": round(float(np.mean(line_counts)), 2) if line_counts else 0.0,
        "failures": dict(failures), "soft_warnings": dict(soft_warns),
        "diversity": _diversity_stats(texts_for_div),
        "bytes_per_sec": round(total_bytes / max(total_dt, 1e-6), 1), "elapsed_s": round(total_dt, 2),
    }
    return summary, entries


def run_live_demos(decoder, temperature: float, min_p: float, dry_mult: float, dry_min_len: int, seed: int):
    from gen_prosium_ambient import validate_dialogue
    scenes_out, barks_out = [], []
    for si, sc in enumerate(LIVE_SCENES):
        hist: list[str] = []
        for ti in range(sc["turns"]):
            spk = sc["speakers"][ti % len(sc["speakers"])]
            tp = sc["prompt"] + ("\n".join(hist) + "\n" if hist else "") + f"{spk}:"
            gt, _, _, _ = generate_until_eos(dec := decoder, tp.encode("ascii"), 220, temperature, min_p, dry_mult=dry_mult, dry_min_len=dry_min_len, seed=seed + si * 100 + ti, stop_seq=b"\n")
            fl = gt.splitlines()[0].rstrip() if gt.splitlines() else gt
            hist.append(f"{spk}: {fl.lstrip()}")
        comp_nt = "\n".join(hist)
        card = {"biome": sc["biome"], "mode": "ambient_scene", "mood": "live", "cast": sc["speakers"], "prompt": sc["prompt"]}
        ok_nt, r_nt, _ = validate_dialogue(card, comp_nt)
        comp_full, hit_eos_full, _, _ = generate_until_eos(dec, sc["prompt"].encode("ascii"), 850, temperature, min_p, dry_mult=dry_mult, dry_min_len=dry_min_len, seed=seed + 900 + si)
        ok_full, r_full, _ = validate_dialogue(card, comp_full)
        scenes_out.append({
            "id": sc["id"], "biome": sc["biome"], "prompt": sc["prompt"],
            "rollout_dialogue": comp_nt, "rollout_ok": ok_nt, "rollout_reason": r_nt,
            "oneshot_dialogue": comp_full, "oneshot_ok": ok_full, "oneshot_reason": r_full, "oneshot_hit_eos": hit_eos_full,
        })
    for bi, bk in enumerate(LIVE_BARKS):
        comp, hit_eos, _, _ = generate_until_eos(decoder, bk["prompt"].encode("ascii"), 220, temperature, min_p, dry_mult=dry_mult, dry_min_len=dry_min_len, seed=seed + 2000 + bi)
        ok, reason, _ = validate_dialogue({"biome": bk["biome"], "mode": "single_bark", "mood": "live", "cast": [bk["speaker"]], "prompt": bk["prompt"]}, comp)
        barks_out.append({"id": bk["id"], "biome": bk["biome"], "prompt": bk["prompt"], "generated": comp, "ok": ok, "reason": reason, "hit_eos": hit_eos})
    return scenes_out, barks_out


def cmd_eval_ambient(args) -> int:
    from incremental import StaticV16Decoder
    from posttrain import build_eval_batches, eval_ambient_nll
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _, ck = load_ckpt_model(args.ckpt, dev, no_flex=True)
    eval_rows = load_jsonl(Path(args.eval_data))
    gold_rows = load_jsonl(Path(args.gold_eval_data)) if args.gold_eval_data else []
    nll_gen = eval_ambient_nll(model, build_eval_batches(eval_rows, 16, args.max_bytes, dev), dev.type)
    nll_gold = eval_ambient_nll(model, build_eval_batches(gold_rows, 16, args.max_bytes, dev), dev.type) if gold_rows else None
    decoder = StaticV16Decoder(model, mode=args.decoder_mode, max_bytes=args.max_bytes, device=dev)
    gen_gold_greedy, _ = eval_generation_set(decoder, gold_rows, "gold_greedy", 0.0, 0.0, 0.0, args.dry_min_len, args.seed) if gold_rows else ({}, [])
    gen_gold_sampled, gold_entries = eval_generation_set(decoder, gold_rows, "gold_sampled", args.temp, args.min_p, args.dry_mult, args.dry_min_len, args.seed + 1000) if gold_rows else ({}, [])
    gen_eval_sampled, _ = eval_generation_set(decoder, eval_rows, "eval_gen_sampled", args.temp, args.min_p, args.dry_mult, args.dry_min_len, args.seed + 5000)
    live_scenes, live_barks = run_live_demos(decoder, args.temp, args.min_p, args.dry_mult, args.dry_min_len, args.seed + 9000)
    payload = {
        "ckpt": args.ckpt, "step": ck.get("step"), "decoder_mode": args.decoder_mode, "decoder_setup_s": round(decoder.setup_s, 3),
        "nll_gen": nll_gen, "nll_gold": nll_gold, "gen_gold_greedy": gen_gold_greedy,
        "gen_gold_sampled": gen_gold_sampled, "gen_eval_sampled": gen_eval_sampled,
        "live_scenes": live_scenes, "live_barks": live_barks,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# Ambient NPC SFT Samples (`{args.ckpt}`)", "",
        f"- **eval_gen NLL:** `{nll_gen['weighted_bpb']:.4f}` bpb",
        f"- **eval_gold NLL:** `{nll_gold['weighted_bpb']:.4f}` bpb" if nll_gold else "",
        f"- **Gold sampled:** `{gen_gold_sampled.get('strict_pass',0)}/{gen_gold_sampled.get('n',0)}` (`{gen_gold_sampled.get('strict_rate',0)*100:.1f}%`)",
        "", "## Live 6-Turn Rollouts & One-Shot Scenes", "",
    ]
    for sc in live_scenes:
        lines.extend([f"### {sc['id']} (`{sc['biome']}`)", "```text", sc["prompt"].rstrip(), "```", f"**Rollout (`ok={sc['rollout_ok']}`):**", "```text", sc["rollout_dialogue"], "```", f"**One-shot (`ok={sc['oneshot_ok']}`):**", "```text", sc["oneshot_dialogue"], "```", ""])
    lines.extend(["## Custom Single Barks", ""])
    for bk in live_barks:
        lines.extend([f"### {bk['id']} (`{bk['biome']}`, `ok={bk['ok']}`)", "```text", bk["prompt"].rstrip(), bk["generated"], "```", ""])
    shown = 0
    for e in gold_entries:
        if e["mode"] in ("ambient_scene", "single_bark") and e["biome"] in ("market_haggling", "tavern_gossip", "blacksmith", "mage_immaterial", "guard_post"):
            lines.extend([f"### {e['id']} ({e['biome']}/{e['mode']}, `ok={e['ok']}`)", "```text", e["prompt"].rstrip(), e["generated"], "```", ""])
            shown += 1
            if shown >= 12:
                break
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md}", flush=True)
    return 0


# ---- RPG Bark Eval -----------------------------------------------------------

def encode_rpg_eval_batches(rows: list[dict], batch_size: int, device: str) -> list[dict]:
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
        target_lens, fact_lens = [], []
        for j, (r, pb, tb, fb) in enumerate(zip(sub, prompts_b, targets_b, fulls_b)):
            P, R = len(pb), len(tb)
            xs[j, : len(fb)] = torch.tensor(list(fb), dtype=torch.long)
            bark_mask[j, P - 1 : P + R - 1] = True
            target_lens.append(R)
            t_str, t_low, fcnt = r["target"], r["target"].lower(), 0
            for _slot, val in r["turns"][-1].get("required", []):
                pos = t_str.find(val) if val.startswith("{{") else t_low.find(val.lower())
                if pos >= 0:
                    for off in range(pos, pos + len(val)):
                        if not fact_mask[j, P - 1 + off]:
                            fact_mask[j, P - 1 + off] = True
                            fcnt += 1
            fact_lens.append(fcnt)
        if i0 == 0:
            assert bytes(xs[0, 1:][bark_mask[0]].tolist()) == targets_b[0]
        batches.append({"rows": sub, "xs": xs.to(device), "bark_mask": bark_mask.to(device), "fact_mask": fact_mask.to(device), "prompts_b": prompts_b, "target_lens": target_lens, "fact_lens": fact_lens})
    return batches


@torch.no_grad()
def eval_rpg_nll_pass(model: HNetV5ByteLM, batches: list[dict], device: str) -> tuple[np.ndarray, np.ndarray]:
    amp = amp_ctx(device)
    bark_nats, fact_nats = [], []
    for b in batches:
        xs = b["xs"]
        with amp:
            logits, _ = model(xs)
        ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, 256), xs[:, 1:].reshape(-1), reduction="none").view(xs.shape[0], xs.shape[1] - 1)
        bm, fm = b["bark_mask"], b["fact_mask"]
        bark_nats.extend(((ce * bm).sum(dim=1) / bm.sum(dim=1).clamp(min=1)).cpu().tolist())
        fsum, fcnt = (ce * fm).sum(dim=1), fm.sum(dim=1)
        fact_nats.extend([float((fsum[j] / fcnt[j]).item()) if fcnt[j] > 0 else float("nan") for j in range(xs.shape[0])])
    return np.asarray(bark_nats, dtype=np.float64), np.asarray(fact_nats, dtype=np.float64)


def compute_rpg_loss_metrics(rows: list[dict], batches: list[dict], model: HNetV5ByteLM, device: str) -> dict:
    import gen_rpg_sft as gen
    base_b, base_f = eval_rpg_nll_pass(model, batches, device)
    t_lens = np.asarray([len(r["target"].encode("ascii")) + 1 for r in rows], dtype=np.float64)
    w_nats, m_nats, sem_nats = float(np.sum(base_b * t_lens) / np.sum(t_lens)), float(base_b.mean()), float(np.std(base_b, ddof=1) / math.sqrt(len(base_b)))
    f_valid = base_f[~np.isnan(base_f)]
    f_lens = np.asarray([c for b in batches for c in b["fact_lens"] if c > 0], dtype=np.float64)
    fw_nats = float(np.sum(f_valid * f_lens) / np.sum(f_lens)) if len(f_valid) else float("nan")
    fm_nats = float(f_valid.mean()) if len(f_valid) else float("nan")
    fsem_nats = float(np.std(f_valid, ddof=1) / math.sqrt(len(f_valid))) if len(f_valid) > 1 else 0.0

    def _grp(pred):
        idx = [i for i, r in enumerate(rows) if pred(r)]
        if not idx:
            return {"n": 0}
        vals = base_b[idx]
        s = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return {"n": len(idx), "nats": round(float(vals.mean()), 5), "bpb": round(float(vals.mean()) / LN2, 5), "sem_bpb": round(s / LN2, 5)}

    breakdowns = {
        "by_mode": {m: _grp(lambda r, mm=m: r["mode"] == mm) for m in ("slot", "paraphrase")},
        "fact_bearing": _grp(lambda r: r["intent"] in gen.FACT_INTENTS),
        "factless": _grp(lambda r: r["intent"] not in gen.FACT_INTENTS),
        "single_turn": _grp(lambda r: r["n_turns"] == 1),
        "multi_turn": _grp(lambda r: r["n_turns"] > 1),
        "by_intent": {it: _grp(lambda r, ii=it: r["intent"] == ii) for it in gen.INTENTS},
    }
    inner = model.inner
    saved_g = inner.gate.detach().clone()
    with torch.no_grad():
        inner.gate.zero_()
    try:
        gz_b, _ = eval_rpg_nll_pass(model, batches, device)
    finally:
        with torch.no_grad():
            inner.gate.copy_(saved_g)
    h = inner.register_forward_hook(lambda _m, _i, o: o.roll(shifts=1, dims=0) if o.shape[0] > 1 else o)
    try:
        rs_b, _ = eval_rpg_nll_pass(model, batches, device)
    finally:
        h.remove()

    def _astat(vec):
        d = base_b - vec
        lm = float(vec.mean())
        return {"ablated_nats": round(lm, 5), "ablated_bpb": round(lm / LN2, 5), "past_uniform_floor": bool(lm > UNIFORM_FLOOR),
                "delta_nats": round(float(d.mean()), 5), "delta_sem_nats": round(float(np.std(d, ddof=1)) / math.sqrt(len(d)), 5), "delta_bpb": round(float(d.mean()) / LN2, 5)}

    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    b0 = batches[0]
    with amp_ctx(device):
        lg0, _ = model(b0["xs"])
    F.cross_entropy(lg0[:, :-1].float().reshape(-1, 256), b0["xs"][:, 1:].reshape(-1), reduction="none").view(b0["xs"].shape[0], b0["xs"].shape[1] - 1)[b0["bark_mask"]].mean().backward()
    gi = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.inner.parameters() if p.grad is not None) ** 0.5
    go = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.stage0.parameters() if p.grad is not None) ** 0.5
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    pass_curve, r_max = None, int(inner.gate.shape[0])
    if r_max > 1:
        curve = []
        try:
            for r in range(1, r_max + 1):
                inner._passes_override = r
                curve.append(eval_rpg_nll_pass(model, batches, device)[0])
        finally:
            inner._passes_override = None
        pass_curve = []
        for idx, arr in enumerate(curve):
            pc = {"pass": idx + 1, "nats": round(float(arr.mean()), 5), "bpb": round(float(arr.mean()) / LN2, 5)}
            if idx > 0:
                adj, cum = arr - curve[idx - 1], arr - curve[0]
                pc.update(adj_delta_nats=round(float(adj.mean()), 5), adj_delta_sem=round(float(np.std(adj, ddof=1) / math.sqrt(len(adj))), 5),
                          cum_delta_nats=round(float(cum.mean()), 5), cum_delta_sem=round(float(np.std(cum, ddof=1) / math.sqrt(len(cum))), 5))
            pass_curve.append(pc)
    return {
        "n_rows": len(rows), "bark_weighted_nats": round(w_nats, 5), "bark_weighted_bpb": round(w_nats / LN2, 5),
        "bark_mean_nats": round(m_nats, 5), "bark_mean_bpb": round(m_nats / LN2, 5), "bark_sem_nats": round(sem_nats, 5), "bark_sem_bpb": round(sem_nats / LN2, 5),
        "fact_n_rows": int(len(f_valid)),
        "fact_weighted_nats": round(fw_nats, 5) if not math.isnan(fw_nats) else None,
        "fact_weighted_bpb": round(fw_nats / LN2, 5) if not math.isnan(fw_nats) else None,
        "fact_mean_bpb": round(fm_nats / LN2, 5) if not math.isnan(fm_nats) else None,
        "fact_sem_bpb": round(fsem_nats / LN2, 5) if len(f_valid) > 1 else None,
        "gshare_pct": round(gi / max(gi + go, 1e-12) * 100.0, 2),
        "breakdowns": breakdowns, "ablations": {"n": len(rows), "uniform_floor": UNIFORM_FLOOR, "gate_zero": _astat(gz_b), "resample": _astat(rs_b)},
        "pass_curve": pass_curve,
    }


@torch.no_grad()
def generate_barks(model: HNetV5ByteLM, batches: list[dict], device: str, max_new_bytes: int, temperature: float, top_p: float, gen_seed: int) -> list[dict]:
    amp, outputs = amp_ctx(device), []
    for b_idx, b in enumerate(batches):
        prompts_b = b["prompts_b"]
        B = len(prompts_b)
        cur = torch.full((B, max(len(p) for p in prompts_b) + max_new_bytes), 10, dtype=torch.long, device=device)
        pos = torch.tensor([len(p) for p in prompts_b], dtype=torch.long, device=device)
        for j, pb in enumerate(prompts_b):
            cur[j, : len(pb)] = torch.tensor(list(pb), dtype=torch.long, device=device)
        gen_bytes, done, clean_eos = [[] for _ in range(B)], [False] * B, [False] * B
        rng_g = torch.Generator(device=device).manual_seed(gen_seed + b_idx)
        for _ in range(max_new_bytes):
            with amp:
                lg, _ = model(cur[:, : int(pos.max().item())])
            nlg = lg[torch.arange(B, device=device), pos - 1].float()
            if temperature <= 0.0:
                ntok = nlg.argmax(dim=-1)
            else:
                pr = torch.softmax(nlg / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(pr, descending=True, dim=-1)
                    keep = (torch.cumsum(sp, dim=-1) - sp) < top_p
                    keep[..., 0] = True
                    pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
                    pr = pr / pr.sum(dim=-1, keepdim=True)
                ntok = torch.multinomial(pr, 1, generator=rng_g).squeeze(-1)
            for j in range(B):
                if done[j]:
                    continue
                tk = int(ntok[j].item())
                if tk == 10:
                    done[j] = clean_eos[j] = True
                else:
                    gen_bytes[j].append(tk)
                    cur[j, int(pos[j].item())] = tk
                    pos[j] += 1
            if all(done):
                break
        outputs.extend({"reply": bytes(gen_bytes[j]).decode("utf-8", "replace"), "clean_eos": clean_eos[j]} for j in range(B))
    return outputs


def check_single_bark(row: dict, reply: str, clean_eos: bool) -> dict:
    import gen_rpg_sft as gen
    intent, mode, role = row["intent"], row["mode"], row["role"]
    req = row["turns"][-1].get("required", [])
    shots = [ln[len("### said: "):].strip('"') for ln in row["prompt"].splitlines() if ln.startswith("### said: ")]
    allow_names = set(gen.ROLE_NAMES.get(role, "").split())
    no_header_leak, ascii_only, no_digits = ("###" not in reply), reply.isascii(), not bool(re.search(r"\d", reply))
    no_unfilled = not bool(gen.SLOT_RE.search(gen.strip_tokens(reply)))
    sents = gen.sentences(reply) if reply.strip() else []
    words = reply.split()
    n_sents_ok, n_words_ok = (1 <= len(sents) <= 3), (1 <= len(words) <= 40)
    lead_cap = bool(reply) and (reply.startswith("{{") or next((c for c in reply if c.isalpha()), "").isupper())
    term_punct = bool(reply) and reply[-1] in ".!?"
    sent_caps = bool(sents) and all(s[0].isupper() or s.startswith("{{") for s in sents)
    format_pass = bool(clean_eos and no_header_leak and ascii_only and no_digits and no_unfilled and n_sents_ok and n_words_ok and lead_cap and term_punct and sent_caps)
    low_reply, fact_bearing = reply.lower(), len(req) > 0
    if fact_bearing:
        req_ok = all((reply.count(v) >= 1 if v.startswith("{{") else v.lower() in low_reply) for _, v in req)
        if not set(gen.TOKEN_RE.findall(reply)).issubset({v for _, v in req if v.startswith("{{")}):
            req_ok = False
    else:
        req_ok = True
    no_confab = True
    if intent not in gen.FACT_INTENTS:
        bad_pool = [p.lower() for p, _ in gen.PLACES + gen.RUMORS + gen.ITEMS]
        if any(bp in low_reply for bp in bad_pool) or any(w not in allow_names and w.lower() not in gen.ALLOWED_CAPS for w in gen.proper_nouns(reply)):
            no_confab = False
    r_words = [w.lower().strip(".,!?\"'") for w in words]
    no_echo = not any(gen.ngrams(r_words, 6) & gen.ngrams([w.lower().strip(".,!?\"'") for w in ex.split()], 6) for ex in shots)
    grounding_pass = (req_ok if fact_bearing else no_confab) and no_echo
    return {
        "clean_eos": clean_eos, "no_header_leak": no_header_leak, "ascii_no_digits": ascii_only and no_digits,
        "valid_sentences": n_sents_ok and n_words_ok and lead_cap and term_punct and sent_caps,
        "format_pass": format_pass, "fact_bearing": fact_bearing,
        "fact_required_pass": req_ok if fact_bearing else None,
        "no_confabulation": no_confab if intent not in gen.FACT_INTENTS else None,
        "no_example_echo": no_echo, "grounding_pass": grounding_pass,
        "full_strict_pass": format_pass and grounding_pass,
        "accent_hit": bool(ACCENT_REGEXES[role].search(reply)) if role in ACCENT_REGEXES else None,
        "mode": mode, "intent": intent, "n_req": len(req), "n_words": len(words), "n_bytes": len(reply.encode("utf-8", "replace")),
    }


def summarize_generations(rows: list[dict], gens: list[dict], train_rows: list[dict] | None) -> tuple[dict, list[dict]]:
    import gen_rpg_sft as gen
    checks = [check_single_bark(r, g["reply"], g["clean_eos"]) for r, g in zip(rows, gens)]
    n = len(checks)
    def _rate(mask):
        c, tot = sum(1 for v in mask if v), len(mask)
        _, lo, hi = wilson(c, tot)
        return {"rate": round(c / max(tot, 1), 4), "correct": c, "n": tot, "ci95": [round(lo, 4), round(hi, 4)] if tot else [float("nan"), float("nan")]}
    fb_idx = [i for i, c in enumerate(checks) if c["fact_bearing"]]
    fl_idx = [i for i, c in enumerate(checks) if c["intent"] not in gen.FACT_INTENTS]
    slot_idx = [i for i in fb_idx if checks[i]["mode"] == "slot"]
    para_idx = [i for i in fb_idx if checks[i]["mode"] == "paraphrase"]
    rumor_idx = [i for i, c in enumerate(checks) if c["intent"] in ("rumor", "gossip") and c["n_req"] >= 2]
    acc_by_role = {
        role: {"n": len(ri := [i for i, r in enumerate(rows) if r["role"] == role]),
               "gen_rate": round(sum(1 for i in ri if checks[i]["accent_hit"]) / max(len(ri), 1), 4),
               "ref_rate": round(sum(1 for i in ri if ACCENT_REGEXES[role].search(rows[i]["target"])) / max(len(ri), 1), 4)}
        for role in sorted(ACCENT_REGEXES)
    }
    acc_idx = [i for i, c in enumerate(checks) if c["accent_hit"] is not None]
    gen_texts = [g["reply"] for g in gens]
    memorization = None
    if train_rows is not None:
        tr_reps = {t["reply"] for tr in train_rows for t in tr["turns"]}
        tr_51 = {rep[k : k + 51] for rep in tr_reps if len(rep) > 50 for k in range(len(rep) - 50)}
        memorization = {
            "exact_train_match_fact_bearing": round(sum(1 for i in fb_idx if gens[i]["reply"] in tr_reps) / max(len(fb_idx), 1), 4),
            "exact_train_match_factless": round(sum(1 for i in fl_idx if gens[i]["reply"] in tr_reps) / max(len(fl_idx), 1), 4),
            "substr_gt50_train_rate": round(sum(1 for t in gen_texts if len(t) > 50 and any(t[k : k + 51] in tr_51 for k in range(len(t) - 50))) / max(n, 1), 4),
        }
    return {
        "n": n,
        "format": {k: _rate([c[k] for c in checks]) for k in ("clean_eos", "no_header_leak", "ascii_no_digits", "valid_sentences", "format_pass")},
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
            "overall_gen_rate": round(sum(1 for i in acc_idx if checks[i]["accent_hit"]) / max(len(acc_idx), 1), 4),
            "overall_ref_rate": round(sum(1 for i in acc_idx if ACCENT_REGEXES[rows[i]["role"]].search(rows[i]["target"])) / max(len(acc_idx), 1), 4),
            "by_role": acc_by_role,
        },
        "diversity": _diversity_stats(gen_texts, extended=True),
        "memorization": memorization,
    }, checks


def cmd_eval_rpg_barks(args) -> int:
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be >= 2")
    dev = args.device if torch.cuda.is_available() else "cpu"
    eval_rows = load_jsonl(Path(args.eval_data))
    train_rows = load_jsonl(Path(args.train_data)) if args.train_data else None
    panel_ids = json.loads(Path(args.panel_ids).read_text())["panel_ids"] if args.panel_ids else [r["id"] for r in eval_rows[:20]]
    model, _, ck = load_ckpt_model(args.ckpt, dev)
    batches = encode_rpg_eval_batches(eval_rows, args.batch_size, dev)
    loss_metrics = compute_rpg_loss_metrics(eval_rows, batches, model, dev)
    gen_modes, panel_dump = {}, []
    if not args.skip_gen:
        g_gens = generate_barks(model, batches, dev, args.max_new_bytes, 0.0, 1.0, args.gen_seed)
        g_sum, g_chk = summarize_generations(eval_rows, g_gens, train_rows)
        s_gens = generate_barks(model, batches, dev, args.max_new_bytes, 0.7, 0.9, args.gen_seed)
        s_sum, s_chk = summarize_generations(eval_rows, s_gens, train_rows)
        gen_modes = {"greedy": g_sum, "sampled_t0.7_p0.9": s_sum}
        id_to_idx = {r["id"]: idx for idx, r in enumerate(eval_rows)}
        for pid in panel_ids:
            idx = id_to_idx[pid]
            r = eval_rows[idx]
            panel_dump.append({
                "id": pid, "role": r["role"], "intent": r["intent"], "mode": r["mode"], "n_turns": r["n_turns"],
                "prompt": r["prompt"], "reference": r["target"], "required": r["turns"][-1]["required"],
                "greedy": {"reply": g_gens[idx]["reply"], **{k: g_chk[idx][k] for k in ("format_pass", "grounding_pass", "full_strict_pass")}},
                "sampled": {"reply": s_gens[idx]["reply"], **{k: s_chk[idx][k] for k in ("format_pass", "grounding_pass", "full_strict_pass")}},
            })
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "ckpt": args.ckpt, "step": ck.get("step"), "n_params": model.n_params(), "eval_data": args.eval_data,
        "gen_seed": args.gen_seed, "loss_metrics": loss_metrics,
        "reference_diversity": _diversity_stats([r["target"] for r in eval_rows], extended=True),
        "generation": gen_modes, "panel_samples": panel_dump,
    }, indent=2) + "\n")
    print(f"eval_rpg_barks ({args.ckpt}): bark_bpb={loss_metrics['bark_weighted_bpb']:.4f} gz={loss_metrics['ablations']['gate_zero']['delta_nats']:+.4f} gshare={loss_metrics['gshare_pct']}%")
    return 0


# ---- RPG Split Builder -------------------------------------------------------

def cmd_rpg_split(args) -> int:
    import gen_rpg_sft as gen
    from normalise import normalise
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    banks = gen.load_banks(gen.BANKS_DIR)
    probs = [err for _, b in sorted(banks.items()) for err in gen.check_bank(b)]
    assert not probs, f"bank problems: {probs[:5]}"
    rng_sp = random.Random(SPLIT_SEED)
    def _part(items, n_ev):
        pool = list(items)
        rng_sp.shuffle(pool)
        return pool[:-n_ev], pool[-n_ev:]
    parts = {k: _part(getattr(gen, k), n_ev) for k, n_ev in [
        ("PLACES", 5), ("RUMORS", 3), ("ITEMS", 4), ("GREET_DETAILS", 2),
        ("GENERIC_TRAVEL", 2), ("TRADE_DETAILS", 2), ("WARN_DETAILS", 2), ("WARN_GENERIC", 2),
    ]}
    train_p, eval_p = {k: v[0] for k, v in parts.items()}, {k: v[1] for k, v in parts.items()}

    def _fmt(raw: dict, row_id: int, split_name: str) -> dict:
        traits = [normalise(t) for t in raw["traits"]]
        shots = [normalise(ln[len("### said: "):].strip('"')) for ln in raw["prompt"].splitlines() if ln.startswith("### said: ")]
        turns = [{"player": normalise(t["player"]), "intent": t["intent"], "facts": normalise(t["facts"]),
                  "reply": normalise(t["reply"]), "mode": t["mode"], "required": [[normalise(s), normalise(v)] for s, v in t["required"]]} for t in raw["turns"]]
        header = [f"### role: {raw['role']}", f"### voice: {', '.join(traits)}"] + [f'### said: "{s}"' for s in shots]
        prior = [f"### player: {t['player']}\n### intent: {t['intent']}\n### facts: {t['facts']}\n### reply: {t['reply']}" for t in turns[:-1]]
        last = turns[-1]
        prompt = "\n".join(header + prior + [f"### player: {last['player']}", f"### intent: {last['intent']}", f"### facts: {last['facts']}"]) + "\n### reply: "
        text = prompt + last["reply"] + "\n"
        assert text.isascii()
        return {"id": row_id, "source": raw["source"], "split": split_name, "role": raw["role"], "traits": traits,
                "accent": raw["accent"], "n_shots": raw["n_shots"], "n_turns": len(turns), "intent": last["intent"],
                "mode": last["mode"], "turns": turns, "prompt": prompt, "target": last["reply"], "text": text}

    def _gen_rows(pools, per_role, seed, split_name, balance):
        orig = {k: getattr(gen, k) for k in pools}
        for k, v in pools.items():
            setattr(gen, k, v)
        try:
            rng, rows, seen = random.Random(seed), [], set()
            for r_idx, role in enumerate(sorted(banks)):
                usable = [i for i in gen.INTENTS if gen.eligible_frames(banks[role], i)]
                ilist = (usable * (per_role // len(usable)) + [usable[(r_idx * 3 + j) % len(usable)] for j in range(per_role % len(usable))]) if balance else None
                if ilist:
                    rng.shuffle(ilist)
                made = attempts = 0
                while made < per_role and attempts < per_role * 40:
                    attempts += 1
                    smp = gen.make_sample(role, banks[role], ilist[made] if ilist else rng.choice(usable), rng)
                    if smp is None:
                        continue
                    row = _fmt(smp, len(rows), split_name)
                    if balance and row["text"] in seen:
                        continue
                    seen.add(row["text"])
                    rows.append(row)
                    made += 1
                assert made == per_role
            return rows
        finally:
            for k, v in orig.items():
                setattr(gen, k, v)

    train_rows = _gen_rows(train_p, args.train_per_role, TRAIN_SEED, "sft_train", False)
    eval_rows = _gen_rows(eval_p, args.eval_per_role, EVAL_SEED, "sft_eval", True)
    assert {r["text"] for r in train_rows}.isdisjoint({r["text"] for r in eval_rows})
    assert {r["prompt"] for r in train_rows}.isdisjoint({r["prompt"] for r in eval_rows})

    by_role = {}
    for r in eval_rows:
        by_role.setdefault(r["role"], []).append(r)
    chosen, used = [], set()
    for idx, role in enumerate(sorted(by_role)):
        wi = (gen.INTENTS * 2)[idx]
        wm = "slot" if (idx % 3 == 0 and wi in gen.SLOT_INTENTS) else "paraphrase"
        cands = by_role[role]
        pick = next((r for r in cands if r["intent"] == wi and r["mode"] == wm), None) or next((r for r in cands if r["intent"] == wi), cands[0])
        chosen.append(pick)
        used.add(pick["id"])
    for extra in eval_rows:
        if len(chosen) < 20 and extra["id"] not in used and extra["n_turns"] >= 2:
            chosen.append(extra)
            used.add(extra["id"])
    panel_ids = [r["id"] for r in chosen[:20]]
    tr_p, ev_p, pn_p = out_dir / "rpg_train.jsonl", out_dir / "rpg_eval.jsonl", out_dir / "panel_ids.json"
    tr_p.write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    ev_p.write_text("".join(json.dumps(r) + "\n" for r in eval_rows))
    pn_p.write_text(json.dumps({"panel_ids": panel_ids, "n": len(panel_ids)}, indent=2) + "\n")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    (out_dir / "split_manifest.json").write_text(json.dumps({
        "split_seed": SPLIT_SEED, "train_seed": TRAIN_SEED, "eval_seed": EVAL_SEED,
        "train_sha256": sha(tr_p), "eval_sha256": sha(ev_p),
        "train_n": len(train_rows), "eval_n": len(eval_rows), "panel_ids": panel_ids,
    }, indent=2) + "\n")
    print(f"Wrote {tr_p} ({len(train_rows)}) and {ev_p} ({len(eval_rows)})")
    return 0


# ---- HTML / Markdown Comparison Viewers --------------------------------------

_VIEWER_CSS = """
  :root { --bg:#f6f8fa; --card:#fff; --bd:#d0d7de; --fg:#1f2328; --muted:#656d76; --acc:#0969da; --hi:#0a3069; --hibg:#eef6ff; }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); }
  .wrap { max-width:1460px; margin:0 auto; } h1 { margin:0 0 6px; font-size:22px; }
  .sub { color:var(--muted); margin-bottom:14px; font-size:13px; }
  table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--bd); border-radius:8px; overflow:hidden; margin-bottom:16px; }
  th,td { padding:8px 10px; border-bottom:1px solid var(--bd); text-align:left; font-size:12.5px; } th { background:#f0f3f6; font-weight:600; }
  .toolbar { display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; margin-bottom:16px; position:sticky; top:0; background:var(--bg); padding:8px 0; z-index:10; }
  .pills { display:flex; flex-wrap:wrap; gap:6px; }
  .pill,.mpill,.mbtn { border:1px solid var(--bd); background:var(--card); color:var(--fg); padding:4px 10px; border-radius:999px; cursor:pointer; font-size:12px; }
  .pill.active,.mpill.active,.mbtn.active { background:var(--acc); color:#fff; border-color:var(--acc); }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:16px; margin-bottom:16px; }
  .card-hdr { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:10px; }
  .chip { background:#eaeef2; padding:2px 8px; border-radius:999px; font-size:12px; }
  .prompt-box,.reply-box { white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; background:#f6f8fa; border:1px solid var(--bd); border-radius:6px; padding:8px 10px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:12px; }
  .col { border:1px solid var(--bd); border-radius:8px; padding:10px; background:#fbfcfd; }
  .col-hdr { font-weight:700; margin-bottom:8px; font-size:13px; border-bottom:1px solid var(--bd); padding-bottom:4px; }
  .badge { font-size:11px; font-weight:600; padding:1px 6px; border-radius:4px; }
  .b-pass { background:#dafbe1; color:#116329; } .b-fail { background:#ffebe9; color:#cf222e; }
  .pr-dim { color:var(--muted); } .gen-hi { color:var(--hi); background:var(--hibg); font-weight:500; }
  body[data-mode="sampled"] .mode-greedy { display:none; } body[data-mode="greedy"] .mode-sampled { display:none; }
"""


def cmd_rpg_html(args) -> int:
    specs = [(s.split("=", 1)[0].strip(), Path(s.split("=", 1)[1].strip())) if "=" in s else (Path(s).stem, Path(s)) for s in args.evals]
    models = {lbl: json.loads(p.read_text()) for lbl, p in specs}
    labels = list(models.keys())
    p_by = {lbl: {p["id"]: p for p in models[lbl]["panel_samples"]} for lbl in labels}
    order = [p["id"] for p in models[labels[0]]["panel_samples"]]
    badge = lambda ok, nm: f'<span class="badge {"b-pass" if ok else "b-fail"}">{html.escape(nm)}: {"PASS" if ok else "FAIL"}</span>'  # noqa: E731
    srows = "".join(
        f"<tr><td><strong>{html.escape(lbl)}</strong></td><td>{models[lbl].get('step')}</td><td>{models[lbl].get('n_params',0):,}</td>"
        f"<td><code>{models[lbl]['loss_metrics']['bark_weighted_bpb']:.4f}</code></td>"
        f"<td><code>{models[lbl]['generation'].get('sampled_t0.7_p0.9',{}).get('grounding',{}).get('full_strict_pass',{}).get('rate',0)*100:.1f}%</code></td></tr>"
        for lbl in labels
    )
    cards = []
    for idx, pid in enumerate(order, 1):
        ref = p_by[labels[0]][pid]
        cols = "".join(
            f'<div class="col"><div class="col-hdr">{html.escape(lbl)}</div>'
            f'<div class="mode-block mode-sampled"><div>{badge(p_by[lbl][pid]["sampled"]["full_strict_pass"], "Strict")}</div><div class="reply-box">{html.escape(p_by[lbl][pid]["sampled"]["reply"])}</div></div>'
            f'<div class="mode-block mode-greedy"><div>{badge(p_by[lbl][pid]["greedy"]["full_strict_pass"], "Strict")}</div><div class="reply-box">{html.escape(p_by[lbl][pid]["greedy"]["reply"])}</div></div></div>'
            for lbl in labels
        )
        cards.append(f'<section class="card"><div class="card-hdr"><b>#{idx}</b> <code>id={pid}</code> <span class="chip">{html.escape(ref["role"])}</span> <span class="chip">{html.escape(ref["intent"])}</span></div><pre class="prompt-box">{html.escape(ref["prompt"])}</pre><div class="grid">{cols}</div></section>')
    out_html = Path(args.out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>RPG Bark Eval</title><style>{_VIEWER_CSS}</style></head><body data-mode='sampled'><div class='wrap'>"
        f"<h1>RPG NPC Bark Evaluation</h1><table><thead><tr><th>Model</th><th>Step</th><th>Params</th><th>Bark bpb</th><th>Sampled Strict</th></tr></thead><tbody>{srows}</tbody></table>"
        f"<div class='toolbar'><div class='pills'><button class='mbtn active' data-mode='sampled'>Sampled</button><button class='mbtn' data-mode='greedy'>Greedy</button><button class='mbtn' data-mode='both'>Both</button></div></div>"
        f"{''.join(cards)}</div><script>document.querySelectorAll('.mbtn[data-mode]').forEach(b=>b.onclick=()=>{{document.querySelectorAll('.mbtn').forEach(x=>x.classList.remove('active'));b.classList.add('active');document.body.dataset.mode=b.dataset.mode;}});</script></body></html>"
    )
    if args.out_md:
        md = ["# RPG NPC Bark Evaluation", ""]
        for idx, pid in enumerate(order, 1):
            ref = p_by[labels[0]][pid]
            md.extend([f"## {idx}. `id={pid}` ({ref['role']} | {ref['intent']})", "```text", ref["prompt"], "```"])
            for lbl in labels:
                p = p_by[lbl][pid]
                md.append(f"- **{lbl} (sampled)**: {p['sampled']['reply']!r}")
                md.append(f"- **{lbl} (greedy)**: {p['greedy']['reply']!r}")
            md.append("")
        Path(args.out_md).write_text("\n".join(md))
    print(f"Wrote {out_html}")
    return 0


def cmd_sample_panel(args) -> int:
    dev = args.device if torch.cuda.is_available() else "cpu"
    panel = json.loads(Path(args.panel).read_text())
    prompts = panel["prompts"]
    res_map = {}
    for label, ckpt_path in parse_ckpt_specs(args.ckpts):
        model, _, ck = load_ckpt_model(ckpt_path, dev)
        entries = []
        for idx, item in enumerate(prompts):
            pb = item["prompt"].encode("utf-8")
            gb = sample_full_forward(model, pb, args.n_bytes, 0.0, 1.0, args.seed + idx, dev, dry_mult=args.dry_mult, dry_base=args.dry_base, dry_min_len=args.dry_min_len, dry_window=args.dry_window)
            sb = sample_full_forward(model, pb, args.n_bytes, args.temp, args.top_p, args.seed + idx, dev, min_p=args.min_p, dry_mult=args.dry_mult, dry_base=args.dry_base, dry_min_len=args.dry_min_len, dry_window=args.dry_window)
            entries.append({"id": item["id"], "register": item["register"], "prompt": item["prompt"], "greedy": gb.decode("utf-8", "replace"), "sampled": sb.decode("utf-8", "replace")})
        res_map[label] = {"ckpt": str(ckpt_path), "step": ck.get("step"), "n_params": model.n_params(),
                          "greedy_stats": _diversity_stats([e["greedy"] for e in entries]), "sampled_stats": _diversity_stats([e["sampled"] for e in entries]), "entries": entries}
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    payload = {"panel": args.panel, "panel_name": panel.get("panel_name"), "n_bytes": args.n_bytes, "temperature": args.temp, "top_p": args.top_p, "seed": args.seed, "models": res_map}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n")
    if args.out_md:
        md = [f"# Inference Sample Panel — {panel.get('panel_name', 'prose_panel')}", ""]
        for idx, item in enumerate(prompts):
            md.extend([f"## {idx+1}. `{item['id']}` (`{item['register']}`)", "```text", item["prompt"], "```"])
            for lbl, mres in res_map.items():
                e = mres["entries"][idx]
                md.extend([f"- **{lbl} (sampled):** {e['sampled']!r}", f"- **{lbl} (greedy):** {e['greedy']!r}"])
            md.append("")
        Path(args.out_md).write_text("\n".join(md))
    if args.out_html:
        labels = list(res_map.keys())
        cards = "".join(
            f"<section class='card'><div class='card-hdr'><b>#{i+1}</b> <code>{html.escape(it['id'])}</code> <span class='chip'>{html.escape(it['register'])}</span></div><pre class='prompt-box'>{html.escape(it['prompt'])}</pre><div class='grid'>"
            + "".join(f"<div class='col'><div class='col-hdr'>{html.escape(l)}</div><div class='mode-block mode-sampled'><div class='reply-box'><span class='pr-dim'>{html.escape(it['prompt'])}</span><span class='gen-hi'>{html.escape(res_map[l]['entries'][i]['sampled'])}</span></div></div><div class='mode-block mode-greedy'><div class='reply-box'><span class='pr-dim'>{html.escape(it['prompt'])}</span><span class='gen-hi'>{html.escape(res_map[l]['entries'][i]['greedy'])}</span></div></div></div>" for l in labels)
            + "</div></section>" for i, it in enumerate(prompts)
        )
        Path(args.out_html).write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Sample Panel</title><style>{_VIEWER_CSS}</style></head><body data-mode='sampled'><div class='wrap'><h1>Inference Sample Panel</h1><div class='toolbar'><button class='mbtn active' data-mode='sampled'>Sampled</button><button class='mbtn' data-mode='greedy'>Greedy</button><button class='mbtn' data-mode='both'>Both</button></div>{cards}</div><script>document.querySelectorAll('.mbtn[data-mode]').forEach(b=>b.onclick=()=>{{document.querySelectorAll('.mbtn').forEach(x=>x.classList.remove('active'));b.classList.add('active');document.body.dataset.mode=b.dataset.mode;}});</script></body></html>")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluation & sampling CLI: ambient, rpg-barks, rpg-split, rpg-html, sample-panel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ea = sub.add_parser("ambient")
    ea.add_argument("--ckpt", required=True)
    ea.add_argument("--eval-data", required=True)
    ea.add_argument("--gold-eval-data", default=None)
    ea.add_argument("--out-json", required=True)
    ea.add_argument("--out-md", required=True)
    ea.add_argument("--decoder-mode", default="cudagraph")
    ea.add_argument("--max-bytes", type=int, default=2048)
    ea.add_argument("--temp", type=float, default=0.72)
    ea.add_argument("--min-p", type=float, default=0.06)
    ea.add_argument("--dry-mult", type=float, default=0.8)
    ea.add_argument("--dry-min-len", type=int, default=10)
    ea.add_argument("--seed", type=int, default=1337)
    ea.add_argument("--device", default="cuda")

    er = sub.add_parser("rpg-barks")
    er.add_argument("--ckpt", required=True)
    er.add_argument("--eval-data", required=True)
    er.add_argument("--train-data", default=None)
    er.add_argument("--panel-ids", default=None)
    er.add_argument("--out", required=True)
    er.add_argument("--batch-size", type=int, default=18)
    er.add_argument("--gen-seed", type=int, default=1234)
    er.add_argument("--max-new-bytes", type=int, default=220)
    er.add_argument("--skip-gen", action="store_true")
    er.add_argument("--device", default="cuda")

    es = sub.add_parser("rpg-split")
    es.add_argument("--out-dir", default="runs/v13-step3/rpg_data")
    es.add_argument("--train-per-role", type=int, default=500)
    es.add_argument("--eval-per-role", type=int, default=30)
    es.add_argument("--print-n", type=int, default=5)

    eh = sub.add_parser("rpg-html")
    eh.add_argument("--evals", nargs="+", required=True)
    eh.add_argument("--out-html", required=True)
    eh.add_argument("--out-md", default=None)

    sp = sub.add_parser("sample-panel")
    sp.add_argument("--panel", default="experiments/train/prompts/prose_panel.json")
    sp.add_argument("--ckpts", nargs="+", required=True)
    sp.add_argument("--n-bytes", type=int, default=200)
    sp.add_argument("--temp", type=float, default=0.8)
    sp.add_argument("--top-p", type=float, default=0.92)
    sp.add_argument("--min-p", type=float, default=0.0)
    sp.add_argument("--dry-mult", type=float, default=0.0)
    sp.add_argument("--dry-base", type=float, default=1.75)
    sp.add_argument("--dry-min-len", type=int, default=14)
    sp.add_argument("--dry-window", type=int, default=384)
    sp.add_argument("--seed", type=int, default=1337)
    sp.add_argument("--out-json", required=True)
    sp.add_argument("--out-md", default=None)
    sp.add_argument("--out-html", default=None)
    sp.add_argument("--device", default="cuda")

    args = ap.parse_args()
    return {
        "ambient": cmd_eval_ambient, "rpg-barks": cmd_eval_rpg_barks,
        "rpg-split": cmd_rpg_split, "rpg-html": cmd_rpg_html, "sample-panel": cmd_sample_panel,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
