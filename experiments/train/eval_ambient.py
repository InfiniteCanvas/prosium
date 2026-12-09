#!/usr/bin/env python3
"""Evaluate & sample an ambient NPC SFT checkpoint (`sft_ambient.py`).

Measures:
  1. Held-out completion NLL / bpb (overall, by mode, by biome) on both generated
     eval and human-authored gold eval sets.
  2. Fast StaticV16Decoder (`cudagraph`) generation with `\\n\\n` EOS stop, DRY,
     and min_p filtering on all gold scenes + next_turn slices and held-out gen eval.
  3. Strict `validate_dialogue` & `find_soft_warnings` pass rates + diversity stats.
  4. Live interactive 6-turn rollouts (market haggling, tavern, guard post, mage)
     and 4 custom single barks, dumped verbatim to `--out-md`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
sys.path.insert(0, str(ROOT / "tools" / "sft"))

from gen_prosium_ambient import (  # noqa: E402
    extract_cast_from_prompt,
    find_soft_warnings,
    validate_dialogue,
)
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from incremental_graph import StaticV16Decoder  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402
from sample_panel import _diversity_stats  # noqa: E402
from sft_ambient import build_eval_batches, eval_ambient_nll, load_jsonl  # noqa: E402

LN2 = math.log(2)

LIVE_SCENES = [
    {
        "id": "live_market_haggle",
        "biome": "market_haggling",
        "turns": 6,
        "speakers": ["Garrick", "Sera"],
        "prompt": (
            "Scene: Crowded lantern-lit canvas stall beside the weigh-house, wet cobbles, dusk bell tolling.\n"
            "Mood: shrewd, impatient\n"
            "Topic: Secondhand brass astrolabe with a hairline crack on the horizon ring; seller asking 24 silvers, buyer offering 16 plus a waxed wolfskin.\n"
            "Cast:\n"
            "- Garrick (tinker, shrewd, hurried)\n"
            "- Sera (surveyor, blunt, thrifty)\n"
            "Dialogue:\n"
        ),
    },
    {
        "id": "live_tavern_gossip",
        "biome": "tavern_gossip",
        "turns": 6,
        "speakers": ["Bram", "Mirek"],
        "prompt": (
            "Scene: Low-beamed taproom near the dry-dock gate, peat smoke stinging the eyes, rain on shutters.\n"
            "Mood: guarded, gossipy\n"
            "Topic: Customs barge anchored since midnight with shuttered lantern ports and armed toll-clerks on the jetty.\n"
            "Cast:\n"
            "- Bram (caulker, observant, wary)\n"
            "- Mirek (carter, restless, blunt)\n"
            "Dialogue:\n"
        ),
    },
    {
        "id": "live_guard_post",
        "biome": "guard_post",
        "turns": 6,
        "speakers": ["Sergeant Hale", "Otta"],
        "prompt": (
            "Scene: North gatehouse archway under dripping arrow-slits, brazier crusted in grey ash, curfew horn faded.\n"
            "Mood: weary, suspicious\n"
            "Topic: Two peat-carts queued outside the portcullis with forged salt-ward stamps on mismatched hides.\n"
            "Cast:\n"
            "- Sergeant Hale (watch officer, blunt, cynical)\n"
            "- Otta (pikeman, nervous, dutiful)\n"
            "Dialogue:\n"
        ),
    },
    {
        "id": "live_mage_immaterial",
        "biome": "mage_immaterial",
        "turns": 6,
        "speakers": ["Vesper", "Kael"],
        "prompt": (
            "Scene: Chalk-scored cellar vault under the bell-foundry, copper condensers sweating, frost on the cistern rim.\n"
            "Mood: dry, focused\n"
            "Topic: Whether a humming cold-silver ward-pin is bleeding resonance from a buried conduit or simply mis-grounded.\n"
            "Cast:\n"
            "- Vesper (ward-wright, methodical, skeptical)\n"
            "- Kael (apprentice, eager, superstitious)\n"
            "Dialogue:\n"
        ),
    },
]

LIVE_BARKS = [
    {
        "id": "bark_market",
        "biome": "market_haggling",
        "speaker": "Yorik",
        "prompt": (
            "Scene: Rain-slicked spice stall by the canal steps, awnings sagging with puddle weight.\n"
            "Mood: annoyed, blunt\n"
            "Topic: Short ambient bark scolding browsers for handling dry saffron bags with wet gloves.\n"
            "Cast:\n"
            "- Yorik (merchant, testy, stingy)\n"
            "Dialogue:\n"
        ),
    },
    {
        "id": "bark_blacksmith",
        "biome": "blacksmith",
        "speaker": "Dora",
        "prompt": (
            "Scene: Charcoal smithy beside the horse-pond, slack-tub hissing, bellows wheezing.\n"
            "Mood: tired, grumpy\n"
            "Topic: Short overheard grumble while straightening a bent wagon-tire in bad light.\n"
            "Cast:\n"
            "- Dora (farrier, blunt, weary)\n"
            "Dialogue:\n"
        ),
    },
    {
        "id": "bark_guard",
        "biome": "guard_post",
        "speaker": "Rulf",
        "prompt": (
            "Scene: Timber toll-bar on the causeway before dawn, marsh fog knee-deep on the planks.\n"
            "Mood: cold, suspicious\n"
            "Topic: Short spoken warning to a passerby about curfew patrols and slick bridge-timber.\n"
            "Cast:\n"
            "- Rulf (toll-guard, dry, watchful)\n"
            "Dialogue:\n"
        ),
    },
    {
        "id": "bark_bandits",
        "biome": "road_bandits",
        "speaker": "Tarn",
        "prompt": (
            "Scene: Sunken cart-track beneath wind-twisted pines, bruised cloud rolling over the ridge.\n"
            "Mood: tense, irritable\n"
            "Topic: Short ambient bark complaining about damp bowstrings and late scouts.\n"
            "Cast:\n"
            "- Tarn (highwayman, impatient, sharp)\n"
            "Dialogue:\n"
        ),
    },
]


def _apply_dry_penalty(
    lg: torch.Tensor,
    hist: bytearray,
    dry_mult: float,
    dry_base: float,
    dry_min_len: int,
    dry_window: int,
) -> torch.Tensor:
    if dry_mult <= 0.0 or len(hist) < dry_min_len:
        return lg
    w = bytes(hist[-dry_window:])
    m = dry_min_len - 1
    if m <= 0 or len(w) <= m:
        return lg
    tail = w[-m:]
    max_l: dict[int, int] = {}
    pos = 0
    limit = len(w) - 1
    while True:
        idx = w.find(tail, pos)
        if idx < 0 or idx + m >= len(w):
            break
        b = w[idx + m]
        ext = 0
        tail_start = len(w) - m
        while ext < 48 and (idx - ext - 1) >= 0 and (tail_start - ext - 1) >= 0:
            if w[idx - ext - 1] == w[tail_start - ext - 1]:
                ext += 1
            else:
                break
        cand_l = m + 1 + ext
        if cand_l > max_l.get(b, 0):
            max_l[b] = cand_l
        pos = idx + 1
        if pos >= limit:
            break
    if not max_l:
        return lg
    out_lg = lg.clone()
    for b, match_l in max_l.items():
        pen = min(20.0, dry_mult * (dry_base ** (match_l - dry_min_len)))
        out_lg[b] = out_lg[b] - pen
    return out_lg


def _sample_next_byte(
    logits: torch.Tensor,
    hist: bytearray,
    rng: torch.Generator | None,
    temperature: float,
    min_p: float,
    top_p: float,
    dry_mult: float,
    dry_base: float,
    dry_min_len: int,
    dry_window: int,
) -> int:
    lg = _apply_dry_penalty(logits.float(), hist, dry_mult, dry_base, dry_min_len, dry_window)
    if temperature <= 0.0:
        return int(lg.argmax().item())
    pr = torch.softmax(lg / max(temperature, 1e-6), dim=-1)
    if min_p > 0.0:
        thresh = min_p * pr.max()
        keep = pr >= thresh
        keep[int(pr.argmax().item())] = True
        pr = pr * keep
        pr = pr / pr.sum(dim=-1, keepdim=True)
    if 0.0 < top_p < 1.0:
        sp, si = torch.sort(pr, descending=True, dim=-1)
        cs = torch.cumsum(sp, dim=-1)
        keep = (cs - sp) < top_p
        keep[0] = True
        pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
        pr = pr / pr.sum(dim=-1, keepdim=True)
    return int(torch.multinomial(pr, 1, generator=rng).item())


@torch.no_grad()
def generate_until_eos(
    decoder: StaticV16Decoder,
    prompt_bytes: bytes,
    max_new_bytes: int,
    temperature: float = 0.0,
    min_p: float = 0.06,
    top_p: float = 1.0,
    dry_mult: float = 0.8,
    dry_base: float = 1.75,
    dry_min_len: int = 10,
    dry_window: int = 384,
    seed: int = 1337,
    stop_seq: bytes = b"\n\n",
) -> tuple[str, bool, int, float]:
    max_room = decoder.max_bytes - len(prompt_bytes) - 2
    budget = max(1, min(max_new_bytes, max_room))
    prompt_ids = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=decoder.dev)
    t0 = time.perf_counter()
    logits = decoder.prefill(prompt_ids)
    rng = torch.Generator(device=decoder.dev).manual_seed(seed) if temperature > 0.0 else None
    hist = bytearray(prompt_bytes)
    out = bytearray()
    hit_eos = False

    for _ in range(budget):
        nxt = _sample_next_byte(
            logits, hist, rng,
            temperature=temperature, min_p=min_p, top_p=top_p,
            dry_mult=dry_mult if temperature > 0.0 else 0.0,
            dry_base=dry_base, dry_min_len=dry_min_len, dry_window=dry_window,
        )
        out.append(nxt)
        hist.append(nxt)
        if out.endswith(stop_seq):
            hit_eos = True
            break
        logits = decoder.decode_step(nxt)

    dt = time.perf_counter() - t0
    raw_bytes = bytes(out[:-len(stop_seq)] if hit_eos else out)
    text = raw_bytes.decode("ascii", errors="replace")
    return text, hit_eos, len(out), dt


def eval_generation_set(
    decoder: StaticV16Decoder,
    rows: list[dict],
    tag: str,
    temperature: float,
    min_p: float,
    dry_mult: float,
    dry_min_len: int,
    seed_base: int,
) -> tuple[dict, list[dict]]:
    mode_counts: Counter[str] = Counter()
    mode_pass: Counter[str] = Counter()
    eos_hits = 0
    total_bytes = 0
    total_dt = 0.0
    failures: Counter[str] = Counter()
    soft_warns: Counter[str] = Counter()
    line_counts: list[int] = []
    texts_for_div: list[str] = []
    entries: list[dict] = []

    for i, r in enumerate(rows):
        max_new = 900 if r["mode"] == "ambient_scene" else 240
        comp, hit_eos, n_gen_b, dt = generate_until_eos(
            decoder,
            r["prompt"].encode("ascii"),
            max_new_bytes=max_new,
            temperature=temperature,
            min_p=min_p,
            dry_mult=dry_mult,
            dry_min_len=dry_min_len,
            seed=seed_base + i,
        )
        total_bytes += n_gen_b
        total_dt += dt
        if hit_eos:
            eos_hits += 1

        card = {
            "biome": r["biome"],
            "mode": r["mode"],
            "mood": r["mood"],
            "cast": extract_cast_from_prompt(r["prompt"]),
            "prompt": r["prompt"],
        }
        # For next_turn, only check line before any accidental extra turn
        ok, reason, clean_comp = validate_dialogue(card, comp)
        sw = find_soft_warnings(clean_comp if ok else comp)
        for w in sw:
            soft_warns[w] += 1
        mode_counts[r["mode"]] += 1
        if ok:
            mode_pass[r["mode"]] += 1
        else:
            failures[reason] += 1

        n_lines = len([ln for ln in comp.splitlines() if ln.strip()])
        if r["mode"] == "ambient_scene":
            line_counts.append(n_lines)
        texts_for_div.append(comp)
        entries.append({
            "id": r["id"],
            "biome": r["biome"],
            "mode": r["mode"],
            "mood": r["mood"],
            "prompt": r["prompt"],
            "reference": r["completion"],
            "generated": comp,
            "ok": ok,
            "reason": reason,
            "hit_eos": hit_eos,
            "soft_warnings": sw,
            "n_bytes": n_gen_b,
        })

    n = len(rows)
    total_pass = sum(mode_pass.values())
    by_mode = {
        m: {
            "pass": mode_pass[m],
            "total": mode_counts[m],
            "rate": round(mode_pass[m] / max(mode_counts[m], 1), 4),
        }
        for m in sorted(mode_counts)
    }
    div = _diversity_stats(texts_for_div)
    summary = {
        "tag": tag,
        "n": n,
        "temperature": temperature,
        "strict_pass": total_pass,
        "strict_rate": round(total_pass / max(n, 1), 4),
        "by_mode": by_mode,
        "eos_rate": round(eos_hits / max(n, 1), 4),
        "avg_scene_lines": round(float(np.mean(line_counts)), 2) if line_counts else 0.0,
        "failures": dict(failures),
        "soft_warnings": dict(soft_warns),
        "diversity": div,
        "bytes_per_sec": round(total_bytes / max(total_dt, 1e-6), 1),
        "elapsed_s": round(total_dt, 2),
    }
    return summary, entries


def run_live_demos(
    decoder: StaticV16Decoder,
    temperature: float,
    min_p: float,
    dry_mult: float,
    dry_min_len: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    scenes_out = []
    for si, sc in enumerate(LIVE_SCENES):
        prompt = sc["prompt"]
        history_lines: list[str] = []
        # Turn-by-turn rollout using next_turn continuation
        for ti in range(sc["turns"]):
            spk = sc["speakers"][ti % len(sc["speakers"])]
            turn_prompt = prompt + ("\n".join(history_lines) + "\n" if history_lines else "") + f"{spk}:"
            gen_turn, hit_eos, _, _ = generate_until_eos(
                decoder,
                turn_prompt.encode("ascii"),
                max_new_bytes=220,
                temperature=temperature,
                min_p=min_p,
                dry_mult=dry_mult,
                dry_min_len=dry_min_len,
                seed=seed + si * 100 + ti,
                stop_seq=b"\n",
            )
            first_line = gen_turn.splitlines()[0].rstrip() if gen_turn.splitlines() else gen_turn
            if not first_line.startswith(" "):
                first_line = " " + first_line.lstrip()
            history_lines.append(f"{spk}:{first_line}")

        comp_nt = "\n".join(history_lines)
        card = {
            "biome": sc["biome"],
            "mode": "ambient_scene",
            "mood": "live",
            "cast": sc["speakers"],
            "prompt": sc["prompt"],
        }
        ok_nt, reason_nt, _ = validate_dialogue(card, comp_nt)

        # Also generate a full one-shot ambient_scene for comparison
        comp_full, hit_eos_full, _, _ = generate_until_eos(
            decoder,
            sc["prompt"].encode("ascii"),
            max_new_bytes=850,
            temperature=temperature,
            min_p=min_p,
            dry_mult=dry_mult,
            dry_min_len=dry_min_len,
            seed=seed + 900 + si,
        )
        ok_full, reason_full, _ = validate_dialogue(card, comp_full)

        scenes_out.append({
            "id": sc["id"],
            "biome": sc["biome"],
            "prompt": sc["prompt"],
            "rollout_dialogue": comp_nt,
            "rollout_ok": ok_nt,
            "rollout_reason": reason_nt,
            "oneshot_dialogue": comp_full,
            "oneshot_ok": ok_full,
            "oneshot_reason": reason_full,
            "oneshot_hit_eos": hit_eos_full,
        })

    barks_out = []
    for bi, bk in enumerate(LIVE_BARKS):
        comp, hit_eos, _, _ = generate_until_eos(
            decoder,
            bk["prompt"].encode("ascii"),
            max_new_bytes=220,
            temperature=temperature,
            min_p=min_p,
            dry_mult=dry_mult,
            dry_min_len=dry_min_len,
            seed=seed + 2000 + bi,
        )
        card = {
            "biome": bk["biome"],
            "mode": "single_bark",
            "mood": "live",
            "cast": [bk["speaker"]],
            "prompt": bk["prompt"],
        }
        ok, reason, _ = validate_dialogue(card, comp)
        barks_out.append({
            "id": bk["id"],
            "biome": bk["biome"],
            "prompt": bk["prompt"],
            "generated": comp,
            "ok": ok,
            "reason": reason,
            "hit_eos": hit_eos,
        })

    return scenes_out, barks_out


def write_samples_md(
    path: Path,
    payload: dict,
    gold_sampled: list[dict],
    live_scenes: list[dict],
    live_barks: list[dict],
) -> None:
    lines = [
        f"# v16 Ambient NPC SFT Samples (`{payload['ckpt']}`)",
        "",
        "## Held-Out NLL & Validation Summary",
        f"- **eval_gen NLL:** `{payload['nll_gen']['weighted_bpb']:.4f}` bpb (`{payload['nll_gen']['by_mode']}`)",
        f"- **eval_gold NLL:** `{payload['nll_gold']['weighted_bpb']:.4f}` bpb (`{payload['nll_gold']['by_mode']}`)" if payload.get("nll_gold") else "",
        f"- **Gold greedy pass:** `{payload['gen_gold_greedy']['strict_pass']}/{payload['gen_gold_greedy']['n']}` (`{payload['gen_gold_greedy']['strict_rate']*100:.1f}%`), EOS `{payload['gen_gold_greedy']['eos_rate']*100:.1f}%`, `{payload['gen_gold_greedy']['bytes_per_sec']:.0f}` B/s",
        f"- **Gold sampled pass:** `{payload['gen_gold_sampled']['strict_pass']}/{payload['gen_gold_sampled']['n']}` (`{payload['gen_gold_sampled']['strict_rate']*100:.1f}%`), EOS `{payload['gen_gold_sampled']['eos_rate']*100:.1f}%`, `rep-3={payload['gen_gold_sampled']['diversity']['rep_3_rate']}`, `distinct-2={payload['gen_gold_sampled']['diversity']['distinct_2']}`",
        f"- **Gen-eval sampled pass:** `{payload['gen_eval_sampled']['strict_pass']}/{payload['gen_eval_sampled']['n']}` (`{payload['gen_eval_sampled']['strict_rate']*100:.1f}%`), EOS `{payload['gen_eval_sampled']['eos_rate']*100:.1f}%`, `rep-3={payload['gen_eval_sampled']['diversity']['rep_3_rate']}`",
        "",
        "## Live Interactive 6-Turn Rollouts & One-Shot Scenes",
        "",
    ]
    for sc in live_scenes:
        lines.extend([
            f"### {sc['id']} (`{sc['biome']}`)",
            "```text",
            sc["prompt"].rstrip(),
            "```",
            f"**Turn-by-turn 6-turn rollout (`ok={sc['rollout_ok']}`, `{sc['rollout_reason']}`):**",
            "```text",
            sc["rollout_dialogue"],
            "```",
            f"**One-shot multi-turn scene (`ok={sc['oneshot_ok']}`, `{sc['oneshot_reason']}`, `eos={sc['oneshot_hit_eos']}`):**",
            "```text",
            sc["oneshot_dialogue"],
            "```",
            "",
        ])

    lines.extend(["## Custom Single Barks", ""])
    for bk in live_barks:
        lines.extend([
            f"### {bk['id']} (`{bk['biome']}`, `ok={bk['ok']}`, `{bk['reason']}`, `eos={bk['hit_eos']}`)",
            "```text",
            bk["prompt"].rstrip(),
            bk["generated"],
            "```",
            "",
        ])

    lines.extend(["## Sampled Held-Out Gold Prompts (Market, Tavern, Blacksmith, Mage, Guards)", ""])
    shown = 0
    for e in gold_sampled:
        if e["mode"] in ("ambient_scene", "single_bark") and e["biome"] in (
            "market_haggling", "tavern_gossip", "blacksmith", "mage_immaterial", "guard_post"
        ):
            lines.extend([
                f"### {e['id']} ({e['biome']} / {e['mode']}, `ok={e['ok']}`, `{e['reason']}`)",
                "```text",
                e["prompt"].rstrip(),
                e["generated"],
                "```",
                "",
            ])
            shown += 1
            if shown >= 12:
                break

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--gold-eval-data", default=None)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--decoder-mode", default="cudagraph")
    ap.add_argument("--max-bytes", type=int, default=2048)
    ap.add_argument("--temp", type=float, default=0.72)
    ap.add_argument("--min-p", type=float, default=0.06)
    ap.add_argument("--dry-mult", type=float, default=0.8)
    ap.add_argument("--dry-min-len", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck)
    cfg.flex_attention = False
    cfg.flex_kv_sharing = False
    model = HNetV5ByteLM(cfg).to(dev)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    eval_rows = load_jsonl(Path(args.eval_data))
    gold_rows = load_jsonl(Path(args.gold_eval_data)) if args.gold_eval_data else []

    eval_batches = build_eval_batches(eval_rows, 16, args.max_bytes, dev)
    nll_gen = eval_ambient_nll(model, eval_batches, dev.type)
    nll_gold = None
    if gold_rows:
        gold_batches = build_eval_batches(gold_rows, 16, args.max_bytes, dev)
        nll_gold = eval_ambient_nll(model, gold_batches, dev.type)

    print(f"NLL eval_gen:  {nll_gen}", flush=True)
    if nll_gold:
        print(f"NLL eval_gold: {nll_gold}", flush=True)

    decoder = StaticV16Decoder(
        model, mode=args.decoder_mode, max_bytes=args.max_bytes, device=dev
    )
    print(f"StaticV16Decoder mode={args.decoder_mode} ready in {decoder.setup_s:.2f}s", flush=True)

    gen_gold_greedy, _ = eval_generation_set(
        decoder, gold_rows, "gold_greedy",
        temperature=0.0, min_p=0.0, dry_mult=0.0, dry_min_len=args.dry_min_len, seed_base=args.seed,
    ) if gold_rows else ({}, [])
    print(f"Gold greedy:  {gen_gold_greedy}", flush=True)

    gen_gold_sampled, gold_entries = eval_generation_set(
        decoder, gold_rows, "gold_sampled",
        temperature=args.temp, min_p=args.min_p, dry_mult=args.dry_mult, dry_min_len=args.dry_min_len, seed_base=args.seed + 1000,
    ) if gold_rows else ({}, [])
    print(f"Gold sampled: {gen_gold_sampled}", flush=True)

    gen_eval_sampled, _ = eval_generation_set(
        decoder, eval_rows, "eval_gen_sampled",
        temperature=args.temp, min_p=args.min_p, dry_mult=args.dry_mult, dry_min_len=args.dry_min_len, seed_base=args.seed + 5000,
    )
    print(f"Eval sampled: {gen_eval_sampled}", flush=True)

    live_scenes, live_barks = run_live_demos(
        decoder, args.temp, args.min_p, args.dry_mult, args.dry_min_len, args.seed + 9000
    )

    payload = {
        "ckpt": args.ckpt,
        "step": ck.get("step"),
        "decoder_mode": args.decoder_mode,
        "decoder_setup_s": round(decoder.setup_s, 3),
        "nll_gen": nll_gen,
        "nll_gold": nll_gold,
        "gen_gold_greedy": gen_gold_greedy,
        "gen_gold_sampled": gen_gold_sampled,
        "gen_eval_sampled": gen_eval_sampled,
        "live_scenes": live_scenes,
        "live_barks": live_barks,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_samples_md(Path(args.out_md), payload, gold_entries, live_scenes, live_barks)
    print(f"Wrote {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
