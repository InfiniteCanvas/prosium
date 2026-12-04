#!/usr/bin/env python3
"""Build a frozen, strictly disjoint RPG NPC SFT train/eval split under runs/v13-step3/rpg_data/.

Fixes the prompt-truncation bug in tools/sft/gen_rpg_sft.py (which used blocks[:-1] and
dropped the final turn's player/intent/facts) and enforces disjoint entity/detail pools
between train and eval using SPLIT_SEED = 778899.

Usage:
    uv run python experiments/train/build_rpg_split.py --out-dir runs/v13-step3/rpg_data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "sft"))
sys.path.insert(0, str(ROOT / "tools" / "collect"))
import gen_rpg_sft as gen  # noqa: E402
from normalise import normalise  # noqa: E402

SPLIT_SEED = 778899
TRAIN_SEED = 1337
EVAL_SEED = 4242


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def split_pools(seed: int = SPLIT_SEED) -> tuple[dict, dict]:
    """Deterministically partition world-state pools into disjoint train and eval sets."""
    rng = random.Random(seed)

    def _part(items: list, n_eval: int) -> tuple[list, list]:
        pool = list(items)
        rng.shuffle(pool)
        return pool[:-n_eval], pool[-n_eval:]

    tr_places, ev_places = _part(gen.PLACES, 5)          # 19 / 5
    tr_rumors, ev_rumors = _part(gen.RUMORS, 3)          # 9 / 3
    tr_items, ev_items = _part(gen.ITEMS, 4)             # 16 / 4
    tr_greet, ev_greet = _part(gen.GREET_DETAILS, 2)     # 4 / 2
    tr_travel, ev_travel = _part(gen.GENERIC_TRAVEL, 2)  # 8 / 2
    tr_trade, ev_trade = _part(gen.TRADE_DETAILS, 2)     # 6 / 2
    tr_wdet, ev_wdet = _part(gen.WARN_DETAILS, 2)        # 8 / 2
    tr_wgen, ev_wgen = _part(gen.WARN_GENERIC, 2)        # 6 / 2

    train_p = {
        "PLACES": tr_places,
        "RUMORS": tr_rumors,
        "ITEMS": tr_items,
        "GREET_DETAILS": tr_greet,
        "GENERIC_TRAVEL": tr_travel,
        "TRADE_DETAILS": tr_trade,
        "WARN_DETAILS": tr_wdet,
        "WARN_GENERIC": tr_wgen,
    }
    eval_p = {
        "PLACES": ev_places,
        "RUMORS": ev_rumors,
        "ITEMS": ev_items,
        "GREET_DETAILS": ev_greet,
        "GENERIC_TRAVEL": ev_travel,
        "TRADE_DETAILS": ev_trade,
        "WARN_DETAILS": ev_wdet,
        "WARN_GENERIC": ev_wgen,
    }
    return train_p, eval_p


def format_and_normalise_row(raw: dict, row_id: int, split_name: str) -> dict:
    """Normalise fields and rebuild prompt/target/text with the full final turn."""
    role = raw["role"]
    traits = [normalise(t) for t in raw["traits"]]
    shots = []
    for line in raw["prompt"].splitlines():
        if line.startswith("### said: "):
            shots.append(normalise(line[len("### said: "):].strip('"')))

    turns = []
    for t in raw["turns"]:
        req = [[normalise(s), normalise(v)] for s, v in t["required"]]
        turns.append({
            "player": normalise(t["player"]),
            "intent": t["intent"],
            "facts": normalise(t["facts"]),
            "reply": normalise(t["reply"]),
            "mode": t["mode"],
            "required": req,
        })

    header = [f"### role: {role}", f"### voice: {', '.join(traits)}"]
    header += [f'### said: "{s}"' for s in shots]
    prior_blocks = [
        f"### player: {t['player']}\n### intent: {t['intent']}\n"
        f"### facts: {t['facts']}\n### reply: {t['reply']}"
        for t in turns[:-1]
    ]
    last = turns[-1]
    prompt_lines = header + prior_blocks + [
        f"### player: {last['player']}",
        f"### intent: {last['intent']}",
        f"### facts: {last['facts']}",
    ]
    prompt = "\n".join(prompt_lines) + "\n### reply: "
    target = last["reply"]
    text = prompt + target + "\n"

    assert prompt.endswith("### reply: "), prompt[-20:]
    assert "\n" not in target, target
    assert text == prompt + target + "\n"
    assert text.isascii(), text

    return {
        "id": row_id,
        "source": raw["source"],
        "split": split_name,
        "role": role,
        "traits": traits,
        "accent": raw["accent"],
        "n_shots": raw["n_shots"],
        "n_turns": len(turns),
        "intent": last["intent"],
        "mode": last["mode"],
        "turns": turns,
        "prompt": prompt,
        "target": target,
        "text": text,
    }


def generate_rows(
    banks: dict, pools: dict, per_role: int, seed: int, split_name: str,
    balance_intents: bool = False,
) -> list[dict]:
    """Generate rows using only the supplied pool partition."""
    orig = {k: getattr(gen, k) for k in pools}
    for k, v in pools.items():
        setattr(gen, k, v)
    try:
        rng = random.Random(seed)
        rows = []
        seen_texts: set[str] = set()
        for role_idx, role in enumerate(sorted(banks)):
            bank = banks[role]
            usable = [i for i in gen.INTENTS if gen.eligible_frames(bank, i)]
            if balance_intents:
                # 30 per role over 9 intents -> 3 each (27) + 3 rotated extras
                intent_list = usable * (per_role // len(usable))
                rem = per_role % len(usable)
                for j in range(rem):
                    intent_list.append(usable[(role_idx * 3 + j) % len(usable)])
                rng.shuffle(intent_list)
            else:
                intent_list = None

            made, attempts = 0, 0
            while made < per_role and attempts < per_role * 40:
                attempts += 1
                intent = intent_list[made] if intent_list is not None else rng.choice(usable)
                sample = gen.make_sample(role, bank, intent, rng)
                if sample is None:
                    continue
                row = format_and_normalise_row(sample, len(rows), split_name)
                if balance_intents and row["text"] in seen_texts:
                    continue
                seen_texts.add(row["text"])
                rows.append(row)
                made += 1
            assert made == per_role, f"{role}: only generated {made}/{per_role}"
        return rows
    finally:
        for k, v in orig.items():
            setattr(gen, k, v)


def select_panel_ids(eval_rows: list[dict]) -> list[int]:
    """Select 20 diverse panel IDs covering all 18 roles, all 9 intents, slot/paraphrase, and multi-turn."""
    by_role: dict[str, list[dict]] = {}
    for r in eval_rows:
        by_role.setdefault(r["role"], []).append(r)

    chosen: list[dict] = []
    used_ids: set[int] = set()
    roles_sorted = sorted(by_role)
    # Assign a target intent to each of the 18 roles (every intent appears twice)
    target_intents = (gen.INTENTS * 2)
    for idx, role in enumerate(roles_sorted):
        want_intent = target_intents[idx]
        want_mode = "slot" if (idx % 3 == 0 and want_intent in gen.SLOT_INTENTS) else "paraphrase"
        cands = by_role[role]
        pick = next(
            (r for r in cands if r["intent"] == want_intent and r["mode"] == want_mode),
            None,
        ) or next(
            (r for r in cands if r["intent"] == want_intent),
            cands[0],
        )
        chosen.append(pick)
        used_ids.add(pick["id"])

    # Add 2 extra diverse multi-turn / accented / 3-field rumor examples
    for extra in eval_rows:
        if extra["id"] in used_ids:
            continue
        if extra["n_turns"] >= 2 and extra["intent"] in ("rumor", "gossip") and extra["accent"] != "none":
            chosen.append(extra)
            used_ids.add(extra["id"])
            if len(chosen) == 20:
                break
    while len(chosen) < 20:
        for extra in eval_rows:
            if extra["id"] not in used_ids and extra["n_turns"] >= 2:
                chosen.append(extra)
                used_ids.add(extra["id"])
                break
    return [r["id"] for r in chosen]


def verify_zero_leakage(train_rows: list[dict], eval_rows: list[dict], train_p: dict, eval_p: dict) -> dict:
    """Assert zero text, prompt, entity-pool, or (role, intent, facts) leakage between splits."""
    tr_texts = {r["text"] for r in train_rows}
    ev_texts = {r["text"] for r in eval_rows}
    shared_texts = tr_texts & ev_texts
    assert not shared_texts, f"shared texts: {len(shared_texts)}"

    tr_prompts = {r["prompt"] for r in train_rows}
    ev_prompts = {r["prompt"] for r in eval_rows}
    shared_prompts = tr_prompts & ev_prompts
    assert not shared_prompts, f"shared prompts: {len(shared_prompts)}"

    tr_fact_tuples = {
        (r["role"], t["intent"], t["facts"])
        for r in train_rows for t in r["turns"] if t["facts"] != "none"
    }
    ev_fact_tuples = {
        (r["role"], t["intent"], t["facts"])
        for r in eval_rows for t in r["turns"] if t["facts"] != "none"
    }
    shared_fact_tuples = tr_fact_tuples & ev_fact_tuples
    assert not shared_fact_tuples, f"shared fact tuples: {list(shared_fact_tuples)[:5]}"

    # Pool disjointness checks
    tr_places = {normalise(p) for p, _ in train_p["PLACES"]}
    ev_places = {normalise(p) for p, _ in eval_p["PLACES"]}
    assert tr_places.isdisjoint(ev_places)
    tr_rumor_ents = {normalise(e) for e, _ in train_p["RUMORS"]}
    ev_rumor_ents = {normalise(e) for e, _ in eval_p["RUMORS"]}
    assert tr_rumor_ents.isdisjoint(ev_rumor_ents)
    tr_items = {normalise(it) for it, _ in train_p["ITEMS"]}
    ev_items = {normalise(it) for it, _ in eval_p["ITEMS"]}
    assert tr_items.isdisjoint(ev_items)
    tr_greet = {normalise(g) for g in train_p["GREET_DETAILS"]}
    ev_greet = {normalise(g) for g in eval_p["GREET_DETAILS"]}
    assert tr_greet.isdisjoint(ev_greet)

    # Verify no eval-pool string appears in train facts and vice versa
    ev_markers = ev_places | ev_rumor_ents | ev_items | ev_greet
    tr_markers = tr_places | tr_rumor_ents | tr_items | tr_greet
    tr_facts_all = [t["facts"] for r in train_rows for t in r["turns"] if t["facts"] != "none"]
    ev_facts_all = [t["facts"] for r in eval_rows for t in r["turns"] if t["facts"] != "none"]
    for f in tr_facts_all:
        for m in ev_markers:
            assert m not in f, f"eval marker {m!r} leaked into train facts {f!r}"
    for f in ev_facts_all:
        for m in tr_markers:
            assert m not in f, f"train marker {m!r} leaked into eval facts {f!r}"

    return {
        "shared_texts": 0,
        "shared_prompts": 0,
        "shared_fact_tuples": 0,
        "pool_overlaps": 0,
        "cross_pool_fact_leaks": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/v13-step3/rpg_data")
    ap.add_argument("--train-per-role", type=int, default=500)
    ap.add_argument("--eval-per-role", type=int, default=30)
    ap.add_argument("--print-n", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    banks = gen.load_banks(gen.BANKS_DIR)
    problems = []
    for _role, bank in sorted(banks.items()):
        problems.extend(gen.check_bank(bank))
    assert not problems, f"bank problems: {problems[:5]}"

    train_p, eval_p = split_pools(SPLIT_SEED)
    train_rows = generate_rows(banks, train_p, args.train_per_role, TRAIN_SEED, "sft_train", balance_intents=False)
    eval_rows = generate_rows(banks, eval_p, args.eval_per_role, EVAL_SEED, "sft_eval", balance_intents=True)
    leakage = verify_zero_leakage(train_rows, eval_rows, train_p, eval_p)

    panel_ids = select_panel_ids(eval_rows)
    assert len(panel_ids) == 20

    train_path = out_dir / "rpg_train.jsonl"
    eval_path = out_dir / "rpg_eval.jsonl"
    panel_path = out_dir / "panel_ids.json"
    manifest_path = out_dir / "split_manifest.json"

    for p, rows in ((train_path, train_rows), (eval_path, eval_rows)):
        with p.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    panel_path.write_text(json.dumps({"panel_ids": panel_ids, "n": len(panel_ids)}, indent=2) + "\n")

    def _stats(rows: list[dict]) -> dict:
        tlens = [len(r["text"].encode("ascii")) for r in rows]
        rlens = [len(r["target"].encode("ascii")) for r in rows]
        intents = {}
        for r in rows:
            intents[r["intent"]] = intents.get(r["intent"], 0) + 1
        return {
            "n": len(rows),
            "roles": len({r["role"] for r in rows}),
            "text_bytes_min_med_max": [min(tlens), sorted(tlens)[len(tlens) // 2], max(tlens)],
            "target_bytes_mean": round(sum(rlens) / len(rlens), 2),
            "slot_frac": round(sum(1 for r in rows if r["mode"] == "slot") / len(rows), 4),
            "multiturn_frac": round(sum(1 for r in rows if r["n_turns"] > 1) / len(rows), 4),
            "intents": dict(sorted(intents.items())),
        }

    manifest = {
        "split_seed": SPLIT_SEED,
        "train_seed": TRAIN_SEED,
        "eval_seed": EVAL_SEED,
        "train_file": str(train_path),
        "eval_file": str(eval_path),
        "panel_file": str(panel_path),
        "train_sha256": sha256_file(train_path),
        "eval_sha256": sha256_file(eval_path),
        "leakage_checks": leakage,
        "train_stats": _stats(train_rows),
        "eval_stats": _stats(eval_rows),
        "eval_heldout_pools": {
            "places": [p for p, _ in eval_p["PLACES"]],
            "rumors": [[e, h] for e, h in eval_p["RUMORS"]],
            "items": [it for it, _ in eval_p["ITEMS"]],
            "greet_details": eval_p["GREET_DETAILS"],
            "generic_travel": eval_p["GENERIC_TRAVEL"],
            "trade_details": eval_p["TRADE_DETAILS"],
            "warn_details": eval_p["WARN_DETAILS"],
            "warn_generic": eval_p["WARN_GENERIC"],
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Wrote {train_path} ({len(train_rows)} rows) and {eval_path} ({len(eval_rows)} rows)")
    print(f"Leakage checks: {leakage}")
    print(f"Panel IDs ({len(panel_ids)}): {panel_ids}")
    print(f"\n=== {args.print_n} RAW TRAIN EXAMPLES ===")
    for i in range(args.print_n):
        r = train_rows[(i * 499) % len(train_rows)]
        print(f"--- TRAIN id={r['id']} role={r['role']} intent={r['intent']} mode={r['mode']} turns={r['n_turns']} ---")
        print(r["text"].rstrip("\n"))
    print(f"\n=== {args.print_n} RAW EVAL EXAMPLES ===")
    for i in range(args.print_n):
        r = eval_rows[(i * 31) % len(eval_rows)]
        print(f"--- EVAL id={r['id']} role={r['role']} intent={r['intent']} mode={r['mode']} turns={r['n_turns']} ---")
        print(r["text"].rstrip("\n"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
