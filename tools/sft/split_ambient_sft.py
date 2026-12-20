#!/usr/bin/env python3
"""Biome-stratified, leak-free parent-scene train/eval splitter for ambient SFT data.

Groups primary scenes (`ambient_scene`, `single_bark`) together with all of their
derived `next_turn` (`_nt1`, `_nt2`) rows before splitting 95/5 per biome, and
emits the untouched 54 gold seed rows + 70 derived gold `next_turn` rows as a
separate human-authored eval set.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "sft"))
from gen_prosium_ambient import derive_next_turn_rows  # noqa: E402


def parent_id(row_id: str) -> str:
    return re.sub(r"_nt\d+$", "", row_id)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


def summarize(name: str, rows: list[dict]) -> None:
    modes = Counter(r["mode"] for r in rows)
    biomes = Counter(r["biome"] for r in rows)
    teachers = Counter(r.get("teacher_model", "unknown") for r in rows)
    archaic_n = sum(
        1 for r in rows
        if r.get("register") == "archaic" or "archaic" in r.get("mood", "") or "antiquated" in r.get("mood", "")
    )
    max_b = max(r["total_bytes"] for r in rows) if rows else 0
    mean_b = sum(r["total_bytes"] for r in rows) / max(len(rows), 1)
    assert all(r["total_bytes"] + 2 <= 2048 for r in rows), f"{name}: found row > 2046 bytes"
    assert all(r["text"].isascii() for r in rows), f"{name}: found non-ASCII row"
    extra = ""
    if any(k != "unknown" for k in teachers):
        extra += f" | teachers={dict(teachers)}"
    if archaic_n:
        extra += f" | archaic={archaic_n}"
    print(
        f"{name:12s}: {len(rows):5d} rows | modes={dict(modes)} | "
        f"biomes={len(biomes)} | mean={mean_b:.1f}B max={max_b}B{extra}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("data/processed/sft/ambient_npc_2500.jsonl"))
    ap.add_argument("--gold-seed", type=Path, default=Path("tools/sft/data/prosium_ambient_seed_54.jsonl"))
    ap.add_argument("--out-train", type=Path, default=Path("data/processed/sft/ambient_npc_2500_train.jsonl"))
    ap.add_argument("--out-eval", type=Path, default=Path("data/processed/sft/ambient_npc_2500_eval.jsonl"))
    ap.add_argument("--out-gold-eval", type=Path, default=Path("data/processed/sft/ambient_npc_gold_eval.jsonl"))
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--max-eval-parents", type=int, default=0, help="Optional cap on total held-out parent scenes (0=uncapped)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    rows = load_jsonl(args.input)
    groups: dict[str, list[dict]] = defaultdict(list)
    biome_of_parent: dict[str, str] = {}
    for r in rows:
        pid = parent_id(r["id"])
        groups[pid].append(r)
        if r["mode"] != "next_turn":
            biome_of_parent[pid] = r["biome"]

    by_biome: dict[str, list[str]] = defaultdict(list)
    for pid, grp in sorted(groups.items()):
        bio = biome_of_parent.get(pid, grp[0]["biome"])
        by_biome[bio].append(pid)

    rng = random.Random(args.seed)
    train_pids: set[str] = set()
    eval_pids: set[str] = set()
    sorted_biomes = sorted(by_biome)
    n_biomes = max(len(sorted_biomes), 1)
    base_cap = args.max_eval_parents // n_biomes if args.max_eval_parents > 0 else 0
    rem_cap = args.max_eval_parents % n_biomes if args.max_eval_parents > 0 else 0

    for bi, bio in enumerate(sorted_biomes):
        pids = list(by_biome[bio])
        rng.shuffle(pids)
        n_eval = max(1, round(len(pids) * args.eval_frac))
        if args.max_eval_parents > 0:
            cap = max(1, base_cap + (1 if bi < rem_cap else 0))
            n_eval = min(n_eval, cap)
        if len(pids) > 1:
            n_eval = min(n_eval, len(pids) - 1)
        eval_pids.update(pids[:n_eval])
        train_pids.update(pids[n_eval:])

    assert not (train_pids & eval_pids), "parent ID overlap between train and eval!"

    train_rows = [r for pid in sorted(train_pids) for r in groups[pid]]
    eval_rows = [r for pid in sorted(eval_pids) for r in groups[pid]]

    gold_seeds = load_jsonl(args.gold_seed)
    gold_rows: list[dict] = []
    nt_rng = random.Random(0)
    for s in gold_seeds:
        gold_rows.append(s)
        gold_rows.extend(derive_next_turn_rows(s, nt_rng))

    gold_pids = {parent_id(r["id"]) for r in gold_rows}
    assert not (train_pids & gold_pids), "parent ID overlap with gold seeds!"
    assert not (eval_pids & gold_pids), "parent ID overlap with gold seeds!"

    write_jsonl(args.out_train, train_rows)
    write_jsonl(args.out_eval, eval_rows)
    write_jsonl(args.out_gold_eval, gold_rows)

    print(f"Parent scenes: train={len(train_pids)}, eval_gen={len(eval_pids)}, gold={len(gold_seeds)} (0 overlap)")
    summarize("train", train_rows)
    summarize("eval_gen", eval_rows)
    summarize("eval_gold", gold_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
