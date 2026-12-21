#!/usr/bin/env python3
"""Multi-teacher ambient NPC SFT orchestrator & leak-free splitter."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SFT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SFT_DIR))

from gen_prosium_ambient import (  # noqa: E402
    BIOME_SPECS,
    CURRENCIES,
    build_messages,
    build_scenario_card,
    call_teacher,
    derive_next_turn_rows,
    extract_cast_from_prompt,
    find_soft_warnings,
    validate_dialogue,
)

DEFAULT_SEED_PATH = SFT_DIR / "data" / "prosium_ambient_seed_54.jsonl"
DEFAULT_SHARDS_DIR = Path("data/processed/sft/shards_15k")
DEFAULT_MERGED_OUT = Path("data/processed/sft/ambient_npc_15k.jsonl")
DEFAULT_QWEN_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_ZAI_URL = "https://api.z.ai/api/coding/paas/v4"


def parent_id(row_id: str) -> str:
    return re.sub(r"_nt\d+$", "", row_id)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


@dataclass(frozen=True)
class ShardSpec:
    name: str
    model: str
    base_url: str
    env_vars: tuple[str, ...]
    id_prefix: str
    seed_rng: int
    workers: int
    max_tokens: int
    no_thinking: bool = False
    thinking_enabled: bool = False
    reasoning_effort: str = ""

    def resolve_env(self) -> tuple[str | None, str]:
        for var in self.env_vars:
            val = os.environ.get(var, "").strip()
            if val:
                return var, val
        return None, ""


def build_shard_specs(args: argparse.Namespace) -> dict[str, ShardSpec]:
    minimax_host = os.environ.get("MINIMAX_API_HOST", "https://api.minimax.io").strip().rstrip("/")
    minimax_url = minimax_host if minimax_host.endswith("/v1") else f"{minimax_host}/v1"
    zai_url = (getattr(args, "zai_base_url", "") or os.environ.get("ZAI_BASE_URL", DEFAULT_ZAI_URL)).strip().rstrip("/")
    qw = getattr(args, "qwen_workers", 6)
    return {
        "qwen4": ShardSpec("qwen4", "qwen4-max", DEFAULT_QWEN_URL, ("QWEN_TOKEN_PLAN_API_KEY",), "q4m", 10001, qw, 512, no_thinking=True),
        "deepseek": ShardSpec("deepseek", "deepseek-v4.1-flash-1214", DEFAULT_QWEN_URL, ("QWEN_TOKEN_PLAN_API_KEY",), "dsv4", 20002, qw, 512, no_thinking=True),
        "minimax": ShardSpec("minimax", "MiniMax-M4", minimax_url, ("MINIMAX_API_KEY", "MINIMAX_TOKEN"), "mm4", 30003, 4, 2048, reasoning_effort="low"),
        "glm": ShardSpec("glm", "glm-5.4", zai_url, ("ZAI_API_KEY",), "glm54", 40004, 4, 2048, thinking_enabled=True, reasoning_effort="low"),
    }


def parse_selected_teachers(raw: str, available: dict[str, ShardSpec]) -> list[ShardSpec]:
    if raw.strip().lower() == "all":
        return list(available.values())
    names = [x.strip().lower() for x in raw.split(",") if x.strip()]
    bad = [n for n in names if n not in available]
    if bad:
        raise SystemExit(f"Unknown teacher shard(s): {bad}. Valid: {list(available)}")
    return [available[n] for n in names]


def count_shard_rows(path: Path) -> tuple[int, int]:
    if not path.exists() or path.stat().st_size == 0:
        return 0, 0
    primary = next_turn = 0
    for r in _load_jsonl(path):
        if r.get("mode") == "next_turn":
            next_turn += 1
        else:
            primary += 1
    return primary, next_turn


def build_shard_cmd(spec: ShardSpec, args: argparse.Namespace, for_display: bool = False) -> list[str]:
    cmd = [
        sys.executable, str(SFT_DIR / "gen_prosium_ambient.py"),
        "--seed", str(args.seed_path), "--out", str(args.shards_dir / f"{spec.name}.jsonl"),
        "--base-url", spec.base_url, "--model", spec.model, "--count", str(args.per_teacher),
        "--workers", str(spec.workers), "--temperature", str(args.temperature),
        "--max-tokens", str(spec.max_tokens), "--id-prefix", spec.id_prefix,
        "--seed-rng", str(spec.seed_rng), "--derive-next-turn", "--resume",
    ]
    if spec.no_thinking:
        cmd.append("--no-thinking")
    if spec.thinking_enabled:
        cmd.append("--thinking-enabled")
    if spec.reasoning_effort:
        cmd.extend(["--reasoning-effort", spec.reasoning_effort])
    if for_display:
        return [f"OPENAI_API_KEY={' / '.join(f'${v}' for v in spec.env_vars)}"] + cmd
    return cmd


def _norm_key(prompt: str, completion: str) -> tuple[str, str]:
    return re.sub(r"\s+", " ", prompt.strip()), re.sub(r"\s+", " ", completion.strip())


def summarize_split(name: str, rows: list[dict]) -> None:
    modes = Counter(r["mode"] for r in rows)
    biomes = Counter(r["biome"] for r in rows)
    teachers = Counter(r.get("teacher_model", "unknown") for r in rows)
    archaic_n = sum(1 for r in rows if r.get("register") == "archaic" or "archaic" in r.get("mood", "") or "antiquated" in r.get("mood", ""))
    max_b = max((r["total_bytes"] for r in rows), default=0)
    mean_b = sum(r["total_bytes"] for r in rows) / max(len(rows), 1)
    assert all(r["total_bytes"] + 2 <= 2048 for r in rows), f"{name}: found row > 2046 bytes"
    assert all(r["text"].isascii() for r in rows), f"{name}: found non-ASCII row"
    extra = f" | teachers={dict(teachers)}" if any(k != "unknown" for k in teachers) else ""
    if archaic_n:
        extra += f" | archaic={archaic_n}"
    print(f"{name:12s}: {len(rows):5d} rows | modes={dict(modes)} | biomes={len(biomes)} | mean={mean_b:.1f}B max={max_b}B{extra}")


def split_ambient(
    input_path: Path,
    gold_seed: Path,
    out_train: Path,
    out_eval: Path,
    out_gold_eval: Path,
    eval_frac: float = 0.05,
    max_eval_parents: int = 0,
    seed: int = 1337,
) -> int:
    rows = _load_jsonl(input_path)
    groups: dict[str, list[dict]] = defaultdict(list)
    biome_of_parent: dict[str, str] = {}
    for r in rows:
        pid = parent_id(r["id"])
        groups[pid].append(r)
        if r["mode"] != "next_turn":
            biome_of_parent[pid] = r["biome"]

    by_biome: dict[str, list[str]] = defaultdict(list)
    for pid, grp in sorted(groups.items()):
        by_biome[biome_of_parent.get(pid, grp[0]["biome"])].append(pid)

    rng = random.Random(seed)
    train_pids, eval_pids = set(), set()
    sorted_biomes = sorted(by_biome)
    n_biomes = max(len(sorted_biomes), 1)
    base_cap = max_eval_parents // n_biomes if max_eval_parents > 0 else 0
    rem_cap = max_eval_parents % n_biomes if max_eval_parents > 0 else 0

    for bi, bio in enumerate(sorted_biomes):
        pids = list(by_biome[bio])
        rng.shuffle(pids)
        n_eval = max(1, round(len(pids) * eval_frac))
        if max_eval_parents > 0:
            n_eval = min(n_eval, max(1, base_cap + (1 if bi < rem_cap else 0)))
        if len(pids) > 1:
            n_eval = min(n_eval, len(pids) - 1)
        eval_pids.update(pids[:n_eval])
        train_pids.update(pids[n_eval:])

    assert not (train_pids & eval_pids), "parent ID overlap between train and eval!"
    train_rows = [r for pid in sorted(train_pids) for r in groups[pid]]
    eval_rows = [r for pid in sorted(eval_pids) for r in groups[pid]]

    gold_seeds = _load_jsonl(gold_seed)
    gold_rows: list[dict] = []
    nt_rng = random.Random(0)
    for s in gold_seeds:
        gold_rows.append(s)
        gold_rows.extend(derive_next_turn_rows(s, nt_rng))

    gold_pids = {parent_id(r["id"]) for r in gold_rows}
    assert not (train_pids & gold_pids) and not (eval_pids & gold_pids), "parent ID overlap with gold seeds!"

    _write_jsonl(out_train, train_rows)
    _write_jsonl(out_eval, eval_rows)
    _write_jsonl(out_gold_eval, gold_rows)

    print(f"Parent scenes: train={len(train_pids)}, eval_gen={len(eval_pids)}, gold={len(gold_seeds)} (0 overlap)")
    summarize_split("train", train_rows)
    summarize_split("eval_gen", eval_rows)
    summarize_split("eval_gold", gold_rows)
    return 0


def cmd_plan(args) -> int:
    all_specs = build_shard_specs(args)
    specs = parse_selected_teachers(args.teachers, all_specs)
    print(f"=== 15k Multi-Teacher Ambient SFT Plan (per_teacher={args.per_teacher}, total={args.per_teacher * len(specs)}) ===")
    print(f"Seeds: {args.seed_path} | Shards: {args.shards_dir} | Merged: {args.merged_out}\n")
    for spec in specs:
        found_var, _ = spec.resolve_env()
        env_status = f"SET ({found_var})" if found_var else f"MISSING ({'/'.join(spec.env_vars)})"
        p_cnt, nt_cnt = count_shard_rows(args.shards_dir / f"{spec.name}.jsonl")
        print(f"[{spec.name}] model={spec.model} | env={env_status} | disk={p_cnt}/{args.per_teacher} primary (+{nt_cnt} next_turn)")
        print("  " + " ".join(build_shard_cmd(spec, args, for_display=True)))
    if args.shards_dir.exists():
        for sf in sorted(args.shards_dir.glob("*.jsonl")):
            if sf.stem not in all_specs:
                p_cnt, nt_cnt = count_shard_rows(sf)
                print(f"[extra: {sf.stem}] file={sf} | disk={p_cnt} primary (+{nt_cnt} next_turn)")
    return 0


def cmd_preflight(args) -> int:
    specs = parse_selected_teachers(args.teachers, build_shard_specs(args))
    all_seeds = _load_jsonl(args.seed_path)
    seeds_by_biome: dict[str, list[dict]] = defaultdict(list)
    for s in all_seeds:
        seeds_by_biome[s["biome"]].append(s)
    rng = random.Random(9001)
    card = build_scenario_card(rng, list(BIOME_SPECS.keys())[0], single_bark=False)
    msgs = build_messages(card, seeds_by_biome, all_seeds, rng)

    print(f"=== Preflight Check ({len(specs)} teachers, 1 card each) ===")
    failures = 0
    for spec in specs:
        _, api_key = spec.resolve_env()
        if not api_key:
            print(f"[{spec.name}] FAIL: missing env var {'/'.join(spec.env_vars)}")
            failures += 1
            continue
        t0 = time.perf_counter()
        try:
            raw = call_teacher(
                base_url=spec.base_url, api_key=api_key, model=spec.model, messages=msgs,
                temperature=args.temperature, max_tokens=spec.max_tokens, timeout=60,
                no_thinking=spec.no_thinking, reasoning_effort=spec.reasoning_effort or None,
                thinking_enabled=spec.thinking_enabled,
            )
            dt = time.perf_counter() - t0
            ok, reason, clean = validate_dialogue(card, raw)
            first_line = clean.splitlines()[0] if clean else ""
            if ok:
                print(f"[{spec.name}] PASS ({dt:.2f}s) {spec.model}: {first_line[:110]}")
            else:
                print(f"[{spec.name}] WARN ({dt:.2f}s) validator={reason}: {first_line[:110]}")
                failures += 1
        except (urllib.error.HTTPError, Exception) as exc:
            dt = time.perf_counter() - t0
            print(f"[{spec.name}] FAIL ({dt:.2f}s) {type(exc).__name__} at {spec.base_url}")
            failures += 1
    return 1 if failures else 0


def cmd_run(args) -> int:
    specs = parse_selected_teachers(args.teachers, build_shard_specs(args))
    args.shards_dir.mkdir(parents=True, exist_ok=True)
    missing = [s.name for s in specs if not s.resolve_env()[1]]
    if missing:
        raise SystemExit(f"Error: missing API key env var for shard(s): {missing}")

    procs = []
    for spec in specs:
        _, api_key = spec.resolve_env()
        env = os.environ.copy()
        env["OPENAI_API_KEY"] = api_key
        log_path = args.shards_dir / f"{spec.name}.log"
        log_f = log_path.open("a", encoding="utf-8")
        proc = subprocess.Popen(build_shard_cmd(spec, args, for_display=False), stdout=log_f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        procs.append((spec, proc, log_f))
        print(f"Started shard [{spec.name}] pid={proc.pid} -> {args.shards_dir / f'{spec.name}.jsonl'}", flush=True)

    t0 = time.time()
    try:
        while True:
            alive, status_parts = 0, []
            for spec, proc, _ in procs:
                rc = proc.poll()
                p_cnt, _ = count_shard_rows(args.shards_dir / f"{spec.name}.jsonl")
                if rc is None:
                    alive += 1
                status_parts.append(f"{spec.name}:{p_cnt}/{args.per_teacher}({'RUN' if rc is None else f'EXIT({rc})'})")
            print(f"[{time.time()-t0:6.1f}s] " + " | ".join(status_parts), flush=True)
            if alive == 0:
                break
            time.sleep(30)
    finally:
        for _, _, log_f in procs:
            log_f.close()

    failed = [(spec.name, proc.returncode) for spec, proc, _ in procs if proc.returncode != 0]
    if failed:
        print(f"Shard failures (resumable): {failed}", file=sys.stderr)
        return 1
    print("All teacher shards finished cleanly.")
    return 0


def cmd_merge(args) -> int:
    shard_files = sorted(args.shards_dir.glob("*.jsonl"))
    if not shard_files:
        raise SystemExit(f"No shard JSONL files found under {args.shards_dir}")

    primary_by_id: dict[str, dict] = {}
    nt_by_parent: dict[str, list[dict]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    dup_dropped = total_raw_primary = 0

    for sf in shard_files:
        for row in _load_jsonl(sf):
            if row.get("mode") == "next_turn":
                nt_by_parent[parent_id(row["id"])].append(row)
            else:
                total_raw_primary += 1
                key = _norm_key(row["prompt"], row["completion"])
                if key in seen_pairs:
                    dup_dropped += 1
                    continue
                seen_pairs.add(key)
                primary_by_id[row["id"]] = row

    primaries = list(primary_by_id.values())
    merged_rows = []
    for row in primaries:
        merged_rows.append(row)
        merged_rows.extend(nt_by_parent.get(row["id"], []))
    _write_jsonl(args.merged_out, merged_rows)

    soft_warns = sum(1 for r in primaries if find_soft_warnings(r["completion"]))
    print(f"Merged {len(primaries)} primary ({dup_dropped} dups dropped, total {len(merged_rows)} rows), soft_warnings={soft_warns}")

    stem = args.merged_out.with_suffix("")
    return split_ambient(
        args.merged_out, args.seed_path,
        Path(f"{stem}_train.jsonl"), Path(f"{stem}_eval.jsonl"),
        args.merged_out.parent / "ambient_npc_gold_eval.jsonl",
        max_eval_parents=args.max_eval_parents,
    )


def cmd_ingest(args) -> int:
    src_path: Path = args.ingest
    if not src_path.exists():
        raise SystemExit(f"Input file not found: {src_path}")
    shard_name = (args.shard_name or args.teacher_name).strip()
    if not shard_name:
        raise SystemExit("--shard-name / --teacher-name must be non-empty")

    args.shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = args.shards_dir / f"{shard_name}.jsonl"
    seen_pairs: set[tuple[str, str]] = set()
    max_job_idx, existing_primary = -1, 0
    if shard_path.exists() and shard_path.stat().st_size > 0:
        for r in _load_jsonl(shard_path):
            if r.get("mode") != "next_turn":
                existing_primary += 1
                seen_pairs.add(_norm_key(r["prompt"], r["completion"]))
            m_id = re.search(r"_(\d{6})$", parent_id(r.get("id", "")))
            if m_id:
                max_job_idx = max(max_job_idx, int(m_id.group(1)))

    next_idx = max_job_idx + 1 if max_job_idx >= 0 else existing_primary
    raw_rows = _load_jsonl(src_path)
    rng = random.Random(0)
    new_primary = new_nt = dups = 0
    rejects: Counter[str] = Counter()

    with shard_path.open("a", encoding="utf-8") as fout:
        for row in raw_rows:
            prompt = row["prompt"]
            card = {"biome": row["biome"], "mode": row["mode"], "mood": row["mood"],
                    "cast": extract_cast_from_prompt(prompt), "prompt": prompt}
            ok, reason, clean_comp = validate_dialogue(card, row["completion"])
            if not ok:
                rejects[reason] += 1
                continue
            key = _norm_key(prompt, clean_comp)
            if key in seen_pairs:
                dups += 1
                continue
            seen_pairs.add(key)

            mood_low = row.get("mood", "").lower()
            register = row.get("register") or ("archaic" if ("archaic" in mood_low or "antiquated" in mood_low) else "standard")
            full = prompt + clean_comp
            primary_row = {
                "id": f"{args.id_prefix}_{row['biome'][:3]}_{next_idx:06d}",
                "split": "sft_only", "biome": row["biome"], "mode": row["mode"], "mood": row["mood"],
                "register": register, "teacher_model": args.teacher_name,
                "prompt": prompt, "completion": clean_comp,
                "prompt_bytes": len(prompt.encode("utf-8")),
                "completion_bytes": len(clean_comp.encode("utf-8")),
                "total_bytes": len(full.encode("utf-8")), "text": full,
            }
            assert primary_row["text"].isascii() and primary_row["total_bytes"] + 2 <= 2048
            nt_rows = derive_next_turn_rows(primary_row, rng)
            for nt in nt_rows:
                assert nt["text"].isascii() and nt["total_bytes"] + 2 <= 2048
            for out_r in [primary_row] + nt_rows:
                fout.write(json.dumps(out_r, ensure_ascii=True) + "\n")
            new_primary += 1
            new_nt += len(nt_rows)
            next_idx += 1

    print(f"Ingested {new_primary} primary + {new_nt} next_turn -> {shard_path} (dups={dups}, rejects={dict(rejects)})")
    return 1 if rejects else 0


def cmd_split(args) -> int:
    return split_ambient(
        args.input, args.gold_seed, args.out_train, args.out_eval,
        args.out_gold_eval, args.eval_frac, args.max_eval_parents, args.seed,
    )


def _add_mix_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--teachers", type=str, default="all")
    p.add_argument("--per-teacher", type=int, default=3750)
    p.add_argument("--qwen-workers", type=int, default=6)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--zai-base-url", type=str, default="")
    p.add_argument("--seed-path", type=Path, default=DEFAULT_SEED_PATH)
    p.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    p.add_argument("--merged-out", type=Path, default=DEFAULT_MERGED_OUT)
    p.add_argument("--max-eval-parents", type=int, default=260)


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-teacher ambient SFT pipeline & splitter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, fn, help_s in [
        ("plan", cmd_plan, "Print shard plan & env/disk status"),
        ("preflight", cmd_preflight, "Test 1 card per selected teacher"),
        ("run", cmd_run, "Launch selected teacher shards in parallel"),
        ("merge", cmd_merge, "Deduplicate, audit, and split shards"),
    ]:
        p = sub.add_parser(name, help=help_s)
        _add_mix_args(p)
        p.set_defaults(fn=fn)

    p = sub.add_parser("ingest", help="Normalize, validate, and ingest an external raw JSONL")
    _add_mix_args(p)
    p.add_argument("ingest", type=Path, help="Input raw JSONL path")
    p.add_argument("--teacher-name", type=str, default="external")
    p.add_argument("--id-prefix", type=str, default="ext")
    p.add_argument("--shard-name", type=str, default="")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("split", help="Biome-stratified parent-scene train/eval splitter")
    p.add_argument("--input", type=Path, default=Path("data/processed/sft/ambient_npc_2500.jsonl"))
    p.add_argument("--gold-seed", type=Path, default=DEFAULT_SEED_PATH)
    p.add_argument("--out-train", type=Path, default=Path("data/processed/sft/ambient_npc_2500_train.jsonl"))
    p.add_argument("--out-eval", type=Path, default=Path("data/processed/sft/ambient_npc_2500_eval.jsonl"))
    p.add_argument("--out-gold-eval", type=Path, default=Path("data/processed/sft/ambient_npc_gold_eval.jsonl"))
    p.add_argument("--eval-frac", type=float, default=0.05)
    p.add_argument("--max-eval-parents", type=int, default=0)
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(fn=cmd_split)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
