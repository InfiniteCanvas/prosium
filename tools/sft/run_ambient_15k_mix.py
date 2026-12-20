#!/usr/bin/env python3
"""Multi-teacher 15k ambient NPC SFT orchestrator, preflight verifier, and merger.

Splits 15,000 primary dark-fantasy ambient scenes across four frontier teacher shards
(3,750 each by default) to avoid single-teacher phrasing tics:
  - qwen4   : qwen4-max               (Qwen Token Plan)
  - deepseek: deepseek-v4.1-flash-1214 (Qwen Token Plan)
  - minimax : MiniMax-M4              (MiniMax API)
  - glm     : glm-5.4                 (Z.AI API)

Pure Python standard library only. Never prints secret API keys.

Examples:
  # Offline inspection (zero network calls):
  uv run --no-sync python tools/sft/run_ambient_15k_mix.py --plan

  # After 22:00 quota reset — verify all 4 endpoints on 1 card each:
  uv run --no-sync python tools/sft/run_ambient_15k_mix.py --preflight

  # Run all 4 shards in parallel (resumable):
  uv run --no-sync python tools/sft/run_ambient_15k_mix.py --run

  # Deduplicate, audit, and split into 15k train/eval/gold JSONLs:
  uv run --no-sync python tools/sft/run_ambient_15k_mix.py --merge
"""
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
    if not minimax_host.endswith("/v1"):
        minimax_url = f"{minimax_host}/v1"
    else:
        minimax_url = minimax_host

    zai_url = (args.zai_base_url or os.environ.get("ZAI_BASE_URL", DEFAULT_ZAI_URL)).strip().rstrip("/")

    return {
        "qwen4": ShardSpec(
            name="qwen4",
            model="qwen4-max",
            base_url=DEFAULT_QWEN_URL,
            env_vars=("QWEN_TOKEN_PLAN_API_KEY",),
            id_prefix="q4m",
            seed_rng=10001,
            workers=args.qwen_workers,
            max_tokens=512,
            no_thinking=True,
        ),
        "deepseek": ShardSpec(
            name="deepseek",
            model="deepseek-v4.1-flash-1214",
            base_url=DEFAULT_QWEN_URL,
            env_vars=("QWEN_TOKEN_PLAN_API_KEY",),
            id_prefix="dsv4",
            seed_rng=20002,
            workers=args.qwen_workers,
            max_tokens=512,
            no_thinking=True,
        ),
        "minimax": ShardSpec(
            name="minimax",
            model="MiniMax-M4",
            base_url=minimax_url,
            env_vars=("MINIMAX_API_KEY", "MINIMAX_TOKEN"),
            id_prefix="mm4",
            seed_rng=30003,
            workers=4,
            max_tokens=2048,
            reasoning_effort="low",
        ),
        "glm": ShardSpec(
            name="glm",
            model="glm-5.4",
            base_url=zai_url,
            env_vars=("ZAI_API_KEY",),
            id_prefix="glm54",
            seed_rng=40004,
            workers=4,
            max_tokens=2048,
            thinking_enabled=True,
            reasoning_effort="low",
        ),
    }


def parse_selected_teachers(raw: str, available: dict[str, ShardSpec]) -> list[ShardSpec]:
    if raw.strip().lower() == "all":
        return list(available.values())
    names = [x.strip().lower() for x in raw.split(",") if x.strip()]
    bad = [n for n in names if n not in available]
    if bad:
        raise SystemExit(f"Unknown teacher shard(s): {bad}. Valid choices: {list(available)}")
    return [available[n] for n in names]


def count_shard_rows(path: Path) -> tuple[int, int]:
    if not path.exists() or path.stat().st_size == 0:
        return 0, 0
    primary = 0
    next_turn = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("mode") == "next_turn":
            next_turn += 1
        else:
            primary += 1
    return primary, next_turn


def build_shard_cmd(spec: ShardSpec, args: argparse.Namespace, for_display: bool = False) -> list[str]:
    out_path = args.shards_dir / f"{spec.name}.jsonl"
    cmd = [
        sys.executable,
        str(SFT_DIR / "gen_prosium_ambient.py"),
        "--seed",
        str(args.seed_path),
        "--out",
        str(out_path),
        "--base-url",
        spec.base_url,
        "--model",
        spec.model,
        "--count",
        str(args.per_teacher),
        "--workers",
        str(spec.workers),
        "--temperature",
        str(args.temperature),
        "--max-tokens",
        str(spec.max_tokens),
        "--id-prefix",
        spec.id_prefix,
        "--seed-rng",
        str(spec.seed_rng),
        "--derive-next-turn",
        "--resume",
    ]
    if spec.no_thinking:
        cmd.append("--no-thinking")
    if spec.thinking_enabled:
        cmd.append("--thinking-enabled")
    if spec.reasoning_effort:
        cmd.extend(["--reasoning-effort", spec.reasoning_effort])
    if for_display:
        env_hint = " / ".join(f"${v}" for v in spec.env_vars)
        return [f"OPENAI_API_KEY={env_hint}"] + cmd
    return cmd


def mode_plan(specs: list[ShardSpec], all_specs: dict[str, ShardSpec], args: argparse.Namespace) -> int:
    print(f"=== 15k Multi-Teacher Ambient SFT Plan (per_teacher={args.per_teacher}, total={args.per_teacher * len(specs)}) ===")
    print(f"Seeds:      {args.seed_path}")
    print(f"Shards dir: {args.shards_dir}")
    print(f"Merged out: {args.merged_out}\n")
    for spec in specs:
        found_var, _ = spec.resolve_env()
        env_status = f"SET ({found_var})" if found_var else f"MISSING ({'/'.join(spec.env_vars)})"
        shard_file = args.shards_dir / f"{spec.name}.jsonl"
        p_cnt, nt_cnt = count_shard_rows(shard_file)
        print(f"[{spec.name}] model={spec.model} | env={env_status} | disk={p_cnt}/{args.per_teacher} primary (+{nt_cnt} next_turn)")
        print("  " + " ".join(build_shard_cmd(spec, args, for_display=True)))
    if args.shards_dir.exists():
        extras = [
            sf for sf in sorted(args.shards_dir.glob("*.jsonl"))
            if sf.stem not in all_specs
        ]
        if extras:
            print("\nExtra ingested shards:")
            for sf in extras:
                p_cnt, nt_cnt = count_shard_rows(sf)
                print(f"[extra: {sf.stem}] file={sf} | disk={p_cnt} primary (+{nt_cnt} next_turn, {p_cnt + nt_cnt} total)")
    return 0


def mode_preflight(specs: list[ShardSpec], args: argparse.Namespace) -> int:
    all_seeds = [json.loads(l) for l in args.seed_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    seeds_by_biome: dict[str, list[dict]] = defaultdict(list)
    for s in all_seeds:
        seeds_by_biome[s["biome"]].append(s)

    rng = random.Random(9001)
    biomes = list(BIOME_SPECS.keys())
    card = build_scenario_card(rng, biomes[0], single_bark=False)
    msgs = build_messages(card, seeds_by_biome, all_seeds, rng)

    print(f"=== Preflight Check ({len(specs)} teachers, 1 card each) ===")
    failures = 0
    for spec in specs:
        found_var, api_key = spec.resolve_env()
        if not api_key:
            print(f"[{spec.name}] FAIL: missing env var {'/'.join(spec.env_vars)}")
            failures += 1
            continue
        t0 = time.perf_counter()
        try:
            raw = call_teacher(
                base_url=spec.base_url,
                api_key=api_key,
                model=spec.model,
                messages=msgs,
                temperature=args.temperature,
                max_tokens=spec.max_tokens,
                timeout=60,
                no_thinking=spec.no_thinking,
                reasoning_effort=spec.reasoning_effort or None,
                thinking_enabled=spec.thinking_enabled,
            )
            dt = time.perf_counter() - t0
            ok, reason, clean = validate_dialogue(card, raw)
            first_line = clean.splitlines()[0] if clean else ""
            if ok:
                print(f"[{spec.name}] PASS ({dt:.2f}s) {spec.model}: {first_line[:110]}")
            else:
                print(f"[{spec.name}] WARN ({dt:.2f}s) HTTP OK but validator={reason}: {first_line[:110]}")
                failures += 1
        except urllib.error.HTTPError as exc:
            dt = time.perf_counter() - t0
            print(f"[{spec.name}] FAIL ({dt:.2f}s) HTTP {exc.code} at {spec.base_url}")
            failures += 1
        except Exception as exc:
            dt = time.perf_counter() - t0
            print(f"[{spec.name}] FAIL ({dt:.2f}s) {type(exc).__name__} at {spec.base_url}")
            failures += 1
    return 1 if failures else 0


def mode_run(specs: list[ShardSpec], args: argparse.Namespace) -> int:
    args.shards_dir.mkdir(parents=True, exist_ok=True)
    missing = [s.name for s in specs if not s.resolve_env()[1]]
    if missing:
        raise SystemExit(f"Error: missing API key env var for shard(s): {missing}")

    procs: list[tuple[ShardSpec, subprocess.Popen, object]] = []
    for spec in specs:
        _, api_key = spec.resolve_env()
        cmd = build_shard_cmd(spec, args, for_display=False)
        env = os.environ.copy()
        env["OPENAI_API_KEY"] = api_key
        log_path = args.shards_dir / f"{spec.name}.log"
        log_f = log_path.open("a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        procs.append((spec, proc, log_f))
        print(f"Started shard [{spec.name}] pid={proc.pid} -> {args.shards_dir / f'{spec.name}.jsonl'} (log: {log_path})", flush=True)

    t0 = time.time()
    try:
        while True:
            alive = 0
            status_parts = []
            for spec, proc, _ in procs:
                rc = proc.poll()
                p_cnt, nt_cnt = count_shard_rows(args.shards_dir / f"{spec.name}.jsonl")
                state = "RUN" if rc is None else f"EXIT({rc})"
                if rc is None:
                    alive += 1
                status_parts.append(f"{spec.name}:{p_cnt}/{args.per_teacher}({state})")
            print(f"[{time.time()-t0:6.1f}s] " + " | ".join(status_parts), flush=True)
            if alive == 0:
                break
            time.sleep(30)
    finally:
        for _, _, log_f in procs:
            log_f.close()

    failed = [(spec.name, proc.returncode) for spec, proc, _ in procs if proc.returncode != 0]
    if failed:
        print(f"Shard failures (resumable with --run): {failed}", file=sys.stderr)
        return 1
    print("All teacher shards finished cleanly.")
    return 0


def _norm_key(prompt: str, completion: str) -> tuple[str, str]:
    p = re.sub(r"\s+", " ", prompt.strip())
    c = re.sub(r"\s+", " ", completion.strip())
    return p, c


def mode_merge(args: argparse.Namespace) -> int:
    shard_files = sorted(args.shards_dir.glob("*.jsonl"))
    if not shard_files:
        raise SystemExit(f"No shard JSONL files found under {args.shards_dir}")

    primary_by_id: dict[str, dict] = {}
    nt_by_parent: dict[str, list[dict]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    dup_dropped = 0
    total_raw_primary = 0

    for sf in shard_files:
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("mode") == "next_turn":
                pid = re.sub(r"_nt\d+$", "", row["id"])
                nt_by_parent[pid].append(row)
            else:
                total_raw_primary += 1
                key = _norm_key(row["prompt"], row["completion"])
                if key in seen_pairs:
                    dup_dropped += 1
                    continue
                seen_pairs.add(key)
                primary_by_id[row["id"]] = row

    merged_rows: list[dict] = []
    primaries = list(primary_by_id.values())
    for row in primaries:
        merged_rows.append(row)
        merged_rows.extend(nt_by_parent.get(row["id"], []))

    args.merged_out.parent.mkdir(parents=True, exist_ok=True)
    with args.merged_out.open("w", encoding="utf-8") as fout:
        for r in merged_rows:
            fout.write(json.dumps(r, ensure_ascii=True) + "\n")

    # Quality audit on surviving primary scenes
    teacher_counts = Counter(r.get("teacher_model", "unknown") for r in primaries)
    biome_counts = Counter(r["biome"] for r in primaries)
    mode_counts = Counter(r["mode"] for r in primaries)
    archaic_cnt = sum(
        1 for r in primaries
        if r.get("register") == "archaic" or "archaic" in r.get("mood", "") or "antiquated" in r.get("mood", "")
    )
    titled_cnt = sum(
        1 for r in primaries
        if any(" " in name for name in extract_cast_from_prompt(r["prompt"]))
    )
    openers: Counter[str] = Counter()
    currency_counts: Counter[str] = Counter()
    num_counts: Counter[str] = Counter()
    soft_warns = 0
    for r in primaries:
        comp = r["completion"]
        if find_soft_warnings(comp):
            soft_warns += 1
        for ln in comp.splitlines():
            if ': "' in ln:
                q = ln.split(': "', 1)[1].strip('"')
                w = " ".join(q.split()[:2])
                if w:
                    openers[w] += 1
        low = comp.lower()
        for cur in CURRENCIES:
            if re.search(rf"\b{cur}\b", low):
                currency_counts[cur] += 1
        for m in re.findall(r"\b\d+\b", comp):
            num_counts[m] += 1

    print(f"\n=== Merged 15k Ambient Audit ({args.merged_out}) ===")
    print(f"Primary scenes: {len(primaries)} kept (raw={total_raw_primary}, dedup_dropped={dup_dropped})")
    print(f"Total rows (incl. next_turn): {len(merged_rows)}")
    print(f"Modes:         {dict(mode_counts)}")
    print(f"Teachers:      {dict(teacher_counts)}")
    print(f"Biomes ({len(biome_counts)}): min={min(biome_counts.values()) if biome_counts else 0}, max={max(biome_counts.values()) if biome_counts else 0}")
    print(f"Archaic scenes:{archaic_cnt} ({archaic_cnt / max(len(primaries), 1) * 100:.1f}%)")
    print(f"Titled cast:   {titled_cnt} ({titled_cnt / max(len(primaries), 1) * 100:.1f}%)")
    print(f"Soft warnings: {soft_warns} ({soft_warns / max(len(primaries), 1) * 100:.2f}%)")
    print(f"Top-10 open 2g:{openers.most_common(10)}")
    print(f"Currencies:    {dict(currency_counts)}")
    print(f"Top-10 digits: {num_counts.most_common(10)}")

    stem = args.merged_out.with_suffix("")
    out_train = Path(f"{stem}_train.jsonl")
    out_eval = Path(f"{stem}_eval.jsonl")
    out_gold = args.merged_out.parent / "ambient_npc_gold_eval.jsonl"
    split_cmd = [
        sys.executable,
        str(SFT_DIR / "split_ambient_sft.py"),
        "--input",
        str(args.merged_out),
        "--gold-seed",
        str(args.seed_path),
        "--out-train",
        str(out_train),
        "--out-eval",
        str(out_eval),
        "--out-gold-eval",
        str(out_gold),
        "--max-eval-parents",
        str(args.max_eval_parents),
    ]
    print("\nRunning splitter:", " ".join(split_cmd), flush=True)
    subprocess.run(split_cmd, check=True, cwd=ROOT)
    return 0


def mode_ingest(args: argparse.Namespace) -> int:
    src_path: Path = args.ingest
    if not src_path.exists():
        raise SystemExit(f"Input file not found: {src_path}")

    shard_name = (args.shard_name or args.teacher_name).strip()
    if not shard_name:
        raise SystemExit("--shard-name / --teacher-name must be non-empty")

    args.shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = args.shards_dir / f"{shard_name}.jsonl"

    seen_pairs: set[tuple[str, str]] = set()
    max_job_idx = -1
    existing_primary = 0
    existing_nt = 0
    if shard_path.exists() and shard_path.stat().st_size > 0:
        for line in shard_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("mode") == "next_turn":
                existing_nt += 1
            else:
                existing_primary += 1
                seen_pairs.add(_norm_key(r["prompt"], r["completion"]))
            m_id = re.search(r"_(\d{6})$", re.sub(r"_nt\d+$", "", r.get("id", "")))
            if m_id:
                max_job_idx = max(max_job_idx, int(m_id.group(1)))

    next_idx = max_job_idx + 1 if max_job_idx >= 0 else existing_primary
    raw_rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    rng = random.Random(0)
    new_primary = 0
    new_nt = 0
    dups = 0
    rejects: Counter[str] = Counter()
    soft_warns: Counter[str] = Counter()

    with shard_path.open("a", encoding="utf-8") as fout:
        for row in raw_rows:
            prompt = row["prompt"]
            cast = extract_cast_from_prompt(prompt)
            card = {
                "biome": row["biome"],
                "mode": row["mode"],
                "mood": row["mood"],
                "cast": cast,
                "prompt": prompt,
            }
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
            register = row.get("register") or (
                "archaic" if ("archaic" in mood_low or "antiquated" in mood_low) else "standard"
            )
            full = prompt + clean_comp
            primary_row = {
                "id": f"{args.id_prefix}_{row['biome'][:3]}_{next_idx:06d}",
                "split": "sft_only",
                "biome": row["biome"],
                "mode": row["mode"],
                "mood": row["mood"],
                "register": register,
                "teacher_model": args.teacher_name,
                "prompt": prompt,
                "completion": clean_comp,
                "prompt_bytes": len(prompt.encode("utf-8")),
                "completion_bytes": len(clean_comp.encode("utf-8")),
                "total_bytes": len(full.encode("utf-8")),
                "text": full,
            }
            assert primary_row["text"].isascii(), f"Non-ASCII row after normalization: {primary_row['id']}"
            assert primary_row["total_bytes"] + 2 <= 2048, f"Row exceeds 2046B: {primary_row['id']}"

            nt_rows = derive_next_turn_rows(primary_row, rng)
            for nt in nt_rows:
                assert nt["text"].isascii(), f"Non-ASCII derived row: {nt['id']}"
                assert nt["total_bytes"] + 2 <= 2048, f"Derived row exceeds 2046B: {nt['id']}"

            fout.write(json.dumps(primary_row, ensure_ascii=True) + "\n")
            for nt in nt_rows:
                fout.write(json.dumps(nt, ensure_ascii=True) + "\n")

            for w in find_soft_warnings(clean_comp):
                soft_warns[w] += 1
            new_primary += 1
            new_nt += len(nt_rows)
            next_idx += 1

    tot_p, tot_nt = count_shard_rows(shard_path)
    print(f"=== Ingested {src_path} -> {shard_path} ===")
    print(f"Input rows:     {len(raw_rows)}")
    print(f"New ingested:   {new_primary} primary + {new_nt} derived next_turn = {new_primary + new_nt} rows")
    print(f"Skipped:        dups={dups}, rejects={dict(rejects)}")
    print(f"Soft warnings:  {dict(soft_warns)}")
    print(f"Shard total:    {tot_p} primary + {tot_nt} next_turn = {tot_p + tot_nt} rows")
    return 1 if rejects else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Orchestrate 15k multi-teacher ambient NPC SFT generation.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Print shard plan & env/disk status (zero network calls)")
    mode.add_argument("--preflight", action="store_true", help="Test 1 card per selected teacher endpoint")
    mode.add_argument("--run", action="store_true", help="Launch selected teacher shards in parallel (--resume)")
    mode.add_argument("--merge", action="store_true", help="Deduplicate, audit, and split shards into 15k train/eval")
    mode.add_argument("--ingest", type=Path, help="Normalize, validate, and ingest an external raw JSONL into shards_dir")

    ap.add_argument("--teachers", type=str, default="all", help="all or comma-separated: qwen4,deepseek,minimax,glm")
    ap.add_argument("--per-teacher", type=int, default=3750, help="Primary scenes per teacher shard")
    ap.add_argument("--qwen-workers", type=int, default=6, help="Workers for each Qwen Token Plan shard")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--zai-base-url", type=str, default="", help=f"Override Z.AI base URL (default {DEFAULT_ZAI_URL})")
    ap.add_argument("--seed-path", type=Path, default=DEFAULT_SEED_PATH)
    ap.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    ap.add_argument("--merged-out", type=Path, default=DEFAULT_MERGED_OUT)
    ap.add_argument("--max-eval-parents", type=int, default=260)
    ap.add_argument("--teacher-name", type=str, default="external", help="teacher_model tag for --ingest")
    ap.add_argument("--id-prefix", type=str, default="ext", help="ID prefix for --ingest (e.g. 'gem')")
    ap.add_argument("--shard-name", type=str, default="", help="Output shard filename stem for --ingest (defaults to --teacher-name)")
    args = ap.parse_args()

    available = build_shard_specs(args)
    specs = parse_selected_teachers(args.teachers, available)

    if args.plan:
        return mode_plan(specs, available, args)
    if args.preflight:
        return mode_preflight(specs, args)
    if args.run:
        return mode_run(specs, args)
    if args.merge:
        return mode_merge(args)
    if args.ingest is not None:
        return mode_ingest(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
