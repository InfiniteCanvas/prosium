#!/usr/bin/env python3
"""Single-pass stream audit and 98/2 packer for /mnt/cloud/gdrive/ai/ln_pretrain.jsonl.

Reads the source JSONL in strictly one sequential streaming pass (no random seeks),
collects schema/cleanliness/duplicate statistics, applies tools/collect/normalise.py,
builds a frozen series- or book-level 98/2 uint8 split under data/processed/v5cache/,
and extracts a frozen 64 KB (32 x 2048 B) probe buffer compatible with probe_abl.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "collect"))
from normalise import GROUPS, TABLE, normalise  # noqa: E402

DOC_SEP = b" "
SPLIT_SEED = 778899
MIN_DOC_BYTES = 2048

HTML_RE = re.compile(r"<(?:p|div|br|img)\b[^>]*>", re.IGNORECASE)
COPYRIGHT_RE = re.compile(
    r"(?:\bISBN[-\s:0-9X]{10,}|Copyright\s*(?:©|\(c\))|\bAll rights reserved\b)",
    re.IGNORECASE,
)
TOC_RE = re.compile(r"(?:^|\n)\s*Table of Contents\s*(?:\n|$)", re.IGNORECASE)
TL_NOTE_RE = re.compile(
    r"(?:\bTranslator'?s Note\b|\bTL Note\b|(?<!\w)T/N\s*:)",
    re.IGNORECASE,
)
ILLUS_RE = re.compile(
    r"(?:\[Illustration[^\]]*\]|<illustration\b[^>]*>)",
    re.IGNORECASE,
)
WS_RE = re.compile(r"\s+")


def _classify_codepoint(cp: int) -> str:
    if cp in TABLE:
        return "typography_table"
    if (0x3000 <= cp <= 0x9FFF) or (0xFF00 <= cp <= 0xFFEF) or (0xF900 <= cp <= 0xFAFF):
        return "cjk_kana_fullwidth"
    cat = unicodedata.category(chr(cp))
    if cat.startswith("L"):
        return "accented_or_nonlatin_letter"
    return "other"


def _top15(counter: Counter[int]) -> list[dict]:
    out = []
    for cp, count in counter.most_common(15):
        ch = chr(cp)
        out.append({
            "codepoint": f"U+{cp:04X}",
            "char": repr(ch),
            "name": unicodedata.name(ch, "UNKNOWN"),
            "category": _classify_codepoint(cp),
            "count": count,
        })
    return out


def _has_broken_wraps(text: str) -> bool:
    """Heuristic: >=10 interior single newlines where a lower/comma ends before lowercase."""
    lines = text.splitlines()
    if len(lines) < 20:
        return False
    wraps = 0
    for a, b in zip(lines, lines[1:]):
        a_s = a.rstrip()
        b_s = b.lstrip()
        if not a_s or not b_s:
            continue
        if (a_s[-1].islower() or a_s[-1] == ",") and b_s[0].islower():
            wraps += 1
            if wraps >= 10:
                return True
    return False


def _percentiles(vals: list[int]) -> dict:
    if not vals:
        return {"min": 0, "p50": 0, "p95": 0, "max": 0}
    arr = np.asarray(vals, dtype=np.int64)
    return {
        "min": int(arr.min()),
        "p50": int(np.percentile(arr, 50)),
        "p95": int(np.percentile(arr, 95)),
        "max": int(arr.max()),
    }


def _atomic_npy_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f".{path.stem}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _build_64k_probe(eval_docs: list[bytes], seed: int, n_windows: int = 32, block: int = 2048) -> np.ndarray:
    rng = random.Random(seed)
    eligible = [d for d in eval_docs if len(d) >= block]
    if not eligible:
        raise ValueError("No held-out eval document >= 2048 bytes for 64 KB probe.")
    chunks: list[bytes] = []
    for i in range(n_windows):
        doc = eligible[i % len(eligible)]
        max_start = len(doc) - block
        if max_start == 0:
            chunks.append(doc[:block])
            continue
        lo = min(1024, len(doc) // 4, max_start)
        hi = max_start
        start = rng.randint(lo, hi) if lo < hi else hi
        # Snap forward up to 128 bytes to a newline boundary if possible
        snap_end = min(len(doc), start + 128)
        nl = doc.find(b"\n", start, snap_end)
        if nl != -1 and nl + 1 <= max_start:
            start = nl + 1
        win = doc[start : start + block]
        assert len(win) == block
        chunks.append(win)
    buf = b"".join(chunks)
    assert len(buf) == n_windows * block
    return np.frombuffer(buf, dtype=np.uint8).copy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="/mnt/cloud/gdrive/ai/ln_pretrain.jsonl")
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--audit-out", default=str(ROOT / "runs/v15-prep/ln_epub_audit.json"))
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = ap.parse_args()

    inp = Path(args.inp)
    cache_dir = Path(args.cache_dir)
    audit_out = Path(args.audit_out)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng_excerpt = random.Random(args.seed)

    malformed = 0
    total_records = 0
    skipped_short = 0
    top_keys: set[str] = set()
    meta_keys: set[str] = set()
    raw_lengths: list[int] = []
    norm_lengths: list[int] = []

    raw_total_chars = 0
    raw_nonascii_chars = 0
    raw_nonascii_bytes = 0
    raw_cp_counts: Counter[int] = Counter()
    raw_cat_counts: Counter[str] = Counter()

    norm_total_chars = 0
    norm_nonascii_chars = 0
    norm_nonascii_bytes = 0
    norm_cp_counts: Counter[int] = Counter()
    norm_cat_counts: Counter[str] = Counter()

    boilerplate_counts = Counter()
    excerpts_reservoir: list[dict] = []

    exact_hashes: set[bytes] = set()
    opening_map: dict[bytes, tuple[str, int]] = {}
    near_map: dict[tuple[bytes, bytes], int] = {}
    unique_docs: list[tuple[str, str, bytes] | None] = []
    exact_dups = 0
    opening_collisions = 0
    near_dups = 0
    near_dup_samples: list[dict] = []
    opening_collision_samples: list[dict] = []

    with open(inp, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                malformed += 1
                continue
            total_records += 1
            top_keys.update(rec.keys())
            meta = rec.get("meta")
            if isinstance(meta, dict):
                meta_keys.update(meta.keys())

            doc_id = str(rec.get("id") or f"doc_{line_idx}")
            title = str(rec.get("title") or "")
            text = rec.get("text") or ""
            raw_b = text.encode("utf-8", errors="replace")
            raw_len = len(raw_b)
            raw_lengths.append(raw_len)
            raw_total_chars += len(text)

            # Raw non-ASCII audit
            for ch in text:
                cp = ord(ch)
                if cp >= 128:
                    raw_nonascii_chars += 1
                    raw_nonascii_bytes += len(ch.encode("utf-8"))
                    raw_cp_counts[cp] += 1
                    raw_cat_counts[_classify_codepoint(cp)] += 1

            # Boilerplate / artifact checks
            if HTML_RE.search(text):
                boilerplate_counts["html_tags"] += 1
            if COPYRIGHT_RE.search(text):
                boilerplate_counts["copyright_isbn"] += 1
            if TOC_RE.search(text):
                boilerplate_counts["toc"] += 1
            if TL_NOTE_RE.search(text):
                boilerplate_counts["translator_note"] += 1
            if ILLUS_RE.search(text):
                boilerplate_counts["illustration_placeholder"] += 1
            if _has_broken_wraps(text):
                boilerplate_counts["broken_line_wraps"] += 1

            # Reservoir sample 3 deterministic raw excerpts in one pass
            mid = max(0, len(text) // 2 - 200)
            cand_excerpt = {
                "record_index": total_records - 1,
                "id": doc_id,
                "title": title,
                "raw_bytes": raw_len,
                "start_excerpt": text[:400],
                "mid_excerpt": text[mid : mid + 400],
            }
            if len(excerpts_reservoir) < 3:
                excerpts_reservoir.append(cand_excerpt)
            else:
                j = rng_excerpt.randrange(total_records)
                if j < 3:
                    excerpts_reservoir[j] = cand_excerpt

            # Normalize
            norm_text = normalise(text)
            norm_b = norm_text.encode("utf-8")
            if len(norm_b) < MIN_DOC_BYTES:
                skipped_short += 1
                continue

            norm_lengths.append(len(norm_b))
            norm_total_chars += len(norm_text)
            for ch in norm_text:
                cp = ord(ch)
                if cp >= 128:
                    norm_nonascii_chars += 1
                    norm_nonascii_bytes += len(ch.encode("utf-8"))
                    norm_cp_counts[cp] += 1
                    norm_cat_counts[_classify_codepoint(cp)] += 1

            exact_h = hashlib.blake2b(norm_b, digest_size=16).digest()
            if exact_h in exact_hashes:
                exact_dups += 1
                continue

            stripped = norm_text.strip()
            near_key = None
            open_h = None
            if len(stripped) >= 1024:
                opening = WS_RE.sub(" ", stripped[:1024].lower())[:512].encode("utf-8")
                mid_s = len(stripped) // 2
                middle = WS_RE.sub(" ", stripped[mid_s : mid_s + 1024].lower())[:512].encode("utf-8")
                open_h = hashlib.blake2b(opening, digest_size=16).digest()
                mid_h = hashlib.blake2b(middle, digest_size=16).digest()
                if open_h in opening_map:
                    opening_collisions += 1
                    if len(opening_collision_samples) < 10:
                        oid, ob = opening_map[open_h]
                        opening_collision_samples.append({
                            "first_id": oid,
                            "first_bytes": ob,
                            "colliding_id": doc_id,
                            "colliding_bytes": len(norm_b),
                        })
                else:
                    opening_map[open_h] = (doc_id, len(norm_b))
                near_key = (open_h, mid_h)
                if near_key in near_map:
                    prev_idx = near_map[near_key]
                    prev_entry = unique_docs[prev_idx]
                    assert prev_entry is not None
                    prev_group, prev_id, prev_b = prev_entry
                    near_dups += 1
                    if len(norm_b) > len(prev_b):
                        group_key = doc_id.split("/")[0].strip() if "/" in doc_id else doc_id
                        unique_docs[prev_idx] = (group_key, doc_id, norm_b)
                        exact_hashes.add(exact_h)
                        if len(near_dup_samples) < 15:
                            near_dup_samples.append({
                                "kept_id": doc_id,
                                "kept_bytes": len(norm_b),
                                "dropped_id": prev_id,
                                "dropped_bytes": len(prev_b),
                            })
                    else:
                        if len(near_dup_samples) < 15:
                            near_dup_samples.append({
                                "kept_id": prev_id,
                                "kept_bytes": len(prev_b),
                                "dropped_id": doc_id,
                                "dropped_bytes": len(norm_b),
                            })
                    continue

            exact_hashes.add(exact_h)
            group_key = doc_id.split("/")[0].strip() if "/" in doc_id else doc_id
            idx = len(unique_docs)
            unique_docs.append((group_key, doc_id, norm_b))
            if near_key is not None:
                near_map[near_key] = idx

    kept_docs = [d for d in unique_docs if d is not None]
    total_dedup_bytes = sum(len(d[2]) for d in kept_docs)

    # Check series-level vs book-level split criterion
    by_group: dict[str, list[tuple[str, bytes]]] = {}
    for g, doc_id, b in kept_docs:
        by_group.setdefault(g, []).append((doc_id, b))
    group_bytes = {g: sum(len(b) for _, b in items) for g, items in by_group.items()}
    max_group_share = max(group_bytes.values()) / max(total_dedup_bytes, 1)

    if len(by_group) >= 50 and max_group_share < 0.05:
        split_level = "series"
        unit_map = by_group
    else:
        split_level = "book"
        unit_map = {doc_id: [(doc_id, b)] for _, doc_id, b in kept_docs}

    units = sorted(unit_map.keys())
    rng_split = random.Random(args.seed)
    rng_split.shuffle(units)

    target_eval = 0.02 * total_dedup_bytes
    eval_units: list[str] = []
    eval_bytes_acc = 0
    for u in units:
        u_bytes = sum(len(b) for _, b in unit_map[u])
        if eval_bytes_acc + u_bytes < target_eval:
            eval_units.append(u)
            eval_bytes_acc += u_bytes
        else:
            if abs((eval_bytes_acc + u_bytes) - target_eval) < abs(eval_bytes_acc - target_eval):
                eval_units.append(u)
                eval_bytes_acc += u_bytes
            break

    eval_unit_set = set(eval_units)
    train_units = [u for u in units if u not in eval_unit_set]

    assert set(train_units).isdisjoint(eval_unit_set)

    train_items = [item for u in train_units for item in unit_map[u]]
    eval_items = [item for u in eval_units for item in unit_map[u]]
    train_ids = {doc_id for doc_id, _ in train_items}
    eval_ids = {doc_id for doc_id, _ in eval_items}
    assert train_ids.isdisjoint(eval_ids)

    rng_split.shuffle(train_items)
    rng_split.shuffle(eval_items)

    train_doc_bytes = [b for _, b in train_items]
    eval_doc_bytes = [b for _, b in eval_items]

    train_joined = DOC_SEP.join(train_doc_bytes)
    eval_joined = DOC_SEP.join(eval_doc_bytes)
    train_arr = np.frombuffer(train_joined, dtype=np.uint8).copy()
    eval_arr = np.frombuffer(eval_joined, dtype=np.uint8).copy()
    probe_64k_arr = _build_64k_probe(eval_doc_bytes, seed=args.seed, n_windows=32, block=2048)

    train_out = cache_dir / "ln_epub_train.npy"
    eval_out = cache_dir / "ln_epub_eval.npy"
    probe_out = cache_dir / "ln_epub_eval_64k.npy"

    _atomic_npy_save(train_out, train_arr)
    _atomic_npy_save(eval_out, eval_arr)
    _atomic_npy_save(probe_out, probe_64k_arr)

    elapsed = time.time() - t0
    raw_total_bytes = sum(raw_lengths)
    audit = {
        "source": str(inp),
        "elapsed_s": round(elapsed, 2),
        "seed": args.seed,
        "schema": {
            "top_keys": sorted(top_keys),
            "meta_keys": sorted(meta_keys),
        },
        "records": {
            "total": total_records,
            "malformed": malformed,
            "skipped_short_lt_2048": skipped_short,
            "exact_dups_dropped": exact_dups,
            "opening_512_collisions": opening_collisions,
            "near_dups_dropped": near_dups,
            "unique_kept": len(kept_docs),
            "unique_series": len(by_group),
            "max_series_byte_share": round(max_group_share, 5),
        },
        "bytes": {
            "raw_utf8_total": raw_total_bytes,
            "dedup_norm_utf8_total": total_dedup_bytes,
            "raw_doc_percentiles": _percentiles(raw_lengths),
            "norm_doc_percentiles": _percentiles(norm_lengths),
        },
        "non_ascii_raw": {
            "chars": raw_nonascii_chars,
            "char_share_pct": round(100.0 * raw_nonascii_chars / max(raw_total_chars, 1), 4),
            "utf8_bytes": raw_nonascii_bytes,
            "byte_share_pct": round(100.0 * raw_nonascii_bytes / max(raw_total_bytes, 1), 4),
            "by_category": dict(raw_cat_counts),
            "top_15": _top15(raw_cp_counts),
        },
        "non_ascii_after_normalise": {
            "chars": norm_nonascii_chars,
            "char_share_pct": round(100.0 * norm_nonascii_chars / max(norm_total_chars, 1), 4),
            "utf8_bytes": norm_nonascii_bytes,
            "byte_share_pct": round(100.0 * norm_nonascii_bytes / max(sum(norm_lengths), 1), 4),
            "by_category": dict(norm_cat_counts),
            "top_15": _top15(norm_cp_counts),
        },
        "boilerplate_doc_hits": dict(boilerplate_counts),
        "opening_collision_samples": opening_collision_samples,
        "near_dup_samples": near_dup_samples,
        "split": {
            "level": split_level,
            "n_train_units": len(train_units),
            "n_eval_units": len(eval_units),
            "n_train_docs": len(train_items),
            "n_eval_docs": len(eval_items),
            "train_bytes": int(train_arr.nbytes),
            "eval_bytes": int(eval_arr.nbytes),
            "eval_share_pct": round(100.0 * eval_arr.nbytes / max(train_arr.nbytes + eval_arr.nbytes, 1), 3),
            "eval_64k_bytes": int(probe_64k_arr.nbytes),
            "eval_units": sorted(eval_units),
            "outputs": {
                "train_npy": str(train_out),
                "eval_npy": str(eval_out),
                "eval_64k_npy": str(probe_out),
            },
        },
        "excerpts": excerpts_reservoir,
    }
    audit_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Packed {len(kept_docs)} unique docs ({len(by_group)} series) in {elapsed:.1f}s")
    print(f"  split_level={split_level} | train={len(train_items)} docs ({train_arr.nbytes:,} B) | "
          f"eval={len(eval_items)} docs ({eval_arr.nbytes:,} B, {audit['split']['eval_share_pct']}%) | "
          f"64k={probe_64k_arr.nbytes:,} B")
    print(f"  dups: exact={exact_dups}, near={near_dups}, short_skipped={skipped_short}, malformed={malformed}")
    print(f"  wrote audit to {audit_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
