#!/usr/bin/env python3
"""Collect a code and a mathematics corpus for the v3 data mix.

Both sources stream: nothing is held beyond one shard, and the normalisation table is the
project's own (`tools/collect/normalise.py`), so curly quotes and typographic conventions
do not become a style signal that exists only in this part of the mix.

Sources, and why these:
  code  codeparrot/codeparrot-clean - ungated, JSON.gz shards of permissively licensed
        GitHub Python. `bigcode/the-stack-smol` is gated and needs an HF token.
  math  open-web-math/open-web-math - ODC-By, one parquet shard per file, 114 shards.

Writes `{id, text, source}` JSONL, which is the shape `MixedCorpus` already reads.

    uv run python tools/collect/fetch_codemath.py --code-gb 6 --math-gb 4
    ... --dry-run          # resolve and report sizes without downloading

Resume is automatic: ids already in the output file are skipped.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/collect"))
from normalise import normalise  # noqa: E402

UA = "prosium-datacollect/0.1"
CODE_REPO = "codeparrot/codeparrot-clean"
CODE_SHARD = "file-{i:012d}.json.gz"
MATH_REPO = "open-web-math/open-web-math"
MATH_SHARD = "data/train-{i:05d}-of-00114-{h}.parquet"


def hf_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def math_shard_name(i: int) -> str:
    """open-web-math names every shard with its own hash suffix; ask the API for it."""
    url = f"https://huggingface.co/api/datasets/{MATH_REPO}/tree/main/data"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        entries = json.load(r)
    files = [e["path"] for e in entries if e["path"].endswith(".parquet")]
    files.sort()
    if i >= len(files):
        raise SystemExit(f"only {len(files)} math shards")
    return files[i]


def already(out: Path) -> set[str]:
    seen: set[str] = set()
    if not out.exists():
        return seen
    with out.open(encoding="utf-8") as f:
        for line in f:
            try:
                seen.add(json.loads(line)["id"])
            except Exception:
                continue
    return seen


def write_record(f, ident: str, text: str, source: str) -> int:
    b = normalise(text).encode("utf-8")
    if len(b) < 2048:
        return 0
    f.write(json.dumps({"id": ident, "text": b.decode("utf-8", "ignore"),
                        "source": source}) + "\n")
    return len(b)


def stream_code(out: Path, target: int, verbose: bool) -> int:
    seen = already(out)
    total = 0
    with out.open("a", encoding="utf-8") as f:
        i = 1
        while total < target:
            name = CODE_SHARD.format(i=i)
            url = hf_url(CODE_REPO, name)
            if verbose:
                print(f"code shard {name} (have {total/1e9:.2f} GB)", flush=True)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = r.read()
            except Exception as e:
                print(f"  skipped {name}: {e}", flush=True)
                i += 1
                if i > 60:
                    break
                continue
            try:
                buf = gzip.decompress(raw)
            except Exception as e:
                print(f"  not gzip {name}: {e}", flush=True)
                i += 1
                continue
            n_before = total
            for line in buf.decode("utf-8", "ignore").splitlines():
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                ident = "c-" + hashlib.sha1(
                    (rec.get("repo_name", "") + rec.get("path", "") +
                     str(rec.get("copies", ""))).encode()).hexdigest()[:20]
                if ident in seen:
                    continue
                seen.add(ident)
                total += write_record(f, ident, rec.get("content") or "", "code")
                if total >= target:
                    break
            f.flush()
            if verbose:
                print(f"  +{(total - n_before)/1e9:.2f} GB -> {total/1e9:.2f} GB", flush=True)
            i += 1
    return total


def stream_math(out: Path, target: int, verbose: bool) -> int:
    import pyarrow.parquet as pq
    seen = already(out)
    total = 0
    with out.open("a", encoding="utf-8") as f:
        i = 0
        while total < target:
            try:
                name = math_shard_name(i)
            except SystemExit:
                break
            url = hf_url(MATH_REPO, name)
            if verbose:
                print(f"math shard {i} {name.split('/')[-1][:40]} "
                      f"(have {total/1e9:.2f} GB)", flush=True)
            try:
                local = Path(out).parent / ".tmp_math.parquet"
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=180) as r, local.open("wb") as g:
                    while chunk := r.read(1 << 20):
                        g.write(chunk)
                pf = pq.ParquetFile(local)
                n_before = total
                for batch in pf.iter_batches(batch_size=512, columns=["text", "url"]):
                    for txt, u in zip(batch.column(0).to_pylist(),
                                      batch.column(1).to_pylist()):
                        if not txt:
                            continue
                        ident = "m-" + hashlib.sha1((u or txt[:64]).encode()).hexdigest()[:20]
                        if ident in seen:
                            continue
                        seen.add(ident)
                        total += write_record(f, ident, txt, "math")
                        if total >= target:
                            break
                    if total >= target:
                        break
                local.unlink(missing_ok=True)
                f.flush()
                if verbose:
                    print(f"  +{(total - n_before)/1e9:.2f} GB -> {total/1e9:.2f} GB",
                          flush=True)
            except Exception as e:
                print(f"  math shard {i} failed: {e}", flush=True)
            i += 1
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-gb", type=float, default=6.0)
    ap.add_argument("--math-gb", type=float, default=4.0)
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if args.dry_run:
        for repo, shard, what in ((CODE_REPO, CODE_SHARD.format(i=1), "code"),
                                  (MATH_REPO, math_shard_name(0), "math")):
            url = hf_url(repo, shard)
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                print(f"{what:5} {repo}/{shard[:48]} "
                      f"{int(r.headers.get('Content-Length', 0))/1e6:.0f} MB")
        return 0

    t0 = time.time()
    code_total = stream_code(out / "code.jsonl", int(args.code_gb * 1e9), not args.quiet)
    math_total = stream_math(out / "math.jsonl", int(args.math_gb * 1e9), not args.quiet)
    print(f"\ncode {code_total/1e9:.2f} GB  math {math_total/1e9:.2f} GB  "
          f"in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())