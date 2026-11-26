#!/usr/bin/env python3
"""Stream a HF parquet dataset row-group by row-group, keeping only what you ask for.

Why not `datasets.load_dataset` or `hf download`: both hold or write the whole shard.
FineWeb-Edu shards are 2.15 GB each and we want a slice of them; a row group is
~5 MB and 1000 documents, so that is the natural unit of transfer.

Only dependency is pyarrow. Transport is ranged HTTP GETs against the resolved CDN URL,
so a stalled connection resumes at the byte it stopped at rather than restarting the
shard, and nothing beyond one row group is ever in memory.

    # 8B tokens of FineWeb-Edu, filtered to the top of the edu-quality score
    python tools/collect/stream_parquet.py --repo HuggingFaceFW/fineweb-edu \
        --shards "sample/10BT/{i:03d}_00000.parquet" --n 14 \
        --max-tokens 8e9 --min-int-score 4 --out data/processed/fineweb_edu.jsonl

    # resume is automatic: ids already in --out are skipped
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

import pyarrow.parquet as pq

UA = "prosium-datacollect/0.1"


# --------------------------------------------------------------------------- transport
def resolve_cdn(repo: str, path: str):
    """One HEAD to HF, returns (cdn_url, size). The redirect is signed and time-limited."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.url, int(r.headers["Content-Length"])


class RemoteFile:
    """Seekable file object over HTTP range requests. Parquet wants the footer first."""

    closed = False

    def __init__(self, url, size, retries=6):
        self.url, self.size, self.pos, self.retries = url, size, 0, retries
        self.stats = {"requests": 0, "bytes": 0}

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def close(self):
        pass

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(self.retries):
            try:
                out = subprocess.run(
                    ["curl", "-sS", "--fail", "--max-time", "300", "-r", f"{self.pos}-{end}", self.url],
                    capture_output=True, check=True,
                ).stdout
                self.pos += len(out)
                self.stats["requests"] += 1
                self.stats["bytes"] += len(out)
                return out
            except subprocess.CalledProcessError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(min(2 ** attempt, 30))
        return b""


# --------------------------------------------------------------------------- filtering
def keep(row, args):
    if args.min_int_score is not None:
        v = row.get("int_score")
        if v is None or v < args.min_int_score:
            return False
    if args.min_language_score is not None:
        v = row.get("language_score")
        if v is None or v < args.min_language_score:
            return False
    if args.min_text_bytes:
        if len((row.get("text") or "").encode("utf-8")) < args.min_text_bytes:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. HuggingFaceFW/fineweb-edu")
    ap.add_argument("--shards", required=True, help="path template, e.g. sample/10BT/{i:03d}_00000.parquet")
    ap.add_argument("--n", type=int, required=True, help="number of shards")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True, help="JSONL of {id, text, ...}")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--keep-cols", default="", help="comma-separated extra columns to carry through")
    ap.add_argument("--max-tokens", type=float, default=0, help="stop after this many dataset tokens")
    ap.add_argument("--min-int-score", type=int, default=None)
    ap.add_argument("--min-language-score", type=float, default=None)
    ap.add_argument("--min-text-bytes", type=int, default=0)
    args = ap.parse_args()

    if not os.path.isdir(os.path.dirname(args.out) or "."):
        sys.exit(f"output dir does not exist: {os.path.dirname(args.out)}")

    keep_cols = [c for c in args.keep_cols.split(",") if c]

    # resume: ids already written are skipped
    seen = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(json.loads(line)[args.id_col])
                except Exception:
                    pass
        print(f"resume: {len(seen)} docs already in {args.out}", flush=True)

    tokens = 0
    docs = 0
    t0 = time.time()
    mode = "a" if seen else "w"
    with open(args.out, mode, encoding="utf-8") as out:
        for i in range(args.start, args.start + args.n):
            path = args.shards.format(i=i)
            try:
                cdn, size = resolve_cdn(args.repo, path)
            except Exception as e:
                print(f"shard {path}: skipped ({e})", file=sys.stderr)
                continue
            rf = RemoteFile(cdn, size)
            try:
                pf = pq.ParquetFile(rf)
            except Exception as e:
                print(f"shard {path}: not readable as parquet ({e})", file=sys.stderr)
                continue
            cols = [args.text_col, args.id_col, "token_count"] + keep_cols
            # a score filter needs the score column in the row group read, or keep()
            # sees None for every row and silently drops the entire shard
            # (measured 2026-11-26: 726,000 rows read, 0 kept, empty output, exit 0).
            if args.min_int_score is not None and "int_score" in pf.schema_arrow.names:
                cols.append("int_score")
            if args.min_language_score is not None and "language_score" in pf.schema_arrow.names:
                cols.append("language_score")
            cols = [c for c in dict.fromkeys(cols) if c in pf.schema_arrow.names]
            stop = False
            for rg in range(pf.metadata.num_row_groups):
                try:
                    batch = pf.read_row_group(rg, columns=cols)
                except Exception as e:
                    print(f"  {path} rg{rg}: read failed ({e}), continuing", file=sys.stderr)
                    continue
                for row in batch.to_pylist():
                    if not keep(row, args):
                        continue
                    did = row.get(args.id_col)
                    if did in seen:
                        continue
                    seen.add(did)
                    rec = {args.id_col: did, "text": row.get(args.text_col) or ""}
                    for c in keep_cols:
                        rec[c] = row.get(c)
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    docs += 1
                    tokens += row.get("token_count") or 0
                    if args.max_tokens and tokens >= args.max_tokens:
                        stop = True
                        break
                out.flush()
                if stop:
                    break
            el = time.time() - t0
            print(
                f"{path} rows={pf.metadata.num_rows} kept_total={docs} tokens={tokens/1e9:.3f}B "
                f"read={rf.stats['bytes']/1e6:.0f}MB elapsed={el:.0f}s",
                flush=True,
            )
            if stop:
                print("max-tokens reached", flush=True)
                break

    print(json.dumps({"docs": docs, "tokens": tokens, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()