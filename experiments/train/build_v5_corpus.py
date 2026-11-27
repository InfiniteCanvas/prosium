"""Build (and cache) the v5 mixed FineWeb-Edu + Gutenberg corpus buffers.

    uv run python experiments/train/build_v5_corpus.py

Writes `data/processed/v5cache/{fineweb,gutenberg}_<N>mb.{train,eval}.npy` on the data
drive (11.5 GB per corpus by default). The trainer rebuilds from JSONL if the cache is
missing; this script is the explicit, one-shot way to do it before a run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_v5 import MixedCorpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fineweb", default=str(ROOT / "data/processed/fineweb_edu.jsonl"))
    ap.add_argument("--gutenberg", default=str(ROOT / "data/processed/gutenberg_norm.jsonl"))
    ap.add_argument("--split", default=str(ROOT / "data/processed/splits/gutenberg_split.json"))
    ap.add_argument("--fineweb-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--gutenberg-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--eval-bytes", type=int, default=64_000_000)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--no-cache", action="store_true", help="build without writing cache")
    args = ap.parse_args()

    c = MixedCorpus(
        args.fineweb, args.gutenberg, args.split,
        fineweb_bytes=args.fineweb_bytes,
        gutenberg_bytes=args.gutenberg_bytes,
        eval_bytes=args.eval_bytes,
        cache_dir=None if args.no_cache else args.cache_dir,
    )
    print("stats:", c.stats(), flush=True)
    print("probe docs:", len(c.probe_docs), flush=True)


if __name__ == "__main__":
    main()