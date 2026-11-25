#!/usr/bin/env python3
"""Split a corpus into train / heldout, whole works only, and record the decision.

docs/data-collection.md §3: "Reserve 2-3 novels entirely as a held-out set. Then you can
measure whether the model learned style or memorised passages." The holdout is only
useful if it is decided *before* anything is trained and never leaked into train, so
this writes the split to a committed manifest keyed by document id, rather than
re-rolling a seed at training time.

Whole works, never chunks: a heldout made of random passages from the same books is
measuring interpolation within a text you already memorised, which is exactly the
false confidence the plan is trying to avoid.

Gutenberg's ids are `<text_number>-<part>`; a multi-part book is one work, so the
split is on the text number, not the part.

    python tools/collect/make_split.py --in data/processed/gutenberg_norm.jsonl \
        --n-heldout 3 --out data/processed/splits/gutenberg_split.json
"""
import argparse
import json
import os
import random
import sys


def work_id(doc_id: str) -> str:
    return str(doc_id).split("-")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--n-heldout", type=int, default=3,
                    help="number of whole works to hold out (plan says 2-3 for novels)")
    ap.add_argument("--frac-heldout", type=float, default=None,
                    help="hold out this FRACTION of corpus bytes instead of a work count. "
                         "Preferred for a corpus of thousands of works: 3 works out of 38k "
                         "is 0.006%% of bytes, too little to measure generalisation.")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # pass 1: works and their sizes, so the holdout is representative rather than random
    sizes = {}
    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            w = work_id(r["id"])
            sizes[w] = sizes.get(w, 0) + len(r["text"])

    works = sorted(sizes)
    if len(works) <= args.n_heldout:
        sys.exit(f"only {len(works)} works; cannot hold out {args.n_heldout}")

    # Choose from the middle of the size distribution: a holdout of the 3 longest books
    # measures a different regime than the training set, which would confound the
    # train/heldout loss comparison before it starts.
    works_by_size = sorted(works, key=lambda w: sizes[w])
    rng = random.Random(args.seed)

    if args.frac_heldout:
        total_bytes = sum(sizes.values())
        target = args.frac_heldout * total_bytes
        # Shuffle then take whole works until the byte target is met. Sampling works
        # uniformly (not by size) keeps the holdout representative of the corpus;
        # sampling by size would make heldout loss measure a different regime.
        shuffled = works_by_size[:]
        rng.shuffle(shuffled)
        heldout = []
        acc = 0
        for w in shuffled:
            if acc >= target:
                break
            heldout.append(w)
            acc += sizes[w]
        heldout.sort()
        ho = acc
    else:
        lo, hi = int(len(works_by_size) * 0.25), int(len(works_by_size) * 0.75)
        middle = works_by_size[lo:hi]
        heldout = sorted(rng.sample(middle, args.n_heldout))
        ho = sum(sizes[w] for w in heldout)

    total = sum(sizes.values())
    manifest = {
        "corpus": args.inp,
        "seed": args.seed,
        "rule": (f"whole works, uniformly sampled until {args.frac_heldout*100:.1f}% of bytes"
                 if args.frac_heldout else
                 "whole works, sampled from the interquartile size band"),
        "n_works": len(works),
        "n_heldout_works": len(heldout),
        "heldout_works": heldout,
        "heldout_chars": ho,
        "heldout_pct": round(ho / total * 100, 3),
        "train_works": len(works) - len(heldout),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in
                      ("n_works", "n_heldout_works", "heldout_works", "heldout_pct", "train_works")},
                     indent=1))


if __name__ == "__main__":
    main()