"""Reproducible model evaluation: entity handling, in-context learning, generation.

The ad-hoc scripts used during development produced the numbers in
`docs/training-harness.md`. This module makes them reproducible and adds the controls
that make them interpretable.

    uv run python experiments/train/eval_model.py --model runs/hnet2-v3/ckpt_0046000.pt \
        --out runs/hnet2-v3/eval.json

Three measurements, each with its own control:

1. **Name splitting.** Does the router place boundaries inside invented proper nouns?
   Control: ordinary capitalised words of the same length in the same documents. A router
   that chunks at word boundaries splits both; one that recognises names splits neither.

2. **In-context name learning.** How much surprise does an unseen name cost on its first
   mention, and on later mentions? Controls: a familiar name (already known) and a
   nonsense string (memorisable but unpredictable). The interesting quantity is the
   *first-mention* cost, ordered familiar < invented < nonsense.

3. **Name re-emission.** Given a prompt that mentions an invented name, does the model
   produce that name again? Control: the same template with a familiar name.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

CAP_WORD = re.compile(rb"\b[A-Z][a-z]{8}\b")
ANY_WORD = re.compile(rb"\b[a-z]{9}\b")

NAMES = {
    "invented": [b"Vaelthorn", b"Mirielle", b"Kaelen"],
    "familiar": [b"Elizabeth", b"Jonathan", b"Charlotte"],
    "nonsense": [b"Kvrnnthq", b"Zhaaqel", b"Pxbmvtr"],
}


def load_model(path: str, device: str):
    from hnet2 import HNet2ByteLM, HNet2Config
    ck = torch.load(path, map_location=device, weights_only=False)
    model = HNet2ByteLM(HNet2Config(**ck["hcfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def load_docs(corpus: str, n: int, ctx: int, seed: int = 0):
    docs = []
    rng = random.Random(seed)
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r["text"]
            if len(t) < ctx:
                continue
            docs.append(t[:ctx])
            if len(docs) >= n:
                break
    rng.shuffle(docs)
    return docs


# --- 1. name splitting ---------------------------------------------------------------

@torch.no_grad()
def split_rates(model, docs, device, n_docs=30, name=b"Vaelthorn"):
    """Does the router cut inside a name-like token?

    **Paired design.** For each document we take the capitalised 9-letter words it
    actually contains, and for each one build two texts that differ only in that token:

      * the ORIGINAL text, where the token is an ordinary capitalised word;
      * the MODIFIED text, where that same token has been replaced by an invented name.

    Everything else - position, surrounding context, document, length - is identical. So
    the difference in split rate isolates the *identity of the token* and nothing else.

    (An earlier version searched for invented names in the original corpus, where they
    do not occur, and so compared invented names against a mix of real names and
    arbitrary words. It reported no difference between them. That was the bug.)
    """
    from consolidation import chunk_boundaries
    rng = random.Random(0)
    splits_word = tot_word = 0
    splits_name = tot_name = 0
    for d in docs[:n_docs]:
        b = d.encode()
        cands = [mm.start() for mm in CAP_WORD.finditer(b)]
        if not cands:
            continue
        mask_orig = chunk_boundaries(model, b, device, level=0)
        # cap the work per document
        for p in rng.sample(cands, min(8, len(cands))):
            tok = b[p:p + 9]
            if tok == name:
                continue
            splits_word += int(mask_orig[p + 1:p + 9].sum() > 0)
            tot_word += 1
            # the same text with that one token replaced by an invented name
            mod = b[:p] + name + b[p + 9:]
            mask_mod = chunk_boundaries(model, mod, device, level=0)
            splits_name += int(mask_mod[p + 1:p + 9].sum() > 0)
            tot_name += 1
    return {
        "ordinary_capitalised_word": {"n": tot_word,
                                      "split_rate": splits_word / max(tot_word, 1)},
        "invented_name": {"n": tot_name,
                          "split_rate": splits_name / max(tot_name, 1)},
    }


# --- 2. in-context name learning -----------------------------------------------------

@torch.no_grad()
def surprise_curve(model, name: bytes, device, prompt_tpl: bytes, n_mentions: int = 5):
    """Mean per-byte surprise of each mention, excluding the first byte."""
    p = prompt_tpl.replace(b"%s", name)
    ids = torch.tensor(list(p), dtype=torch.long, device=device)[None]
    logits, _ = model(ids)
    lp = F.log_softmax(logits.float(), -1)[0]
    pos, start = [], 0
    while True:
        i = p.find(name, start)
        if i < 0:
            break
        pos.append(i)
        start = i + len(name)
    vals = []
    for q in pos:
        vals.append(float(np.mean([
            -lp[q + j - 1, p[q + j]].item() for j in range(1, len(name))
        ])))
    return vals


# --- 3. name re-emission -------------------------------------------------------------

@torch.no_grad()
def reemission(model, name: bytes, device, n_seeds=6, n_bytes=160, temp=0.8):
    tpl = (b"%s said that %s would arrive before dawn, and %s waited all night for %s "
           b"to come.")
    p = tpl.replace(b"%s", name)
    ids = torch.tensor(list(p), dtype=torch.long, device=device)[None]
    hits = 0
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        out = ids.clone()
        for _ in range(n_bytes):
            ctx = out[:, -1024:]
            logits, _ = model(ctx)
            lg = logits[:, -1, :].float() / temp
            pr = torch.softmax(lg, -1)
            sp, si = torch.sort(pr, descending=True, dim=-1)
            c = torch.cumsum(sp, -1)
            keep = (c - sp) < 0.95
            keep[..., 0] = True
            pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
            pr = pr / pr.sum(-1, keepdim=True)
            out = torch.cat([out, torch.multinomial(pr, 1)], 1)
        gen = out[0, ids.shape[1]:].to(torch.uint8).cpu().numpy().tobytes()
        if name in gen:
            hits += 1
    return hits, n_seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", default="data/processed/gutenberg_norm.jsonl")
    ap.add_argument("--n-docs", type=int, default=30)
    ap.add_argument("--context-bytes", type=int, default=16384)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, ck = load_model(args.model, args.device)
    docs = load_docs(args.corpus, args.n_docs, args.context_bytes)
    print(f"model: {args.model}  step {ck.get('step')}  params "
          f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print(f"docs: {len(docs)} x {args.context_bytes} bytes")

    report = {"model": args.model, "step": ck.get("step")}

    print("\n[1] name splitting (does the router cut inside a name?)")
    sp = split_rates(model, docs, args.device)
    report["split_rates"] = sp
    for k, v in sp.items():
        print(f"    {k:26s} {v['split_rate']*100:5.1f}% of {v['n']} tokens are split")
    a = sp["ordinary_capitalised_word"]["split_rate"]
    c = sp["invented_name"]["split_rate"]
    if c == 0:
        print(f"    -> ordinary capitalised words are split {a*100:.1f}% of the time; "
              f"invented names are NEVER split")
    elif a > 0:
        print(f"    -> names are split {a/c:.1f}x LESS often than ordinary capitalised words")

    print("\n[2] in-context name learning (mean nats per byte, first mention onwards)")
    tpl = (b"The stranger called himself %s. %s had come from the north, and %s was "
           b"afraid. Nobody had heard of %s before, yet %s spoke as though we knew him. ")
    learn = {}
    for kind, names in (("familiar", NAMES["familiar"]), ("invented", NAMES["invented"]),
                        ("nonsense", NAMES["nonsense"])):
        curves = [surprise_curve(model, n, args.device, tpl) for n in names]
        curves = [c for c in curves if c]
        if not curves:
            continue
        L = min(len(c) for c in curves)
        arr = np.array([c[:L] for c in curves])
        mean = arr.mean(0)
        learn[kind] = {"curve": [round(float(v), 4) for v in mean],
                       "first": float(mean[0]), "last": float(mean[-1])}
        print(f"    {kind:9s} first={mean[0]:6.2f}  " +
              "  ".join(f"{v:.2f}" for v in mean[:5]) +
              f"   fall={mean[0]/max(mean[-1],1e-9):.1f}x")
    report["in_context_learning"] = learn

    print("\n[3] name re-emission in sampled continuations")
    re_emit = {}
    for kind, names in (("invented", NAMES["invented"]), ("familiar", NAMES["familiar"])):
        tot_h = tot_n = 0
        for n in names:
            h, c = reemission(model, n, args.device)
            tot_h += h
            tot_n += c
        re_emit[kind] = {"hits": tot_h, "n": tot_n}
        print(f"    {kind:9s} name reappeared in {tot_h}/{tot_n} sampled continuations")
    report["re_emission"] = re_emit

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
