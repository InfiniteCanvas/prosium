"""Long-range recall as a function of distance, for two checkpoints.

The question this answers: is a higher compression rate *free*? Heldout bpb on 1024-byte
blocks cannot tell - it never asks whether information survives to be used later. This does.

For each distance d, build a prompt in which a fact appears ONCE at the start and must be
reproduced after d bytes of intervening prose. Score the model's per-byte surprise on the
fact at recall time (lower = it remembered), and compare against a CONTROL: the same fact
at the same position, having never appeared in the prompt (so the score is "guessing").

    recall_margin = surprise(control) - surprise(seen)

A positive margin that holds out to 16 kB means compression is not costing anything.

    uv run python experiments/train/recall_eval.py \
        --models runs/hnet2-v2/ckpt_0046000.pt runs/hnet2-v3/ckpt_0046000.pt \
        --out runs/recall.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

FACTS = [b"Vaelthorn", b"Mirielle", b"Kaelendor", b"Zhaaqel"]


def load_model(path: str, device: str):
    from hnet2 import HNet2ByteLM, HNet2Config
    ck = torch.load(path, map_location=device, weights_only=False)
    m = HNet2ByteLM(HNet2Config(**ck["hcfg"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def load_prose(corpus: str, n_bytes: int, seed: int = 0) -> bytes:
    """Real prose to use as filler, so the intervening text is in-distribution."""
    rng = random.Random(seed)
    out = []
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t) > 4000:
                out.append(t)
            if len(out) >= 40:
                break
    rng.shuffle(out)
    buf = "".join(out).encode()
    # take a contiguous slice from a random offset so filler differs per seed
    off = rng.randrange(0, len(buf) - n_bytes - 1)
    return buf[off:off + n_bytes]


@torch.no_grad()
def surprise_of(model, text: bytes, target: bytes, device: str) -> float:
    """Mean per-byte nats for `target`'s bytes 1..n-1 at its LAST occurrence in `text`."""
    from incremental import DecodeState, decode_step
    state = DecodeState(hybrid=False)
    pos = text.rfind(target)
    assert pos > 0
    scores = []
    for i, b in enumerate(text):
        if i + 1 == pos + 1:
            pass
        logits = decode_step(model, b, state)
        # after consuming byte i, logits predict byte i+1
        j = i + 1
        if pos + 1 <= j < pos + len(target):
            lp = F.log_softmax(logits.float(), 0)
            scores.append(-lp[text[j]].item())
    assert len(scores) == len(target) - 1, (len(scores), pos, len(target))
    return float(np.mean(scores))


def build_prompt(fact: bytes, filler: bytes, distance: int, seen: bool) -> bytes:
    """`fact` at the start (if seen), `distance` bytes of prose, then a cue asking for it."""
    cue = b"\n\nThe name was "
    head = (b"Remember this name: " + fact + b".\n\n") if seen else b""
    body = filler[:max(distance, 0)]
    return head + body + cue + fact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--corpus", default="data/processed/gutenberg_norm.jsonl")
    ap.add_argument("--distances", default="1000,2000,4000,8000,16000")
    ap.add_argument("--n-facts", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    distances = [int(d) for d in args.distances.split(",")]
    facts = FACTS[: args.n_facts]
    max_d = max(distances)
    # filler must cover the longest distance plus the fact; one slice per fact
    fillers = [load_prose(args.corpus, max_d + 200, seed=i) for i in range(len(facts))]

    results = {}
    for mpath in args.models:
        model = load_model(mpath, args.device)
        tag = Path(mpath).parent.name
        print(f"\n=== {tag}  ({mpath})")
        rows = {}
        for d in distances:
            seen_s, ctrl_s = [], []
            for fact, filler in zip(facts, fillers):
                p_seen = build_prompt(fact, filler, d, seen=True)
                p_ctrl = build_prompt(fact, filler, d, seen=False)
                seen_s.append(surprise_of(model, p_seen, fact, args.device))
                ctrl_s.append(surprise_of(model, p_ctrl, fact, args.device))
            seen = float(np.mean(seen_s))
            ctrl = float(np.mean(ctrl_s))
            margin = ctrl - seen
            rows[d] = {"seen": seen, "control": ctrl, "margin": margin}
            print(f"  d={d:6d}  seen={seen:6.3f}  control={ctrl:6.3f}  "
                  f"margin={margin:+6.3f}  {'REMEMBERS' if margin > 0.5 else 'lost'}")
        results[tag] = rows
        del model
        torch.cuda.empty_cache()

    if len(results) >= 2:
        tags = list(results)
        a, b = tags[0], tags[1]
        print(f"\n=== recall margin vs distance: {a} (keep~21%) vs {b} (keep~5%)")
        print(f"  {'d':>7}  {a:>10}  {b:>10}   verdict")
        for d in distances:
            ma, mb = results[a][d]["margin"], results[b][d]["margin"]
            if mb >= ma - 0.15:
                v = f"{b} holds" if mb > 0.5 else "both lost"
            else:
                v = f"{b} DEGRADES"
            print(f"  {d:7d}  {ma:+10.3f}  {mb:+10.3f}   {v}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
