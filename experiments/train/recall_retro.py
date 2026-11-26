"""Long-range recall vs distance for the v4 RetroStack — full-forward, no KV cache.

recall_eval.py (the v2/v3 instrument) relies on incremental.py, which does not know the
donor stack; the per-pass-state decoder is the spec's hardest piece and is not built yet.
Recall does not need it: a full forward over the whole prompt yields the same logits. This
is that, for RetroStack.

The question it answers (v4-spec.md §6): does information survive to be USED at distance?
bpb on 1024-byte blocks cannot see this. Byte-first compresses ~5x before the donor; if
that compression is lossy, recall at distance will show it and bpb will not.

Both arms, same prompts, same metric:
  seen    = surprise of the fact at recall time, having appeared at the start
  control = the same fact at the same position, never having appeared (pure guessing)
  margin  = control - seen            > 0.5 nats = REMEMBERS

Byte mode scores bytes. Token mode scores the fact's tokens via the donor tokenizer, so the
two arms' absolute numbers differ; the SHAPE of the margin-vs-distance curve is comparable.

    uv run python experiments/train/recall_retro.py \
        --models runs/v4-byte/ckpt_0002000.pt runs/v4-token/ckpt_0000500.pt --out runs/recall-v4.json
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


def load(path, device):
    from retro import RetroStack, RetroConfig
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    cfg = RetroConfig(donor=a["donor"], mode=a["mode"], n_loops=a["n_loops"],
                      loop_start=a["loop_start"], loop_periods=a["loop_periods"])
    m = RetroStack(cfg).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, a["mode"]


def prose(corpus, n_bytes, seed):
    out = []
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t) > 4000:
                out.append(t)
            if len(out) >= 40:
                break
    random.Random(seed).shuffle(out)
    buf = "".join(out).encode()
    off = random.Random(seed + 1).randrange(0, len(buf) - n_bytes - 1)
    return buf[off : off + n_bytes]


def build(fact, filler, dist, seen):
    head = (b"Remember this name: " + fact + b".\n\n") if seen else b""
    return head + filler[:dist] + b"\n\nThe name was " + fact


@torch.no_grad()
def margin(model, mode, fact, filler, dist, device, tok=None):
    """control - seen, in nats per scored unit."""
    def score(text):
        if mode == "byte":
            ids = torch.tensor([list(text)], device=device)
            logits, _, _ = model(ids)
            lp = F.log_softmax(logits[0].float(), -1)
            pos = text.rfind(fact)
            s = [-lp[pos + j - 1, text[pos + j]].item() for j in range(1, len(fact))]
            return float(np.mean(s))
        # token mode. An invented name tokenises DIFFERENTLY in context than alone (the
        # preceding space merges into the first token), so matching standalone ids fails.
        # Locate the fact in BYTES, then use the tokenizer's offset mapping to find which
        # tokens cover it, and score the tokens whose span lies inside the fact.
        text_s = text.decode("utf-8", errors="ignore")
        enc = tok(text_s, return_offsets_mapping=True, add_special_tokens=False)
        t, offs = enc["input_ids"], enc["offset_mapping"]
        fact_s = fact.decode()
        # byte position of the fact's last occurrence -> char position (text is ASCII here)
        pos_b = text.rfind(fact)
        if pos_b < 0:
            return float("nan")
        pos_c = len(text[:pos_b].decode("utf-8", errors="ignore"))
        end_c = pos_c + len(fact_s)
        # tokens fully inside the fact, excluding the first (it is predicted from before)
        inside = [i for i, (a, b) in enumerate(offs) if a >= pos_c + 1 and b <= end_c]
        if not inside:
            return float("nan")
        ids = torch.tensor([t], device=device)
        logits, _, _ = model(ids)
        lp = F.log_softmax(logits[0].float(), -1)
        s = [-lp[i - 1, t[i]].item() for i in inside]
        return float(np.mean(s))
    seen = score(build(fact, filler, dist, True))
    ctrl = score(build(fact, filler, dist, False))
    return seen, ctrl, ctrl - seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--corpus", default="data/processed/gutenberg_norm.jsonl")
    ap.add_argument("--distances", default="500,1000,2000,4000")
    ap.add_argument("--n-facts", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dists = [int(d) for d in args.distances.split(",")]
    facts = FACTS[: args.n_facts]
    fillers = [prose(args.corpus, max(dists) + 400, seed=i) for i in range(len(facts))]

    results = {}
    for path in args.models:
        model, mode = load(path, args.device)
        tok = None
        if mode == "token":
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
        tag = Path(path).parent.name
        print(f"\n=== {tag}  mode={mode}", flush=True)
        rows = {}
        for d in dists:
            ms, ss, cs = [], [], []
            for fact, fl in zip(facts, fillers):
                s, c, m = margin(model, mode, fact, fl, d, args.device, tok)
                if np.isnan(m):
                    continue
                ss.append(s); cs.append(c); ms.append(m)
            if not ms:
                print(f"  d={d:5d}  fact not found in tokenisation", flush=True)
                continue
            rows[d] = {"seen": float(np.mean(ss)), "control": float(np.mean(cs)),
                       "margin": float(np.mean(ms)), "n": len(ms)}
            v = "REMEMBERS" if rows[d]["margin"] > 0.5 else "lost"
            print(f"  d={d:5d}  seen={rows[d]['seen']:6.3f}  control={rows[d]['control']:6.3f}  "
                  f"margin={rows[d]['margin']:+6.3f}  {v}", flush=True)
        results[tag] = rows
        del model
        torch.cuda.empty_cache()

    if len(results) >= 2:
        tags = list(results)
        a, b = tags
        print(f"\n=== margin vs distance: {a} (byte) vs {b} (token)", flush=True)
        print(f"  {'d':>6} {a:>10} {b:>10}   verdict", flush=True)
        for d in dists:
            if d not in results[a] or d not in results[b]:
                continue
            ma, mb = results[a][d]["margin"], results[b][d]["margin"]
            # pre-committed: byte-first matches the twin if within 0.3 nats at every d
            v = "matches" if ma >= mb - 0.3 else "byte DEGRADES"
            print(f"  {d:6d} {ma:+10.3f} {mb:+10.3f}   {v}", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"\nwritten to {args.out}", flush=True)


if __name__ == "__main__":
    main()
