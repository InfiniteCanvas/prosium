"""Instruments for the v5 from-scratch run: entity chunking and long-range recall.

Entity chunking is the user's target: a name / known place / invented fiction name should
be ONE token at the level the looped inner net consumes (stage 1, ~37 B at keep 0.125).
Two measurements:

  * `name_split_probe` — paired design. For a heldout document window, ordinary
    capitalised 9-letter words are replaced one at a time by an invented 9-byte name in the
    *identical position*; the fraction of the token's bytes containing an internal boundary
    is compared word-vs-name at stage 0 and stage 1. Success = names split less than words,
    near 0 at stage 1.
  * `recall_probe` — the v4 instrument: a fact at the start must be predicted at distance
    d; margin = surprise(control) - surprise(seen), in nats per byte of the fact. The
    control is the same fact at the same position with no prior mention. Reported with the
    control and margin/control so the number is interpretable (the audit's unit fix).

Both are run from the training loop; neither is used to train anything.
"""

from __future__ import annotations

import random
import re

import numpy as np
import torch
import torch.nn.functional as F

CAP9 = re.compile(rb"\b[A-Z][a-z]{8}\b")
# 9-byte invented names, fiction-like, not present in the corpora. The substitution must
# preserve length (CAP9 matches 9 bytes), or the paired design breaks.
INVENTED = [b"Vaelthorn", b"Kaelorrow", b"Sorrelane", b"Maravelle", b"Thornwick",
            b"Duskhaven", b"Emberlyne", b"Ashbourne"]
assert all(len(n) == 9 for n in INVENTED), [n for n in INVENTED if len(n) != 9]
FACTS = [b"Vaelthorn", b"Mirielle", b"Kaelendor", b"Zhaaqel"]


@torch.no_grad()
def name_split(model, docs, device, n_windows: int = 12, window: int = 1024,
               max_subs: int = 4, seed: int = 0):
    rng = random.Random(seed)
    wins = []
    for d in docs:
        for off in range(0, max(0, len(d) - window) + 1, window):
            w = d[off:off + window]
            if len(CAP9.findall(w)) >= 2:
                wins.append(w)
    rng.shuffle(wins)
    acc = {k: 0 for k in ("word0", "word1", "name0", "name1", "n")}
    for w in wins[:n_windows]:
        pos = [m.start() for m in CAP9.finditer(w)]
        chosen = rng.sample(pos, min(max_subs, len(pos)))
        names = [rng.choice(INVENTED) for _ in chosen]
        texts = [w] + [w[:p] + nm + w[p + 9:] for p, nm in zip(chosen, names)]
        assert all(len(t) == len(w) for t in texts), "paired substitution changed length"
        x = torch.tensor([list(t) for t in texts], dtype=torch.long, device=device)
        b0, b1 = model.chunk_boundaries(x)
        for i, p in enumerate(chosen):
            if w[p:p + 9] in INVENTED:
                continue
            acc["word0"] += int(b0[0, p + 1:p + 9].sum() > 0)
            acc["word1"] += int(b1[0, p + 1:p + 9].sum() > 0)
            acc["name0"] += int(b0[i + 1, p + 1:p + 9].sum() > 0)
            acc["name1"] += int(b1[i + 1, p + 1:p + 9].sum() > 0)
            acc["n"] += 1
    n = max(acc["n"], 1)
    return {
        "n": acc["n"],
        "word_stage0": acc["word0"] / n,
        "name_stage0": acc["name0"] / n,
        "word_stage1": acc["word1"] / n,
        "name_stage1": acc["name1"] / n,
        "ratio_stage1": (acc["name1"] / max(acc["word1"], 1)),
    }


@torch.no_grad()
def recall_probe(model, prose: bytes, device, facts=None, distances=(200, 500, 1000)):
    """margin = surprise(fact | no prior mention) - surprise(fact | mentioned) nats/byte."""
    facts = facts or FACTS
    out = {}
    for d in distances:
        seen_s, ctrl_s = [], []
        for fact in facts:
            if len(prose) < d + 64:
                continue
            filler = prose[:d]
            p_seen = b"Remember this name: " + fact + b".\n\n" + filler + b"\n\nThe name was " + fact
            p_ctrl = filler + b"\n\nThe name was " + fact
            seen_s.append(_fact_surprise(model, p_seen, fact, device))
            ctrl_s.append(_fact_surprise(model, p_ctrl, fact, device))
        if not seen_s:
            continue
        seen = float(np.mean(seen_s))
        ctrl = float(np.mean(ctrl_s))
        out[str(d)] = {"seen": seen, "control": ctrl, "margin": ctrl - seen,
                       "margin_over_control": (ctrl - seen) / max(ctrl, 1e-9), "n": len(seen_s)}
    return out


@torch.no_grad()
def _fact_surprise(model, text: bytes, fact: bytes, device) -> float:
    ids = torch.tensor([list(text)], dtype=torch.long, device=device)
    logits, _ = model(ids)
    lp = F.log_softmax(logits[0].float(), -1)
    pos = text.rfind(fact)
    if pos < 0:
        return float("nan")
    vals = [-lp[pos + j - 1, text[pos + j]].item() for j in range(1, len(fact))]
    return float(np.mean(vals))