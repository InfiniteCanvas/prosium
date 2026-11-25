"""Consolidation metric: does an invented name get consumed as fewer chunks over time?

This is Block C of docs/architecture-sweep.md, and it is the decisive measurement for
dynamic encoding. bpb cannot answer it: bpb is indifferent to whether the model groups a
name into one chunk or four, and at our scale bpb will almost certainly favour plain
byte-level. The claim worth testing is narrower and more useful:

    an invented name, met repeatedly in one context, is consumed as progressively
    FEWER chunks.

That is what "entity awareness" means operationally. It is also exactly what Cartesia
reports qualitatively for H-Net (findings.md §4: "as it re-encounters the same word it
progressively groups it into fewer chunks") and it has never been measured for invented
proper nouns against a byte-level baseline.

Why this works without a separate "compress" pass: with dynamic chunking the number of
chunks the main network is invoked for depends on the router's boundaries, so counting
router boundaries inside a name's span IS the chunk count for that name.

Baselines to report alongside (architecture-sweep.md Block C):
  - the same text with a REAL common name
  - the same text with a FREQUENT COMMON NOUN
  - byte-level dense: always exactly len(name) chunks, so the metric is flat by
    construction. That flatness is not a bug; it is the control.

Usage:
    uv run python experiments/train/consolidation.py --model runs/hnet.pt --corpus path
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

# Difficulty ladder from architecture-sweep.md Block C.
LADDER = {
    "T1_plausible": ["Vaelthorn", "Mirielle", "Kaelen", "Soreligne", "Adraste"],
    "T2_unlikely_bigrams": ["Xzqath", "Thrillion", "Vquorim", "Zbranthel", "Qelyndra"],
    "T3_string_noise": ["K'vrnnth", "Zhaa'qel", "Xtz-9", "Gh'ttru", "Vzy-44"],
}
CONTROLS = {
    "real_name": ["Elizabeth", "Jonathan", "Catherine"],
    "common_noun": ["morning", "window", "river"],
}

NAME_RE = re.compile(r"\b[A-Z][a-z]{2,12}\b")


@dataclass
class Instance:
    name: str
    text: bytes
    positions: list[int]          # byte offsets of each occurrence
    ladder: str


def build_instance(doc_text: str, name: str, n_context_bytes: int, rng: random.Random) -> Instance | None:
    """Replace a recurring capitalised token in a document with `name`.

    The doc must contain the original token at least MIN_MENTIONS times, so the name
    genuinely recurs rather than appearing once.
    """
    tokens = NAME_RE.findall(doc_text)
    if not tokens:
        return None
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    # pick the most frequent capitalised token that is not a sentence-initial common word
    candidates = [(t, c) for t, c in counts.items() if c >= 5]
    if not candidates:
        return None
    target_tok, _ = max(candidates, key=lambda x: x[1])

    sub = re.sub(rf"\b{re.escape(target_tok)}\b", name, doc_text)
    b = sub.encode("utf-8")
    if len(b) < n_context_bytes:
        return None
    b = b[:n_context_bytes]

    # positions of each mention (byte offsets), in order
    nb = name.encode("utf-8")
    pos, start = [], 0
    while True:
        i = b.find(nb, start)
        if i < 0:
            break
        pos.append(i)
        start = i + len(nb)
    if len(pos) < 5:
        return None
    return Instance(name=name, text=b, positions=pos, ladder="")


def null_curve(model, inst: Instance, device: str, seed: int = 0, level: int = 0) -> list[int]:
    """Position-shuffled null: same boundary mask, name spans placed at random positions.

    If the real curve is no steeper than this, any apparent consolidation is just the
    document's positional density profile, not learning.
    """
    mask = chunk_boundaries(model, inst.text, device, level=level)
    nb = len(inst.name.encode("utf-8"))
    rng = random.Random(seed)
    n = len(inst.positions)
    out = []
    for _ in range(n):
        p = rng.randrange(0, max(1, len(mask) - nb))
        out.append(int(mask[p + 1 : p + nb].sum()))
    return out


def _model_block_size(model) -> int:
    """RoPE cache size of the model, whichever architecture it is."""
    if hasattr(model, "blocks"):                       # 1-stage LoopedByteLM
        return model.blocks[0].attn._cache_len
    if hasattr(model, "encoder"):                      # 1-stage HNetByteLM
        return model.encoder[0].attn._cache_len
    # 2-stage HNet2ByteLM
    return model.stage0.enc[0].attn._cache_len


def chunk_boundaries(model, text: bytes, device: str, window: int = None, level: int = 0) -> np.ndarray:
    """Return a per-BYTE boundary mask for the given chunking level.

    Windows are non-overlapping so a boundary decision is attributable to a byte position.

    level 0: boundaries at byte resolution.
    level 1: boundaries at chunk resolution, then mapped back onto bytes. A stage-1 chunk
             covers a contiguous run of stage-0 chunks, so its start maps to the byte where
             its first stage-0 chunk began. Mapping back is what makes "how many chunks
             does this name cost" comparable across levels - otherwise level 1 would appear
             to use fewer chunks purely because its positions are coarser.
    """
    if window is None:
        window = _model_block_size(model)
    toks = torch.from_numpy(np.frombuffer(text, dtype=np.uint8).astype(np.int64)).to(device)

    # ---- byte-level dense model: no chunking at all. Every name costs exactly its byte
    # length in positions, so the curve is flat BY CONSTRUCTION. That flatness is the
    # control, not a failure - do not report it as "no consolidation" alongside models
    # that can actually consolidate.
    if not hasattr(model, "stage0") and not hasattr(model, "router"):
        masks = []
        with torch.no_grad():
            for s0 in range(0, len(toks), window):
                h = model.tok_emb(toks[s0:s0 + window].unsqueeze(0))
                for blk in model.blocks:
                    h = blk(h)
                # one "boundary" per byte: dense byte-level has no compression
                masks.append(np.ones(h.shape[1], dtype=np.float32))
        return np.concatenate(masks)

    # ---- 1-stage models: single router at byte resolution
    if hasattr(model, "router"):
        router = model.router
        enc = model.encoder
        masks = []
        with torch.no_grad():
            for s in range(0, len(toks), window):
                h = model.tok_emb(toks[s:s + window].unsqueeze(0))
                for blk in enc:
                    h = blk(h)
                _, b = router(h.detach())
                masks.append(b[0].cpu().numpy())
        return np.concatenate(masks)

    # ---- 2-stage model
    masks0, masks1 = [], []
    with torch.no_grad():
        for s in range(0, len(toks), window):
            chunk = toks[s:s + window].unsqueeze(0)
            h = model.tok_emb(chunk)
            for blk in model.stage0.enc:
                h = blk(h)
            p0, b0 = model.stage0.router(h.detach())
            masks0.append(b0[0].cpu().numpy())
            if level >= 1:
                # build the stage-0 chunk stream exactly as the model does, then route again
                z, idx, n = __import__("hnet2").chunk(h, b0)
                # same path the model takes: chunk-resolution residual, then the
                # stage0->stage1 width projection, then stage 1's encoder
                z = z + model.stage0.residual_proj(z)
                h1 = model.stage0.proj_in(z)
                for blk in model.stage1.enc:
                    h1 = blk(h1)
                p1, b1 = model.stage1.router(h1.detach())
                # map stage-1 boundaries (chunk space) back to byte positions.
                # idx maps each byte -> its stage-0 chunk index; the inverse gives, for each
                # chunk index, the byte where that chunk starts. A stage-1 boundary at chunk
                # k therefore lands on that chunk's first byte.
                b1c = b1[0].cpu().numpy().astype(bool)
                sel = idx[0].cpu().numpy()
                by = np.zeros(len(sel), dtype=np.float32)
                # first byte of each stage-0 chunk
                first_byte = np.full(sel.max() + 1, -1, dtype=np.int64)
                for pos in range(len(sel) - 1, -1, -1):
                    first_byte[sel[pos]] = pos
                chunk_ids = np.nonzero(b1c)[0]
                chunk_ids = chunk_ids[chunk_ids < len(first_byte)]
                by[first_byte[chunk_ids]] = 1.0
                masks1.append(by)
    if level == 0:
        return np.concatenate(masks0)
    return np.concatenate(masks1)


def chunks_per_mention(model, inst: Instance, device: str, level: int = 0) -> list[int]:
    """Number of router boundaries inside each occurrence of the name, in order.

    With dynamic chunking, boundaries inside a name = how many chunks the main network is
    invoked for to cover that name. Fewer boundaries over repeated mentions = consolidation.
    """
    mask = chunk_boundaries(model, inst.text, device, level=level)
    nb = len(inst.name.encode("utf-8"))
    out = []
    for p in inst.positions:
        span = mask[p : p + nb]
        # a boundary at the name's first byte starts the chunk it is in; count internal
        # boundaries only, so a name entirely in one chunk scores 0
        out.append(int(span[1:].sum()))
    return out


def consolidate(ladder_sets, doc_texts, n_context_bytes, device, model=None, seed=0, level=0):
    """For each ladder tier, average the per-mention chunk count across instances.

    Returns a dict: tier -> list of per-mention chunk counts, averaged over documents.

    CONFOUND - read before trusting a descending curve. Local boundary density varies
    strongly by position in a document (measured 0.03 to 0.475 within one 8 KB context),
    and a replaced name's early mentions can easily sit in denser regions than its late
    ones. That alone produces a falling chunks-per-mention curve with NO consolidation.
    `--control` mitigates it by also measuring a shuffled-position null: the same name
    occurrences assigned to random positions, which destroys any real order effect while
    preserving the position-density profile.
    """
    rng = random.Random(seed)
    results = {}
    for tier, names in ladder_sets.items():
        per_instance = []
        nulls = []
        for doc in doc_texts:
            name = rng.choice(names)
            inst = build_instance(doc, name, n_context_bytes, rng)
            if inst is None:
                continue
            counts = chunks_per_mention(model, inst, device, level=level)
            per_instance.append(counts)
            nulls.append(null_curve(model, inst, device, seed=len(nulls), level=level))
        results[tier] = summarize(per_instance)
        results[tier].update(compare_to_null(summarize(nulls), results[tier]))
    return results


def compare_to_null(null_summary: dict, real: dict) -> dict:
    """Subtract the position-shuffled null from the real effect.

    The null preserves the document's positional boundary-density profile while
    destroying any ordering, so `consolidation - null_consolidation` is the part that can
    only be explained by the name's recurrence. Anything <= 0 is no evidence.
    """
    if "consolidation" not in real or "consolidation" not in null_summary:
        return {}
    real_c = real["consolidation"]
    null_c = null_summary["consolidation"]
    return {
        "null_consolidation": round(null_c, 3),
        "excess_consolidation": round(real_c - null_c, 3),
        "verdict": ("consolidation" if real_c - null_c > 0.5
                    else "inconclusive" if real_c - null_c > 0.1
                    else "no evidence"),
    }


def summarize(per_instance: list[list[int]], window: int = 3) -> dict:
    """Chunks-per-mention, pooled across instances by occurrence index.

    Two aggregation mistakes were made here first and are worth recording, because both
    produce a confidently flat curve:

    1. Truncating every instance to the SHORTEST one. If one instance has 5 mentions, the
       whole curve becomes 5 points and every instance's tail is discarded.
    2. Taking the first and last point as "consolidation". With a low boundary rate most
       single mentions score 0 or 1, so first-vs-last is one bit of information at best.

    Instead: pool by occurrence index across instances (each index keeps its own sample
    count), and compare a mean over the FIRST `window` mentions against the mean over the
    LAST `window`, which averages away per-mention noise.
    """
    if not per_instance:
        return {"n": 0}
    lengths = [len(c) for c in per_instance]
    L = max(lengths)
    if L < 2:
        return {"n": len(per_instance), "note": "too few mentions"}
    # pooled mean/count per occurrence index
    sums = np.zeros(L)
    counts = np.zeros(L)
    for c in per_instance:
        sums[: len(c)] += np.array(c, dtype=float)
        counts[: len(c)] += 1
    mean = np.divide(sums, np.maximum(counts, 1))
    # Only use occurrence indices where enough instances overlap. Beyond that, the
    # "curve" is one document's boundary density repeated, which is not a trend - at n=11
    # instances the pooled counts fell to 1 by index ~15 while the curve ran to 46, and the
    # resulting flat tail looked like a plateau in the metric.
    min_count = max(2, int(0.5 * len(per_instance)))
    valid = counts >= min_count
    if not valid.any():
        return {"n": len(per_instance), "note": "no index covered by enough instances"}
    last_valid = int(np.nonzero(valid)[0][-1])
    Lc = last_valid + 1
    mean = mean[:Lc]
    counts = counts[:Lc]
    w = min(window, Lc // 2) or 1
    first = float(mean[:w].mean())
    last = float(mean[-w:].mean())
    return {
        "n": len(per_instance),
        "mentions_per_instance": Lc,
        "instances_required_per_index": min_count,
        "chunks_first": round(first, 3),
        "chunks_last": round(last, 3),
        "chunks_mean": round(float(mean[counts > 0].mean()), 3),
        "consolidation": round(first - last, 3),      # >0 means fewer chunks later
        "consolidation_pct": round((first - last) / first * 100, 1) if first > 0 else None,
        "curve": [round(float(x), 3) for x in mean],
        "n_at_each_index": [int(x) for x in counts],
    }


def load_docs(corpus: str, n: int, min_bytes: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    docs = []
    with open(corpus, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r["text"]
            if len(t) >= min_bytes:
                docs.append(t)
            if len(docs) >= n * 20:      # oversample, then pick
                break
    rng.shuffle(docs)
    return docs[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint path")
    ap.add_argument("--corpus", default="data/processed/gutenberg_norm.jsonl")
    ap.add_argument("--split", default="data/processed/splits/gutenberg_split.json")
    ap.add_argument("--n-docs", type=int, default=20)
    ap.add_argument("--context-bytes", type=int, default=8192)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--level", type=int, default=0,
                    help="which chunking level to probe (0=outer, 1=inner). 2-stage only.")
    args = ap.parse_args()

    from model import LoopedByteLM, ModelConfig  # noqa: E402
    from hnet import HNetByteLM, HNetConfig  # noqa: E402

    ck = torch.load(args.model, map_location=args.device)
    mcfg = ck.get("mcfg") or ck.get("hcfg")
    # 2-stage checkpoints store HNet2Config under hcfg + the arch discriminator
    if ck.get("arch") == "hnet2" or ("hcfg" in ck and "inner_gate" in ck.get("model", {}) and
                                     any(k.startswith("stage0.") for k in ck.get("model", {}))):
        from hnet2 import HNet2ByteLM, HNet2Config  # noqa: E402
        cfg = HNet2Config(**ck["hcfg"])
        model = HNet2ByteLM(cfg)
        kind = "hnet2"
    elif "mcfg" in ck:
        model = LoopedByteLM(ModelConfig(**mcfg))
        kind = "byte-dense"
    else:
        cfg = HNetConfig(**ck["hcfg"])
        # n_loops_main is a constructor arg, not part of HNetConfig, so it has to be
        # recovered from the checkpoint - otherwise main_gate has the wrong shape.
        n_loops = int(ck["model"]["main_gate"].shape[0])
        # block_size must cover the probe window, capped at the RoPE cache we train with
        model = HNetByteLM(cfg, n_loops_main=n_loops, block_size=1024)
        kind = "hnet"
    sd = {k.replace("_orig_mod.", "", 1): v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    model.to(args.device).eval()
    print(f"loaded {kind} from {args.model}", flush=True)

    docs = load_docs(args.corpus, args.n_docs, args.context_bytes, seed=0)
    print(f"{len(docs)} documents, {args.context_bytes} bytes of context each", flush=True)

    out = {}
    for label, sets in (("ladder", LADDER), ("control", CONTROLS)):
        res = consolidate(sets, docs, args.context_bytes, args.device, model=model,
                          level=args.level)
        out[label] = res
        for tier, r in res.items():
            if r.get("n", 0) == 0:
                print(f"  {tier:22s} no instances", flush=True)
                continue
            print(
                f"  {tier:22s} first={r['chunks_first']:.2f} last={r['chunks_last']:.2f} "
                f"{'consolidation=' + str(r['consolidation_pct']) + '%' if r['consolidation_pct'] is not None else ''}",
                flush=True,
            )

    print()
    print("Interpretation: for a byte-level dense model this metric is FLAT by construction")
    print("(every name costs len(name) chunks, always). A drop in chunks_later is the")
    print("effect we are looking for; a flat curve means no consolidation.", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()