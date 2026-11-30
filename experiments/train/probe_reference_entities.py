#!/usr/bin/env python3
"""Does a real dynamic encoder consolidate invented names? Ask Cartesia's H-Net.

Our probe (experiments/train/probes_v5.py) measures, for an invented name:
    surprise(name | mentioned earlier in the context) - surprise(name | not mentioned)
in nats/byte. A positive margin means the name was consolidated into the context.

This runs the same probe against the pretrained hnet_2stage_L, so the project's
question (Q3 in docs/architecture-sweep.md Block C) has an answer from a model that
actually does dynamic chunking.

Usage:
    uv run python experiments/train/probe_reference_entities.py \
        --ckpt /media/chaana/Data/prosium/hf-ref/hnet_2stage_L.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
# order matters: our own experiments/train/hnet.py would shadow the reference package
sys.path.insert(0, str(ROOT / "experiments" / "train"))
sys.path.insert(0, str(ROOT / "tools/hnet_ref"))

from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig  # noqa: E402
from hnet.models.mixer_seq import HNetForCausalLM  # noqa: E402
from probes_v5 import FACTS  # noqa: E402


def load_config(path: Path) -> HNetConfig:
    raw = json.loads(path.read_text())
    return HNetConfig(
        arch_layout=raw["arch_layout"], d_model=raw["d_model"],
        d_intermediate=raw["d_intermediate"], vocab_size=raw["vocab_size"],
        ssm_cfg=SSMConfig(**raw["ssm_cfg"]), attn_cfg=AttnConfig(**raw["attn_cfg"]),
        tie_embeddings=raw.get("tie_embeddings", False))


def prose() -> bytes:
    """Some prose for the filler; the reference model's own training data is FineWeb-Edu,
    so this is only a carrier."""
    ev = np.load(ROOT / "data/processed/v5cache/gutenberg_13750mb.eval.npy", mmap_mode="r")
    return bytes(np.asarray(ev[:2000], dtype=np.int64).tolist())


@torch.no_grad()
def surprise(model, text: bytes, fact: bytes, device) -> float:
    ids = torch.tensor([list(text)], dtype=torch.long, device=device)
    mask = torch.ones(1, ids.shape[1], dtype=torch.bool, device=device)
    out = model(ids, mask=mask)
    logits = out.logits if hasattr(out, "logits") else out
    lp = F.log_softmax(logits[0].float(), -1)
    pos = text.rfind(fact)
    if pos < 0:
        return float("nan")
    vals = [-lp[pos + j - 1, text[pos + j]].item() for j in range(1, len(fact))]
    return float(np.mean(vals))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=str(ROOT / "tools/hnet_ref/configs/hnet_2stage_L.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "runs/audit/reference-hnet/entities.json"))
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    model = HNetForCausalLM(load_config(Path(args.config)))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model", ck), strict=False)
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    filler = prose()
    out = {}
    for d in (200, 500, 1000):
        seen_s, ctrl_s = [], []
        for fact in FACTS:
            f = fact.encode() if isinstance(fact, str) else fact
            if len(filler) < d + 64:
                continue
            fill = filler[:d]
            seen_s.append(surprise(model, b"Remember this name: " + f + b".\n\n" + fill
                                   + b"\n\nThe name was " + f, f, device))
            ctrl_s.append(surprise(model, fill + b"\n\nThe name was " + f, f, device))
        if not seen_s:
            continue
        seen, ctrl = float(np.mean(seen_s)), float(np.mean(ctrl_s))
        out[str(d)] = {"seen": seen, "control": ctrl, "margin": ctrl - seen,
                       "margin_over_control": (ctrl - seen) / max(ctrl, 1e-9),
                       "n": len(seen_s)}
        print(f"d={d}: seen {seen:.4f}  control {ctrl:.4f}  margin {ctrl - seen:+.4f} nats/byte "
              f"({(ctrl - seen) / max(ctrl, 1e-9) * 100:+.1f}% of control)", flush=True)

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
