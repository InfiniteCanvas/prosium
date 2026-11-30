#!/usr/bin/env python3
"""Inspect Cartesia's trained H-Net: what does a working dynamic encoder look like?

Their pretrained 2-stage H-Net (hnet_2stage_L, byte-level, 1.75B params) is the
reference point for the question we are chasing: does the second stage of a real
H-Net carry information, and does its router stay confident?

Measured here:
  - the router's probability distribution at each stage (mean, std, fraction within
    +/-0.05 of the cut) - the statistic that collapsed to std 0.0028 in our run
  - the keep rate and the chunk count per stage
  - the inner stage's contribution: its blocks' outputs zeroed, which leaves the
    passthrough intact - the same ablation semantics as our inner_ablation_delta

Usage:
    uv run python experiments/train/inspect_reference_hnet.py \
        --ckpt <path to hnet_2stage_L.pt> --config tools/hnet_ref/configs/hnet_2stage_L.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/hnet_ref"))

from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig  # noqa: E402
from hnet.models.mixer_seq import HNetForCausalLM  # noqa: E402


def load_config(path: Path) -> HNetConfig:
    raw = json.loads(path.read_text())
    return HNetConfig(
        arch_layout=raw["arch_layout"],
        d_model=raw["d_model"],
        d_intermediate=raw["d_intermediate"],
        vocab_size=raw["vocab_size"],
        ssm_cfg=SSMConfig(**raw["ssm_cfg"]),
        attn_cfg=AttnConfig(**raw["attn_cfg"]),
        tie_embeddings=raw.get("tie_embeddings", False),
    )


def windows(cache_dir: Path, n: int, block: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    outs = []
    for name in ("fineweb_13750mb.eval.npy", "gutenberg_13750mb.eval.npy"):
        ev = np.load(cache_dir / name, mmap_mode="r")
        for _ in range(n // 2):
            s = int(rng.integers(0, max(1, len(ev) - block - 1)))
            outs.append(np.asarray(ev[s:s + block], dtype=np.int64))
    return torch.from_numpy(np.stack(outs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=str(ROOT / "tools/hnet_ref/configs/hnet_2stage_L.json"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "runs/audit/reference-hnet/reference.json"))
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    cfg = load_config(Path(args.config))
    model = HNetForCausalLM(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing[:5]:
        print("  first missing:", missing[:5], flush=True)
    # the reference runs in bf16 (their flash-attn path requires it)
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    # capture the routing statistics at every level
    stats: list[dict] = []
    routers: list = []

    def make_hook():
        def hook(mod, inputs, output):
            out = output
            p = out.boundary_prob[..., -1].float()      # (B, L) boundary probability
            b = out.boundary_mask.float()
            routers.append({
                "p_mean": float(p.mean()),
                "p_std": float(p.std()),
                "p_frac_at_thr": float(((p > 0.45) & (p < 0.55)).float().mean()),
                "p_frac_sat_hi": float((p > 0.99).float().mean()),
                "p_frac_sat_lo": float((p < 0.01).float().mean()),
                "keep": float(b.mean()),
                "chunks": float(b.sum(1).mean()),
            })
        return hook

    handles = []
    for name, mod in model.named_modules():
        if type(mod).__name__ == "RoutingModule":
            handles.append(mod.register_forward_hook(make_hook()))

    x = windows(Path(args.cache_dir), args.windows, args.block).to(device)  # int ids
    mask = torch.ones(x.shape[0], x.shape[1], dtype=torch.bool, device=device)

    def loss_and_logits():
        out = model(x, mask=mask)
        logits = out.logits if hasattr(out, "logits") else out
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits

    with torch.no_grad():
        logits = loss_and_logits()
    base_loss = float(torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))

    # ablate the innermost stage's blocks: their outputs zeroed, the passthrough kept.
    # That is exactly the "inner stack contributes nothing" ablation.
    inner_blocks = None
    for name, mod in model.named_modules():
        if type(mod).__name__ == "HNet" and getattr(mod, "is_innermost", False):
            inner_blocks = mod.main_network
            break
    # Two ablations, matching the two questions:
    #   blocks: the innermost stage's mixer and MLP outputs zeroed - the stage still
    #           passes its input through, so this asks "do the blocks add anything?"
    #   whole:  the innermost stage's output zeroed entirely - the stage contributes
    #           nothing at all, which is what our inner_ablation_delta measures.
    abl_loss = None
    whole_loss = None

    def _zero(m, i, o):
        if isinstance(o, tuple):
            return (torch.zeros_like(o[0]),) + tuple(o[1:])
        return torch.zeros_like(o)

    layers = getattr(inner_blocks, "layers", None) or getattr(inner_blocks, "blocks", None)
    if layers is not None:
        hooks = []
        for b in layers:
            for sub in ("mixer", "mlp"):
                mod = getattr(b, sub, None)
                if mod is not None:
                    hooks.append(mod.register_forward_hook(_zero))
        with torch.no_grad():
            logits = loss_and_logits()
        abl_loss = float(torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))
        for h in hooks:
            h.remove()

        hook = inner_blocks.register_forward_hook(_zero)
        with torch.no_grad():
            logits = loss_and_logits()
        whole_loss = float(torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 256).float(), x[:, 1:].reshape(-1)))
        hook.remove()
    else:
        print("innermost blocks not found; no ablation", flush=True)

    for h in handles:
        h.remove()

    report = {
        "ckpt": args.ckpt,
        "block": args.block,
        "windows": args.windows,
        "routing": stats or routers,
        "loss_nats": base_loss,
        "loss_nats_inner_blocks_ablated": abl_loss,
        "loss_nats_inner_whole_ablated": whole_loss,
        "inner_blocks_delta": (base_loss - abl_loss) if abl_loss is not None else None,
        "inner_whole_delta": (base_loss - whole_loss) if whole_loss is not None else None,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
