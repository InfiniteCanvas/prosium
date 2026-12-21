"""Shared utilities across training, post-training, evaluation, probes, and benchmarks."""
from __future__ import annotations

import json
import math
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
LN2 = math.log(2)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def host_ram_used_gib() -> float:
    """Return host RAM currently used (MemTotal - MemAvailable) in GiB from /proc/meminfo."""
    try:
        tot = avail = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    tot = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1])
                if tot and avail:
                    break
        return (tot - avail) / 1048576.0 if tot > 0 else 0.0
    except Exception:
        return 0.0


def load_jsonl(path: Path | str) -> list[dict]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (point_est, ci_low, ci_high) Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return p, max(0.0, ctr - half), min(1.0, ctr + half)


def cosine_lr(step: int, total: int, warmup: int, min_ratio: float = 0.1) -> float:
    if step <= warmup:
        return step / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def wsd_lr(step: int, total: int, warmup: int, decay_frac: float) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    return max(0.0, (total - step) / max(total - decay_start, 1))


def amp_ctx(dev: str | torch.device = "cuda"):
    is_cuda = (dev == "cuda" or (isinstance(dev, torch.device) and dev.type == "cuda"))
    if is_cuda and torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def no_amp_ctx(dev: str | torch.device = "cuda"):
    is_cuda = (dev == "cuda" or (isinstance(dev, torch.device) and dev.type == "cuda"))
    if is_cuda and torch.cuda.is_available():
        return torch.autocast("cuda", enabled=False)
    return nullcontext()


def build_cfg(ck: dict):
    """Reconstruct HNetV5Config from a checkpoint dict (`ck['hcfg']`)."""
    from hnet_v5 import HNetV5Config
    cfg = HNetV5Config()
    for k, v in ck["hcfg"].items():
        if hasattr(cfg, k):
            if isinstance(getattr(cfg, k), tuple) and isinstance(v, list):
                v = tuple(v)
            setattr(cfg, k, v)
    return cfg


def load_ckpt_model(
    path: str | Path,
    device: str | torch.device,
    *,
    block_size: int | None = None,
    no_flex: bool = False,
    lr_multipliers: tuple[float, ...] | None = None,
    strict: bool = True,
    eval_mode: bool = True,
):
    """Load an HNetV5ByteLM checkpoint and return `(model, cfg, ckpt_dict)`."""
    from hnet_v5 import HNetV5ByteLM
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = build_cfg(ck)
    if no_flex:
        cfg.flex_attention = False
        cfg.flex_kv_sharing = False
    if block_size is not None:
        cfg.block_size = int(block_size)
    if lr_multipliers is not None:
        cfg.lr_multipliers = lr_multipliers
    model = HNetV5ByteLM(cfg).to(device)
    model.load_state_dict(ck["model"], strict=strict)
    if eval_mode:
        model.eval()
    return model, cfg, ck


def masked_router_loss(ios, doc_mask: torch.Tensor, cfg) -> torch.Tensor:
    """Compute masked H-Net Eq.(10) ratio + chunk-rate losses over unpadded `doc_mask` bytes."""
    from hnet_ops import chunk_rate_loss, load_balancing_loss
    p0, b0 = ios[0]
    p0_m = p0[doc_mask].unsqueeze(0)
    b0_m = b0[doc_mask].unsqueeze(0)
    target_keep = 1.0 / cfg.stage0_downsample_factor
    loss = cfg.ratio_loss_weight * load_balancing_loss(p0_m, b0_m, cfg.stage0_downsample_factor)
    loss = loss + 0.5 * chunk_rate_loss(b0_m.float().mean(), target_keep)
    return loss


def parse_ckpt_specs(raw: list[str]) -> list[tuple[str, Path]]:
    """Parse `label=path` or bare `path` checkpoint arguments."""
    out = []
    for item in raw:
        if "=" in item:
            lbl, path = item.split("=", 1)
        else:
            p = Path(item)
            lbl, path = p.parent.name, item
        out.append((lbl, Path(path)))
    return out


def atomic_save(obj, path: Path | str) -> None:
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)
