#!/usr/bin/env python3
"""Measure per-pass residual norms, cosine similarity, and relative step movement inside InnerLoopedNet.

Writes a JSON report matching the schema of `runs/step2-1s-L2-R6/pass_norms.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_abl import build_buffer  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt())


@torch.no_grad()
def measure_pass_norms(model: HNetV5ByteLM, x_bytes: torch.Tensor, dev: str) -> dict:
    """Capture InnerLoopedNet's real input and trace per-pass update norms/cosines."""
    inner = model.inner
    captured = {}

    def _capture_in(_mod, inp):
        captured["z"] = inp[0].detach()
        return None

    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()
    hook = inner.register_forward_pre_hook(_capture_in)
    try:
        with amp:
            model(x_bytes)
    finally:
        hook.remove()

    z = captured["z"]
    with amp:
        x = inner.in_norm(inner.proj_in(z)) if inner.use_proj else inner.pad(z)
        for blk in inner.pre_blocks:
            x = blk(x)
        if inner.latent_init == "zero":
            m = torch.zeros_like(x)
        else:
            m = F.rms_norm(x.float(), (inner.d,)).to(x.dtype) if inner.state_norm else x
        x_read = inner.input_proj(x) if inner.input_proj is not None else None
        sharing = inner.kv_sharing and any(inner.is_attn)
        local_w = inner.local_window
        cap = None
        n_passes = int(inner.gate.shape[0])

        init_rms = round(_rms(m), 5)
        hc = getattr(inner, "hc", None)
        H = hc.expand(m) if hc is not None else None
        passes = []
        for r in range(n_passes):
            m_prev = m
            if H is not None:
                H_pre, H_post, H_res = hc.routing(H, r)
                m_in = hc.read(H, H_pre)
            elif inner.input_mix and r > 0:
                alpha = torch.sigmoid(inner.input_mix_logit).to(m.dtype)
                m_in = (1.0 - alpha) * m + alpha * x
            else:
                m_in = m
            h_in = inner.loop_norm(m_in) + inner.loop_pos[r]
            if x_read is not None:
                h_in = h_in + x_read
            out = h_in
            for i, blk in enumerate(inner.blocks):
                is_attn = inner.is_attn[i]
                shared = cap[i] if (r > 0 and cap is not None and is_attn) else None
                win = None if (r == 0 or not sharing or not is_attn) else local_w
                if r == 0 and sharing and is_attn:
                    blk.attn._capture = {}
                out = blk(out, shared=shared, window_override=win, pass_idx=r)
            if r == 0 and sharing:
                cap = []
                for i, blk in enumerate(inner.blocks):
                    if inner.is_attn[i]:
                        c = blk.attn._capture
                        cap.append((c["k"], c["v"], c["pos"]))
                        blk.attn._capture = None
                    else:
                        cap.append(None)
            delta = out - h_in
            if inner.orthogonal_write:
                hh = h_in / h_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                delta = delta - (delta * hh).sum(-1, keepdim=True) * hh
            if inner.write_norm:
                delta = F.rms_norm(delta, (delta.shape[-1],))
            step_vec_raw = inner.gate[r].to(m.dtype).unsqueeze(0).unsqueeze(0) * delta
            if H is not None:
                active = (inner.gate[r].detach().abs().amax() > 0).to(H.dtype)
                H = hc.write(H, step_vec_raw, H_post, H_res, active)
                m = hc.collapse(H)
                step_vec = m - m_prev
                Hf = F.normalize(H.float(), dim=-1)
                sim = torch.einsum("bmcd,bmed->bmce", Hf, Hf)
                off_mask = ~torch.eye(H.shape[2], dtype=torch.bool, device=H.device)
                stream_cos = float(sim[:, :, off_mask].mean())
            else:
                step_vec = step_vec_raw
                m = m + step_vec
                if inner.state_norm:
                    m = F.rms_norm(m.float(), (inner.d,)).to(m.dtype)
                stream_cos = None

            cos_state = float(
                F.cosine_similarity(m.float(), m_prev.float(), dim=-1).mean()
            )
            cos_step = float(
                F.cosine_similarity(step_vec.float(), m_prev.float(), dim=-1).mean()
            )
            prev_rms = max(_rms(m_prev), 1e-8)
            step_rms = _rms(step_vec)
            entry = {
                "pass": r + 1,
                "step_rms": round(step_rms, 5),
                "m_rms": round(_rms(m), 5),
                "cos_prev": round(cos_state, 5),
                "cos_step": round(cos_step, 5),
                "rel_move": round(step_rms / prev_rms, 5),
            }
            if stream_cos is not None:
                entry["stream_cos_mean"] = round(stream_cos, 5)
            passes.append(entry)

    rep = {"init_rms": init_rms, "passes": passes}
    if hc is not None:
        w = F.softmax(hc.exit_logits.float(), dim=0)
        rep["exit_weights"] = [round(float(v), 5) for v in w]
    if getattr(inner, "input_mix_logit", None) is not None:
        rep["input_mix_alpha"] = round(float(torch.sigmoid(inner.input_mix_logit)), 5)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=999_999)
    ap.add_argument("--bytes", type=int, default=None,
                    help="optional buffer size hint for build_buffer; defaults to batch * block")
    ap.add_argument("--eval-npy", default=None)
    ap.add_argument("--build-run-corpus", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.bytes is None:
        args.bytes = args.batch * args.block

    dev = args.device if torch.cuda.is_available() else "cpu"
    run_args = json.loads((Path(args.ckpt).parent / "config.json").read_text())["args"]
    ev, buf_desc = build_buffer(run_args, args)
    need = args.batch * args.block
    if len(ev) < need:
        raise SystemExit(f"eval buffer ({len(ev)} B) smaller than batch*block ({need} B)")
    x_bytes = torch.from_numpy(
        np.asarray(ev[:need], dtype=np.uint8).reshape(args.batch, args.block).astype(np.int64)
    ).to(dev)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HNetV5ByteLM(build_cfg(ck)).to(dev)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()

    rep = measure_pass_norms(model, x_bytes, dev)
    rep["ckpt"] = args.ckpt
    rep["buffer"] = buf_desc
    Path(args.out).write_text(json.dumps(rep, indent=2))
    print(f"pass_norms ({args.ckpt}): init_rms={rep['init_rms']}"
          + (f" alpha={rep['input_mix_alpha']}" if "input_mix_alpha" in rep else ""))
    for p in rep["passes"]:
        print(f"  pass {p['pass']}: step_rms={p['step_rms']:.4f} m_rms={p['m_rms']:.4f} "
              f"cos_prev={p['cos_prev']:.5f} rel_move={p['rel_move']:.5f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
