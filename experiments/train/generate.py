"""Generate samples from a trained checkpoint.

Byte-level models need no tokenizer, so this is just a decode loop: feed bytes, sample
next byte, append. No vocab, no unk tokens - whatever it wants to emit it can emit.

    uv run python experiments/train/generate.py \
        --model runs/hnet2-v2/ckpt_0046000.pt --prompts docs/sample_prompts.txt

Sampling defaults are deliberately conservative because this model is small and
under-trained: temperature 0.9 with top-p 0.95 avoids both the repetitive degenerate mode
(greedy / low temperature) and pure noise (high temperature). Every prompt is run at a
couple of temperatures so you can see what is a model property and what is a sampling
artefact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

DEFAULT_PROMPTS = [
    "The sea was not calm that night, and the",
    "She opened the letter a second time, as if",
    "He had never been afraid of the dark until",
    "The old man sold fish in the market every morning, and",
    "Rain fell on the empty street. In the doorway,",
    "They buried the dog behind the house, and nobody spoke until",
]


def load_model(path: str, device: str):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("arch") == "hnet2" or any(k.startswith("stage0.") for k in ck["model"]):
        from hnet2 import HNet2ByteLM, HNet2Config
        m = HNet2ByteLM(HNet2Config(**ck["hcfg"]))
        kind = "hnet2 (2-stage, looped inner)"
    elif "mcfg" in ck:
        from model import LoopedByteLM, ModelConfig
        m = LoopedByteLM(ModelConfig(**ck["mcfg"]))
        kind = "byte-level looped dense (baseline)"
    else:
        from hnet import HNetByteLM, HNetConfig
        cfg = HNetConfig(**ck["hcfg"])
        n = int(ck["model"]["main_gate"].shape[0])
        m = HNetByteLM(cfg, n_loops_main=n, block_size=1024)
        kind = "hnet (1-stage)"
    sd = {k.replace("_orig_mod.", "", 1): v for k, v in ck["model"].items()}
    m.load_state_dict(sd)
    return m.to(device).eval(), kind


@torch.no_grad()
def generate(model, prompt: str, n_bytes: int, temperature: float, top_p: float,
             device: str, incremental: bool = True, hybrid: bool = False) -> str:
    if incremental:
        return _generate_incremental(model, prompt, n_bytes, temperature, top_p,
                                     device, hybrid)
    ids = torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long, device=device)[None]
    out = ids
    for _ in range(n_bytes):
        # feed at most block_size bytes of context
        ctx = out[:, -1024:]
        logits, _ = model(ctx)
        logits = logits[:, -1, :].float() / max(temperature, 1e-6)
        probs = torch.softmax(logits, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sp, dim=-1)
            keep = cum - sp < top_p          # standard nucleus: drop beyond the mass
            keep[..., 0] = True
            probs = torch.zeros_like(probs).scatter_(-1, si, sp * keep)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        nxt = torch.multinomial(probs, 1)
        out = torch.cat([out, nxt], dim=1)
    # out is int64; tobytes() would reinterpret each as 8 bytes (one value + 7 nulls).
    # Cast to uint8 first - that is the actual byte stream.
    new = out[0, ids.shape[1]:].to(torch.uint8).cpu().numpy()
    return new.tobytes().decode("utf-8", errors="replace")


@torch.no_grad()
def _generate_incremental(model, prompt: str, n_bytes: int, temperature: float,
                          top_p: float, device: str, hybrid: bool) -> str:
    """KV-cached generation: one forward per byte instead of one per byte over the whole
    context. Verified to reproduce the full-forward logits exactly."""
    from incremental import DecodeState, decode_step
    state = DecodeState(hybrid=hybrid)
    ids = list(prompt.encode("utf-8"))
    for b in ids:
        decode_step(model, b, state)
    out = bytearray(ids)
    for _ in range(n_bytes):
        logits = decode_step(model, out[-1], state)
        logits = logits.float() / max(temperature, 1e-6)
        probs = torch.softmax(logits, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp, dim=-1)
            keep = cum - sp < top_p
            keep[0] = True
            probs = torch.zeros_like(probs).scatter_(0, si, sp * keep)
            probs = probs / probs.sum()
        nxt = int(torch.multinomial(probs, 1))
        out.append(nxt)
    return bytes(out[len(ids):]).decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default=None, help="file with one prompt per line")
    ap.add_argument("--n-bytes", type=int, default=400)
    ap.add_argument("--temperatures", default="0.7,0.9")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-incremental", action="store_true",
                    help="re-run the whole context per byte (slow; for comparison)")
    ap.add_argument("--hybrid-kv", action="store_true",
                    help="use GLM-5.4's hybrid KV (changes the model's function)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model, kind = load_model(args.model, device)
    prompts = (Path(args.prompts).read_text().splitlines() if args.prompts
               else DEFAULT_PROMPTS)
    prompts = [p for p in prompts if p.strip()]

    results = []
    print(f"model: {kind}")
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print(f"sampling: {args.n_bytes} bytes, top_p={args.top_p}, temps={args.temperatures}")
    for t in [float(x) for x in args.temperatures.split(",")]:
        print("\n" + "=" * 78)
        print(f"TEMPERATURE {t}")
        print("=" * 78)
        for p in prompts:
            text = generate(model, p, args.n_bytes, t, args.top_p, device,
                            incremental=not args.no_incremental, hybrid=args.hybrid_kv)
            print(f"\n--- prompt: {p!r}")
            print(repr(text[:args.n_bytes]))
            print(text[:args.n_bytes])
            results.append({"temperature": t, "prompt": p, "continuation": text})

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()