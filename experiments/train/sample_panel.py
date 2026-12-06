#!/usr/bin/env python3
"""Reusable frozen prose/register inference sample panel for HNetV5ByteLM checkpoints.

Works across 1-stage, 2-stage, --inner-write-norm, --inner-proj, --loop-kv-sharing,
--inner-input-mix, and GDN/GLA hybrid mixers via full-forward bf16 autocast decoding.

Usage:
    uv run python experiments/train/sample_panel.py \
        --panel experiments/train/prompts/prose_panel.json \
        --ckpts A-wn=runs/v13-ov-d384-L1-R1-wnorm/ckpt_0015000.pt \
                D=runs/v13-ov-d384-L1-R6-wnorm/ckpt_0015000.pt \
                B=runs/v13-ov-d384-L6-R1/ckpt_0015000.pt \
        --n-bytes 200 --temp 0.8 --top-p 0.92 --seed 1337 \
        --out-json runs/v13-step3/samples/v13_prose_samples.json \
        --out-md runs/v13-step3/samples/v13_prose_panel_side_by_side.md
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/train"))
from hnet_v5 import HNetV5ByteLM  # noqa: E402
from probe_cot_pair import build_cfg  # noqa: E402


@torch.no_grad()
def sample_full_forward(
    model: HNetV5ByteLM,
    prompt_bytes: bytes,
    n_bytes: int,
    temperature: float = 0.8,
    top_p: float = 0.92,
    seed: int = 1337,
    device: str | torch.device = "cuda",
    min_p: float = 0.0,
    dry_mult: float = 0.0,
    dry_base: float = 1.75,
    dry_min_len: int = 14,
    dry_window: int = 384,
) -> bytes:
    """Autoregressive byte generation using full forward passes under bf16 autocast."""
    was_training = model.training
    model.eval()
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    use_amp = dev.type == "cuda"
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    max_ctx = int(getattr(model.cfg, "block_size", 1024))
    ids = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed) if temperature > 0.0 else None
    hist = bytearray(prompt_bytes)
    out = bytearray()
    try:
        for _ in range(n_bytes):
            ctx = ids[:, -max_ctx:]
            with amp:
                logits, _ = model(ctx)
            lg = logits[0, -1, :].float()
            if dry_mult > 0.0 and len(hist) >= dry_min_len:
                w = bytes(hist[-dry_window:])
                m = dry_min_len - 1
                if m > 0 and len(w) > m:
                    tail = w[-m:]
                    max_l: dict[int, int] = {}
                    pos = 0
                    limit = len(w) - 1
                    while True:
                        idx = w.find(tail, pos)
                        if idx < 0 or idx + m >= len(w):
                            break
                        if idx + m < len(w):
                            b = w[idx + m]
                            ext = 0
                            tail_start = len(w) - m
                            while ext < 48 and (idx - ext - 1) >= 0 and (tail_start - ext - 1) >= 0:
                                if w[idx - ext - 1] == w[tail_start - ext - 1]:
                                    ext += 1
                                else:
                                    break
                            cand_l = m + 1 + ext
                            if cand_l > max_l.get(b, 0):
                                max_l[b] = cand_l
                        pos = idx + 1
                        if pos >= limit:
                            break
                    for b, match_l in max_l.items():
                        pen = min(20.0, dry_mult * (dry_base ** (match_l - dry_min_len)))
                        lg[b] = lg[b] - pen
            if temperature <= 0.0:
                nxt = int(lg.argmax().item())
            else:
                pr = torch.softmax(lg / max(temperature, 1e-6), dim=-1)
                if min_p > 0.0:
                    thresh = min_p * pr.max()
                    keep_minp = pr >= thresh
                    keep_minp[int(pr.argmax().item())] = True
                    pr = pr * keep_minp
                    pr = pr / pr.sum(dim=-1, keepdim=True)
                if 0.0 < top_p < 1.0:
                    sp, si = torch.sort(pr, descending=True, dim=-1)
                    cs = torch.cumsum(sp, dim=-1)
                    keep = (cs - sp) < top_p
                    keep[0] = True
                    pr = torch.zeros_like(pr).scatter_(-1, si, sp * keep)
                    pr = pr / pr.sum(dim=-1, keepdim=True)
                nxt = int(torch.multinomial(pr, 1, generator=g).item())
            out.append(nxt)
            hist.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    finally:
        model.train(was_training)
    return bytes(out)


def _diversity_stats(texts: list[str]) -> dict:
    unigrams, bigrams = [], []
    rep3_hits = 0
    for t in texts:
        ws = [w.lower().strip(".,!?;:\"'") for w in t.split() if w.strip(".,!?;:\"'")]
        unigrams.extend(ws)
        bigrams.extend(tuple(ws[i : i + 2]) for i in range(max(0, len(ws) - 1)))
        tg = [tuple(ws[i : i + 3]) for i in range(max(0, len(ws) - 2))]
        if len(tg) > len(set(tg)):
            rep3_hits += 1
    return {
        "distinct_1": round(len(set(unigrams)) / max(len(unigrams), 1), 4),
        "distinct_2": round(len(set(bigrams)) / max(len(bigrams), 1), 4),
        "rep_3_rate": round(rep3_hits / max(len(texts), 1), 4),
    }


def _parse_ckpt_specs(specs: list[str]) -> list[tuple[str, str]]:
    out = []
    for s in specs:
        if "=" in s:
            lbl, path = s.split("=", 1)
            out.append((lbl.strip(), path.strip()))
        else:
            p = Path(s)
            out.append((p.parent.name, s))
    return out


def render_prose_html(payload: dict, out_html: Path) -> None:
    """Write a self-contained HTML viewer for side-by-side prose panel samples."""
    models = payload["models"]
    labels = list(models.keys())
    prompts = models[labels[0]]["entries"]
    registers = sorted({e["register"] for e in prompts})

    rows_html = []
    for lbl in labels:
        m = models[lbl]
        gs, ss = m["greedy_stats"], m["sampled_stats"]
        rows_html.append(
            f"<tr><td><strong>{html.escape(lbl)}</strong></td>"
            f"<td>{m['step']}</td><td>{m['n_params']:,}</td>"
            f"<td><code>{gs['distinct_2']:.3f}</code> / <code>{gs['rep_3_rate']:.3f}</code></td>"
            f"<td><code>{ss['distinct_2']:.3f}</code> / <code>{ss['rep_3_rate']:.3f}</code></td></tr>"
        )

    filter_btns = ['<button class="pill active" data-reg="all">All</button>'] + [
        f'<button class="pill" data-reg="{html.escape(r)}">{html.escape(r)}</button>'
        for r in registers
    ]

    cards_html = []
    for idx, item in enumerate(prompts, 1):
        reg = html.escape(item["register"])
        pid = html.escape(item["id"])
        pr_esc = html.escape(item["prompt"])
        cols_html = []
        for lbl in labels:
            e = models[lbl]["entries"][idx - 1]
            s_esc = html.escape(e["sampled"])
            g_esc = html.escape(e["greedy"])
            cols_html.append(
                f'<div class="col">'
                f'<div class="col-hdr">{html.escape(lbl)}</div>'
                f'<div class="mode-block mode-sampled"><span class="tag tag-s">Sampled</span>'
                f'<div class="gen-box"><span class="pr-dim">{pr_esc}</span><span class="gen-hi">{s_esc}</span></div></div>'
                f'<div class="mode-block mode-greedy"><span class="tag tag-g">Greedy</span>'
                f'<div class="gen-box"><span class="pr-dim">{pr_esc}</span><span class="gen-hi">{g_esc}</span></div></div>'
                f'</div>'
            )
        cards_html.append(
            f'<section class="card" data-reg="{reg}">'
            f'<div class="card-hdr"><span class="idx">#{idx}</span> <code>{pid}</code> '
            f'<span class="reg-badge">{reg}</span></div>'
            f'<pre class="prompt-box">{pr_esc}</pre>'
            f'<div class="grid">{"".join(cols_html)}</div>'
            f'</section>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(payload.get("panel_name") or "Prose Sample Panel")}</title>
<style>
  :root {{ --bg:#f6f8fa; --card:#ffffff; --bd:#d0d7de; --fg:#1f2328; --muted:#656d76; --acc:#0969da; --hi:#0a3069; --hibg:#eef6ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); }}
  .wrap {{ max-width:1440px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:var(--muted); margin-bottom:16px; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--bd); border-radius:8px; overflow:hidden; margin-bottom:18px; }}
  th,td {{ padding:8px 12px; border-bottom:1px solid var(--bd); text-align:left; font-size:13px; }}
  th {{ background:#f0f3f6; font-weight:600; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; margin-bottom:18px; position:sticky; top:0; background:var(--bg); padding:8px 0; z-index:10; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .pill,.mbtn {{ border:1px solid var(--bd); background:var(--card); color:var(--fg); padding:5px 11px; border-radius:999px; cursor:pointer; font-size:12px; }}
  .pill.active,.mbtn.active {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:16px; margin-bottom:16px; }}
  .card-hdr {{ display:flex; align-items:center; gap:8px; margin-bottom:10px; }}
  .idx {{ font-weight:700; color:var(--muted); }}
  .reg-badge {{ background:#eaeef2; padding:2px 8px; border-radius:999px; font-size:12px; color:#24292f; }}
  .prompt-box {{ margin:0 0 12px; padding:10px 12px; background:#f6f8fa; border:1px solid var(--bd); border-radius:6px; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:12px; }}
  .col {{ border:1px solid var(--bd); border-radius:8px; padding:10px; background:#fbfcfd; }}
  .col-hdr {{ font-weight:700; margin-bottom:8px; font-size:13px; border-bottom:1px solid var(--bd); padding-bottom:4px; }}
  .mode-block {{ margin-bottom:10px; }}
  .mode-block:last-child {{ margin-bottom:0; }}
  .tag {{ display:inline-block; font-size:11px; font-weight:600; padding:1px 6px; border-radius:4px; margin-bottom:4px; }}
  .tag-s {{ background:#ddf4ff; color:#0969da; }}
  .tag-g {{ background:#eaeef2; color:#57606a; }}
  .gen-box {{ white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; line-height:1.45; background:#fff; border:1px solid #eaeef2; border-radius:6px; padding:8px; }}
  .pr-dim {{ color:var(--muted); }}
  .gen-hi {{ color:var(--hi); background:var(--hibg); font-weight:500; }}
  body[data-mode="sampled"] .mode-greedy {{ display:none; }}
  body[data-mode="greedy"] .mode-sampled {{ display:none; }}
</style>
</head>
<body data-mode="sampled">
<div class="wrap">
  <h1>Inference Sample Panel — {html.escape(payload.get("panel_name") or "Prose Panel")}</h1>
  <div class="sub">n_bytes={payload['n_bytes']} | sampled: temp={payload['temperature']}, top_p={payload['top_p']}, seed={payload['seed']} | greedy: temp=0.0</div>
  <table>
    <thead><tr><th>Model</th><th>Step</th><th>Params</th><th>Greedy d2 / rep-3</th><th>Sampled d2 / rep-3</th></tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
  <div class="toolbar">
    <div class="pills">{"".join(filter_btns)}</div>
    <div class="pills">
      <button class="mbtn active" data-mode="sampled">Sampled</button>
      <button class="mbtn" data-mode="greedy">Greedy</button>
      <button class="mbtn" data-mode="both">Both</button>
    </div>
  </div>
  {"".join(cards_html)}
</div>
<script>
document.querySelectorAll('.pill[data-reg]').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.pill[data-reg]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const r = btn.dataset.reg;
    document.querySelectorAll('.card').forEach(c => {{
      c.style.display = (r === 'all' || c.dataset.reg === r) ? '' : 'none';
    }});
  }};
}});
document.querySelectorAll('.mbtn[data-mode]').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.mbtn[data-mode]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    document.body.dataset.mode = btn.dataset.mode;
  }};
}});
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc)
    print(f"Wrote {out_html}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="experiments/train/prompts/prose_panel.json")
    ap.add_argument("--ckpts", nargs="+", required=True, help="label=path or path")
    ap.add_argument("--n-bytes", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--dry-mult", type=float, default=0.0)
    ap.add_argument("--dry-base", type=float, default=1.75)
    ap.add_argument("--dry-min-len", type=int, default=14)
    ap.add_argument("--dry-window", type=int, default=384)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-html", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device if torch.cuda.is_available() else "cpu"
    panel = json.loads(Path(args.panel).read_text())
    prompts = panel["prompts"]
    specs = _parse_ckpt_specs(args.ckpts)

    results_by_label: dict[str, dict] = {}
    for label, ckpt_path in specs:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = HNetV5ByteLM(build_cfg(ck)).to(dev)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        print(f"Sampling {label} ({ckpt_path}, step={ck.get('step')}, params={model.n_params():,})...", flush=True)

        entries = []
        for idx, item in enumerate(prompts):
            pb = item["prompt"].encode("utf-8")
            g_bytes = sample_full_forward(
                model, pb, args.n_bytes, temperature=0.0, top_p=1.0, seed=args.seed + idx, device=dev,
                dry_mult=args.dry_mult, dry_base=args.dry_base,
                dry_min_len=args.dry_min_len, dry_window=args.dry_window,
            )
            s_bytes = sample_full_forward(
                model, pb, args.n_bytes, temperature=args.temp, top_p=args.top_p, seed=args.seed + idx, device=dev,
                min_p=args.min_p, dry_mult=args.dry_mult, dry_base=args.dry_base,
                dry_min_len=args.dry_min_len, dry_window=args.dry_window,
            )
            entries.append({
                "id": item["id"],
                "register": item["register"],
                "prompt": item["prompt"],
                "greedy": g_bytes.decode("utf-8", "replace"),
                "sampled": s_bytes.decode("utf-8", "replace"),
            })

        results_by_label[label] = {
            "ckpt": ckpt_path,
            "step": ck.get("step"),
            "n_params": model.n_params(),
            "greedy_stats": _diversity_stats([e["greedy"] for e in entries]),
            "sampled_stats": _diversity_stats([e["sampled"] for e in entries]),
            "entries": entries,
        }
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "panel": args.panel,
        "panel_name": panel.get("panel_name"),
        "n_bytes": args.n_bytes,
        "temperature": args.temp,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "dry_mult": args.dry_mult,
        "dry_base": args.dry_base,
        "dry_min_len": args.dry_min_len,
        "dry_window": args.dry_window,
        "seed": args.seed,
        "models": results_by_label,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_json}")

    if args.out_md:
        md_lines = [
            f"# Inference Sample Panel — {panel.get('panel_name', 'prose_panel')}",
            "",
            f"- **Params:** `n_bytes={args.n_bytes}`, `temp={args.temp}`, `top_p={args.top_p}`, `seed={args.seed}`",
            "",
            "## Summary Diversity Stats",
            "",
            "| Model | Step | Params | Greedy `distinct-2` / `rep-3` | Sampled `distinct-2` / `rep-3` |",
            "| --- | ---: | ---: | --- | --- |",
        ]
        for label, mres in results_by_label.items():
            gs = mres["greedy_stats"]
            ss = mres["sampled_stats"]
            md_lines.append(
                f"| **{label}** | {mres['step']} | {mres['n_params']:,} | "
                f"`{gs['distinct_2']:.3f}` / `{gs['rep_3_rate']:.3f}` | "
                f"`{ss['distinct_2']:.3f}` / `{ss['rep_3_rate']:.3f}` |"
            )
        md_lines.append("")
        for idx, item in enumerate(prompts):
            md_lines.append(f"## {idx + 1}. `{item['id']}` (`{item['register']}`)")
            md_lines.append("")
            md_lines.append("**Prompt:**")
            md_lines.append("```text")
            md_lines.append(item["prompt"])
            md_lines.append("```")
            md_lines.append("")
            for label, mres in results_by_label.items():
                e = mres["entries"][idx]
                md_lines.append(f"- **{label} (sampled):** {e['sampled']!r}")
                md_lines.append(f"- **{label} (greedy):** {e['greedy']!r}")
            md_lines.append("")
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(md_lines))
        print(f"Wrote {out_md}")
    if args.out_html:
        render_prose_html(payload, Path(args.out_html))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
