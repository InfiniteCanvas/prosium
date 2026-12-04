#!/usr/bin/env python3
"""Render standalone HTML (and optional Markdown) side-by-side comparison for RPG NPC bark eval JSONs.

Usage:
    uv run python experiments/train/render_rpg_html.py \
        --evals A-wn=runs/v13-step3/rpg_eval/sft_A-wn.json \
                D=runs/v13-step3/rpg_eval/sft_D.json \
                B=runs/v13-step3/rpg_eval/sft_B.json \
        --out-html runs/v13-step3/rpg_eval/rpg_bark_samples.html \
        --out-md runs/v13-step3/rpg_eval/panel_samples_side_by_side.md
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def _parse_specs(specs: list[str]) -> list[tuple[str, str]]:
    out = []
    for s in specs:
        if "=" in s:
            lbl, path = s.split("=", 1)
            out.append((lbl.strip(), path.strip()))
        else:
            p = Path(s)
            out.append((p.stem, s))
    return out


def _badge(ok: bool, name: str) -> str:
    cls = "b-pass" if ok else "b-fail"
    txt = f"{name}: {'PASS' if ok else 'FAIL'}"
    return f'<span class="badge {cls}">{html.escape(txt)}</span>'


def render_html(models: dict[str, dict], out_html: Path) -> None:
    labels = list(models.keys())
    panels_by_lbl = {lbl: {p["id"]: p for p in models[lbl]["panel_samples"]} for lbl in labels}
    order = [p["id"] for p in models[labels[0]]["panel_samples"]]

    intents = sorted({panels_by_lbl[labels[0]][pid]["intent"] for pid in order})
    modes = sorted({panels_by_lbl[labels[0]][pid]["mode"] for pid in order})

    summary_rows = []
    for lbl in labels:
        d = models[lbl]
        lm = d["loss_metrics"]
        ab = lm["ablations"]
        g_s = d["generation"].get("sampled_t0.7_p0.9", {})
        g_g = d["generation"].get("greedy", {})
        s_fmt = g_s.get("format", {}).get("format_pass", {}).get("rate", float("nan"))
        s_grd = g_s.get("grounding", {}).get("grounding_pass", {}).get("rate", float("nan"))
        s_str = g_s.get("grounding", {}).get("full_strict_pass", {}).get("rate", float("nan"))
        g_str = g_g.get("grounding", {}).get("full_strict_pass", {}).get("rate", float("nan"))
        acc = g_s.get("accent_markers", {}).get("overall_gen_rate", float("nan"))
        d2 = g_s.get("diversity", {}).get("distinct_2", float("nan"))
        r3 = g_s.get("diversity", {}).get("rep_3_rate", float("nan"))
        summary_rows.append(
            f"<tr><td><strong>{html.escape(lbl)}</strong></td>"
            f"<td>{d.get('step')}</td><td>{d.get('n_params', 0):,}</td>"
            f"<td><code>{lm['bark_weighted_bpb']:.4f}</code></td>"
            f"<td><code>{lm['fact_weighted_bpb']:.4f}</code></td>"
            f"<td><code>{ab['gate_zero']['delta_nats']:+.4f}</code> / <code>{ab['resample']['delta_nats']:+.4f}</code></td>"
            f"<td><code>{lm['gshare_pct']:.1f}%</code></td>"
            f"<td><code>{s_fmt*100:.1f}%</code> / <code>{s_grd*100:.1f}%</code> / <code>{s_str*100:.1f}%</code></td>"
            f"<td><code>{g_str*100:.1f}%</code></td>"
            f"<td><code>{acc*100:.1f}%</code></td>"
            f"<td><code>{d2:.3f}</code> / <code>{r3:.3f}</code></td></tr>"
        )

    intent_pills = ['<button class="pill active" data-intent="all">All intents</button>'] + [
        f'<button class="pill" data-intent="{html.escape(it)}">{html.escape(it)}</button>'
        for it in intents
    ]
    mode_pills = ['<button class="mpill active" data-modefilter="all">All modes</button>'] + [
        f'<button class="mpill" data-modefilter="{html.escape(m)}">{html.escape(m)}</button>'
        for m in modes
    ]

    cards = []
    for idx, pid in enumerate(order, 1):
        ref = panels_by_lbl[labels[0]][pid]
        req_str = ", ".join(f"{s}={v}" for s, v in ref["required"]) if ref["required"] else "none"
        cols = []
        for lbl in labels:
            p = panels_by_lbl[lbl][pid]
            sp = p["sampled"]
            gp = p["greedy"]
            cols.append(
                f'<div class="col">'
                f'<div class="col-hdr">{html.escape(lbl)}</div>'
                f'<div class="mode-block mode-sampled">'
                f'<div class="badges"><span class="tag tag-s">Sampled</span> '
                f'{_badge(sp["format_pass"], "Fmt")} {_badge(sp["grounding_pass"], "Grd")} {_badge(sp["full_strict_pass"], "Strict")}</div>'
                f'<div class="reply-box">{html.escape(sp["reply"])}</div></div>'
                f'<div class="mode-block mode-greedy">'
                f'<div class="badges"><span class="tag tag-g">Greedy</span> '
                f'{_badge(gp["format_pass"], "Fmt")} {_badge(gp["grounding_pass"], "Grd")} {_badge(gp["full_strict_pass"], "Strict")}</div>'
                f'<div class="reply-box">{html.escape(gp["reply"])}</div></div>'
                f'</div>'
            )
        cards.append(
            f'<section class="card" data-intent="{html.escape(ref["intent"])}" data-modefilter="{html.escape(ref["mode"])}">'
            f'<div class="card-hdr">'
            f'<span class="idx">#{idx}</span> <code>id={pid}</code> '
            f'<span class="chip">{html.escape(ref["role"])}</span>'
            f'<span class="chip">{html.escape(ref["intent"])}</span>'
            f'<span class="chip">{html.escape(ref["mode"])}</span>'
            f'<span class="chip">turns={ref["n_turns"]}</span>'
            f'</div>'
            f'<pre class="prompt-box">{html.escape(ref["prompt"])}</pre>'
            f'<div class="ref-row"><strong>Required:</strong> <code>{html.escape(req_str)}</code><br>'
            f'<strong>Reference:</strong> <span class="ref-txt">{html.escape(ref["reference"])}</span></div>'
            f'<div class="grid">{"".join(cols)}</div>'
            f'</section>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RPG NPC Bark Eval — Side-by-Side Panel</title>
<style>
  :root {{ --bg:#f6f8fa; --card:#fff; --bd:#d0d7de; --fg:#1f2328; --muted:#656d76; --acc:#0969da; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); }}
  .wrap {{ max-width:1460px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:var(--muted); margin-bottom:14px; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--bd); border-radius:8px; overflow:hidden; margin-bottom:16px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--bd); text-align:left; font-size:12.5px; }}
  th {{ background:#f0f3f6; font-weight:600; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; margin-bottom:16px; position:sticky; top:0; background:var(--bg); padding:8px 0; z-index:10; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .pill,.mpill,.mbtn {{ border:1px solid var(--bd); background:var(--card); color:var(--fg); padding:4px 10px; border-radius:999px; cursor:pointer; font-size:12px; }}
  .pill.active,.mpill.active,.mbtn.active {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:16px; margin-bottom:16px; }}
  .card-hdr {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:10px; }}
  .idx {{ font-weight:700; color:var(--muted); }}
  .chip {{ background:#eaeef2; padding:2px 8px; border-radius:999px; font-size:12px; }}
  .prompt-box {{ margin:0 0 10px; padding:10px 12px; background:#f6f8fa; border:1px solid var(--bd); border-radius:6px; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
  .ref-row {{ background:#f0f7ff; border:1px solid #b6e3ff; border-radius:6px; padding:8px 12px; margin-bottom:12px; font-size:13px; }}
  .ref-txt {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:12px; }}
  .col {{ border:1px solid var(--bd); border-radius:8px; padding:10px; background:#fbfcfd; }}
  .col-hdr {{ font-weight:700; margin-bottom:8px; font-size:13px; border-bottom:1px solid var(--bd); padding-bottom:4px; }}
  .mode-block {{ margin-bottom:10px; }}
  .mode-block:last-child {{ margin-bottom:0; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:4px; align-items:center; margin-bottom:5px; }}
  .tag {{ font-size:11px; font-weight:600; padding:1px 6px; border-radius:4px; }}
  .tag-s {{ background:#ddf4ff; color:#0969da; }}
  .tag-g {{ background:#eaeef2; color:#57606a; }}
  .badge {{ font-size:11px; font-weight:600; padding:1px 6px; border-radius:4px; }}
  .b-pass {{ background:#dafbe1; color:#116329; }}
  .b-fail {{ background:#ffebe9; color:#cf222e; }}
  .reply-box {{ white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px; background:#fff; border:1px solid #eaeef2; border-radius:6px; padding:8px; }}
  body[data-mode="sampled"] .mode-greedy {{ display:none; }}
  body[data-mode="greedy"] .mode-sampled {{ display:none; }}
</style>
</head>
<body data-mode="sampled">
<div class="wrap">
  <h1>RPG NPC Bark Evaluation — 20-Prompt Side-by-Side Panel</h1>
  <div class="sub">Evaluated on 540 strictly disjoint held-out prompts (unseen places, rumors, items, greet/warn/trade details). Sampled: temp=0.7, top_p=0.9, seed=1234.</div>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Best Step</th><th>Params</th><th>Bark bpb</th><th>Fact bpb</th>
        <th>gz / rs (nats)</th><th>gshare</th><th>Sampled Fmt / Grd / Strict</th>
        <th>Greedy Strict</th><th>Accent</th><th>Sampled d2 / rep-3</th>
      </tr>
    </thead>
    <tbody>{"".join(summary_rows)}</tbody>
  </table>
  <div class="toolbar">
    <div class="pills">{"".join(intent_pills)}</div>
    <div class="pills">{"".join(mode_pills)}</div>
    <div class="pills">
      <button class="mbtn active" data-mode="sampled">Sampled</button>
      <button class="mbtn" data-mode="greedy">Greedy</button>
      <button class="mbtn" data-mode="both">Both</button>
    </div>
  </div>
  {"".join(cards)}
</div>
<script>
let curIntent = 'all', curModeFilter = 'all';
function applyFilters() {{
  document.querySelectorAll('.card').forEach(c => {{
    const okI = (curIntent === 'all' || c.dataset.intent === curIntent);
    const okM = (curModeFilter === 'all' || c.dataset.modefilter === curModeFilter);
    c.style.display = (okI && okM) ? '' : 'none';
  }});
}}
document.querySelectorAll('.pill[data-intent]').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.pill[data-intent]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curIntent = btn.dataset.intent;
    applyFilters();
  }};
}});
document.querySelectorAll('.mpill[data-modefilter]').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.mpill[data-modefilter]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curModeFilter = btn.dataset.modefilter;
    applyFilters();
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


def render_md(models: dict[str, dict], out_md: Path) -> None:
    labels = list(models.keys())
    panels_by_lbl = {lbl: {p["id"]: p for p in models[lbl]["panel_samples"]} for lbl in labels}
    order = [p["id"] for p in models[labels[0]]["panel_samples"]]
    lines = [
        "# RPG NPC Bark Evaluation — 20-Prompt Frozen Side-by-Side Panel",
        "",
    ]
    for idx, pid in enumerate(order, 1):
        ref = panels_by_lbl[labels[0]][pid]
        lines.append(f"## {idx}. `id={pid}` — `{ref['role']}` | `{ref['intent']}` | `{ref['mode']}` | turns={ref['n_turns']}")
        lines.append("")
        lines.append("```text")
        lines.append(ref["prompt"])
        lines.append("```")
        lines.append(f"- **Required:** `{ref['required']}`")
        lines.append(f"- **Reference:** {ref['reference']!r}")
        for lbl in labels:
            p = panels_by_lbl[lbl][pid]
            g, s = p["greedy"], p["sampled"]
            lines.append(f"- **{lbl} (sampled)** `[fmt={s['format_pass']}, grd={s['grounding_pass']}, strict={s['full_strict_pass']}]`: {s['reply']!r}")
            lines.append(f"- **{lbl} (greedy)** `[fmt={g['format_pass']}, grd={g['grounding_pass']}, strict={g['full_strict_pass']}]`: {g['reply']!r}")
        lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines))
    print(f"Wrote {out_md}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", nargs="+", required=True, help="label=path or path")
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    models = {lbl: json.loads(Path(p).read_text()) for lbl, p in _parse_specs(args.evals)}
    render_html(models, Path(args.out_html))
    if args.out_md:
        render_md(models, Path(args.out_md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
