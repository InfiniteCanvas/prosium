#!/usr/bin/env python3
"""Draw the prosium architecture as a standalone SVG.

No dependencies (no graphviz, no matplotlib): emits SVG text directly, so it renders in
any browser, in the DSH GUI, and diffs sanely in git.

    uv run python tools/viz/architecture.py --out docs/architecture.svg

The diagram describes the INTENDED joint architecture (looped layers + dynamic chunking,
trained end-to-end). Where the current code differs from what is drawn, the diagram says
so -- see the "STATUS" callouts -- because a diagram that silently shows the design as
built is how design documents start lying.
"""

from __future__ import annotations

import argparse

# palette
INK = "#1a1a1a"
MUTED = "#6b6b6b"
LINE = "#9a9a9a"
BYTES = "#e8f0fb"
ENC = "#dcebdc"
ROUTER = "#fbe6d4"
MAIN = "#e3ddf5"
DEC = "#dcebdc"
HEAD = "#f7f2c8"
NOTE = "#fff4e5"
WARN = "#ffe4e1"


def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


class SVG:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.parts: list[str] = []

    def rect(self, x, y, w, h, fill="none", stroke=LINE, rx=6, sw=1.4, dash=None, opacity=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d}/>'
        )

    def text(self, x, y, s, size=13, fill=INK, anchor="start", weight="normal", mono=False):
        fam = "ui-monospace,SFMono-Regular,Menlo,monospace" if mono else \
              "system-ui,-apple-system,Segoe UI,Roboto,sans-serif"
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke=LINE, sw=1.4, dash=None, arrow=True):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = ' marker-end="url(#arrow)"' if arrow else ""
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
            f'stroke-width="{sw}"{d}{m}/>'
        )

    def path(self, d, stroke=LINE, sw=1.4, dash=None, arrow=True, fill="none"):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = ' marker-end="url(#arrow)"' if arrow else ""
        self.parts.append(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}{m}/>'
        )

    def circle(self, cx, cy, r, fill="none", stroke=LINE, sw=1.4):
        self.parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def render(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" role="img" '
            f'aria-label="prosium architecture: byte-level input, dynamic chunking, looped main network">'
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            'markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>'
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>'
        )
        return head + "\n".join(self.parts) + "</svg>"


def draw() -> str:
    W, H = 1160, 1120
    s = SVG(W, H)

    s.text(40, 46, "prosium — intended architecture", size=24, weight="700")
    s.text(40, 70, "byte-level input · dynamic chunking (H-Net) · looped main network · trained end-to-end",
           size=13, fill=MUTED)

    # ---------------- column geometry
    LX = 60          # left column x
    CW = 300         # column width
    RX = 520         # right column x
    RW = 580

    # ============ left column: the 2-stage byte pipeline
    def box(y, h, fill, title, sub, note=None):
        s.rect(LX, y, CW, h, fill=fill)
        s.text(LX + 16, y + 24, title, size=13.5, weight="600")
        s.text(LX + 16, y + 44, sub, size=11.5, fill=MUTED)
        if note:
            s.text(LX + 16, y + h - 12, note, size=11, fill="#7a3030")

    y0 = 108
    s.rect(LX, y0, CW, 46, fill=BYTES)
    s.text(LX + 16, y0 + 22, "raw bytes  (vocab 256)", size=13.5, weight="600")
    s.text(LX + 16, y0 + 39, "no tokenizer, no <unk> possible", size=11, fill=MUTED)

    y1 = 176
    box(y1, 74, ENC, "stage 0 — outer", "encoder: 4 windowed attn (w=256), d=256",
        "then router A -> chunk  (target 1/4.57)")

    y2 = 272
    box(y2, 74, "#eef4ee", "stage 1 — middle", "encoder: 5 windowed attn, d=384",
        "then router B -> chunk  (target 1/4.57)")

    y3 = 368
    s.rect(LX, y3, CW, 92, fill=MAIN, stroke="#b9a8e0")
    s.text(LX + 16, y3 + 24, "stage 2 — innermost  (looped)", size=13.5, weight="600")
    s.text(LX + 16, y3 + 44, "8 blocks x R=2 passes, d=768, GLOBAL attn", size=11.5, fill=MUTED)
    s.text(LX + 16, y3 + 62, "shared weights: 3x fewer unique params", size=11, fill=MUTED)
    s.text(LX + 16, y3 + 80, "-> main network panel at right", size=11, fill="#4a3d7a")

    y4 = 482
    box(y4, 74, "#f0f0f0", "dechunk x2", "stage1 -> stage0 -> byte resolution",
        "STE(p) confidence weighting")

    y5 = 578
    box(y5, 62, DEC, "decoders", "4 windowed attn at each level", None)

    y6 = 662
    s.rect(LX, y6, CW, 54, fill=HEAD)
    s.text(LX + 16, y6 + 22, "head -> 256 logits", size=13.5, weight="600")
    s.text(LX + 16, y6 + 40, "next-byte prediction · metric: bpb", size=11, fill=MUTED)

    # flow arrows
    for y_a, y_b in ((y0 + 46, y1), (y1 + 74, y2), (y2 + 74, y3),
                     (y3 + 92, y4), (y4 + 74, y5), (y5 + 62, y6)):
        s.line(LX + CW // 2, y_a, LX + CW // 2, y_b - 5)

    # what a router is, in one box, since both stages use the same module
    ry = 742
    s.rect(LX, ry, CW, 118, fill=ROUTER)
    s.text(LX + 16, ry + 22, "router (used at BOTH stages)", size=13, weight="600")
    s.text(LX + 16, ry + 44, "cosₜ = cos(qₜ, kₜ₋₁)   identity init", size=11.5, mono=True)
    s.text(LX + 16, ry + 62, "pₜ = ½(1 − cosₜ)   bₜ = [pₜ > 0.5]", size=11.5, mono=True)
    s.text(LX + 16, ry + 82, "p₁ = 1 forced · STE on bₜ", size=11, fill=MUTED)
    s.text(LX + 16, ry + 100, "trained end-to-end: no detach", size=11, fill="#7a3030")

    # ============ main network (right)
    MX = 520
    MW = 560
    my = 316
    s.rect(MX, my, MW, 420, fill="#faf8ff", stroke="#c9bde8", dash="5 4")
    s.text(MX + 20, my + 30, "main network", size=15, weight="600")
    s.text(MX + 20, my + 50, "stage2 (innermost) · d_model=768 · 8 blocks · applied R=2× · global attn", size=11.5, fill=MUTED)

    # loop band
    ly = my + 76
    s.rect(MX + 24, ly, MW - 48, 150, fill=MAIN, stroke="#b9a8e0")
    s.text(MX + 40, ly + 24, "loop r = 0 … R−1", size=12.5, weight="600", fill="#4a3d7a")

    # block stack
    by = ly + 42
    for i in range(3):
        s.rect(MX + 56, by + i * 30, 190, 24, fill="#ffffff", stroke="#b9a8e0")
        s.text(MX + 66, by + i * 30 + 17, f"block {i+1}  (attn+RoPE, SwiGLU)", size=10.5)
    s.text(MX + 262, by + 50, "⋮", size=18, fill=MUTED)
    s.text(MX + 300, by + 30, "shared weights across loops", size=12, fill=MUTED)
    s.text(MX + 300, by + 52, "depth = Lb × R = 12", size=12, fill=MUTED)
    s.text(MX + 300, by + 74, "weight bytes ∝ Lb, not depth", size=12, fill=MUTED)

    # gate + injection
    s.rect(MX + 24, ly + 168, MW - 48, 92, fill="#ffffff", stroke="#d8cef0")
    s.text(MX + 40, ly + 192, "per-loop residual", size=12.5, weight="600")
    s.text(MX + 40, ly + 214, "h ← h + gᵣ[token] · (block(h) − h_in)", size=12.5, mono=True)
    s.text(MX + 40, ly + 236, "gᵣ per-token, zero-init · h_in = h + inject[r]", size=11.5, fill=MUTED)
    s.text(MX + 40, ly + 252, "→ starts as identity; depth is learnable, not forced", size=11, fill=MUTED)

    # feedback from dechunk to router — the end-to-end loop
    s.text(MX + 20, my + 400, "gradient flows back through dechunk into the router", size=12, fill="#7a3030")
    s.text(MX + 20, my + 418, "the router is NOT detached — boundaries learn from the task", size=12, fill="#7a3030")

    # arrows into/out of main
    # router decides, chunk applies; the chunk stream is what the main network consumes.
    # One arrow, from the chunk box, so the diagram shows a single truthful path.
    s.line(LX + CW, 522, MX - 8, 522, dash="4 3")        # chunk -> main
    s.line(MX - 8, 646, LX + CW, 646, dash="4 3")        # main -> dechunk

    # ============ status / truth boxes on the right
    sx = MX
    sy = 770
    s.rect(sx, sy, MW, 232, fill=NOTE, stroke="#e2b877")
    s.text(sx + 20, sy + 28, "status — measured on runs/hnet2-v2 (46k steps)", size=13, weight="600")

    rows = [
        ("OK", "2-stage chunking + looped inner net, end-to-end", "#2e7d32"),
        ("OK", "routers hold trained rate on unseen text (0.226 / 0.208)", "#2e7d32"),
        ("OK", "invented names never split: 1.3% vs 21.4% for words", "#2e7d32"),
        ("OK", "per-token loop gates (adopted from GLM-5.4)", "#2e7d32"),
        ("--", "heldout bpb 1.373 · matched dense control still training", "#8a6d00"),
        ("!!", "no hybrid KV cache: loops cost Rx decode memory", "#c62828"),
    ]
    ry = sy + 54
    for mark, label, col in rows:
        s.text(sx + 26, ry, mark, size=11, fill=col, weight="700")
        s.text(sx + 52, ry, label, size=11.5)
        ry += 24

    # ============ the key design note
    nx = 40
    ny = 1020
    s.rect(nx, ny, W - 80, 70, fill=WARN, stroke="#e0a0a0")
    s.text(nx + 20, ny + 26, "the design constraint everything follows from", size=13, weight="600")
    s.text(nx + 20, ny + 48,
           "byte-level costs ~4.5 bytes/token; chunking is meant to pay that back. Loops buy depth at equal weight bytes —",
           size=12)
    s.text(nx + 20, ny + 64,
           "not decode speed (bytes-neutral at batch 1). Dynamic encoding and looping must train jointly, not separately.",
           size=12)

    return s.render()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/architecture.svg")
    args = ap.parse_args()
    svg = draw()
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"wrote {args.out} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()