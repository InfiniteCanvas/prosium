# prosium — deferred vision connector plan

> **Status:** Deferred until core text architecture & SFT stabilize (`2026-11-25` measurements in [`../findings.md`](../findings.md) §6, `WindowedAttention2D` unit-tested in [`attention.py`](../../experiments/train/attention.py)).

Add image input by feeding a **frozen** `google/siglip2-so400m-patch16-512` vision tower (`428.8M` params, ungated, `[1, 1024, 1152]` = `32×32` 16-px patches, `144 ms/image` fp32 on GB10) into the shared inner LM, testing adaptive chunking against fixed pixel-shuffle.

## Measured Spatial Signal (`findings.md` §6)

Partitioning patch energy on a test image (`1.0` = unexplained, `0.0` = exact): global mean `0.604`, random `128` = `0.530`, semantic sky-vs-rest `2` = `0.570`, spatial `128 px` (`16`) = `0.531`, `64 px` (`64`) = `0.449`, **`32 px` (`256`) = `0.281`**. Final-layer SigLIP features compress only at local spatial neighborhoods (`1024 → ~64` tokens ≈ `16×`), not semantic object regions.

## Experiment Design (`Arms A / B / C`)

```text
image ─► frozen SigLIP2 [1024, 1152] ─► (A: 4x4 pixel-shuffle → 64 | B: 2D router+chunk → N | C: all 1024) ─► <image> in LM
```

- **Outer stages vs shared inner:** Keep 1D byte outer stages for text, and test either pixel-shuffle into text (`A`, baseline) or **separate 2D-windowed `(row, col)` RoPE outer stages + 4-neighbor spatial router** (`B`) feeding the **shared 1D inner looped net** (`~6M` extra outer params). Mask LM loss on image positions.
- **`WindowedAttention2D` unit checks (`experiments/train/attention.py`):** Full-grid window matches global attn (`0.00e+00`), translation invariance at fixed content (`8.3e-07` spread across 100 positions), within-row shift exact (`0.00e+00`).

## Data, Cost & Exclusions

- **Verified open HF datasets (`2026-11-25`):** `mlfoundations/datacomp_small` (`12M` cc-by-4.0), `silk-road/MMC4-130k-image-english` (`130k` interleaved odc-by), `HuggingFaceM4/OBELICS` (`141M` cc-by-4.0), `pixparse/cc12m-wds` (`12M`). Start with `~100k` captions + `130k` interleaved (~`4 GPU-h` cached SigLIP feature precompute; `1M` images ≈ `40 GPU-h`).
- **Scope exclusions:** Do not train a vision tower from scratch, do not swap out our byte-level LM for a VLM backbone, and defer YaRN on looped inner states (windowed byte RoPE extends without YaRN; inner global range is already `22–119 KB` chunks, or extend blocks directly).
