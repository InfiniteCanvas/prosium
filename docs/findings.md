# prosium — findings

Small byte-level prose LM for roleplay (SillyTavern) on one **ASUS Ascent GX10** (`GB10`). Records verified facts, measurements, retractions, and bug root causes.

> *Section numbering note:* `§6` (prose quality vs. image input), `§7` (data constraint vs. scaling up), and `§8` (environment vs. retrofit) occur twice; preserve section numbers so existing citations remain valid.

---

## 1. Hardware (official)

Source: [NVIDIA DGX Spark Hardware Overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html). GPU Blackwell (`6,144` CUDA cores, ~`1,000` TOPS / ~`1` PFLOP sparse FP4, `140 W` TDP / `240 W` PSU); CPU 20-core Arm (`10×Cortex-X925 + 10×Cortex-A725`); memory `128` decimal GB LPDDR5X-8533 (`256-bit`, `16` ch, **`273 GB/s`**). Batch-1 decode is **weight-fetch bound**, not compute bound.

- **Unit identity (`ASUS Ascent GX10`, not NVIDIA Founders Edition):** From `/opt/nvidia/dgx-oobe-customizations/customize.json` (`company: "ASUS"`, `deviceType: "Ascent GX10"`). OEM firmware updates come from ASUS, not NVIDIA DGX Dashboard guidance.
- **Usable memory:** `130,593,828,864 B` = **`121.6 GiB`** (`free -g` printing `121` is normal). Plan against **`~113 GiB` free**; `torch.cuda.mem_get_info()` shares unified host+GPU RAM. CPU streaming is `~35 / ~52 (2r+1w) / ~41 GB/s` (GPU path is `273 GB/s`).
- **Host CUDA works natively (verified `2026-11-25`):** Older `cuInit` error 304 is gone; `torch 2.15.0+cu132` (`sm_121a`, CUDA Toolkit `>= 13.0`) runs BF16 matmuls directly on `NVIDIA GB10` without Docker (`triton 3.9.0`, `torch.float4_e2m1fn_x2` and `torch._scaled_mm` present). PyPI's default aarch64 wheel is `cu130`, so `pyproject.toml` pins `pytorch-cu132` + `unsafe-best-match`.

---

## 2. Decode budget

`tok/s ≈ 273e9 × 0.60 / (params × bytes_per_param)` (weight-bytes bound; excludes KV cache overhead, see §5b):

| Params | FP16 | FP8 | NVFP4 | NVFP4+CSF |
| --- | --- | --- | --- | --- |
| `100M` | `0.20 GB`, `819` | `0.10 GB`, `1638` | `0.056 GB`, `2912` | `0.053 GB`, `3066` |
| `200M` | `0.40 GB`, `410` | `0.20 GB`, `819` | `0.113 GB`, `1456` | `0.107 GB`, `1533` |
| `400M` | `0.80 GB`, `205` | `0.40 GB`, `410` | `0.225 GB`, `728` | `0.214 GB`, `767` |
| `1B` | `2.00 GB`, `82` | `1.00 GB`, `164` | `0.563 GB`, `291` | `0.534 GB`, `307` |

---

## 3. NVFP4 — corrected understanding

`x = x_e2m1 × s_block × s_global`: E2M1 4-bit weights (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), E4M3 8-bit scale per `16` weights (`0.5625 B/param`, `+11.1%` scale overhead), FP32 tensor global scale (`amax / 2688`).

- **CSF (Compressed Scale Format):** Losslessly encodes scales via row base (`<=240`), 4-bit delta nibbles, and uint32 outlier list (`640×2560` expert tensor: `819,200 B` weights + `102,400 B` scales → `51,840 B` bases/deltas + `4,180 B` exceptions (`1,045×4 B`) = **`0.5625 → 0.5342 B/param`**, a `5.0%` savings). Shipping CSF targets MoE experts only (`B12X`, `TP-only`, weight reload raises `NotImplementedError`; escape flag `b12x_moe_uncompressed_scales`).

---

## 4. Dynamic chunking / H-Nets

Paper: *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (`arXiv:2507.07955`, Cartesia Oct 2026 posts). Structure: `Encoder → Chunk → MainNetwork → Dechunk → Decoder` + `Linear(encoder_out)` residual.

- **Equations (4)–(10):**
  - `q_t = W_q x_t`, `k_t = W_k x_t`, `p_t = ½(1 − cos(q_t, k_{t−1})) ∈ [0,1]`, `p_1 = 1`, `b_t = 1[p_t ≥ 0.5]`
  - `z̄_t = P_t ẑ_t + (1 − P_t) z̄_{t−1}`, `c_t = p_t` if `b_t` else `1 − p_t`, `STE(c) = c + stopgrad(1 − c)`, `z̃_t = z̄_{cumsum(b)_t}`, `out_t = STE(c_t) · z̃_t`
  - Ratio loss Eq. (10): `L = N/(N−1) · ((N−1)FG + (1−F)(1−G))`, `F = mean(b)`, `G = mean(p)`
- **Literature numbers & caveats (`1e18–1e21` FLOP frontier):** Reported `1.28×` val bpb compute efficiency and `1.61×` loss-to-loss (~`2.06×` compute→OLMES) vs BPE; end-to-end beats frozen H-Net (`0.7488` vs `0.7504` @ `1e19.5`) and entropy proxy (`0.7623`); 2-stage beats BPE after `~30B` bytes and matched SmolLM3 in `~1T` vs `~11T` tokens. Caveats: 2025 1-stage collapsed to whitespace (`words`); router is purely local adjacent cosine; reference outer stages use Mamba-2; BPE and H-Nets compress subdomains differently.

---

## 5. Looped layers

- At batch 1, looping `L` shared layers `R` times is **bytes-neutral** against dense `D = L·R` params (`L·R` compute headroom buys depth at constant weight-bytes, ignoring KV cache per §5b). Comparisons must control for FLOPs or params explicitly.

---

## 6. Prose quality — the open problem

`bpb` rewards predictability, not vivid or non-bland creative prose. Candidate judge-free checks needing validation: matched literary vs non-literary bpb ratio, `distinct-n` / TTR, `rep-n` / self-BLEU, word-level entropy rate (plus FGEW / LitBench / EQ-Bench follow-up).

---

## 7. Data — the binding constraint

Literary public-domain volume vs `>=20` tokens/param (`~4.5 B/tok`): Gutenberg (~70k books, `~15 GB` = `~3.3B` tok) gives `16.7×` @ 200M, `8.3×` @ 400M, `4.8×` @ 700M, `3.3×` @ 1B (`~25 GB` = `27.8× / 13.9× / 7.9× / 5.6×`). Literary-only training undertrains `>200–300M` models; Gutenberg also has archaic/OCR/boilerplate noise (`corpus-status.md`).

---

## 8. Environment

- `uv 0.11.3` (`~/.local/bin/uv`); `data/raw` & `data/processed` symlink to `/media/chaana/Data/prosium/data/` (`sda1`, NTFS).
- **Automount drift (`2026-12-01` → `02`):** udisks2 once remounted `sda1` at `/media/chaana/Data1`, stranding `/media/chaana/Data` on the SSD (`FileNotFoundError`). `tools/collect/check_mount.sh` blocks unsafe writes; `data_v5.py` falls back to `/media/chaana/Data1/...` for reads, and `MixedCorpus._cache_write` keeps `d.mkdir()` inside `try` so dangling cache links never crash training.
- **Thermal / clock cap (`2026-11-25`):** Board has been seen capped at `2398 / 3003 MHz` (~80% SM clock) with `clocks_throttle_reasons.active = 0x0` (cleared only by power cycle). Check `nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active --format=csv`. Reference 94M d24 throughput: `606 ms/step` (~`7.6 TFLOP/s`) eager, `381 ms/step` (~`12.1 TFLOP/s`) compiled vs `~96 TFLOP/s` raw BF16 `8192³` (gap = per-op dispatch overhead).

---

## 4b. Cartesia posts I/II (Oct 2026) — corrections and additions

Reconciled `2026-11-25` against [Part I](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1), [Part II](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2), and `goombalab/hnet`:

- **Retraction on causality:** Reading `hnet/modules/dc.py` (`cos(q[:, :-1], k[:, 1:])` / `RoutingModule.step`) confirmed the reference router **is** strictly causal `cos(q_t, k_{t−1})`; we had built the right rule (the early whitespace-collapse caveat in §4 described the 2025 paper/LH-Net, while their improved stem-aligned in-house H-Net added a sliding-window block in stage 1 alongside `4` Mamba-2 outer enc/dec layers and `4×` then `2×` targets).
- **Important findings & recipe corrections:**
  - Eq. (10) targets **BPE-matched `4.57 B/chunk`** (`keep ≈ 0.22`; our `0.5` was off-target and we added an explicit anchor because our early Eq. 10 weight `0.001` wasn't strong enough).
  - Their large recipe: AdamW `(0.9, 0.95)`, `wd=0.1`, `clip=1.0`, **peak `lr=2e-4`**, `5B`-tok warmup, `15%` WSD cooldown.
  - **Loss-to-loss matters:** Equal val bpb gives H-Net `1.61×` OLMES advantage over BPE; removing regex pretokenization hurts BPE (`1.48×` compute, `1.26×` loss-to-loss) despite `6.03` vs `4.57 B/tok`.
  - **End-to-end beats frozen boundaries at all FLOPs** (`0.8001` vs `0.8139` @ `1e19`; `0.7488` vs `0.7504` @ `1e19.5`; `0.7027` vs `0.7057` @ `1e20`).
  - Qualitative consolidation note covers unfamiliar words, repeated formats, and motifs without numbers (Q3 remains open to quantify).

---

## 5b. GLM-5.4 Loop Transformer (Zhipu, 2026-11-23) — what it means for us

Source: <https://z.ai/blog/glm-5.4> (28 layers of 750B executed ×2). Key implications:
- From-scratch looped models lag unshared compute-matched models in pretraining; Zhipu retrofitted a pretrained dense base (`joint continued training`). Our from-scratch looping trades pretraining compute for `273 GB/s` parameter-byte efficiency at deployment.
- **Per-token loop gates (`[n_loops, d_model]`):** Adopted to stop activation blow-up across iterations; Zhipu also reported best gains on long reasoning (`10–14%` fewer output tokens), weaker expected gain on local-coherence roleplay, and a 750B "marathon thinking" loop issue.
- **Decode KV-cache cost:** Recomputing full attention across `R` loops costs `R×` KV memory & FLOPs unless paired with a **hybrid KV cache** (shared global + per-loop sliding window).

## 5c. Q3 answered: entity handling works, but not via consolidation

At 2-stage resolution (`training-harness.md` Block C), invented proper nouns do **not** consolidate from many chunks to one because the router already keeps them in **1 chunk from mention 1** (`1.3%` internal split vs `21.4%` ordinary capitalised words; dense baseline excess = `0.000`). Measured first → fifth mention surprise & continuation re-emission (`6` samples):
- Familiar `Elizabeth`: `0.41 → 0.01` nats, `5/6` re-emitted.
- Invented `Vaelthorn`: **`2.76 → 0.03` nats, `4/6` re-emitted**.
- Nonsense control `Kvrnnthq`: `5.13 → 0.67` nats, `0/6` re-emitted (memorises bytes, predicts plausible morphology).

## 5d. What we implemented from GLM-5.4, and the two bugs it surfaced

Adopted per-token `[n_loops, d_model]` gates and the hybrid KV cache (`8.9e-08` exact vs full forward; KV saving `33%` @ `w=4`, `20%` @ `w=8`, `0%` @ `w=64` on 1024-B context because `~15 < 64` chunks). Writing the exact incremental decoder exposed:
1. `p_sel + (1 - p_sel).detach()` evaluates to exact `1.0` forward (fixed via `dechunk_weight()`).
2. Router `cos(q_t, k_{t−1})` requires 2 positions (1-byte calls force `p=1`).
Also noted inner global attention runs on `~48` chunks vs `1,024` bytes (`~455×` FLOP reduction → `~74` vs `~17 KB/s`).

## 5e. Two dechunk bugs that masked each other

`runs/hnet2-v2` had two compensating bugs: (1) `STE = 1.0` forward, masking (2) `p` (byte-indexed) gathered with chunk index `cumsum(b) - 1` (`4e-1` mismatch when #1 was fixed alone). Unlike `goombalab/hnet`'s EMA Mamba-2 `DeChunkLayer`, our gather needed both fixes (`runs/hnet2-v3`).

## 5f. The byte-level context limit was an artefact of the RoPE cache, not of the model

Stage-0 attention (`w=256`) uses only relative RoPE distances `(m − n)`, so extending precomputed RoPE tables past `1,024` bytes leaves existing logits **bit-identical** (`0.000e+00`, verified to `6,000` bytes). Inner global layers remain bounded by trained chunk spans.

---

## 6. Image input: feasibility and what dynamic chunking can and cannot exploit

Tested `2026-11-25` using `google/siglip2-so400m-patch16-512` (`428.8M` vision tower, `[1, 1024, 1152]` = `32×32` patches of `16 px`, `144 ms/image` fp32 on GB10; `transformers 5.24.1` + `pillow`).

- **Patch energy partition (`1.0` = no compression, `0.0` = exact, 1 synthetic test image):** Global mean `0.604`, random `2/8/32/128` = `0.603/0.599/0.584/0.530`, semantic sky-vs-rest `2` = `0.570`, spatial `128 px` (`16` groups) `0.531`, `64 px` (`64`) `0.449`, **`32 px` (`256`) `0.281`**.
- **Conclusion:** Final-layer contrastive features compress only at local spatial neighborhoods (`1024 → ~64` patches ≈ `16×`), not semantic object regions; freeze the `428.8M` tower rather than training it.
- **Retraction (2026-11-25):** Replaced non-existent memory-cited dataset names (`DCDC`, `SaFMIR`, `apple/mmc4`) with verified HF repos: `mlfoundations/datacomp_small`, `silk-road/MMC4-130k-image-english`, `HuggingFaceM4/OBELICS`, `pixparse/cc12m-wds`.

---

## 7. Scaling up: what a semantically-sound model costs, from measured rates

- **Corrected byte-level corpus math:** `14.86 GB / 20 B/param = 743M params` in 1 pass (earlier ~165M figure mixed BPE tokens with bytes by 4.5×). At `150–300M`, Gutenberg carries `2–4×` passes without FineWeb-Edu.
- **Time is the binding constraint** (early `1/params` projections from `75M` `@ ~80 KB/s` vs `94M` dense `@ ~20 KB/s` — *caution: `§12` later showed this extrapolation is `~3×` pessimistic*): `150M` (`3 GB / 6 GB`) ≈ `21 h / 42 h` (`67 h / 133 h` dense); `300M` (`6 GB / 12 GB`) ≈ `83 h / 167 h`; `740M` (`14.8 GB`) ≈ `507 h`. Multi-day runs need router drift fixed (v3 drifted to 5% keep), in-loop sample logging, and block-size validation (`1024 B` vs `22–119 KB`).

---

## 8. Retrofitting a pretrained base into the looped inner net (GLM-5.4's path)

- **Retraction:** `hnet-2stage.md` overstated that a retrofit is "impossible" due to joint encoder training; GLM-5.4's continued joint training allows warm-starting the inner net (`53.1M / 75M = 70.5%` in our 2-stage layout; Stage 1 `15.6M`, Stage 0 `6.4M`).
- **Donors checked:** `Pythia-160M` (`d=768, 12L, 12H, FFN 3072, 162M`), `Pythia-410M` (`1024, 24L`), `SmolLM2-135M` (`576, 30L`), `SmolLM2-360M` (`960, 32L`). SwiGLU vs GELU MLP is non-transferable (`keep GELU` or re-init MLP).
- **Fundamental limitation:** Our inner net sees `5–25×` coarser chunks (`~22 B/vec` v2, `~117 B/vec` v3) than Pythia's `~4.5 B/tok` BPE input, starting from an untrained chunker. Must evaluate held-out bpb + samples against random-init controls (not fluent priors alone).

---

## 9. Normalization: we have none between stages, and the residual stream collapses

In `v2`/`v3`, `proj_in`/`proj_out` were unnormalized bare `nn.Linear` layers; the network muted the inner path (`RMSNorm` added between stages in `v5`, solving this).

- **Measured RMS stream norms (`1,024 B`):** Token emb `0.06` → s0 enc `1.25 / 1.18` → `proj_in(384)` `0.69 / 0.27` → `proj_in(768)` `0.21 / 0.022` → inner out `0.07 / 0.0218` (`Δ = 0.0042` = 19% of input; `gate[0/1] mean = 0.000288 / 0.000364`) → `proj_out` `0.06 / 0.03` (`20–40×` smaller than Stage 0).
- **Retraction:** Small gates in `v3` reflected a collapsed `50×`-smaller input, not GLM-5.4-style conservative writes; step-0 `scale_trace` (`s0_enc=4.91, inner_in=6.23`) proved the collapse is learned during training (`0.021` by step `46k`), not init. `w=p` halved the signal vs `w=1` without boundary norms. `scale_trace` is now logged every eval.

---

## 10. The 27B target: what it actually is, and what this box can do

Checked `Qwen/Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration`, multimodal + d=1152 vision tower, `d=5120`, `64` layers, `248,320` vocab): **3:1 hybrid** of `48 linear_attention` (GDN) + `16 full_attention` (GQA `24/4`, dim 128). `Qwen3-0.6B/4B-Base` are dense `qwen3` and not architectural stand-ins.

- **Family stand-in (`Qwen3.5-0.8B`):** Shares the exact `qwen3_5` 3:1 pattern and `248,320` vocab (`0.75B` params, `d=1024, 24L, 6 full`; loads in `152 s` bf16 on GB10 and executes `44 ms` / 17 tok). `Qwen3.5-2B/4B` match at `d=2048/2560`. (`Qwen3.8-Flash-Next` is `qwen4_exp` 512-expert MoE — rejected as a first donor because looping MoE routers was unsolved then; later solved via `per_pass` routers in §38.)
- **GB10 memory ceiling on 27B:** Full continued training needs `~432 GiB` (`162 GiB` bf16+8-bit Adam without fp32 master) vs `121.6 GiB` box; LoRA fits in `~55 GiB` but freezes inner layers (the worse frozen-boundary regime). Even `Qwen3.5-0.8B` keeps unnormalized `proj_in`/`proj_out` requiring boundary RMSNorm (§9).

---

## 11. Gemma 4 as a donor family — better fit than Qwen in three ways, with one hard limit

All ungated, shared `262,144` vocab, `head_dim=256`, **5 sliding : 1 full** attention pattern (matching H-Net's local-outer + global-inner hierarchy directly):
- `Gemma-4-E2B` (`d=1536, 35L, 8/1 kv`, `~3.9B`, `7 GiB` bf16, `~58 GiB` est full train — only trainable member on GB10; multimodal + audio). `E4B` (`~8.2B`), `12B` (`~13B`), `26B-A4B` (`MoE`), `31B` (`~34B`) exceed 121.6 GiB for full training.

---

## 12. Gemma-4-E2B on the GB10: measured, and the memory ceiling is real

Measured directly on `google/gemma-4-E2B` (`5.10B` total w/ vision+audio, `9.5 GiB` bf16, `67 s` disk load):
- **Throughput (`bs4 × 1024`, BF16 + AdamW):** **`3,698 ms/step` = `1.1 Ktok/s` (`~5 KB/s`)**, `3×` faster than `1/params` extrapolated (`1.54 KB/s`) — *caveat:* measured using slow PyTorch fallback kernels without `fla`/`causal_conv1d` (on `Qwen3.5-0.8B`, native Triton runs `2.4×` faster: `1.48 → 3.50 Ktok/s`). Even so, `0.5 B/param` (`0.6 B` tok) = `6.0 days` exclusive.
- **Hard UMA memory limit (`67.6 GiB` PyTorch reported):** Any larger batch (`bs8×1024+`) was driver/kernel OOM-killed (`NV_ERR_NO_MEMORY`) when host+AdamW exceeded `121.6 GiB`, leaving **zero headroom** for concurrent jobs at `bs4×1024`.
- **HF cache move (`2026-11-25`):** Symlinked `~/.cache/huggingface` → `/media/chaana/Data/prosium/hf/` (`74 GB` freed on SSD; `6.9 GB` root-owned leftovers in `~/.cache/huggingface.ssd.bak/`).

---

## 13. The looped inner net: why it idles, and what the loop was never given

Measured on `runs/v6-scalar-stop/ramp/ckpt_0002400.pt` (`32.8M`) and `versions/v7-{recon,lookback}/`:

- **Tokens vs weights (`probe_cot_pair.py`, `n=100`, depths 2/4/6/8):** Direct (`⇛`): `0% / 4% / 0% / 0%` = **`1%`**; Chain (`⇝`): `96% / 92% / 100% / 92%` = **`95%`**. On direct-only training (`LM bpb 0.520`, `probe_direct_errors.py`): **`0%` exact** at every depth despite answer digits carrying **24.6% of total loss** (`2.223` bpb on `8.3%` of bytes vs `0.616` elsewhere; RLVR has zero reward variance at `0%`).
- **Root cause — operand starvation (`probe_loop_reads.py`, `n=400`, 80/20 split):** Ridge probe recovers seed at **`R² = 0.984`** from byte embeddings, vs **`0.025`** (linear) and **`0.001`** (MLP) from loop chunk input (`11%` rule id vs `10%` chance; output `R² = −0.034`). Stage-0's byte residual serves next-byte prediction directly, leaving the chunked boundary state stripped of digit identity.
- **Auxiliary / lookback remedies fail on a bypassed 2-stage H-Net:**
  - `v7-recon`: forward reconstruction impossible (`3.4 > 2.894` marginal); unanchored backward collapses router (`0.86` / `2.31`); router-anchored digits (`anchor 1.0, recon 0.2`) keeps healthy `keep=0.23/0.22` but **`seed R² = 0.000`** at step `1,000`.
  - `v7-lookback` (`n=2,000`): moved seed `R²` only from `−0.004` to **`+0.014`**.

---

## 14. The mastery ladder: stage 0 clears, once the gate stops measuring a distribution shift

Stage 0 of `versions/v8-ladder/` (`32.8M`, `65 MB`, `2,000` steps, 1-step modular arithmetic) passed on frozen random 20% split `GATE_SPLIT_SEED = 778899`: `782/800` (`97.75%`) @ `1k` → **`796/800 = 99.5%` (95% CI `98.7–99.8%`, `99.6%` invariance)** @ `2k` (`runs/ladder2/stage0-a0/ckpt_0002000.pt`).

- **Caught split & prompt bugs:** Contiguous `000–799/800–999` leaked hundreds digit (`21.0%`, `72%` of errors right on last 2 digits); `seed % 5` leaked units `{0,5}` (`2.6%` / `5.4%`, `58%` ending in `0`); missing space before `⇛` (`... n 02⇛ `) corrupted invariance readings (`99.6% / 97% / 53%`) before format assertion was added.

---

## 15. The v8 ladder: direct depth-2 composition reaches 97%, and does not transfer from chains

`runs/ladder2/` (`n=800`, `GATE_SPLIT_SEED = 778899`, fixed invariance):
- Rung 0 (1-step direct): **`99.5%`** (`796/800`, `100%` inv) — PASS
- Rung 1 (2-step chain): **`100.0%`** (`800/800`, `100%` inv) — PASS
- Rung 2 (2-step direct): `97.5%` (`780/800`), retry **`97.1%`** (`777/800`, `100%` inv) — failed `99%` bar twice (`300` error audit: `293` exact, `4` within `±9`, `3` other, `0` seed echoes, `0` 1-step). Re-validating Finding 7: direct 2-step composition *is* learnable (`97.1%`), unlike the untrained `1%` checkpoint.
- **Retraction (2026-12-01):** Earlier "chain→direct 0.2% transfer failure" tested `n 02 ⇛`, which occurred **0 times** in Stage-1 training (`n 02 ⇝` `7,727×`, `n 01 ⇛` `1,362×`), so the model returned the exact 1-step value on `4/5` prompts (`141`, `820`, `485`, `224`). Transfer remains untested (needs a savings curve). Notice also affine depth-`k` (`a^k s + b(a^k−1)/(a−1)`) allows closed-form shortcuts, motivating `v9` prime-modulus programs.

---

## 16. v9 program task: 0.4% at 2,000 steps, and the failure is not about depth

`runs/v9-prog/run0` (`32.8M`, `2k` steps / `65.5 MB`, `a∈2..9, b∈0..99`, 9 primes `M≈100/1000/10000`, `n0<M, k∈1..8`): `3/800 = 0.4%` exact (`0.0%` at `k=1` — formatting/reading failure, not depth; `745` other, `25` near-miss, `15` intermediate echo, `12` wrong-modulus, `3` exact).

- **Entropy decomposition (`87.9 B` mean doc):** Inputs = `25.78 bits` (`a 3.00 + b 6.64 + (M,n0) 13.30 + k 3.00`) → **`0.293` bpb** if solved vs **`0.407` bpb** (`+9.97` answer bits) if uncomputed; measured **`0.412` bpb** (formatted perfectly, solved nothing at `2 B/param`).
- **Corrected ablation columns (see §17):** `abl` moved `−0.0192` (`step 199`) → **`+0.0007`** (`1,999`); `gate_zero` stayed flat (`−0.0011 → −0.0001`), proving the entire hierarchy above Stage 0 was deleted for free even with operands in the prompt. (Earlier `compute = −2.487` @ `199` was OOD decoder damage, not early loop utility.)

---

## 17. External review: nothing above stage 0 is in use, and the loop findings were measuring a discarded path

Confirmed against code/logs (`2026-12-01`, `archive/review4/external-review.md`):

- **Ablation column definitions (`train_v5.py`):**
  - `abl` (`inner_ablation_bpb_delta`): zero inner output → deletes Stage 1 + loop (OOD).
  - `compute` (`inner_compute_delta`): replace inner output with raw input `z` (OOD).
  - `loop` (`inner_gate_zero_delta`): zero per-pass gates through `out_norm` (in-distribution).
- **`v1` invalid headline:** `versions/archive/v1-two-stage-pass-through/README.md`'s `−4.1191` nats (`1.640 + 4.119 = 5.759 > 5.5452` uniform floor) was decoder breakage, not compute attribution.
- **Confirmed bugs fixed:** (1) `chain→direct` prompt artifact retracted (§15); (2) 1-block `GGGA` framing returns `['gdn']` only (`inner_block_kinds`); (3) `lr_multiplier_for` compounded `(3.0, 1.7, 0.9)` into `3.0 / 5.1 / 4.59×` (fixed to match Appendix C direct `λ^s`); (4) `write_norm` pass-norm convergence cannot be read when `abl ≈ 0`; (5) resample permutation ablation (`resample`) needed to isolate compute without OOD damage.

---

## 18. Paper audit: the chunking maths is faithful; the window and LR claims were not

Audited independently in [`verify_paper_equations.py`](../experiments/train/verify_paper_equations.py) against `arXiv:2507.07955v2` (`13/13` initial checks exact, now `20/20`):
- **Matches paper:** Eqs. (4)–(10), `PadTo`, stage-end `RMSNorm`, fixed `α = 0.03` (paper §2.2.3).
- **Fixed deviations:** (1) Eq. (4) time index `cos(q_{t−1}, k_t) → cos(q_t, k_{t−1})` (was hidden by `W_q = W_k` tying); (2) Appendix C `λ^s` direct stage multiplier (was compounded); (3) docstring corrected (`α=0.03` *is* published); (4) clarified "windowed outer stages" claim was false for both Mamba-2 (paper) and GGGA/GDN (ours), where only attention layers are windowed.

---

## 19. The hierarchy is not merely unused — it is architecturally unable to contribute

Implemented external review checks A2 & A3 on `runs/ladder2/` (`2026-12-01`, `n=400`):
- **A2 (zero hierarchy):** `stage1-a0` chain `399/400 (99.8%) → 399/400 (99.8%)` (`−0.000`); `stage2-a1` direct `392/400 (98.0%) → 391/400 (97.8%)` (`−0.002`). The 8-block `d=160` byte Stage 0 did all the work.
- **A3 (`probe_boundary_timing.py`, `n=200` prompts):** Stage-0 boundary fell in answer window **`82%`** (`163/200`), **Stage-1 boundary `0%` (`0/200`)** (median `1` Stage-1 chunk/prompt, `29` B stale at answer). Every `v1`–`v9` loop ran before seeing the question.

---

## 20. The loop is load-bearing where it cannot be bypassed: first positive loop result

`versions/flat-pointer/` (`961,542` params, `d=256`, `4` heads, 1 block × `R∈1..6` via `x + gate[r]*block(norm(x))`, no chunkers, no residual bypass) on `k∈1..4`-hop permutation pointer chasing (`R` drawn per batch; `n=4,000` held-out docs):

| Split / Run | `k=1` (`R=1 → R=2`) | One-short `acc(k, R=k)` (`k=2,3,4`) | Matching `acc(k, R=k+1)` (`k=2,3,4`) |
| --- | --- | --- | --- |
| `40k` `standard` (`n=4,000`) | `0.19 → 1.00` | `0.19 / 0.40 / 0.39` | `0.95 / 0.89 / 0.83` |
| `40k` **`start_at_end`** (`s1337`) | `1.00 → 1.00` (`k=1`) | **`1.00 / 1.00 / 0.99`** (`R=k`) | `1.00 / 1.00 / 0.99` (`R=k−1`: `0.12/0.54/0.58`) |
| **`200k` 5-seed (`1337–1341`)** | **`0.167–0.199 → 0.993–1.000`** | `0.34±0.16 / 0.61±0.05 / 0.73±0.13` | **`0.99±0.01 / 0.98±0.04 / 0.96±0.07`** |

- **Findings & Review-4 corrections (`n=400` superseded by `n=4,000`):**
  - Moving `start` right before prediction (`start_at_end`, `16/4000` errors) fixed the `0.83 → 0.99` ceiling (1 hop was fetching the operand), **not** the step cost.
  - `R=1` accuracy (`0.17–0.20`) is mostly neighbor-token `k` echoing (`17.4%..94.9%`), not uniform `1/16 = 0.0625` chance; cycle revisits explain only `0–33%` of `R >= k+1` errors.
  - **"Passes compile into fewer" is NOT established:** `acc(4, R=4) >= 0.85` held on `3/5` seeds (`0.550–0.849` spread); gate vectors predict per-seed accuracy (`[0.03..0.69, 0.35]` in seed 1341 vs `[0.05..1.53, 1.36]` in seed 1337). Repeated passes do not hurt solved states (`acc(1, R=6)=0.998`).

---

## 21. v10: removing the bypass holds the path, and the forward aux head fails its floor

`5k` steps, 400 MB FineWeb, `160/288/480, L=12, R=1`, `--middle-residual-off` + rate anchors (`64 KB` buffer):

| Arm (`params`) | Change | `bpb @5k` | `abl @5k` | `gate_zero` / `compute` | Note |
| --- | --- | --- | --- | --- | --- |
| `v10-0` (`51.54M`) | control (`GGGA`, `4L`) | **`1.6098`** | `−0.0603` | `−2.8235` / `−1.7733` *(past floor)* | Decoder broke on `gz`/`compute` |
| `v10-b` (`51.58M`) | next-8-byte aux head | `1.6409` | `−0.2826` *(invalid)* | `−0.0101` / `−0.0079` | Head gained only `+0.015–0.031` nats over OOS marginal; fresh MLP hit `3.0868 > 3.0740` |
| `v10-a` (`50.00M`) | Stage-0 `2+2 attn (w=16)` | `1.7509` | `−0.2024` (growing) | `−0.0217` / `−0.0190` | Clean across all 4 instruments; `1.53M` smaller (GDN `204.8k` weights/layer vs attn `102.4k`, `2+2` vs `4L`) |

*(Note: Review 4 dropped earlier invalid `300×` comparison against single-batch `v9` `−0.0002` and fixed `probe_next_head.py` in-sample marginal.)*

---

## 22. v11: the added passes open, plateau, and buy nothing

Extended `v10-a` (`50.00M`, step `5,001`) from `R=1 → R∈{1,3}` with exact zero-init `gate[1:]` (`|diff| = 0.000e+00`, `extend_passes.py`) for `3,000` steps against two `R=1` controls (`seed 1337` and `1338`):
- **Measured noise bar (`5,499–7,999`):** `v11-r1` vs `v11-r1-s2` differed by **`0.0020` mean / `0.0046` max bpb**; `v11-r3` vs `v11-r1` differed by `0.0024` mean / `0.0082` max (`1.7006` vs `1.6983 / 1.7003` @ `7,999`, `abl −0.2439` vs `−0.2546`, `n3−n1 = 0.00000 ± 0.00004`).
- `gate[1], gate[2]` opened cleanly from zero (`0.0053→0.0124`, `0.0048→0.0115`) and plateaued at **`1.2%`** of `gate[0] = 0.979`, buying nothing at `50M` prose while Stage 1 remained in front of the loop.

---

## 23. v12: 1-stage local codec clears T9 Item 3 at 22M params, while prose pass gains remain small

Added 2026-12-02 (`versions/v12-1stage-loop/`). Tests whether removing stage 1 (`--n-stages 1`) — so the looped inner net sits directly behind `v10-a`'s `2+2` `window=16` stage-0 local byte codec — connects the working dynamic encoder with the working `flat-pointer` loop mechanism.

### Step 1 — Synthetic chunked pointer chasing (cold-start negative)

Four runs of `experiments/train/chunked_pointer.py` (`~31` min total) isolated three facts:

- **Pad-diluted router anchor (`runs/step1-chunked-pointer`, 1.27M, 25k steps):** Computing ratio/rate loss over trailing `\n` pad bytes made `keep0 = 0.185` on padded tensors correspond to `0.308` on real document bytes (`ent_split = 0.604`, `acc = 0.002`).
- **Tied Stage-0 router symmetry defect (`runs/step1b-chunked-pointer-12ent`, 1.27M, 30k steps):** Fixing the unpadded `doc_mask` aligned train/eval `keep0` (`0.179` / `0.172`) and made the inner net load-bearing (`resample` `+0.549` nats), **but** a tied router (`cos(u_t, u_{t-1}) < 0`) double-fires around single-byte delimiters (`|z|o|ra|>`, `s|aba|:t|ali|`, `ent_split = 0.430`), scrambling rules across chunks (`acc = 0.19` flat across `R=1..6`). Stage 0 must remain untied (`router_tie_outer = False`).
- **Cold-start saddle point (`runs/step1c-oracle-delims`, 1.28M, 20k steps; `runs/step1d-oracle-k2`, 3.36M, 15k steps):** Even with oracle delimiter boundaries (`ent_split = 0.000`, `colon_hit = 1.000`), `d_outer = d_inner = 256`, `prompt_weight = 0.0`, `lr_mults = 1.0,1.0,1.0`, and `max_k = 2`, Stage 0's active `residual_proj` (`s0_res = 1.874`) settles onto the 12-entity uniform guess floor (`ans_ce = 0.437`, `acc = 0.13` flat `R=1..4`) and ignores the loop (`gate_zero = +0.0000`, `resample = +0.0001`).

### Step 2 — 400 MB FineWeb prose (5,000 steps, seed 1337, 64 KB fixed buffer)

All runs use `n_stages=1`, `d_outer=160`, untied stage-0 router (`2+2` `window=16` attn, `chunk_rate_weight=0.5` on stage 0, `keep0 ~ 0.22–0.23`), `inner_pattern=A`, `pre=0, post=0`, `gate_init=1.0`:

| arm | run | params | `d_inner` / `L` / `R` | trainer bpb @4999 | 64 KB `full_bpb` | `abl` (nats) | `gate_zero` (nats) | `resample` (nats) | `n6 − n1` (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **2A** | `runs/step2-1s-L2-R1` | 21.96M | 960 / 2 / 1 | **1.6376** | 1.6885 | `−0.4406 ± 0.0082` | `−1.7312 ± 0.0143` | **`−0.2646 ± 0.0152`** | — |
| **2B** | `runs/step2-1s-L2-R6` | 21.96M | 960 / 2 / 1..6 | 1.7045 | 1.7482 | `−0.3587 ± 0.0045` | **`−1.7661 ± 0.0106`** | **`−0.0976 ± 0.0072`** | `−0.00138 ± 0.00035` |
| **2C** | `runs/step2-1s-L12-R1` | 20.78M | 384 / 12 / 1 | 1.6384 | **1.6818** | `−0.4325 ± 0.0062` | `−1.1583 ± 0.0119` | **`−0.2426 ± 0.0116`** | — |
| **2B-norm** | `runs/step2b-1s-L2-R6-norm` | 22.27M | 960 / 2 / 1..6 (`proj+state_norm`) | 1.7511 | 1.7995 | `−0.5508 ± 0.0056` | `−0.3985 ± 0.0072` | `−0.0165 ± 0.0026` | `+0.00096 ± 0.00028` |

*(No ablation loss exceeds the `5.5452` uniform floor.)*

### What this settles

1. **T9 Item 3 is cleared decisively.** Removing stage 1's 9 GDN layers puts the inner net directly on the critical path: `resample` jumps from `−0.0211` (`v11-r1`) / `−0.0158` (`v10-a`) to **`−0.0976`** (`2B`) and **`−0.2646` / `−0.2426` nats** (`2A` / `2C`), with `gate_zero` at **`−1.766` / `−1.731` / `−1.158` nats** and `18.8–29.0%` gradient share. All three 21–22M baseline models beat 50M `v10-a` (`1.7509` bpb) on FineWeb.
2. **Training with `R ∈ 1..6` (`PadTo`, `L=2`) creates a 12:1 pass-1 norm spike and does not yet beat `R=1` at 5k steps.** In `step2-1s-L2-R6` (`pass_norms.json`), pass 1 explodes from `init_rms = 0.400` to `|step| = 14.67` (`|m| = 14.68`), leaving passes 2..6 with `|step| = 1.05..1.26` (`cos_prev = 0.9966..0.9981`). While `n6 − n1 = −0.00138 ± 0.00035` nats is statistically real (`3.9σ`, monotonic through `n5`), it is ~0.002 bpb, and `step2-1s-L2-R1` (`1.6376`) + `step2-1s-L12-R1` (`1.6384`) beat `step2-1s-L2-R6` (`1.7045`) because `R ∈ 1..6` trains pass 1 under `1/sqrt(32)` init scaling while forcing it to handle `R=1` batches.
3. **Post-update `RMSNorm` (`--inner-proj --inner-state-norm`) creates a fixed-point attractor.** In `step2b-1s-L2-R6-norm`, pass 1 emits `|step| = 14.79` into unit `RMSNorm` and passes 2..6 emit `|step| ≈ 14.0` parallel to it (`cos_prev = 0.99990`, `rel_move = 0.0139`), degrading FineWeb bpb to `1.7511`, dropping `resample` to `−0.0165`, and flipping the pass curve to `+0.00096 ± 0.00028` nats.
4. **Entity chunking in 1-stage:** At stage-0 resolution (`~4.57` B/chunk), `probes_v5.name_split` reports `word_stage0 = 1.0` and `name_stage0 = 0.946–1.000` (subword granularity); coarse single-chunk names (`1.3%` split in §5c) were a property of stage 1 (`~37` B/chunk).


---

## 24. v13: 1-stage local codec + fixed-R loop with `--inner-write-norm` delivers the first confound-free prose looping win

Added 2026-12-04 (`versions/v13-write-norm-loop/`, goal tracker `docs/archive/goals/v13-depth-loop-goal.md`). Eliminates three confounds left open in §23: (1) width-mismatched `2A` vs `2C`, (2) `R=1` readout pressure under `random_passes=1,6`, and (3) `v12 2B-norm`'s post-update `RMSNorm` hypersphere collapse.

### Step 1 — Initial width-matched probe (`d_inner=512`, 400 MB FineWeb, 5,000 steps, seed 1337)

`runs/v13-1s-d512-L1-R1` (`4,226,464` params) and `runs/v13-1s-d512-L6-R1` (`18,813,344` params) both cleared T9 Item 3 (`gate_zero −1.0143` / `−1.2672`, `resample −0.0984` / `−0.1139` nats), **but** 18.8M `1B` saw only `~8.7 B/param` in 5,000 steps and crossed `1A` only at step 3,499 (`1.6840` vs `1.7043` trainer bpb; `1.7252` vs `1.7460` on 64 KB `fineweb_400mb.eval.npy`), leaving a `−0.0203` bpb depth gap below the pre-registered `≥ 0.05` bpb yardstick gate.

### Step 2 & Step 2b — Width-matched 15,000-step suite (`d_inner=384`, 492 MB FineWeb from `fineweb_11500mb`, seed 1337)

All runs use `--n-stages 1 --d-outer 160 --d-inner 384`, untied `2+2` `window=16` Stage-0 attention (`chunk_rate_weight=0.5`, `stage0_downsample=4.57`), `inner_pattern=A`, `pre=0, post=0`, `gate_init=1.0`, `lr=3e-4`, `lr_mults=3.0,1.7,0.9`. Arm B (`L=6, R=1`) and Arms C/D/E (`L=1, R=6` fixed) share the exact same `1/sqrt(20)` init depth scaling in `hnet_v5.py`. Uniform floor `5.5452` nats on `fineweb_11500mb.eval.npy` (64 KB); negative = path helps.

| arm | run | params | `L` / `R` / option | trainer bpb @14999 | 64 KB `full_bpb` | `keep0` / `p0_std` / `p0_thr` | `gshare` | `gate_zero` (nats) | `compute` (nats) | `resample` (nats) | `n6 − n1` (nats) |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **A** | `runs/v13-ov-d384-L1-R1` | 2,931,360 | `1 / 1 / —` | `1.5959` | `1.6445` | `0.217` / `0.187` / `0.194` | 18.85% | `−1.1368 ± 0.0169` | `−0.6013 ± 0.0108` | `−0.1580 ± 0.0098` | — |
| **A-wn** | `runs/v13-ov-d384-L1-R1-wnorm` | 2,931,360 | `1 / 1 / write_norm` | `1.5873` | `1.6369` | `0.207` / `0.247` / `0.157` | 30.15% | `−0.3240 ± 0.0087` | `−0.1781 ± 0.0065` | `−0.2920 ± 0.0117` | — |
| **B** | `runs/v13-ov-d384-L6-R1` | 11,045,280 | `6 / 1 / —` | **`1.5153`** | **`1.5701`** | `0.223` / `0.313` / `0.030` | 30.81% | `−1.2656 ± 0.0155` | `−0.8078 ± 0.0158` | `−0.3288 ± 0.0171` | — |
| **C** | `runs/v13-ov-d384-L1-R6-fixed` | 2,933,280 | `1 / 6 / —` | `1.5793` | `1.6265` | `0.216` / `0.255` / `0.098` | 28.38% | `−1.3828 ± 0.0134` | `−0.9032 ± 0.0107` | `−0.1413 ± 0.0100` | `−0.9102 ± 0.0088` |
| **D** | `runs/v13-ov-d384-L1-R6-wnorm` | 2,933,280 | `1 / 6 / write_norm` | **`1.5451`** | **`1.5988`** | `0.222` / **`0.312`** / **`0.033`** | **39.72%** | **`−1.1321 ± 0.0146`** | **`−0.6563 ± 0.0124`** | **`−0.3476 ± 0.0165`** | `−0.5859 ± 0.0124` |
| **E** | `runs/v13-ov-d384-L1-R6-mix` | 2,933,281 | `1 / 6 / input_mix` | `1.5901` | `1.6408` | `0.212` / `0.241` / `0.110` | 26.89% | `−1.2147 ± 0.0158` | `−0.8115 ± 0.0138` | `−0.1281 ± 0.0100` | `−0.8182 ± 0.0129` |

*(Arm E added scalar `input_mix_logit` learning `α = 0.21468` in `hnet_v5.py`.)*

### Per-Pass Norm Traces (`experiments/train/probe_pass_norms.py` on `ckpt_0015000.pt`)

| arm | `init_rms` | `step_rms` (p1..p6) | `m_rms` (p1 → p6) | `cos_prev` (p1..p6) | `rel_move` (p1 → p6) | `gate_corr_vs_0` |
| --- | ---: | --- | --- | --- | --- | --- |
| **C (`fixed`)** | `0.59069` | `0.98 → 0.59 → 0.66 → 0.88 → 2.56 → 4.98` | `1.11 → 8.49` | `0.62 → 0.94 → 0.80 → 0.92` | `1.66 → 1.22` | `[+0.04, −0.53, −0.69, −0.68, −0.66]` |
| **D (`wnorm`)** | `0.54334` | **`1.04 → 1.03 → 1.08 → 1.15 → 1.25 → 1.30`** | **`1.10 → 5.07`** | `0.30 → 0.65 → 0.88 → 0.96 → 0.98 → 0.99` | `1.92 → 0.33` | **`[+0.48, +0.76, +0.74, +0.73, +0.44]`** |
| **E (`mix`)** | `0.60763` | `0.80 → 0.99 → 1.02 → 1.41 → 2.79 → 5.33` | `0.94 → 9.83` | `0.55 → 0.93 → 0.82 → 0.92` | `1.31 → 1.00` | `[+0.04, −0.54, −0.69, −0.73, −0.73]` |

### What this settles

1. **Confound-free prose looping win (`A → A-wn → D`):**
   - **Yardstick (`A → B`):** 11.05M `L=6, R=1` beats 2.93M `L=1, R=1` by **`−0.0807` bpb** trainer (`−0.0743` bpb 64 KB), clearing `≥ 0.05` bpb.
   - **`--inner-write-norm` alone (`A → A-wn`):** `−0.0086` bpb trainer (`−0.0076` bpb 64 KB), ~17% of `A → D`.
   - **Pure `R=1 → R=6` looping (`A-wn → D`):** **`−0.0422` bpb** trainer (`−0.0381` bpb 64 KB) — **83% of Arm D's win**, clearing `≥ 0.03` bpb and closing **58.6%** of `A-wn → B` (`63.0%` of `A → B`) trainer bpb (**57.1%** / **61.4%** 64 KB) with `1,920` extra parameters (`3.77×` smaller than Arm B, `6×` fewer inner layers).
2. **Looping sharpens both the inner trunk and Stage-0 dynamic router.** Going `A-wn → D` lifts `gate_zero` `3.5×` (`−0.3240 → −1.1321`), `compute` `3.7×` (`−0.1781 → −0.6563`), `resample` to **`−0.3476 ± 0.0165`** nats (above 11M Arm B's `−0.3288`), `gshare` to `39.72%`, and Stage-0 router sharpness from `p0_std = 0.247 / p0_frac_thr = 0.157` to **`0.312 / 0.033`** (matching Arm B's `0.313 / 0.030`).
3. **Normalizing the write increment (`--inner-write-norm`) vs the state (`--inner-state-norm`) vs `--inner-input-mix`:** Without write normalization, both plain fixed `R=6` (`C`) and unnormalized scalar input injection (`E`, `--inner-input-mix`) suffered Pass 5–6 update explosion (`step_rms = 4.98 / 5.33`, anti-correlated late gates `−0.53..−0.73`) and closed only `20.6%` / `7.3%` of the gap. Normalizing `delta` alone (`rms_norm(delta)`) keeps every pass well-scaled (`step_rms = 1.04..1.30`, positive gate correlations `+0.44..+0.76`) while avoiding `v12 2B-norm`'s hypersphere fixed-point collapse.

### Step 3 — Downstream Baselines, Diagnostics & Frozen Harnesses (`runs/v13-step3/`)

1. **Arm D full per-pass curve (`experiments/train/probe_v13_diag.py`, 64 KB `fineweb_11500mb.eval.npy`, `n=32` windows):**
   - `R=1..6` losses (nats / bpb): `1.69413 (2.4441)` → `1.50452 (2.1706)` → `1.23072 (1.7756)` → `1.14296 (1.6489)` → `1.11664 (1.6110)` → `1.10820 (1.5988)`.
   - Adjacent deltas (`n{r} − n{r-1}` ± SEM): `−0.18962 ± 0.00549` (`z=−34.5`), `−0.27380 ± 0.00710` (`z=−38.5`), `−0.08777 ± 0.00306` (`z=−28.7`), `−0.02632 ± 0.00116` (`z=−22.7`), `−0.00844 ± 0.00087` (`z=−9.7`). **94.1%** of the `R1→R6` reduction (`−0.55118 / −0.58594` nats) lands by Pass 4, though Passes 5–6 remain statistically nonzero (caveat: fixed-`R=6` truncation mixes lost compute with readout distribution mismatch).
2. **1-stage novel entity handling (`runs/v13-step3/wp1/entity_handling.json`):**
   - Stage 0 splits 9-byte words and invented names at subword granularity (`word_stage0 / name_stage0` = `0.681 / 0.846` A-wn, `0.901 / 1.000` D, `1.000 / 1.000` B, `n=91`).
   - `recall500` margins are near zero (`+0.0035`, `+0.0058`, `+0.0044` nats/byte); invented mention-1..5 curves stay flat (`2.867→2.887` A-wn, `2.596→2.530` D, `2.659→2.749` B); continuation re-emission is `0/18` across all three arms (`Vaelthorn` `0/6`).
3. **Warm-start `chunked_pointer.py` (`fixed12`, 8,000 steps, seed `1337`, `n=1000` eval):**
   - All three arms stalled at the `0.430` nats/byte `fixed12` uniform+`start`-echo saddle (analytical 12-entity uniform floor `0.4451` nats/byte): overall acc `0.190` [0.167, 0.216] (`A-wn`), `0.188` [0.165, 0.213] (`D`), `0.191` [0.168, 0.217] (`B`); `k=1..4` ≈ `0.07–0.08 / 0.217 / 0.171 / 0.288` matching `start`-echo permutation fixed-point rates.
   - Warm-start preserved load-bearing inner compute (`gate_zero d_ce = −0.4432 / −1.4137 / −2.1893`; `resample d_ce = −1.2655 / −0.1668 / −0.9047`; `gshare = 10.40% / 12.77% / 4.65%`) and clean entity boundaries on `A-wn` (`ent_split = 0.097`, `colon_hit = 0.981`) and `D` (`0.184`, `0.781`) vs `B` (`0.957`, `0.293`), while `s0_res_rms` (`0.975 / 0.892 / 0.840`) captured the floor. A `D` diagnostic with `prompt_weight=0.0, max_k=1, lr=5e-4, lr_mults=0.3,1.0,2.0` (`cp-D-diag-pw0-k1`, 4k steps, `n=500`) collapsed to constant `'kela'` (`acc = 0.082`, `ans_ce = 0.442`, `resample d_ce = +0.0001`).
4. **Frozen RPG NPC bark eval harness & matched SFT (`runs/v13-step3/rpg_data/`, `rpg_eval/`):**
   - Disjoint split (`build_rpg_split.py`, `SPLIT_SEED=778899`, train `1337` `n=9,000`, eval `4242` `n=540`): zero text/prompt/entity/tuple leakage.

| arm | base `bark_bpb` (zero-shot) | SFT `bark_bpb` (`ckpt_best`) | `fact_bpb` | `gz` / `rs` (nats, `<5.5452`) | `gshare` | sampled `fmt` / `grd` / `strict` [95% CI] | greedy `strict` | `slot` / `para` (sampled) | accent (ref `75.0%`) | `d2` / `rep_3` (sampled) | post-SFT FineWeb 64 KB bpb |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| **A-wn** (`2.93M`) | `2.2202` | `1.1964` (`@500`) | `2.0536` | `−0.8714` / `−1.2935` | `33.82%` | `99.1%` / `36.7%` / `36.3%` [32.4, 40.4] | `37.4%` | `34.3%` / `8.1%` | `16.7%` | `0.241` / `0.150` | `2.6450` |
| **D** (`2.93M`) | `2.1788` | `1.1151` (`@750`) | `2.2924` | **`−2.4944`** / `−1.4551` | **`44.71%`** | `97.8%` / **`45.4%`** / **`44.8%`** [40.7, 49.0] | **`46.5%`** | **`46.3%`** / **`18.0%`** | **`35.6%`** | **`0.288`** / **`0.054`** | `3.0443` |
| **B** (`11.05M`) | `2.1617` | **`1.0169`** (`@500`) | **`1.9452`** | `−2.2491` / **`−1.5984`** | `37.92%` | `98.9%` / `43.3%` / `43.3%` [39.2, 47.6] | `45.4%` | `37.0%` / `16.2%` | `27.8%` | `0.280` / `0.193` | `2.4513` |

   - **Key RPG SFT takeaways:** Arm D closes **70.8%** of the zero-shot `A-wn→B` `bark_bpb` gap and **45.3%** post-SFT, while **outperforming 11M Arm B on strict grounding (`44.8%` vs `43.3%` sampled; `46.5%` vs `45.4%` greedy), slot pass (`46.3%` vs `37.0%`), accent fidelity (`35.6%` vs `27.8%`), and repetition (`rep_3 = 5.4%` vs `19.3%`)**. On SFT-D's RPG pass curve (`pass_curve`), Passes 5 and 6 remain helpful (`−0.07675 ± 0.00289` and `−0.01313 ± 0.00157` nats). All three arms scored `0/128` on 3-field unseen `rumor`/`gossip` paraphrase barks, and pure SFT without pretraining replay forgot FineWeb (`+0.88` to `+1.45` bpb).
   - **Sample viewers & training hook:** `experiments/train/sample_panel.py` + `experiments/train/prompts/prose_panel.json` (wired into `train_v5.py` via `sample_full_forward`) and `experiments/train/render_rpg_html.py` write standalone HTML viewers (`benchmarks/samples/v13/v13_prose_samples.html`, `benchmarks/samples/v13/rpg_bark_samples.html`). On the 12-prompt prose panel (`temp=0.8, top_p=0.92`), all three base models produce grammatical English (`distinct-2 = 0.892 / 0.904 / 0.903`, `rep_3 = 0.000`), while greedy decoding loops (`rep_3 = 1.000`, `distinct-2 = 0.254 / 0.377 / 0.328`).


---

## 25. v14: Inner-Net Topology, KV Sharing & Prelude–Core–Coda Sweep

Added 2026-12-04 (`versions/v14-inner-topology/`). Locks the final inner-net topology before `v15` scaling across a 5-arm pretraining (`15k` steps / `492` MB FineWeb, seed `1337`, `--inner-write-norm` ON everywhere) + replay-controlled RPG SFT matrix, accelerated by a zero-math-change GB10 speedup pass (`WP 0.5`).

### Plumbing & GB10 Throughput Pass (`WP 0` + `WP 0.5`)

- **Framing-block depth scaling (`experiments/train/hnet_v5.py` `_init_weights`):** Fixed `n2` to add `+ 2 * (cfg.inner_pre_blocks + cfg.inner_post_blocks)` for `n_stages in (1, 2)`, ensuring `v14-pcc` (`pre=1, L=1, R=4, post=1`) and `v14-iso` (`pre=0, L=3, R=2, post=0`) share identical `n2 = 20` (`std = 0.02 / sqrt(20) = 0.004472`), 100% `WindowedAttention` mixers, and parameter parity (`6,178,080` vs `6,177,312`, `Δ = 768`).
- **Pretraining replay cures looped-SFT forgetting (`experiments/train/sft_rpg.py --replay-frac 0.15`):** Mixing `15%` random `fineweb_11500mb.train.npy` sequences into each RPG SFT step (`loss_lm = 0.85 * loss_rpg + 0.15 * loss_fw`, RNG `np.random.default_rng(seed + 7919)`) on `v13` Arm D (`runs/v14/sft-D-replay15`) cut post-SFT FineWeb 64 KB forgetting by **92%** (`3.0443 → 1.7154` bpb, `+0.1166` vs `+1.4455` bpb) while improving `bark_bpb` (`1.1151 → 1.0361`) and preserving sampled strict grounding (`44.8%`).
- **Zero-math-change GB10 speedup (`348.0 → 122.1 ms/step`, `94.2 → 268.3 KB/s`, `2.85×` benchmark / `~3.5×` wall-clock `89 → 25 min`):**
  1. `experiments/train/smooth_triton.py`: Fused FP32 Triton forward + exact reverse-pass backward for `smooth_chunks` (`max|dx| = 0.00`, `max|dz| <= 4.77e-7`, `rel_err(dp) <= 1.88e-7` across edge cases `p=1.0`/`p=0.0`, zero NaNs).
  2. Trash-slot `chunk_fast` / `chunk_start_probs` in `hnet_v5.py`: Eliminates `keep.nonzero(as_tuple=True)` host-device sync (`max|d_logits| = 0.00`, `max|d_grad| <= 2.68e-9` FP32 fwd+bwd on `v14-proj` & `v14-kv`).
  3. `FlexWindowedAttention` enabled for `window >= 16` when `T >= 128` and `T % 128 == 0` (`max|dy| = 2.68e-7`, `max|dx| = 4.37e-10` FP32 at `T=2048, w=16`).
  4. `train_v5.py`: `torch.set_float32_matmul_precision("high")`, `AdamW(..., fused=True)`, `--batch-size 16 --grad-accum 1 --eval-batches 5`, and `--compile` (`model.inner.compile(dynamic=True)`).
  *(Caveat vs `v13` Arm D: `bs=16, ga=1` averages `ratio_loss` over 32 KB vs 8 KB per micro-batch, and `train_v5.py` trainer eval covers 5 vs 20 batches; the frozen 64 KB `probe_abl_64k.json` and 540-row `eval_rpg_barks.py` numbers are identical across `v13` and `v14`.)*

### Pretraining (`15k` steps FineWeb) + Replay-Controlled RPG SFT (`--replay-frac 0.15`)

| Arm | Variant (`runs/v14/...`) | Params | 64 KB `full_bpb` | `resample` (nats) | `pass_norms` `step_rms` | RPG `bark_bpb` / `fact_bpb` | RPG sampled / greedy `strict` | RPG `slot` / `accent` / `rep_3` | Post-SFT 64 KB FineWeb |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | ---: |
| **D (no replay)** | `v13-ov-d384-L1-R6-wnorm` | 2,933,280 | `1.5988` | `−0.3476 ± 0.0165` | `1.03..1.30` | `1.1151 / 2.2924` (`@750`) | `44.8%` / `46.5%` | `46.3% / 35.6% / 0.054` | `3.0443` |
| **D (replay15)** | `v13-ov-d384-L1-R6-wnorm` | 2,933,280 | `1.5988` | `−0.3476 ± 0.0165` | `1.03..1.30` | `1.0361 / 2.2548` (`@1250`) | `44.8%` / `45.4%` | `45.4% / 39.4% / 0.050` | `1.7154` |
| **v14-proj** | `v14-d384-L1-R6-wn-proj` | 3,056,320 | `1.5941` | `−0.3349 ± 0.0200` | `1.00..1.19` | `0.8791 / 1.7405` (`@1000`) | `42.0%` / `44.4%` | `39.8% / 35.6% / 0.078` | `1.7343` |
| **v14-R4** | `v14-d384-L1-R4-wn` | 2,932,512 | **`1.5772`** | `−0.5614 ± 0.0238` | `1.03..1.25` | **`0.6183 / 1.3068`** (`@1750`) | `44.6%` / `42.6%` | `49.1% / 47.2% / 0.093` | `1.6914` |
| **v14-kv** | `v14-d384-L1-R6-wn-kv8` | 2,933,280 | `1.5941` | `−0.3674 ± 0.0202` | `1.03..1.22` | `0.9440 / 2.0349` (`@1750`) | `43.9%` / `44.8%` | `48.1% / 37.8% / 0.074` | `1.6999` |
| **v14-pcc** | `v14-d384-pre1-L1R4-post1-wn` | 6,178,080 | `1.5803` | `−0.3958 ± 0.0208` | `1.00..1.03` | `0.8950 / 1.8923` (`@1000`) | `42.8%` / `44.4%` | `40.7% / 38.9% / 0.144` | `1.7059` |
| **v14-iso** | `v14-d384-L3-R2-wn` | 6,177,312 | **`1.5342`** | **`−0.6427 ± 0.0237`** | `1.15..1.18` | `0.6933 / 1.5608` (`@1500`) | **`45.4%` / `46.7%`** | `48.1% / 62.8% / 0.085` | **`1.6161`** |

### Gate Verdicts & Locked `v15` Architecture

1. **`--inner-proj` (`v14-proj` vs `D`) → REJECT:** Missed `0.005` FineWeb gate (`1.5941` vs `1.5988`, `−0.0047` bpb; tied `v14-kv`) and dropped RPG strict (`−0.9 pp` greedy / `−2.8 pp` sampled). Keep `PadTo`.
2. **`R=4` vs `R=6` (`v14-R4` vs `D`) → ADOPT `R=4`:** Beats `D` by `−0.0216` bpb on 64 KB FineWeb (`1.5772` vs `1.5988`; `−0.0169` bpb vs same-regime `v14-kv`/`v14-proj`), cuts RPG `bark_bpb` (`0.6183`) and `fact_bpb` (`1.3068`), and holds sampled strict within `−0.2 pp` (`44.6%` vs `44.8%`).
3. **Shared-Memory KV (`v14-kv` vs `D`) → PASS & ADOPT (`--loop-kv-sharing --loop-local-window 8`):** Beats `D` on FineWeb (`−0.0047` bpb) and holds RPG strict within `≤ 1.0 pp` (`−0.6 pp` greedy / `−0.9 pp` sampled) while cutting decode loop KV cache from `R×` to `~1.1×`.
4. **Prelude–Core–Coda (`v14-pcc` vs `v14-iso`) → DECISIVE REJECT (`pre=0, post=0`):** Uniform whole-stack looping (`v14-iso`, `L=3, R=2`) beats iso-parameter `v14-pcc` across every metric (`−0.0461` bpb FineWeb `1.5342` vs `1.5803`, beating `11.05M` Arm B `1.5701`; `+2.6 pp` sampled / `+2.2 pp` greedy strict; `62.8%` vs `38.9%` accent; `+0.0818` post-SFT FineWeb forgetting).

**Sources:** `runs/v14/{v14-*,sft-*,rpg_eval/sft_*.json}`, `benchmarks/samples/v14/*`, `runs/v13-step3/rpg_eval/sft_D.json`. Recommended `v15` (`48.66M` params): `--n-stages 1 --d-outer 256 --d-inner 896 --inner-layers 5 --inner-loops 4 --inner-pre-blocks 0 --inner-post-blocks 0 --inner-write-norm --inner-gate-init 1.0 --inner-pattern A --loop-kv-sharing --loop-local-window 8 --flex-attention --compile`.

---

## 26. `v15` (`48.66M`) GB10 Compute-Saturation Upgrade & Roofline

Added 2026-12-05 ([`benchmarks/v15-gb10-roofline/README.md`](../benchmarks/v15-gb10-roofline/README.md)). Upgrades training saturation on the locked `v15a` (`48,661,632` params) architecture before launching multi-hour pretraining:

- **Local BF16 GEMM ceiling (`bench_gb10.py`):** `95.88` TFLOP/s (`8192³`), `70.14` (`28672×896×3200`), `68.93` (`28672×896×2176`, actual inner SwiGLU), `39.44` (`131072×256×640`, actual Stage-0 SwiGLU) at sustained `2307 MHz` (`87.6 W`, `3003 MHz` max, zero throttling).
- **Compiler & numeric upgrades:** Upgraded `smooth_triton.py` to `torch.library.triton_op` (`opcheck` + parity clean), eliminated all `HNetV5ByteLM` graph breaks (`graph_count=1, graph_break_count=0` under `fullgraph=True`), added `--compile-scope`/`--compile-mode`/`--ffn-align`, fixed BF16 residual propagation under `--no-residual-fp32` (`+13%` at `bs=16`), and added `--flex-kv-sharing --chunk-bucket 128` after `torch.profiler` showed `22.0%` GPU time in explicit-mask SM80 Cutlass `efficient_attention` (`3.1×` faster per call).
- **Peak safe operating point (`C2-flexkv128-bs64`):** `bs=64` (`128 KB/step`), `mode="default"`, `--no-residual-fp32`, `--flex-kv-sharing --chunk-bucket 128` hits **`124.3 KB/s`** (`1054.22 ms/step` median, `38.78 TFLOP/s` = **`56.3%` of actual inner FFN roof**, `37.23 GB` PyTorch, `65.15 GiB` Host RAM; `bs=96` crossed the `88 GiB` stop at `111.27 GiB` and dropped to `105.9 KB/s`). `torchao` Float8 ran `-20.3%` slower (`99.0 KB/s`) and MXFP8 was unsupported on `sm_121a`.
- **500-step stability & exact `--resume`:** `stab-bf16` beat `stab-fp32` on 64 KB FineWeb (`2.1151` vs `2.1267` bpb, `resample −0.0461` vs `−0.0221`, `n4−n1 −0.20038` vs `−0.14433` nats) with bounded `probe_pass_norms` (`step_rms ≈ 1.004–1.007`) at `105.3 KB/s` steady trainer throughput (`~22.2 h` projected for `8 GB` locally). Fixed `--resume` (`start = int(ck["step"])`, full RNG + `_mult` restoration): verified `0.000e+00` loss difference at first resumed step `100`.
- **Width vs depth (`v15a-wide` `256/1024, L=4, R=4, 50.02M` vs `v15a` `256/896, L=5, R=4, 48.66M`):** Although `v15a-wide`'s isolated `28672×1024×2432` inner FFN GEMM reached `76.70` TFLOP/s (`+11.3%` vs `68.93`), controlled `bs=64` roofline throughput fell `−11.9%` (`109.5` vs `124.3 KB/s`, `67.72` vs `65.15 GiB` Host RAM), trainer steady throughput gained only `+4.27%` (`109.75` vs `105.26 KB/s`, `< +5%`), and 500-step `stab-bf16-wide` trailed `stab-bf16` on 64 KB FineWeb (`2.1209` vs `2.1151` bpb, `+0.0058`), `eval@499` (`2.2207` vs `2.2168`), `resample` (`−0.0348` vs `−0.0461`), and `n4−n1` (`−0.15935` vs `−0.20038` nats). **Verdict: Keep `v15a` (`256/896, L=5, R=4`).**

---

## 27. `v15a` (`48.66M`, `60k` Steps / `7.86 GB`) WSD Pretraining, Cooldown & Entity/Loop Diagnostics

Added 2026-12-06 ([`benchmarks/v15a/README.md`](../benchmarks/v15a/README.md), [`benchmarks/samples/v15a/v15a_prose_samples.html`](../benchmarks/samples/v15a/v15a_prose_samples.html)). First multi-hour (`23h 25m`) pretraining run on the locked `v15a` architecture (`48,661,632` params, `--lr 3e-4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `0` NaNs / `0` alarms):

- **LN-EPUB corpus & pre-launch calibration:** Single-pass audit/packing (`tools/collect/pack_ln_pretrain.py`) produced a strict series-level `98/2` split (`2,688` vols / `494` series; train `951,993,843 B`, eval `19,273,796 B`, stratified `64 KB` eval slice). `bs=64` LR sweep selected `--lr 3e-4` (`2.1011` 64 KB bpb vs `2.1151` at `2e-4`; `4.5e-4` DNF @ step `226`), and `expandable_segments:True` cured bucket-fragmented unified memory (`55.36` vs `92.46 GiB` in `76`-step verification; `89.56` / `78.74 GiB` max live host RAM across Phases 1 and 2).
- **WSD `75/25 → 35/65` cooldown (`48k → 60k`) improves both domains:** Held-out trainer eval bpb dropped on FineWeb (`1.2027 → 1.1644`) and LN-EPUB (`1.2426 → 1.1641`). Frozen 64 KB `probe_abl.py` confirmed **`−0.0349` bpb on FineWeb (`1.2432 → 1.2083`)** and **`−0.0887` bpb on LN-EPUB (`1.2411 → 1.1524`)** (`past_uniform_floor == False` everywhere), while `resample` reached `−1.0182 ± 0.0437` (FineWeb) and **`−1.4014 ± 0.0175`** nats (LN-EPUB).
- **4-pass loop keeps strengthening through step `60k`:** Unlike smaller 2-stage runs that idled, `n4 − n1` grew monotonically from `−0.235` (`4k`) → `−0.481` (`20k`) → `−0.727` (`48k`) → **`−0.88057 ± 0.02432` nats on FineWeb** and **`−1.01898 ± 0.01280` nats on LN-EPUB** at `60k`, with every single pass statistically helpful (`R=4` adj Δ `−0.10089` `z=−27.9` FineWeb, `−0.09545` `z=−35.6` LN-EPUB) and bounded `probe_pass_norms` (`init_rms=0.24585`, `step_rms=0.614..1.562`, `cos_prev=[0.197, 0.534, 0.896, 0.916]`).
- **Emergent long-range recall & mention compression without Stage-0 word-level chunks:** `name_split` stays subword-level at Stage 0 (`word0=1.000, name0=1.000` on `n=91` FineWeb / `n=82` LN-EPUB), yet `v15a-60k` jumps from `v13` (`recall500 +0.0058`, flat mention `1→5`, `0/18` re-emission) to **`+2.560 / +2.562 / +2.469` nats/byte unseen-entity recall at `200 / 500 / 1000` bytes** (`74–77%` surprise reduction on FineWeb; `+2.568 / +2.250 / +1.878` on LN-EPUB), **`12.76×` mention `1→5` surprise drop on invented names** (`2.984 → 0.234`, and `5.86×` on nonsense `5.170 → 0.883`), and **`8/18` (`44.4%`) exact invented-name re-emission** (`Mirielle 5/6`, `Kaelen 3/6`, `Vaelthorn 0/6`, up from `3/18` at `48k`), alongside fluent `400`-byte nucleus-sampled prose/dialogue (`distinct-2 = 0.895` at `48k`, `0.884` at `60k`).

---

## 28. `v15a-cm` (`48.66M`, `48k → 60k → 72k`) `code + math` WSD Branch vs. Prose-Only `v15a-60k`

Added 2026-12-07 ([`benchmarks/v15a-cm/README.md`](../benchmarks/v15a-cm/README.md), [`benchmarks/samples/v15a-cm/ab_samples_bal_minp.html`](../benchmarks/samples/v15a-cm/ab_samples_bal_minp.html)). Resumed `runs/v15a-phase1/ckpt_0048000.pt` through a `45/20/20/15` mid-training phase (`48k → 60k`, `lr=3e-4`, `code_6000mb` + `math_4000mb`, `0%` `synth_math`) and `45/35/10/10` linear cooldown (`60k → 72k`), matching `131,072` B/step (`0` NaNs, `0` alarms):

- **Batch-size memory interaction on source code:** `code` produces substantially higher Stage-0 chunk counts (`mean=763.2`, `p99=1497`, `max=1618` per `2,048`-byte window vs FineWeb `max=716`). Under `bs=64`, a single outlier code sequence pushed padded `chunk_bucket=128` inner activations to `86.0 GB` peak (`94.5 GiB` host RAM); switching to `--batch-size 32 --grad-accum 2` halved peak footprint (`46.4 GB` max GPU, `55.89 GiB` max host RAM) at `70.0–76.1 KB/s`.
- **Cross-domain gains without FineWeb forgetting:** Frozen 64 KB `probe_abl` at `72k` dropped **FineWeb from `1.2083` (`v15a-60k`) to `1.1990` bpb (`−0.0093`)**, held **LN-EPUB at `1.1748` bpb** (despite only `35%` vs `65%` LN cooldown), and cut **Code `1.6489 → 0.7802` bpb** and **Math `1.6563 → 1.1229` bpb** (`past_uniform_floor == False` everywhere), with `resample = −2.6179` (Code) and `−2.3746` nats (Math).
- **Stronger 4-pass loop & mixed entity shifts:** Loop depth became even more load-bearing after `code+math` (`n4 − n1`: **`−1.03340 ± 0.02721` nats FineWeb** and **`−1.24274 ± 0.01319` nats LN-EPUB**, vs `−0.88057 / −1.01898` in `v15a-60k`; `gshare=46.82%`; bounded pass norms `step_rms=0.618..1.665`). `re_emission` rose on familiar (`6/18 → 11/18`) and nonsense strings (`1/18 → 7/18`, `13.74×` mention drop) while staying at `7/18` on invented names; `recall500` gained on LN-EPUB (`+2.250 → +2.261`, `+1.878 → +2.200` at `1000 B`) while easing slightly on FineWeb (`+2.562 → +2.192`).
- **Coherence takeaway (`bal_minp`):** Factual/historical prompts stayed markedly more on-topic and `rep-3` fell (`0.667 → 0.500`), confirming `code+math` helps register grounding, while mid-continuation semantic slips show `48.66M` capacity/architecture (Stages 2–3) remains the primary bottleneck.

---

## 29. `v16` Stage 2 — Stage-0 Hybrid `GatedDeltaNet + Attn` (`GA`) Unlocks `−0.141` bpb & `5.5M`-Param In-Context Recall Without Bypassing the Loop

Added 2026-12-07 ([`benchmarks/v16-stage0-mixers/README.md`](../benchmarks/v16-stage0-mixers/README.md), [`benchmarks/samples/v16-stage0-mixers/s0_samples_bal_minp.html`](../benchmarks/samples/v16-stage0-mixers/s0_samples_bal_minp.html)). Controlled 5-arm `v13`-scale ablation (`d_outer=256, d_inner=384, L=1, R=6`, `15,000` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `--compile --compile-scope inner`, `mamba-ssm 2.3.1` / `v2.3.2` Triton SSD built via `tools/hnet_ref/build_mamba.sh` and hard-guarded in `mixers.py`):

- **`S0-GDN-Hyb` (`GA`, `1×GatedDeltaNet + 1×Attn(w=16)` per Stage-0 enc/dec, `5.51M`) clears every gate decisively:** Cuts 64 KB FineWeb `full_bpb` by **`−0.1414` bpb** vs `S0-A` (`1.3970` vs `1.5384`), running at `209.2 KB/s` (`82.1%` of `S0-A`, `max_ram=13.77 GiB`) with sharp routing (`keep0=0.226`, `p0_std=0.289`, `p0_frac_thr=0.055`).
- **Why hybrid `GA` beats pure recurrent Stage 0 (`S0-GDN`, `S0-M2`) on loop preservation:** Pure `S0-GDN` (`G`, `6.04M`: `1.4256` bpb, `−0.1128`) and pure `S0-M2` (`G`, `5.65M`: `1.4552` bpb, `−0.0832`) both improved prose loss cleanly, **but weakened inner-loop necessity (`resample = −0.1072` and `−0.1542` nats vs `S0-A`'s `−0.2313`)**, failing the `<= −0.25` bypass gate. Interleaving `GatedDeltaNet` with local `window=16` attention (`S0-GDN-Hyb`) flipped this: `resample` strengthened to **`−0.2708 ± 0.0146` nats**, `n6 − n1` steepened `2.44×` to **`−0.71940 ± 0.01242` nats** (`R=6 z=−9.0`), `gshare` hit `36.39%`, and `probe_pass_norms` stayed bounded (`step_rms=1.002..1.150`). `S0-M2-Hyb` (`GA` Mamba-2, `5.31M`) gained little (`1.5269` bpb, `−0.0115`) and lost entity recall (`0/18`).
- **5.5M-param emergent entity consolidation & recall:** Behind `S0-GDN-Hyb`, Stage-0 word splitting dropped from `0.901` (`S0-A`) to **`0.374`** (`62.6%` whole common words in 1 chunk), **`recall500` jumped from `+0.003` (`S0-A`) to `+1.473` nats/B**, invented-name `mention 1→5` dropped **`125×`** (`2.627 → 0.021` vs flat `2.603 → 2.774`), and spontaneous invented re-emission hit **`15/18` (`83.3%`, `Vaelthorn 4/6`)** vs `0/18` in `S0-A` (pure `S0-GDN`: `+0.965`, `14/18`; `S0-M2`: `+0.577`, `5/18`). Adopt `--stage0-pattern GA --stage0-window 16 --mixer-kind gdn` as the Stage-0 backbone for Stage 3.

---

## 30. `v16` Stage 3a — Qwen4-Inspired Byte Engram at Stage-0 Exit (`E1-Stage0`) Cuts `−0.032` bpb & Boosts In-Context Entity Recall Without Slowing Training

Added 2026-12-07 ([`benchmarks/v16-engram/README.md`](../benchmarks/v16-engram/README.md), [`benchmarks/samples/v16-engram/engram_samples_bal_minp.html`](../benchmarks/samples/v16-engram/engram_samples_bal_minp.html)). Controlled 2-arm placement ablation (`E1-Stage0` vs `E2-Inner`) in `experiments/train/engram.py` behind the locked `S0-GDN-Hyb` backbone (`d_outer=256, d_inner=384, L=1, R=6`, `15,000` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `--compile --compile-scope inner`). `ByteEngram` hashes causal suffix byte n-grams `(2,3,4,6)` (`2` heads each = `8` prime-modulo tables totaling `262,353 × 32 = 8,395,328` `_no_weight_decay` weights + `132,864` active projection/gate/Conv1d weights; total `14,035,920` params vs `5,507,728` baseline) using RMSNorm Q/K sigmoid gating and zero-init causal depthwise `conv1d(k=4)` (`init_diff = 9.69e-07`, `causal_diff = 0.00e+00`):

- **`E1-Stage0` (`engram_mode="stage0"`, injected after `stage0.enc[0]`) wins cleanly over `E2-Inner`:** Cuts 64 KB FineWeb `full_bpb` by **`−0.0321` bpb** (`1.3649` vs `1.3970`, clearing the `<= 1.3670` quality bar; trainer `heldout_fineweb_bpb = 1.3602`, `−0.0439`) at **`190.4 KB/s`** (`91.0%` of baseline, only `9.0%` throughput cost, well inside `< 15%`), `max_mem_peak_gb = 5.0 GB`, `max_ram_gib = 13.77 GiB`. Conversely, chunk-boundary `E2-Inner` (`engram_mode="inner"`, `198.1 KB/s`) reached only `1.3921` bpb (`−0.0050` bpb, failing the `>= 0.03` gate) and degraded entity recall because Stage-0 byte positions missed intra-chunk n-gram priors.
- **Whole-name chunking & `16/18` entity re-emission:** `E1-Stage0` dropped Stage-0 proper-noun splitting from `0.967` (`S0-GDN-Hyb`) to **`0.758`** (keeping `"Vaelthorn"` in 1 Stage-0 chunk), lifted `recall @ 200 / 500 / 1000 B` to **`+2.232 / +1.723 / +0.622`** (`+0.251` over `S0-GDN-Hyb` at `500 B`), deepened invented-name `mention 1→5` reduction to **`222.4×`** (`2.755 → 0.0124`), reached **`16/18` (`88.9%`, `Vaelthorn 6/6`)** invented and **`14/18` (`77.8%`)** nonsense re-emission, and reproduced unseen `Kaelorrow` in free `bal_minp` prose. `E2-Inner` regressed to `recall500 = +0.808` and `9/18` invented re-emission.
- **Loop utility & borderline `resample` note:** `E1-Stage0` preserved 6-pass convergence (`n6 − n1 = −0.5063 ± 0.0101` nats `<= −0.40`, `pass 6 z = −6.70`), raised **`gshare` to `38.79%`** (`+2.4pp`), sharpened Stage-0 routing (`p0_std = 0.312`, `thr = 0.042`), and kept bounded `probe_pass_norms` (`step_rms = 1.011..1.035`). `resample` eased slightly from `−0.2708` to **`−0.2238 ± 0.0123`** (`0.026` nats shy of `−0.2500`), consistent with Stage 0 now carrying static lexical n-gram lookup rather than collapsing the inner loop (`abl = −0.4546`, `compute = −0.3218`). Advance `E1-Stage0` (`--engram-mode stage0`) into Stage 3b and track `resample` under 4-branch Hyper-Connections.

---

## 31. `v16` Stage 3b — 4-Branch mHC Hyper-Connections (`HC4-mHC`) Hurts `L=1` Looped Depth & Long-Range Recall; Reject for `v16`

Added 2026-12-07 ([`benchmarks/v16-hc/README.md`](../benchmarks/v16-hc/README.md), [`benchmarks/samples/v16-hc/hc_samples_bal_minp.html`](../benchmarks/samples/v16-hc/hc_samples_bal_minp.html)). Controlled 1-variable ablation (`HC4-mHC` in `experiments/train/hyper_conn.py`: `--hc-count 4 --hc-lowrank 32 --hc-sinkhorn-iters 10`, `92,710` routing params -> `14,128,630` total) inside `InnerLoopedNet` behind the locked `S0-GDN-Hyb + E1-Stage0` backbone (`d_outer=256, d_inner=384, L=1, R=6`, `15,000` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `--compile --compile-scope inner`):

- **Uniform mHC init is bf16-degenerate on shared streams:** Expanding `m` symmetrically (`expand(m)`) with `b_pre = b_post = 0, alpha = 0.01` leaves `H_mixed == H` for any doubly-stochastic `H_res` and rounds `2*sigmoid(0.01 * d_post)` to exact `1.0` in `bf16`, pinning `spread = 0.0` and `exit_logits.grad = 0`. Switching to staggered round-robin asymmetry (`b_pre[r, r%4] = 1.5`, `b_post[r, r%4] = 1.5` vs `-0.5`, `alpha = 0.05`) broke symmetry immediately (`init_diff = 9.69e-07`, `exit_grad = 4.01e-04`, `causal_diff = 0.00e+00`, `gate[n:]=0` vs `_passes_override=n` `max_pass_diff = 0.00e+00`), kept streams separated across passes (`stream_cos_mean = 0.836..0.965`), and learned clean `exit_weights = [0.412, 0.305, 0.163, 0.120]` in training.
- **Failed the quality & throughput bar (`+0.0254` bpb regression):** Despite clean mathematical behavior, `HC4-mHC` regressed 64 KB FineWeb `full_bpb` to **`1.3903`** vs `E1-Stage0`'s **`1.3649`** (`+0.0254` bpb worse, failing `<= 1.3499`; trainer `heldout_fineweb_bpb = 1.3799` vs `1.3602`) at `166.5 KB/s` (`87.4%` of `E1-Stage0`, `max_mem_peak_gb = 5.9` vs `5.0 GB`, `max_ram_gib = 15.05 GiB`).
- **Why multi-stream mHC hurts a 1-layer shared loop:** Splitting a single `L=1` looped block's writes across 4 streams lowered pass-1 loss (`n1 = 1.2071` vs `E1` `1.4524`) via shallower cross-stream buffering, but halved iterative pass refinement (**`n6 − n1 = −0.2434 ± 0.0049` vs `−0.5063`**), weakened inner importance (`abl = −0.3122` vs `−0.4546`, `resample = −0.2058` vs `−0.2238`), and cut long-range **`recall @ 500 B` from `+1.723` (`E1`) down to `+0.614`** (and invented re-emission `16/18 → 14/18`, nonsense `14/18 → 4/18`), even though short-range `m1→m5` dropped `422.1×` (`2.805 → 0.0066`). **Verdict: Reject `hc_count=4` inside `InnerLoopedNet`; lock `hc_count=1` (`S0-GDN-Hyb + E1-Stage0 + --inner-write-norm`) for Stage 3c scale-up.**

---

## 32. `v16` Stage 3c — `49.33M` Active + `16.78M` Engram Multi-Domain Calibration & `--compile-scope inner` FlexKV Memory Fix

Added 2026-12-07 ([`benchmarks/v16-cal/README.md`](../benchmarks/v16-cal/README.md), [`docs/archive/specs/v16-scaleup-spec.md`](./archive/specs/v16-scaleup-spec.md)). Calibrated the combined Stage-1–3b winner (`66,113,744` total = `49,331,344` active + `16,782,400` `_no_weight_decay` `524K×32` Engram lookup weights; `d_outer=256`, Stage-0 `2+2 GA(w=16, gdn)` + `E1` Engram, inner `d_inner=896, L=5, R=4`, `hc_count=1`) for `500` steps (`131,072` B/step at `--batch-size 32 --grad-accum 2`) on the `45/20/20/15` FineWeb/LN-EPUB/Code/Math mix:

- **Bug found and fixed in `--compile-scope inner` + `--flex-kv-sharing`:** Unlike `--compile-scope full`, `train_v5.py`'s `--compile-scope inner` branch omitted `model.prebuild_flex_masks(args.block_size)` and `torch._dynamo.config.cache_size_limit` elevation. Across multi-domain `code+math` batches where Stage-0 chunk counts span more than 8 `chunk_bucket=128` buckets (`640`, `896`, ...), Dynamo hit `cache_size_limit=8` and fell back to eager `FlexAttention`, spiking `cal-lr3e4` from `31.5 GB / 39.74 GiB` (step `300`) → `56.5 GB / 64.18 GiB` (step `350`) → **`89.0 GB / 94.60 GiB` (step `450`)**. Adding `prebuild_flex_masks` and `cache_size_limit = max(..., 24)` (`cal-lr3e4-fixed`) eliminated all `recompile_limit` warnings (`0`), cut peak memory by **`−58.66 GiB`** (`27.3 GB` GPU / **`35.94 GiB` host RAM** max), lifted steady throughput (`73.6 → 77.4 KB/s`), and improved step-500 64 KB FineWeb `full_bpb` (`1.9164 → 1.9011`).
- **`lr=3e-4` beats `lr=2e-4` across every domain cleanly:** At step `500`, `cal-lr3e4-fixed` outperformed `cal-lr2e4` (`77.7 KB/s`, `39.74 GiB`) on trainer eval@499 FineWeb (`1.9465` vs `2.0101`), LN-EPUB (`1.9104` vs `1.9770`), Code (`2.0873` vs `2.2146`), and Math (`2.3559` vs `2.4599`), and on 64 KB `probe_abl` FineWeb (**`1.9011`** vs `1.9560`, **`−0.200` bpb ahead of `v15a`'s `2.1011` step-500 FineWeb baseline**), LN-EPUB (**`1.8959`** vs `1.9656`), and Code (**`1.9773`** vs `2.0985`, `n4−n1 = −0.09608` nats), with `max_grad_norm(>=100) = 0.4595`, `0` NaNs, `0` alarms, and bounded `probe_pass_norms` (`step_rms = 1.011..1.015`).
- **Locked `v16` scale-up projection:** At `77.4 KB/s`, `--batch-size 32 --grad-accum 2`, and `lr=3e-4`, a `60k`-step (`7.86 GB`) Phase 1 + `12k`-step (`1.57 GB`) WSD cooldown (`72k` total / `9.44 GB`) projects to `~33.9 h` inside `< 36 GiB` host RAM.

---

## 33. `v16` (`49.33M` Active + `16.78M` Engram, `72k` Steps / `9.44 GB`) Beats `v15a-cm-72k` Across All 4 Domains and Doubles Novel Entity Re-Emission

Added 2026-12-09 ([`benchmarks/v16/README.md`](../benchmarks/v16/README.md), [`benchmarks/samples/v16/ab_samples_bal_minp.html`](../benchmarks/samples/v16/ab_samples_bal_minp.html)). Executed the calibrated `v16` recipe (`66,113,744` total = `49,331,344` active + `16,782,400` `_no_weight_decay` Stage-0 `ByteEngram`, `S0-GDN-Hyb + E1-Stage0`, `d_outer=256, d_inner=896, L=5, R=4, hc_count=1`, `--batch-size 32 --grad-accum 2`, `--lr 3e-4`, `0` NaNs, `0` alarms):

- **37.1 h WSD runtime & `cache_size_limit=64` follow-up:** Phase 1 (`0 → 60,000`, `45/20/20/15` FineWeb/LN-EPUB/Code/Math) ran `1,863.6 min` at `70.8 KB/s` median (`max_mem_peak_gb=59.7 GB`, `max_host_ram_gib=76.07 GiB`). Multi-batch eval + training pushed past `cache_size_limit=24` once at step `~15,350` (`M=1792`), after which RAM stayed flat (`71.3–76.07 GiB`). Raising `cache_size_limit` from `24 → 64` in `train_v5.py` before Phase 2 (`60,000 → 72,000`, `45/35/10/10`, linear `3e-4 → 0`) gave **`0` `recompile_limit` warnings**, **`73.3 KB/s`**, `max_mem_peak_gb=48.8 GB`, `max_host_ram_gib=67.51 GiB` (`361.1 min`).
- **Gate 1 — Cross-domain 64 KB `probe_abl` (`PASS`, `past_uniform_floor == False` everywhere):** Even before cooldown, `v16-phase1-60k` (`1.1938` FineWeb, `1.1854` LN-EPUB) already matched or beat cooled `v15a-cm-72k`. After cooldown, `v16-72k` dropped **FineWeb `1.1990 → 1.1416` (`−0.0574` bpb)**, **LN-EPUB `1.1748 → 1.1211` (`−0.0537` bpb, also `−0.0313` ahead of `65%`-EPUB `v15a-60k`)**, **Code `0.7802 → 0.7020` (`−0.0782` bpb)**, and **Math `1.1229 → 1.0189` (`−0.1040` bpb)** (final trainer eval `1.0988 / 1.1224 / 0.6909 / 1.1469` bpb).
- **Gate 2 — Loop utility & pass norms (`PARTIAL / SUBSTANTIVE PASS`):** `resample` (`−0.902` FW, `−1.331` EPUB, `−1.197` Code, `−1.666` Math), `gshare` (**`46.84%`**), and `R=4` significance (**`z = −21.44` FW, `−42.16` EPUB**) all cleared their bars, as did `n4 − n1` on LN-EPUB (`−0.818`) and Math (`−0.944`). FineWeb `n4 − n1` (`−0.6925 ± 0.0179` nats) landed `0.107` nats shy of `−0.80` because Stage-0 `GA + E1` cut `R=1` loss from `1.8645 → 1.4838` nats while `R=4` still deepened to `0.7913`; `step_rms` stayed cleanly bounded (`0.416..1.775`, `m_rms 0.498 → 3.504`, `cos_prev 0.562 → 0.936`).
- **Gate 3 — Entity consolidation & recall (`PASS`):** Stage-0 boundary splitting dropped from `1.000/1.000` (`v15a-cm`) → **`0.571/0.418`** (FW, `n=91`) and **`0.524/0.439`** (EPUB, `n=82`), keeping novel `"Vaelthorn"` in 1 chunk. **`recall @ 200 / 500 B` surged to `+3.072 / +2.825`** (FW) and **`+2.774 / +2.580`** (EPUB; vs `v15a-cm` `+2.192 / +2.261`), invented `mention 1→5` plunged **`90.3×`** (`2.688 → 0.0298` nats/B vs `4.57×`), and exact invented `re_emission` more than doubled to **`15/18` (`83.3%`, `Vaelthorn 4/6`)** on FW and **`14/18` (`77.8%`, `Vaelthorn 3/6`)** on EPUB (`2/3` raw `Vaelthorn` continuations hitting vs `0/3`), with only FineWeb `recall1000` easing (`+2.209 → +1.912`; EPUB `recall1000` gained `+2.200 → +2.236`).
- **Gate 4 — Prose coherence (`MIXED: GROUNDED SEMANTICS vs SHORT-SPAN ECHO`):** On the 12-prompt `bal_minp` panel (`400` B, `temp=0.68, min_p=0.06, dry=0.8`), `v16-72k` eliminated `v15a-cm-72k`'s surreal object hallucinations and spelling errors (`"said the lantern"`, `"bucket of condom"`, `"box containing the sounds of clothes"`, `"software develow"`) and held prompt anchors cleanly (`dialogue_1`, `dialogue_2`, `description_2`, `interior_1` `"three days"`, `fineweb_tech_1`, `fineweb_hist_1`). However, stronger local lexical priming echoed key nouns (`straps`, `smell/reeds`, `shutters`, `railway`) inside DRY's `14`-byte window, raising sampled `rep-3` (`0.500 → 0.917`) and nudging `distinct-2` (`0.838 → 0.820`).
- **Pre-SFT NPC / market haggling & `dry_min_len=10` probe (`runs/v16-npc-samples/v16_npc_samples.{json,md,html}`):** Sampling `v16-72k` across 8 custom NPC bark and market-haggling prompts (`320` B, `temp=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10, seed=1337`) cut sampled `rep-3` to **`0.125`** (`distinct-2 = 0.911`, vs `0.917` / `0.820` at `dry_min_len=14`). Pretrained `v16-72k` maintained dialogue quoting and repeated structured headers (`Environment:/NPC:/Bark:`, `Merchant:/Buyer:`), but could not enforce zero-/2-shot traits/alignments or multi-turn bargaining (echoing `"Chaotic Neutraeus!"` and drifting into web-novel prose), motivating replay-controlled RPG SFT (`experiments/train/sft_rpg.py --no-flex --replay-frac 0.15`; `--no-flex` disables `flex_attention`/`flex_kv_sharing` during variable-length SFT/generation to avoid `torch.compile(flex_attention, dynamic=False)` recompiles).

---

## 34. `v16-sft-rpg` (`66.11M`): Replay-Controlled RPG NPC SFT Reaches `86.5–87.0%` Strict Grounding & `74.2%` Unseen Multi-Fact Rumors

Added 2026-12-09 (`runs/v16-sft-rpg/`). Fine-tuned cooled `v16-72k` (`runs/v16-cool/ckpt_0072000.pt`) for `2,000` steps (`31.4 min`, `batch_size=16`, `lr=6e-5`, `--replay-frac 0.15`, `--no-flex`, `seed=1337`) on the frozen `9,000`-row RPG dataset (`runs/v13-step3/rpg_data/rpg_train.jsonl`). Best checkpoint: `ckpt_best.pt` at step `1,700` (`keep0 = 0.222`, `train_replay_bpb = 1.1595`, `0` NaNs):

| Model | Params | Eval `bark_bpb` / `fact_bpb` | Sampled `fmt` / `grd` / `strict` (`n=540`) | Greedy `strict` | `slot` / `para` / unseen 3-fact `rumor` | `accent` (ref `75.0%`) | `d2` / `rep_3` | Post-SFT `64 KB` FW / EPUB bpb |
| --- | ---: | --- | --- | ---: | --- | ---: | --- | --- |
| **`v14-D-replay15`** | 2,933,280 | `1.0361 / 2.2548` | `98.5% / 45.2% / 44.8%` | `45.4%` | `45.4% / 17.3% / 0.0%` (`0/128`) | `39.4%` | `0.283 / 0.050` | `1.7154` / — |
| **`v16-sft-rpg`** | **66,113,744** | **`0.0581 / 0.0438`** | `98.5%` / **`88.0%` / `86.5%`** | **`87.0%`** | **`89.8% / 81.0% / 74.2%`** (`95/128`) | **`75.0%`** | **`0.307 / 0.011`** | **`1.1570 / 1.2000`** |

- **Solves unseen 3-field `rumor`/`gossip` paraphrase barks (`0/128 → 95/128`):** Every `v13`/`v14` (`2.9M–11.1M`) model scored `0/128` (`0.0%`) on unseen 3-fact `rumor`/`gossip` paraphrases (`§24`–`§25`). `v16-sft-rpg` jumps to **`74.22%` (`95/128`)**, **`80.99%` (`230/284`)** overall paraphrase grounding, **`89.81%` (`97/108`)** slot accuracy, **`100.0%` (`148/148`)** no-confabulation on factless turns, and matches the **`75.0%`** eval orthographic accent rate identically with `1.1%` `rep_3` (`rep_4 = 0.56%`).
- **Loop & pretraining retention stay intact:** On the 540-row RPG eval set, `gshare = 47.55%`, `gate_zero = −2.2986`, `resample = −2.9967` nats, and the 4-pass curve drops monotonically (`2.0610 → 0.9342 → 0.2038 → 0.0676` bpb, `n4 − n1 = −1.3817 ± 0.0161` nats). On frozen 64 KB `probe_abl`, `--replay-frac 0.15` held FineWeb at **`1.1570` bpb** (`+0.0154` vs pre-SFT `1.1416`; `resample = −0.8924`, `n4 − n1 = −0.7330`) and LN-EPUB at **`1.2000` bpb** (`+0.0789` vs `1.1211`; `resample = −1.4308`, `n4 − n1 = −0.8650`).
- **Live market barks & 3-turn haggling ([`market_haggle_samples.md`](../benchmarks/samples/v16-sft-rpg/market_haggle_samples.md), [`v16_rpg_bark_samples.html`](../benchmarks/samples/v16-sft-rpg/v16_rpg_bark_samples.html)):** In `### role / ### voice / ### player / ### intent / ### facts / ### reply` rollouts (`temp=0.7, top_p=0.9`), all 6 custom market barks and 3 live 3-turn exchanges ended cleanly on `\n` (`eos=True`) and tracked role voices + supplied facts across turns (`Cloak Haggle`, `Night-Market Fence Exchange`), while unseen custom phrasing (`"stall dues before dusk"` → `"stall duds before duds"`, `"guildmaster's cloak"` → `"guildmaster's clothier clothier"`, and `blacksmith` saying `"Ask the carpenter"` on `"I don't haggle on my iron"`) marks the current edge of this narrow `18`-role synthetic SFT grammar.

---

## 35. `v16` Cached Incremental Decoder: Parity, CUDA Graphs & `torch.compile` Throughput on GB10

Added 2026-12-09 ([`experiments/train/incremental_v5.py`](../experiments/train/incremental_v5.py), [`experiments/train/incremental_graph.py`](../experiments/train/incremental_graph.py), [`experiments/train/bench_decode_v16.py`](../experiments/train/bench_decode_v16.py), `runs/v16-decode-bench/bench_decode_v16_compiled.json`).

- **Streaming decoder & bug fixes (`incremental_v5.py`, `mixers.py`, `engram.py`, `attention.py`, `hnet_v5.py`):**
  - Extended `incremental_v5.py` with `n_stages=1` streaming, `fla.models.utils.Cache` state in `mixers.py` (`chunk` prefill → `fused_recurrent` single-byte step), rolling `conv_state` + byte tail hashing in `engram.py`, `--inner-write-norm` + `--loop-kv-sharing` inside `_run_inner_cached`, and vectorized `prefill()`.
  - Fixed an in-place `WindowedAttention` cache truncation bug (`attention.py`: slicing `own_k` in place before attention masked out earlier prefill keys when `T > window + 1`).
- **Two structural requirements for static CUDA-graph + `fullgraph=True` decode (`incremental_graph.py`):**
  1. **`ByteEngram.hash_bytes` host sync:** `self.primes.tolist()` triggered a GPU→CPU sync on every call; caching `self.primes_list = list(primes)` in `__init__` (`engram.py`) removed all host syncs in Stage 0.
  2. **`fla` `GatedDeltaNet` out-of-place `recurrent_state`:** `ShortConvolution` updates `conv_state` tensors in place (`same ptr: True`), whereas `fused_recurrent_gated_delta_rule` allocates a new `recurrent_state` tensor each call (`same ptr: False`, stored in `fla_cache.layers[idx].state["recurrent_state"]`). Inside static graphs, `StaticV16Decoder` explicitly calls `rec_buf.copy_(new_rec)` and rebinds `state["recurrent_state"] = rec_buf` so replays preserve state across steps, and updates circular `pos_buf[slot]` *before* computing SDPA window masks.
- **Exactness parity (`v16-72k`, `runs/v16-cool/ckpt_0072000.pt`, `66.11M`):**
  - *CPU FP32 unit suite (`CUDA_VISIBLE_DEVICES=""`):* 2-stage `small()` step (`T=128`): `max_abs_diff = 6.56e-07`; 1-stage step (`T=128`): `2.09e-07`; 1-stage `prefill(64) + decode(64)`: `2.09e-07` (`argmax = 1.0`, `boundary = 1.0` everywhere).
  - *GPU BF16 on `v16-72k`:* Every mode (`eager_cached`, `eager_static`, `cudagraph`, `compile_inner_cudagraph`, `compile_all_cudagraph`) passes `prefill(128) + decode(64)` with **`argmax_agreement = 1.000`**, **`boundary_agreement = 1.000`**, `mean_abs_diff = 0.0199–0.0217`, and **`32 / 32` exact byte match (`full_match = True`)** against uncached greedy `sample_full_forward`.
- **Measured GB10 batch-1 decode throughput (BF16, `gen=128` B; `tok/s` at `4.5` B/tok):**

| Mode | Setup (s) | `nb` / `bd` step (ms) | `P=64` B/s (`tok/s`) | `P=256` B/s (`tok/s`) | `P=512` B/s (`tok/s`) | `P=1024` B/s (`tok/s`) | `P=256` vs uncached | Peak MB (`P=256`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`uncached` (`sample_full_forward`)** | — | — | — | `117.3` (`26.1`) | — | — | `1.00×` | `391.1` |
| **`eager_cached` (`incremental_v5`)** | `0.00` | `2.898` / `8.411` | `280.2` (`62.3`) | `228.1` (`50.7`) | `227.5` (`50.6`) | `231.6` (`51.5`) | `1.94×` | `398.7` |
| **`eager_static` (preallocated)** | `0.00` | `2.881` / `9.125` | `274.7` (`61.0`) | `218.4` (`48.5`) | `218.7` (`48.6`) | `222.9` (`49.5`) | `1.86×` | `420.5` |
| **`cudagraph` (3 static graphs)** | `0.07` | `0.781` / `6.216` | `665.0` (`147.8`) | `441.1` (`98.0`) | `477.3` (`106.1`) | `525.1` (`116.7`) | `3.76×` | `442.3` |
| **`compile_inner_cudagraph`** | `10.73` | `0.682` / `6.133` | `756.9` (`168.2`) | `454.8` (`101.1`) | `485.6` (`107.9`) | `472.2` (`104.9`) | `3.88×` | `420.5` |
| **`compile_all_cudagraph`** | **`4.70`** | **`0.242`** / **`5.683`** | **`1153.1`** (`256.2`) | **`561.4`** (`124.8`) | **`621.9`** (`138.2`) | **`652.2`** (`144.9`) | **`4.79×`** | `420.5` |

- **Takeaways:** Splitting streaming decode into 3 captured & Inductor-compiled static graphs (`compile_all_cudagraph`, `4.70 s` warmup) cuts non-boundary Stage-0 latency **`12.0×`** (`2.898 → 0.242 ms/B`), reaches **`561–1,153 B/s` (`125–256 tok/s`, `4.79–9.83×` over `P=256` uncached, `2.46–4.12×` over `eager_cached`)** at `410–463 MB` GPU RAM (`~0.11–0.13 s` for a 75-byte bark), and leaves boundary-step execution (`5.683 ms` across `L=5×R=4` inner layers + weight reads) as the remaining cost.

---

## 36. `v16-sft-ambient` (`66.11M`): Grounded Multi-Turn Ambient NPC Scenes, `next_turn` Rollouts & Barks via `qwen4-max` Distillation

Added 2026-12-10 ([`tools/sft/gen_prosium_ambient.py`](../tools/sft/gen_prosium_ambient.py), [`tools/sft/split_ambient_sft.py`](../tools/sft/split_ambient_sft.py), [`experiments/train/sft_ambient.py`](../experiments/train/sft_ambient.py), [`experiments/train/eval_ambient.py`](../experiments/train/eval_ambient.py), [`ambient_samples.md`](../benchmarks/samples/v16-sft-ambient/ambient_samples.md), [`eval_ambient.json`](../benchmarks/samples/v16-sft-ambient/eval_ambient.json)). Distilled a 13-biome dark-fantasy ambient dialogue dataset from `qwen4-max` (`--no-thinking`) seeded with 54 human-authored gold scenes (`tools/sft/data/prosium_ambient_seed_54.jsonl`) and fine-tuned cooled `v16-72k` (`runs/v16-cool/ckpt_0072000.pt`) with `15%` FineWeb replay and uniform `\n\n` EOS delimitation:

- **Teacher generation & leak-free splits (`2,500` primary scenes in `21.1 min`):** `gen_prosium_ambient.py` (`--count 2500 --single-bark-frac 0.15 --workers 10 --derive-next-turn --no-thinking --seed-rng 1337`) achieved **`99.5%` acceptance (`2,500 / 2,513`, `12` `utterance_len`, `1` `bad_line_format`, `0` hard slop, `0` API errors)**. Biome-stratified `95/5` splitting at the parent-scene ID level (`split_ambient_sft.py`, zero parent overlap across splits, 100% ASCII, `max <= 1,329 B`) produced:
  - `train` (`ambient_npc_2500_train.jsonl`): **`6,398`** rows (`2,028` `ambient_scene`, `342` `single_bark`, `4,028` `next_turn`, mean `799.8 B`).
  - `eval_gen` (`ambient_npc_2500_eval.jsonl`): **`344`** rows (`108` `ambient_scene`, `22` `single_bark`, `214` `next_turn`, mean `797.1 B`).
  - `eval_gold` (`ambient_npc_gold_eval.jsonl`): **`124`** untouched seed rows (`38` `ambient_scene`, `7` `single_bark`, `79` `next_turn` incl. derived cuts, mean `759.5 B`).
- **Replay-controlled SFT curve (`sft_ambient.py`, `20.1 min`, `2,400` steps, `bs=16, lr=6e-5, --replay-frac 0.15 --no-flex`):** `ckpt_best.pt` saved at **step `900`** (~2 epochs, `keep0 = 0.2603`, `train_replay_bpb = 1.1723`) before multi-epoch memorization drove `train_ambient_bpb` down (`0.8313 → 0.2563`) and `eval_gen` up (`1.0725 → 1.6630`):
  - **`eval_gen` weighted completion bpb (`n=344`):** `1.59446` (`step 0`) → `1.09173` (`450`) → **`1.07253`** (`900`: `ambient_scene=1.0463, next_turn=1.1700, single_bark=1.0545`).
  - **`eval_gold` weighted completion bpb (`n=124`):** `1.65826` (`step 0`) → **`1.32076`** (`450`, min) → **`1.34850`** (`900`: `ambient_scene=1.3038, next_turn=1.4884, single_bark=1.3648`).
- **Fast `StaticV16Decoder` (`cudagraph`, `0.11 s` setup) validation & live rollouts ([`ambient_samples.md`](../benchmarks/samples/v16-sft-ambient/ambient_samples.md), [`eval_ambient.json`](../benchmarks/samples/v16-sft-ambient/eval_ambient.json)):** Sampling under `temp=0.72, min_p=0.06, dry_mult=0.8, dry_min_len=10` at **`455–501 B/s`**:
  - **`eval_gen` sampled (`n=344`):** **`219/344` (`63.7%`)** strict `validate_dialogue` pass (`85.8%` clean `\n\n` stop, `rep-3 = 0.0552`, `distinct-2 = 0.6669`, `0` hard-slop rejections), reaching **`21/22` (`95.5%`)** on `single_bark`, `139/214` (`65.0%`) on `next_turn`, and `59/108` (`54.6%`) on `ambient_scene` (`47` of `49` scene misses were `scene_lines=3` — 3 clean alternating lines stopping before the 4-line validator minimum).
  - **`eval_gold` (`n=124`):** `62/124` (`50.0%`, `rep-3 = 0.0726`, `0` soft warnings) sampled vs `60/124` (`48.4%`, `rep-3 = 0.3387`) greedy (`next_turn`: `67.1%` sampled / `72.2%` greedy). Gold multi-line failure modes reflect domain-distribution shifts between hand-written seeds and synthetic teacher scenes (`scene_lines=3: 24`, plus role-titled seed names like `Grumpy Baker` / `Brother Marek` vs single first names in generated cards).
  - **Live demos ([`ambient_samples.md`](../benchmarks/samples/v16-sft-ambient/ambient_samples.md)):** **`4/4`** custom single barks (`market_haggling`, `blacksmith`, `guard_post`, `road_bandits`) passed strictly with `\n\n` EOS; **`4/4`** interactive 6-turn turn-by-turn `next_turn` rollouts (`live_market_haggle`, `live_tavern_gossip`, `live_guard_post`, `live_mage_immaterial`) passed strict format & speaker alternation (`1/4` one-shot `ambient_scene` passed `>=4` lines cleanly, `2/4` stopped cleanly at 3 lines, `1/4` truncated `Sergeant Hale` to `Sergeant`). Multi-turn numeric/pragmatic coherence (`17 → 16` silvers drift and occasional word slips) marks the main remaining gap at `66M`.
- **Pretraining retention & loop health (`64 KB` `probe_abl.py`, `past_uniform_floor == False`):** FineWeb holds **`1.1793` bpb** (`+0.0377` vs `1.1416`, `resample = −0.8679`, `n4 − n1 = −0.71797 ± 0.01626` nats); LN-EPUB holds **`1.1968` bpb** (`+0.0757` vs `1.1211`, `resample = −1.2458`, `n4 − n1 = −0.80635 ± 0.00813` nats).

---

## 37. `v17` Stage 1 — Zero-Centered RMSNorm, QK-Norm Weight Decay & MSA2 Shared-KV MQA (`E1-Stage0`, `15k` Steps)

Added 2026-12-10 ([`experiments/train/norms.py`](../experiments/train/norms.py), [`experiments/train/attention_msa2.py`](../experiments/train/attention_msa2.py), [`benchmarks/v17-norm-skvmqa/README.md`](../benchmarks/v17-norm-skvmqa/README.md)). Controlled `v13`-scale ablation behind `S0-GDN-Hyb + E1-Stage0` (`d_outer=256, d_inner=384, L=1, R=6`, `15k` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms):

- **GB10 `sm_121a` Triton SRAM ceiling for `SharedKVMQAAttention`:** `FlexAttention` backward with `d_qk=256, d_v=192` exceeded GB10's `101,376 B` per-SM shared memory (`114,688 B` required); capping `kv_rope_dim=32, kv_nope_dim=96` (`d_qk=128, d_v=96`) passed full compiled forward+backward, exact `0.0` FP32 causality, and `3.81e-06` BF16 streaming cache parity while shrinking inner KV cache **`6.0×`** at `d_inner=384`.
- **Stage-1 metrics (`512 KB` = `256` windows, `past_uniform_floor == False` everywhere):**
  - **`1A-norm` (`--zero-centered-norm --qk-norm --qk-norm-wd`, `14.04M`, `~176 KB/s`):** Landed within `0.6 SEM` of `E1-Stage0` on 512 KB FineWeb (`1.3638 ± 0.0108` vs `1.3572 ± 0.0107`; 64 KB `1.3713` vs `1.3649`; trainer `1.3277` vs `1.3602`), strengthened `resample` (`−0.2482` vs `−0.2238`), raised `gshare` (`39.59%`), improved `recall500` (`+1.7588`), deepened invented `m1→m5` (`2.772 → 0.009`), and kept `step_rms = 0.993..1.050`.
  - **`1B-skvmqa` (`1A + --shared-kv-mqa --kv-heads 1 --kv-rope-dim 32 --kv-nope-dim 96`, `14.01M`, `~170 KB/s`):** Matched `1A` within `+0.0027` bpb on 512 KB (`1.3665 ± 0.0108`; 64 KB `1.3755`), boosted `R=1` bpb (`2.0478 → 1.7002`), and hit `17/18` invented re-emission (`94.4%`). However, squeezing 6 query heads into 1 KV head at `d_inner=384` dropped `recall500` (`+1.7588 → +0.7021`) and narrowed `n6 − n1` (`−0.4690 → −0.2250`, missing `<= −0.45`).
- **Stage-2 handoff:** Carry `--zero-centered-norm --qk-norm --qk-norm-wd` (`1A-norm`) into Stage 2 Looped MoE, keep dense MHA in Stage 2 to avoid the `kv_heads=1` recall bottleneck, and revisit `SharedKVMQAAttention` in Stage 3 (`MSA2` sparse + `8K`) and Stage 5 (`kv_heads=2`).

---

## 38. `v17` Stage 2 — Per-Pass Routers Unlock Looped Fine-Grained MoE (`2B-moe-perpass` −0.028 bpb, Zero Dead Experts)

Added 2026-12-10 ([`experiments/train/moe.py`](../experiments/train/moe.py), [`benchmarks/v17-looped-moe/README.md`](../benchmarks/v17-looped-moe/README.md)). Controlled ablation behind `1A-norm` (`d_outer=256, d_inner=384, L=1, R=6`, `15k` steps / `492 MB` FineWeb, `0` NaNs, `0` alarms, `0` Dynamo `recompile_limit` warnings), replacing the single `L=1` inner FFN (`1.03M`) with `FineGrainedMoEFFN` (`1` shared expert + `16` routed experts `top_k=2`, `H=384`, CUDA BF16 `torch._grouped_mm`, aux-loss-free bias balancing `bias_lr=1e-3` + `z_loss=1e-4`; total `20.5M` vs `14.04M` dense, `~6.0M` active):

- **Shared router (`2A-moe-shared`, `20.53M`, `150.3 KB/s`) fails to balance across loop depths:** Sharing one router and one `expert_bias[1,16]` across `R=6` passes (`m_rms 0.80 → 4.89`) caused cross-pass load conflict (`Pass 0 min_load=0.000`, `load_cv=0.92` vs `Pass 5 max_load=0.419`, `load_cv=1.68`), halved inner information utility (`resample = −0.2482 → −0.1240` nats, `gshare = 39.6% → 33.2%`), and yielded **zero** bpb gain (`1.3644 ± 0.0105` 512 KB vs `1A-norm` `1.3638 ± 0.0108`; 64 KB `1.3733`; trainer `1.3289`).
- **Per-pass routers (`2B-moe-perpass`, `20.56M`, `150.5 KB/s`, `+30,720` router params) resolve the loop-MoE conflict (fixes the open question from §10):** Giving each pass `r = 0..5` its own router and `expert_bias[r]` eliminated bias tug-of-war: every pass stayed balanced (**`min_load = 0.0184..0.0368 >= 0.01`**, `load_cv = 0.25..0.77`, zero dead experts) while specializing strongly across passes (`top1_eq_vs_0 = 6.4%..15.8%`, `topk_overlap = 12.8%..20.4%`).
- **Measured quality & inner-loop gains (`2B-moe-perpass`):**
  - Cut FineWeb loss to **`1.3011` bpb** trainer (`−0.0266` vs `1A` `1.3277`, `−0.0591` vs `E1-Stage0` `1.3602`), **`1.3362 ± 0.0107`** 512 KB (`−0.0276` vs `1A` `1.3638`, `−0.0210` vs `E1-Stage0` `1.3572`), and **`1.3486`** 64 KB (`−0.0227` vs `1A` `1.3713`).
  - Lifted inner utility well above `1A` and `2A` (`abl = −0.5182`, `gate_zero = −0.3669`, `compute = −0.3814`, **`resample = −0.3149 ± 0.0151`** nats, `gshare = 38.27%`), sharpened Stage-0 routing (`p0_std = 0.327`), kept `step_rms = 0.985..1.031`, and maintained statistically significant improvements through Pass 6 (`R=1` `1.6819 → R=6` `1.3486` bpb, `n6 − n1 = −0.2310 ± 0.0060`, `R=6 z = −7.5`). Advance `2B-moe-perpass` into Stage 3.

---

## 39. `v17` Stage 3 — MSA2 Exp-Free Block-Sparse Indexer, Cross-Pass Lookahead & `2K → 8K` Progressive Context Extension

Added 2026-12-10 ([`experiments/train/sparse_msa2.py`](../experiments/train/sparse_msa2.py), [`experiments/train/bench_msa2_longctx.py`](../experiments/train/bench_msa2_longctx.py), [`benchmarks/v17-msa2-sparse/README.md`](../benchmarks/v17-msa2-sparse/README.md)). Implemented `MSA2BlockSparseAttention` (`16`-chunk blocks, `4→1` causal learned softmax key pooling, exp-free `max`-reduction block scoring, forced local blocks + top-`16` historical blocks `<= 304` keys, cross-pass `lookahead_x` from `r - 1`, and detached KL block-mass `aux_index_loss`), plus `--init-from` progressive `2K → 8K` extension (`2,000` steps, `lr=1e-4`, `bs=2×2`) warm-started from `2B-moe-perpass` (`ckpt_0015000.pt`, `0` NaNs):

- **Inductor `amax` backward bug caught & fixed (`sparse_msa2.py`):** Under `torch.compile(dynamic=True)` in BF16 autocast, `raw.amax(dim=4).amax(dim=1)` produced `NaN` gradients on `idx_q_proj`, `idx_k_proj`, and `pool_gate`; replacing `.amax(...)` with sequential `.max(dim=4).values.max(dim=1).values` + `torch.matmul` yielded clean finite gradients and **`53.4 KB/s` (`14.3 GB` peak)** compiled `8K` training.
- **Progressive `2K → 8K` works cleanly and `MSA2 Sparse` matches `Dense 8K` at `< 17%` chunk density:**
  - `3A (8K Dense)` (`157.7 KB/s`, `7.5 min`, `38.1 GiB` RAM): Improved `0..2048 B` FineWeb bpb (`1.2814 → 1.2732`), held `2048..4096 B` at `1.2734`, reached `1.2839 ± 0.0257` across `256 KB` (`64 KB (8K) = 1.3143`, trainer `1.2907`, `resample = −0.3522`), and boosted entity recall at every distance (`200/500/1000/2000 B = +2.266 / +1.608 / +0.983 / +0.451`).
  - `3B (8K MSA2 Sparse)` (`52.3 KB/s`, `28.4 min`, `45.6 GiB` RAM, attending to `<= 304 / ~1,800` chunks): Matched Dense `8K` within **`+0.00145` bpb** on `256 KB` (`1.2854 ± 0.0257`; `0..2K = 1.2730`, `2K..4K = 1.2745`, `4K..8K = 1.2970`, `64 KB = 1.3152`, trainer `1.2919`), matched recall (`+2.259 / +1.599 / +0.958 / +0.438`, `4000/6000 B = +0.044 / +0.027`), and strengthened inner utility (`resample = −0.3574`, `n6 − n1 = −0.2642`). (At `d=384, L=1` extended for only `2k` steps, raw recall beyond `2000 B` remained small `< +0.1` for both `3A` and `3B`.)
- **Crossover scaling sweep (`M = 512..16,384` chunks / up to `~73 KB` raw bytes, `B=1, d=384, H=6`, BF16):** PyTorch's fused causal Flash SDPA (`Dense MHA`) stayed fast and sub-330 MB through `M = 16,384` (`2.40 ms / 46 MB` @ `512` → `6.54 ms / 163 MB` @ `8,192` → **`18.64 ms / 321 MB` @ `16,384`**), whereas unfused gathered PyTorch tensors in `msa2_sparse` materialized `[Mc, S_keys, D]` (`894.0 ms / 15.1 GB` @ `16,384`) and asymmetric `D_qk=128 != D_v=96` `SharedKVMQAAttention` bypassed the fastest Flash path (`77.08 ms / 325 MB` @ `16,384`). **Verdict:** Adopt Dense MHA + progressive `2K → 8K` cooldown for `v17` Stage 5 (`7.5 min`, `3×` faster than gathered sparse), while keeping verified `sparse_msa2.py` ready for `> 100 KB` contexts once paired with a fused Triton block-sparse kernel.

---

## 40. `v16` Stage 4 — Anti-Jumble On-Policy DPO & 3-Teacher Mini-MOPD Consolidation

Added 2026-12-13 ([`experiments/train/dpo_ambient.py`](../experiments/train/dpo_ambient.py), [`experiments/train/mopd_v16.py`](../experiments/train/mopd_v16.py), [`benchmarks/v16-mopd/README.md`](../benchmarks/v16-mopd/README.md), [`mopd_ambient_samples.md`](../benchmarks/samples/v16-mopd/mopd_ambient_samples.md)). Validated on-policy post-training and multi-teacher consolidation on `v16` (`66.11M`) ahead of `v17`:

- **On-policy rollout + `qwen4-max` pair mining (`dpo_ambient.py build-pairs`):** Generating `K = 4` rollouts across `400` stratified prompts via `StaticV16Decoder(cudagraph)` (`486.9 B/s`, `794.2 s`) and scoring with programmatic anti-bleed/format/price verifiers + blind `qwen4-max` (`90.3 s`, `0` errors) yielded **`133` clear-margin pairs** (`65` `single_bark`, `59` `next_turn`, `9` `ambient_scene`; mean judge `1.62`, chosen **`3.27`** vs rejected **`1.09`**).
- **Aggressive DPO (`lr=2e-5, steps=400, beta=2.0` — overfit pitfall) vs conservative DPO (`lr=4e-6, steps=60, beta=0.5, rpo_alpha=0.25, replay_frac=0.25`):**
  - Training `400` steps (`~27` epochs on `117` train pairs) overfit by step `100` (`rpo_nll = 0.1346 → 0.0048`), exploding `eval_gen / eval_gold` (`1.0726 / 1.3485 → 2.7288 / 3.0095`), collapsing `ambient_scene` to `0.0%` (`55` non-ASCII leaks), and hurting blind `qwen4-max` coherence (`1.6364 → 1.3636`, `9W/14T/21L`).
  - Constraining DPO to **`60` steps at `lr=4e-6, beta=0.5, rpo_alpha=0.25, replay_frac=0.25`** (`runs/v16-dpo-ambient-v2`) kept `eval_gen / eval_gold` bounded (`1.1335 / 1.4294`, `val_dpo = 0.6891`, `val_pair_acc = 0.812`), boosted blind `qwen4-max` coherence by **`+0.5000` (`1.8182` vs `1.3182`, `30W / 5T / 9L` across `44` prompts/live scenes)**, lifted strict pass rates across every split (`Gold greedy 48.39% → 58.87%`, `Gold sampled 50.00% → 54.03%`, `Gen sampled 63.66% → 65.99%`), and cut sampled `rep-3` (`0.0726 → 0.0484` gold; `0.0552 → 0.0349` eval).
- **3-Teacher On-Policy Mini-MOPD (`mopd_v16.py`, `1,200` steps, `lr=5e-5`, `0` NaNs):** Distilling `T_rpg` (`0.35`, `v16-sft-rpg`), `T_amb` (`0.45`, `v16-dpo-ambient-v2`), and `T_base` (`0.20`, `v16-72k`) via symmetric completion JSD on mixed ground-truth + student on-policy rollouts (refreshed every `200` steps via `StaticV16Decoder`) plus forward-KL FineWeb/LN-EPUB replay consolidated all three skills into `runs/v16-mopd/ckpt_best.pt`:
  - **Composite convergence (`0 → 1200`):** `1.29648 → 0.95180` monotonically (`rpg_bpb 1.1209 → 0.3408`, `amb_gen 1.5945 → 1.2283`, `amb_gold 1.6583 → 1.4709`, `fw_64k 1.1422 → 1.1650`, `keep0 = 0.243..0.266`).
  - **Prose retention & loop health (`64 KB` `probe_abl.py`):** Retained FineWeb at **`1.1650` bpb** (`+0.0234` vs `v16-72k` `1.1416`, `resample = −0.8724`, `n4 − n1 = −0.7062`) and **LN-EPUB at `1.1451` bpb** (`+0.0240` vs `v16-72k` `1.1211`, beating single-task `v16-sft-rpg`'s `1.2000` by `−0.0549` bpb and `v16-sft-ambient`'s `1.1968` by `−0.0517` bpb; `n4 − n1 = −0.7995`).
  - **Multi-domain NPC capability:** Ambient `Gold greedy` rose `+8.87%` over SFT (`57.26%` vs `48.39%`, `4/4` custom barks valid); RPG hit `99.07%` format (`bark_bpb = 0.3121`, `fact_bpb = 0.0638`, `gshare = 48.23%`) and **`77.78%` greedy / `78.33%` sampled** strict (`59.38% / 57.81%` rumor), landing `~2%` below the `80% / 65%` target only because `rpg_bpb` was still falling steeply at step `1,200` (`2,000–2,400` steps recommended for `v17` MOPD). *(Upstream `qwen4-max` blind judge for `v16-mopd` hit persistent `HTTP 429 Too Many Requests` at concurrency 10, 2, and 1.)*

---

## 41. `v17` Stage 5 — Multi-Layer MoE Autocast Fix, Bias-LR Calibration & `229.42M` (`51.34M` Active) Scale-Up Spec

Added 2026-12-13 ([`experiments/train/moe.py`](../experiments/train/moe.py), [`benchmarks/v17-cal/README.md`](../benchmarks/v17-cal/README.md), [`archive/specs/v17-scaleup-spec.md`](archive/specs/v17-scaleup-spec.md)). Combined `v17` Stage 1 (`--zero-centered-norm --qk-norm --qk-norm-wd`) + Stage 2 (`FineGrainedMoEFFN` `16` experts `top_k=2, H=768`, `per_pass` routers) + `1.05M`-entry Stage-0 `ByteEngram` (`33.57M` LUT) at `d_outer=256, d_inner=896, L=5, R=4` (`229,418,000` total = `51,339,280` active/token + `33,571,840` Engram LUT + `165,150,720` routed MoE + `10,321,920` shared MoE + `286,720` per-pass routers), calibrated across three `500`-step multi-domain runs (`45/20/20/15` FineWeb/LN-EPUB/Code/Math, `bs=32, grad_accum=2`, `--compile --compile-scope inner`, `cache_size_limit=64`, `0` NaNs, `0` alarms, `0` recompile warnings):

- **Bug 1 fixed — Multi-layer MoE BF16→FP32 autocast promotion (`moe.py`):** `out_sorted.view(N, K, D).sum(dim=1)` promoted output to `float32`; at `L=5`, Blocks `1..4` skipped `torch._grouped_mm` and OOM'd (`252 GiB`) inside `self.w13[topk]`. Casting `x_in = x_flat.to(torch.bfloat16)` under `torch.is_autocast_enabled("cuda")` and casting `.sum(dim=1).to(x_in.dtype)` keeps all `20` `(block, pass)` calls on `torch._grouped_mm` (`35.70 GB` peak CUDA).
- **Bug 2 diagnosed — Step-500 `--moe-bias-lr` & deep-pass alignment transient:** Raising `--moe-bias-lr 1e-3 → 5e-3` doubled routing entropy (`1.10..2.34` / `2.77`), deepened `abl` (`−0.0657 → −0.1062` FW, `−0.1051 → −0.1901` Math) and `n4−n1` (`−0.0151 → −0.0252` FW, `−0.0176 → −0.0392` EPUB), and rotated batch winners cleanly (`expert_bias` span `0.25..0.71`). Deep `blk2..4, p1..3` remained transiently aligned at step `500` (`token_cos_to_mean=1.000`, `logit_tok_std=0.017–0.028` vs `blk0 p0` `0.273 / 1.438`), motivating `step >= 10k` routing checks.
- **Step-500 Calibration Winner (`v17-cal-lr3e4-b5e3`, `52.9 KB/s`, `43.1 GB` peak GPU / `56.72 GiB` host RAM, `max_gn=0.3204`, `step_rms=1.014..1.018`):** Beat `v16-cal` (`1.9011 / 1.8959 / 1.9773`) across every domain (`Eval@499`: `1.9345 / 1.9006 / 2.0604 / 2.3448`; `64 KB probe_abl`: **FineWeb `1.8945`**, **LN-EPUB `1.8955`**, **Code `1.9401`**, **Math `2.4056`**), outperforming `v17-cal-lr2e4` (`1.9470 / 1.9609 / 2.0978 / 2.5455`, `67.92 GiB`) and `bias_lr=1e-3` (`1.8993 / 1.9034 / 1.9746 / 2.4360`). Locked into [`archive/specs/v17-scaleup-spec.md`](archive/specs/v17-scaleup-spec.md).

---

## 42. Agent-Sandbox Access to the GPU and `uv`: NVML Error `999` and `304` Are Sandbox Artifacts, Not Hardware Faults

Added 2026-12-14. Restricted (workspace-only) agent sandboxes block `/dev/nvidiactl` / `/dev/nvidia-uvm` ioctls and `~/.cache/uv` writes even with healthy kernel drivers (`580.178.04`, `666` dev nodes): `nvidia-smi` returns NVML error `999`, `torch.cuda.is_available()` returns `False` (Error `304`), and `uv run` hits `Permission denied (os error 13)` regardless of `--offline`. Verified identical commands succeed under full host access (`nvidia-smi -L` → `NVIDIA GB10`, `torch 2.15.0+cu132` `(12, 1)` bf16 matmul passes). Treat `999`/`304` as a sandbox-mode mismatch, not hardware breakage.

---

## 43. `v17` Full Pretraining (`0 → 60k → 72k → 8K`): MoE Bias-LR Damping & Cross-Domain / Long-Context Gains

Added 2026-12-16 ([`benchmarks/v17/README.md`](../benchmarks/v17/README.md), [`archive/specs/v17-scaleup-spec.md`](archive/specs/v17-scaleup-spec.md)). Executed `v17` (`229.42M` / `51.34M` active, `0` NaNs / alarms / recompile warnings over `60.82 h` total):

- **Phase 1 (`0 → 60k`, `2K`, `35/10/20/20/15` FW/GB/EPUB/Code/Math, `2,970.4 min`, `44.1 KB/s`, `78.4 GB` GPU / `89.06 GiB` RAM):**
  - **Mid-run `--moe-bias-lr` damping (`10k → 20k`):** Step-`10k` `32 KB` probing showed `5/20` single-pass slots at `0.0` flipping across `p2`/`p3` (all 80 block-level experts active: `agg_mix min = 0.0258..0.0382`, `w13_norm = 27.2..33.9`) from a **bang-bang limit cycle** between sharp softmax probabilities (`1e-5..5e-4`) and `--moe-bias-lr 5e-3`. Resuming `ckpt_0010119.pt` at **`1e-3`** cleared all dead slots by `20k` (`0/20` dead, `agg_mix = 0.0379..0.0984`). At `60k`, `64 KB` `probe_abl` beat `v16-60k` (`FW 1.1676` vs `1.1938`, `EPUB 1.1435` vs `1.1854`, `gshare = 44.47%`, `step_rms = 0.878..1.252`).
- **Phase 2 (`60k → 72k` WSD cooldown, `30/15/35/10/10`, `--moe-bias-lr 5e-4`, `583.9 min`, `45.4 KB/s`, `75.9 GB` / `88.77 GiB`):** Cleared every gate vs `v16-72k` (`past_uniform_floor=False`, `gshare=44.39%`, `step_rms=0.786..1.454` FW / `0.753..1.492` EPUB, `0/20` dead slots, 4-pass agg `0.0472..0.0901` around `0.0625`):
  - **`64 KB` `probe_abl`:** **FineWeb `1.1127`** (vs `1.1416`, `resample=−0.9866±0.0359`, `n4−n1=−0.2910`, `z=−46.4`), **LN-EPUB `1.0867`** (vs `1.1211`, `resample=−1.3730±0.0159`, `n4−n1=−0.2784`, `z=−76.5`), **Gutenberg `1.1539`** (`resample=−1.3353±0.0278`, `n4−n1=−0.3021`, `z=−54.2`), **Code `0.6387`** (vs `0.7020`, `resample=−1.7086`, `n4−n1=−0.3019`), **Math `0.9645`** (vs `1.0189`, `resample=−2.0273`, `n4−n1=−0.3759`).
- **Phase 3 (`+2k` Dense `2K → 8K`, `bs4×4×8192`, `--moe-bias-lr 0.0`, `94.9 min`, `49.1 KB/s`, `39.8 GB` / `57.82 GiB`):** Held `0..2048 B` (`1.04226±0.02462` vs `1.03769`; `64 KB` FW `1.1143`, EPUB `1.0859`, GB `1.1573`), improved through `2K..4K` (`1.03385±0.02983`) and **`4K..8K` (`1.03174±0.02145`, full `8K=1.03489`)**, and reached **`+3.206 / +3.215 / +2.751 / +2.355 / +1.307`** recall (`94.3% / 92.1% / 82.1% / 73.6% / 44.2%`) at `200..4000 B`. Selected `runs/v17-8k/ckpt_0002000.pt` as Stage-2 base.

---

## 44. `v17` Fast Decoder Extension & Post-Training (`SFT` → Conservative `DPO` → `2,400`-Step `3`-Teacher Mini-MOPD)

Added 2026-12-17 ([`benchmarks/v17-mopd/README.md`](../benchmarks/v17-mopd/README.md), [`decoder_bench.json`](../benchmarks/v17/decoder_bench.json), [`custom_npc_archaic_haggling.md`](../benchmarks/samples/v17-mopd/custom_npc_archaic_haggling.md)). From `runs/v17-8k/ckpt_0002000.pt`:

- **`StaticV16Decoder` MoE extension ([`incremental_graph.py`](../experiments/train/incremental_graph.py), [`norms.py`](../experiments/train/norms.py)):** Added `ZeroCenteredRMSNorm.normalized_shape`, `attn._apply_qk_norm` before RoPE, and `pass_idx=r` MoE routing. Matches eager FP32 `96 B` (`max_diff=0.000e+00`, `64/64` tok) and GPU BF16 (`1.0` agreement, `32/32` tok); `compile_inner_cudagraph` hits **`405.41 B/s` (`90.09 tok/s`, `17.88×`)** @ `P=256` and **`480.29 B/s` (`106.73 tok/s`, `21.18×`)** @ `P=1024` (`cudagraph = 285.60 / 323.51 B/s`).
- **Specialists & DPO (`collect_moe_aux_loss` prior to `backward()` across SFT/DPO/MOPD; UTF-8 `errors="replace"` in `dpo_ambient.py`):**
  - `v17-sft-rpg` (`2,000`st, `lr=6e-5, bs=16, replay=0.15, --no-flex`, `52.7 min`): `bark_bpb=0.04625`, `fact_bpb=0.02781`, **`90.56%` greedy** (`489/540`, `multifact_rumor=90.62%`), **`90.74%` sampled** (`490/540`, `d2=0.3127`).
  - `v17-sft-ambient` (`2,400`st, best@`450`, `57.7 min`): `eval_gen=1.0480`, `eval_gold=1.2863`, `gold_greedy=58.06%`, `gold_sampled=41.13%`, `eval_gen_sampled=57.27%`.
  - `v17-dpo-ambient` (`116` pairs from `400 × K=4` rollouts @ `285.6 B/s`; `60`st, `lr=4e-6, beta=0.5, rpo_alpha=0.25, replay=0.25`): `eval_gen_sampled` **`57.27% → 66.86%`** (`single_bark 100%`, `next_turn 92.52%`), `gold_greedy=60.48%`, `gold_sampled=45.97%`, `rep_3=0.0407`, blind `qwen4-max` judge **`+0.4091` (`1.2045 → 1.6136`, `23W/12T/9L`, `n=44`)**.
- **`2,400`-step 3-teacher Mini-MOPD (`v17-mopd`, `0.35 T_rpg / 0.45 T_amb / 0.20 T_base`, `lr=5e-5`):** Hit **`87.96%` RPG greedy (`475/540`, `+9.7 pp` vs `v16-mopd`) / `86.48%` sampled (`multifact_rumor=80.47%`)**, **`66.86%` Ambient sampled (`single_bark 100%`, `next_turn 92.06%`, `rep_3=0.0378`, `gold_greedy 59.68%` / `100%` EOS @ `292.3 B/s`)**, and retained `64 KB` prose (**FineWeb `1.1306`**, **LN-EPUB `1.1056`**, **Gutenberg `1.2021`**, `resample = −0.9463 / −1.2524 / −1.2828`, `n4−n1 = −0.3022 / −0.2850 / −0.3186` nats). Live `306–421 B/s` samples still showed memorized `"Twenty-one"` price priors and occasional multi-turn semantic drift.

---

## 45. `v17-mopd-20k`: Isolating Data Starvation vs. the `51M` Active Ceiling via 7-Teacher `20k` SFT & `364`-Pair DPO

Added 2026-12-21 ([`benchmarks/v17-mopd-20k/README.md`](../benchmarks/v17-mopd-20k/README.md), [`custom_npc_archaic_haggling.md`](../benchmarks/samples/v17-mopd-20k/custom_npc_archaic_haggling.md)). To separate SFT data scarcity (`6,398` rows from `359` scene templates, `116` DPO pairs) from the `51.34M`-active-param world-model ceiling, expanded [`tools/sft/gen_prosium_ambient.py`](../tools/sft/gen_prosium_ambient.py) across `13` biomes (with [`run_ambient_15k_mix.py`](../tools/sft/run_ambient_15k_mix.py)) to build a deduplicated **7-teacher `19,771`-scene / `52,332`-row dataset** (`4,700` each from `qwen4-max`, `deepseek-v4.1-flash-1214`, `glm-5.4`, `MiniMax-M4`, plus `546` `gemini-pro`, `275` `gemini`, `150` `fable`; `17.7%` archaic, `32.1%` titled cast, `0` dedup drops, `51,649` train / `683` eval / `124` gold rows) and re-ran post-training from `runs/v17-8k/ckpt_0002000.pt`:

- **6-epoch SFT overfitting vs. 1-epoch 7-teacher convergence (`v17-sft-ambient` vs. `v17-sft-ambient-20k`):** Old `v17-sft-ambient` (`6,398` rows / `359` templates, `bs=16, replay=0.15` → `~470` steps/ep) peaked at step `450` (~`1.1` ep: `eval_gen = 1.0480`, `eval_gold = 1.2863`) and overfit severely by step `2,400` (~`6` ep: `train = 0.1243`, `eval_gen = 1.7699`, `eval_gold = 2.1514`). By contrast, 1.0-epoch `v17-sft-ambient-20k` (`51,649` rows / `19,511` scenes, `3,800` steps, `bs=16, lr=4e-5, replay=0.15`, `99.6 min`) converged monotonically through the final step (`train = 0.9576`, `eval_15k = 1.00125`, `eval_2500 = 1.00451` vs old `1.04802`), cutting human-written **`eval_gold` NLL by `−0.0972` bpb (`1.28631 → 1.18911`)** (`gold_greedy = 58.06%`, `gold_sampled = 38.71%`).
- **`364`-Pair On-Policy DPO (`v17-dpo-ambient-20k`) & length-compression trade-off:** Generating `1,000 × K=4` rollouts at `302.2 B/s` (`0` `qwen4-max` judge errors) yielded `364` clean pairs and ran `120` steps (`lr=4e-6, beta=0.5, rpo_alpha=0.25, replay=0.25`): lifted `gold_greedy` to **`61.29%`** (`100%` EOS), `gold_sampled` to **`48.39%`** (vs `45.97%` old DPO, `rep_3 = 0.0565`), `eval_15k_sampled` to `60.18%` (`eval_2500 = 64.83%`), held `eval_gold = 1.25160` (`−0.0735` vs `1.32506`), and pushed blind `qwen4-max` head-to-head coherence (`n=44`) from **`1.5000 → 1.8864` (`+0.3864`, `30 W / 3 T / 11 L`)** vs. old `1.2045 → 1.6136`. *Trade-off:* `120` steps of length-normalized DPO compressed `ambient_scene` length toward `3` lines (`avg_scene_lines: 4.29 → 3.00` greedy, `4.66 → 3.55` sampled), dropping strict 4–8-line `ambient_scene` pass (`47.4% → 0.0%` greedy, `36.8% → 5.3%` sampled) even as `next_turn` rose to `82.5–89.7%` and `single_bark` hit `95.5–97.5%`.
- **`2,400`-Step 3-Teacher Mini-MOPD (`v17-mopd-20k`, `score = 0.82680`) & `T_amb` dilution:** Consolidating `T_rpg` (`0.35`), `T_amb-20k` (`0.45`), and `v17-8k` (`0.20`) raised unified RPG strict to **`89.63%` greedy (`484/540`, `multifact_rumor = 86.72%`) / `89.44%` sampled (`483/540`)** with `bark_bpb = 0.0978`, `fact_bpb = 0.04025`, and `gshare = 47.52%`, while keeping `64 KB` prose retention intact (**FineWeb `1.1325`**, **LN-EPUB `1.1077`**, **Gutenberg `1.2069`**, `n4−n1 = −0.3056 / −0.2910 / −0.3222` nats). *Dilution caveat:* mixing `0.45 T_amb / 0.35 T_rpg / 0.20 T_base` diluted Ambient `eval_gold` NLL from `1.25160` (`v17-dpo-ambient-20k`) back to `1.34287` (`+0.091` bpb, matching old `v17-mopd`'s `1.3425`), yielding `gold_sampled = 44.35%` (`gold_greedy = 59.68%` / `99.19%` EOS, `eval_2500_sampled = 63.08%`, `eval_15k_sampled = 58.13%`).
- **Multi-teacher synthetic generation operational notes:** Both `MiniMax-M4` and `glm-5.4` are forced-thinking endpoints that reject `thinking: disabled` (HTTP 400) and share `max_tokens` with reasoning tokens (`reasoning_effort="low"`, `max_tokens=2048`, `<think>` stripping required). Across generation, `MiniMax-M4` yields `~1,066–1,084` primary scenes per 5h rolling quota window (`workers=4`, ~`23–25` min/window, cleanly resumable via `--max-consecutive-api-errors 40`); `qwen4-max` (~`66`/min), `deepseek-v4.1-flash-1214` (~`135`/min), and `glm-5.4` (~`40`/min) finished `4,700` scenes each with `0` API errors; and `run_workflow` parallel `"pro"` agents produced `546/546` (`100%` pass, `0` soft warnings) across `13` biomes with zero external API spend.
- **Conclusion:** Scaling to `~20k` 7-teacher scenes cleanly eliminated memorized price-anchor priors (`"Twenty-one"` → prompt-faithful `"Fourteen"` / `"Thirty-two"` / `"Nineteen"`), fixed titled speaker preservation (`Sexton Oswin:`), and substantially improved gold NLL and blind judge quality; remaining multi-turn semantic/lexical slips (`apprentary`, `corward`) reflect the `51.34M`-active-param pretraining ceiling rather than SFT data starvation.

---

## 46. GB10 Unified-Memory Page-Cache CUDA OOM (`cuDevicePrimaryCtxRetain`)

Added 2026-12-21 during `v17-sft-ambient-20k` startup (`v17-mopd-20k` campaign).

- **Symptom.** After heavy disk I/O (large checkpoint and dataset reads/writes), `sft_ambient.py` crashed at CUDA initialization with `CUDA_ERROR_OUT_OF_MEMORY` (`Returning 2 from cuDevicePrimaryCtxRetain`). Meanwhile `free -h` showed `105 GiB` available and `6.2 GiB` `MemFree` with **`100 GiB` in `buff/cache`** (`Inactive(file)`), while `torch.cuda.mem_get_info()` reported only **`6.07 GB` free** out of `130.59 GB`.
- **Cause & Fix.** Known GB10 / DGX Spark unified-memory (UMA) page-cache contention (`NVIDIA DGX Spark Known Issues`): Linux file page cache is not always reclaimed synchronously on CUDA context allocation. Asking the user to run `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` immediately restored `MemFree = 105 GiB` and `torch.cuda.mem_get_info() = 111.90 GB` free, after which SFT, DPO, and Mini-MOPD all ran cleanly without errors.
- **Operational Rule.** Do not treat `free -h` `available` as immediate CUDA-allocatable headroom on GB10; if a job OOMs at startup with `>50 GiB` in `buff/cache`, verify with `torch.cuda.mem_get_info()` and ask the user to flush page caches rather than invoking `sudo` unprompted.
