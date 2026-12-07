# Benchmarks & Sample Outputs

Git-tracked benchmark reports, raw JSON/JSONL probe measurements, and standalone HTML/Markdown sample viewers promoted out of gitignored `runs/`. Large checkpoints (`.pt`), training logs, and scratch runs remain under `runs/`.

## Roofline & Compute Benchmarks

- **[`v15-gb10-roofline/`](./v15-gb10-roofline/README.md)** — ASUS Ascent GX10 (`GB10`) BF16 GEMM ceiling, Top-15 CUDA kernel profile, `48.66M` optimization/batch-size ladder (`79.9 → 124.3 KB/s`), 500-step FP32 vs BF16 residual stability + `probe_pass_norms` + 64 KB `probe_abl`, exact `--resume` check, and 8 GB wall-clock projection:
  - [`gemm_roofline.json`](./v15-gb10-roofline/gemm_roofline.json)
  - [`profile_top15.txt`](./v15-gb10-roofline/profile_top15.txt)
  - [`sweep_results.jsonl`](./v15-gb10-roofline/sweep_results.jsonl)
  - [`stab_fp32_probe_abl_64k.json`](./v15-gb10-roofline/stab_fp32_probe_abl_64k.json) · [`stab_fp32_probe_pass_norms.json`](./v15-gb10-roofline/stab_fp32_probe_pass_norms.json)
  - [`stab_bf16_probe_abl_64k.json`](./v15-gb10-roofline/stab_bf16_probe_abl_64k.json) · [`stab_bf16_probe_pass_norms.json`](./v15-gb10-roofline/stab_bf16_probe_pass_norms.json)
  - `v15a-wide` (`256/1024, L=4, R=4, 50.02M`) comparison: [`wide_gemm_roofline.json`](./v15-gb10-roofline/wide_gemm_roofline.json) · [`wide_sweep_results.jsonl`](./v15-gb10-roofline/wide_sweep_results.jsonl) · [`stab_bf16_wide_probe_abl_64k.json`](./v15-gb10-roofline/stab_bf16_wide_probe_abl_64k.json) · [`stab_bf16_wide_probe_pass_norms.json`](./v15-gb10-roofline/stab_bf16_wide_probe_pass_norms.json)
- **[`v15a/`](./v15a/README.md)** — Full `60k`-step (`7.86 GB`) `48.66M` WSD pretraining (`75/25` FineWeb/LN-EPUB `0→48k`, `35/65` cooldown `48k→60k`), pre/post-cooldown 64 KB `probe_abl` & `probe_pass_norms`, full `R=1..4` pass curves, entity & chunk-boundary diagnostics, and LN-EPUB dataset audit:
  - Phase 1 (`48k`): [`phase1_probe_abl_fineweb_64k.json`](./v15a/phase1_probe_abl_fineweb_64k.json) · [`phase1_probe_abl_epub_64k.json`](./v15a/phase1_probe_abl_epub_64k.json) · [`phase1_probe_pass_norms.json`](./v15a/phase1_probe_pass_norms.json)
  - Phase 2 (`60k`): [`phase2_probe_abl_fineweb_64k.json`](./v15a/phase2_probe_abl_fineweb_64k.json) · [`phase2_probe_abl_epub_64k.json`](./v15a/phase2_probe_abl_epub_64k.json) · [`phase2_probe_pass_norms.json`](./v15a/phase2_probe_pass_norms.json)
  - `R=1..4` pass curves & entity probes: [`phase2_pass_curve_fineweb_64k.json`](./v15a/phase2_pass_curve_fineweb_64k.json) · [`phase2_pass_curve_epub_64k.json`](./v15a/phase2_pass_curve_epub_64k.json) · [`entity_handling_fineweb.json`](./v15a/entity_handling_fineweb.json) · [`entity_handling_epub.json`](./v15a/entity_handling_epub.json) · [`ln_epub_audit.json`](./v15a/ln_epub_audit.json)
- **[`v15a-cm/`](./v15a-cm/README.md)** — `code + math` reasoning-injection WSD branch (`48k→60k` at `45/20/20/15`, `60k→72k` at `45/35/10/10`, `0%` `synth_math`) vs `v15a-60k`, 64 KB `probe_abl` across FineWeb/LN-EPUB/Code/Math, `R=1..4` pass curves, pass norms, and entity probes:
  - Mid (`60k`): [`mid_probe_abl_fineweb_64k.json`](./v15a-cm/mid_probe_abl_fineweb_64k.json) · [`mid_probe_abl_epub_64k.json`](./v15a-cm/mid_probe_abl_epub_64k.json) · [`mid_probe_pass_norms.json`](./v15a-cm/mid_probe_pass_norms.json)
  - Cool (`72k`): [`cool_probe_abl_fineweb_64k.json`](./v15a-cm/cool_probe_abl_fineweb_64k.json) · [`cool_probe_abl_epub_64k.json`](./v15a-cm/cool_probe_abl_epub_64k.json) · [`cool_probe_abl_code_64k.json`](./v15a-cm/cool_probe_abl_code_64k.json) · [`cool_probe_abl_math_64k.json`](./v15a-cm/cool_probe_abl_math_64k.json) · [`cool_probe_pass_norms.json`](./v15a-cm/cool_probe_pass_norms.json) · [`cool_pass_curve_fineweb_64k.json`](./v15a-cm/cool_pass_curve_fineweb_64k.json) · [`cool_pass_curve_epub_64k.json`](./v15a-cm/cool_pass_curve_epub_64k.json) · [`entity_handling_fineweb.json`](./v15a-cm/entity_handling_fineweb.json) · [`entity_handling_epub.json`](./v15a-cm/entity_handling_epub.json)
- **[`v16-stage0-mixers/`](./v16-stage0-mixers/README.md)** — Controlled 5-arm `v13`-scale (`d_outer=256, d_inner=384, L=1, R=6`, `15k` steps) Stage-0 mixer ablation comparing `Attn(w=16)` (`S0-A`), `GatedDeltaNet` (`S0-GDN`, `S0-GDN-Hyb`), and `Mamba-2 SSD` (`S0-M2`, `S0-M2-Hyb`); **`S0-GDN-Hyb` (`GA / gdn`) wins cleanly (`1.3970` vs `1.5384` bpb, `n6−n1 = −0.7194`, `resample = −0.2708`, `15/18` invented re-emission)**:
  - Per-arm 64 KB `probe_abl`, `pass_curve`, `probe_pass_norms`: `s0_{a,gdn,gdn_ga,m2,m2_ga}_{probe_abl_fineweb_64k,pass_curve_fineweb_64k,probe_pass_norms}.json`
  - Comparative entity & recall probes: [`entity_handling_fineweb.json`](./v16-stage0-mixers/entity_handling_fineweb.json)
- **[`v16-engram/`](./v16-engram/README.md)** — Controlled 2-arm Stage-3a `ByteEngram` placement ablation (`14.04M` total = `5.64M` active + `8.40M` O(1) lookup table) behind `S0-GDN-Hyb` (`E1-Stage0` vs `E2-Inner`); **`E1-Stage0` wins cleanly (`1.3649` vs `1.3970` bpb = `−0.0321`, `190.4 KB/s`, `n6−n1 = −0.5063`, `gshare = 38.79%`, `recall500 = +1.723`, `16/18` invented / `14/18` nonsense re-emission, `resample = −0.2238`)**:
  - Per-arm 64 KB `probe_abl`, `pass_curve`, `probe_pass_norms`: [`e1_stage0_probe_abl_fineweb_64k.json`](./v16-engram/e1_stage0_probe_abl_fineweb_64k.json) · [`e1_stage0_pass_curve_fineweb_64k.json`](./v16-engram/e1_stage0_pass_curve_fineweb_64k.json) · [`e1_stage0_probe_pass_norms.json`](./v16-engram/e1_stage0_probe_pass_norms.json) · [`e2_inner_probe_abl_fineweb_64k.json`](./v16-engram/e2_inner_probe_abl_fineweb_64k.json) · [`e2_inner_pass_curve_fineweb_64k.json`](./v16-engram/e2_inner_pass_curve_fineweb_64k.json) · [`e2_inner_probe_pass_norms.json`](./v16-engram/e2_inner_probe_pass_norms.json)
  - Comparative entity & recall probes: [`entity_handling_fineweb.json`](./v16-engram/entity_handling_fineweb.json)

## Model Generation Samples

- **`v13` (`A-wn`, `D`, `B`) — [`samples/v13/`](./samples/v13/):**
  - Prose panel (12 prompts): [`v13_prose_samples.html`](./samples/v13/v13_prose_samples.html) · [`v13_prose_panel_side_by_side.md`](./samples/v13/v13_prose_panel_side_by_side.md) · [`v13_prose_samples.json`](./samples/v13/v13_prose_samples.json)
  - RPG NPC barks (20 prompts): [`rpg_bark_samples.html`](./samples/v13/rpg_bark_samples.html) · [`panel_samples_side_by_side.md`](./samples/v13/panel_samples_side_by_side.md)
- **`v14` (`D`, `v14-proj`, `v14-R4`, `v14-kv`, `v14-pcc`, `v14-iso`) — [`samples/v14/`](./samples/v14/):**
  - Prose panel (12 prompts): [`v14_prose_samples.html`](./samples/v14/v14_prose_samples.html) · [`v14_prose_samples.md`](./samples/v14/v14_prose_samples.md) · [`v14_prose_samples.json`](./samples/v14/v14_prose_samples.json)
  - RPG NPC barks (20 prompts, replay-controlled): [`v14_rpg_bark_samples.html`](./samples/v14/v14_rpg_bark_samples.html) · [`v14_rpg_bark_samples.md`](./samples/v14/v14_rpg_bark_samples.md)
- **`v15a` (`v15a-48k` vs `v15a-60k`, `48.66M`) — [`samples/v15a/`](./samples/v15a/):**
  - Prose panel (12 prompts, `400` bytes): [`v15a_prose_samples.html`](./samples/v15a/v15a_prose_samples.html) · [`v15a_prose_samples.md`](./samples/v15a/v15a_prose_samples.md) · [`v15a_prose_samples.json`](./samples/v15a/v15a_prose_samples.json)
- **`v15a-cm` (`v15a-60k` vs `v15a-cm-72k`, `bal_minp`) — [`samples/v15a-cm/`](./samples/v15a-cm/):**
  - Prose panel (12 prompts, `400` bytes, `temp=0.68, min_p=0.06, dry=0.8`): [`ab_samples_bal_minp.html`](./samples/v15a-cm/ab_samples_bal_minp.html) · [`ab_samples_bal_minp.md`](./samples/v15a-cm/ab_samples_bal_minp.md) · [`ab_samples_bal_minp.json`](./samples/v15a-cm/ab_samples_bal_minp.json)
- **`v16` Stage 2 (`S0-A`, `S0-GDN`, `S0-GDN-Hyb`, `S0-M2`, `S0-M2-Hyb`, `5.0–6.0M`) — [`samples/v16-stage0-mixers/`](./samples/v16-stage0-mixers/):**
  - Prose panel (12 prompts, `200` bytes, `bal_minp`): [`s0_samples_bal_minp.html`](./samples/v16-stage0-mixers/s0_samples_bal_minp.html) · [`s0_samples_bal_minp.md`](./samples/v16-stage0-mixers/s0_samples_bal_minp.md) · [`s0_samples_bal_minp.json`](./samples/v16-stage0-mixers/s0_samples_bal_minp.json)
- **`v16` Stage 3a (`S0-GDN-Hyb` vs `E1-Stage0`, `E2-Inner`, `14.04M` total) — [`samples/v16-engram/`](./samples/v16-engram/):**
  - Prose panel (12 prompts, `200` bytes, `bal_minp`): [`engram_samples_bal_minp.html`](./samples/v16-engram/engram_samples_bal_minp.html) · [`engram_samples_bal_minp.md`](./samples/v16-engram/engram_samples_bal_minp.md) · [`engram_samples_bal_minp.json`](./samples/v16-engram/engram_samples_bal_minp.json)
