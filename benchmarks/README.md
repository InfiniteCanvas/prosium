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

## Model Generation Samples

- **`v13` (`A-wn`, `D`, `B`) — [`samples/v13/`](./samples/v13/):**
  - Prose panel (12 prompts): [`v13_prose_samples.html`](./samples/v13/v13_prose_samples.html) · [`v13_prose_panel_side_by_side.md`](./samples/v13/v13_prose_panel_side_by_side.md) · [`v13_prose_samples.json`](./samples/v13/v13_prose_samples.json)
  - RPG NPC barks (20 prompts): [`rpg_bark_samples.html`](./samples/v13/rpg_bark_samples.html) · [`panel_samples_side_by_side.md`](./samples/v13/panel_samples_side_by_side.md)
- **`v14` (`D`, `v14-proj`, `v14-R4`, `v14-kv`, `v14-pcc`, `v14-iso`) — [`samples/v14/`](./samples/v14/):**
  - Prose panel (12 prompts): [`v14_prose_samples.html`](./samples/v14/v14_prose_samples.html) · [`v14_prose_samples.md`](./samples/v14/v14_prose_samples.md) · [`v14_prose_samples.json`](./samples/v14/v14_prose_samples.json)
  - RPG NPC barks (20 prompts, replay-controlled): [`v14_rpg_bark_samples.html`](./samples/v14/v14_rpg_bark_samples.html) · [`v14_rpg_bark_samples.md`](./samples/v14/v14_rpg_bark_samples.md)
