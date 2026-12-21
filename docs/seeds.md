# Seeds

Every training run logs its full `--seed` config to `runs/<name>/config.json`, and every probe/gate writes its seed into its output JSON.

## Seed Registry

| seed | value | controls | set by |
| --- | --- | --- | --- |
| Training | `1337` default (`1337 + attempt` in ladder) | `torch`, `random`, `numpy`, corpus & batch RNG; pass RNG uses `seed + 100003` | `train_v5.py --seed` |
| Generation samples | `step` | In-training samples | `generate_bytes(..., seed=i)` |
| Eval batches / buffer | `step + 7` / **`999_999` fixed** | In-training probes / cross-run held-out `heldout_synth_bpb` (`probe_abl` prose uses corpus eval stream) | `synth_math.py`, `probe_abl.py` |
| Ladder stages & retry | `seed + 1 + idx` / `1337 + attempt` | Rehearsal streams & stalled rung retries | `curriculum.py`, `ladder.py` |
| Gates (`math`, `prog`, `pointer`) | **`1234` fixed** | `800` gate problems (`curriculum.py`, `prog_curriculum.py`), `4,000` `flat-pointer` docs (`n=400` = first 400), `boundary_timing` | `--eval-seed` / gate defaults |
| Held-out split | **`778899` fixed** | `200` gate seeds vs `800` train seeds (`GATE_SPLIT_SEED`, `GATE_FRACTION = 0.2`) | `synth_math.py`, `build_rpg_split.py` |
| `flat-pointer` sweep | `1337–1341` | 5-seed model init & `(table, start, k, R)` streams | `flat_pointer.py --seed` |
| Probes (`cot`, `err`, `reads`) | `11` / `7` (+`k`) / `3` | Sampled problems / sequences | `probe_{cot_pair,direct_errors,loop_reads}.py` |
| RPG & Ambient SFT | `1337` train, `4242` eval (`build_rpg_split`), **`seed + 7919`** replay | RPG split (`9,000`/`540`), SFT batches, FineWeb replay (`9256` at `--seed 1337`), `eval_rpg_barks.py --gen-seed 1234` | `sft_rpg.py`, `sft_ambient.py` |

## Held-Out Split & Determinism Caveats

- **Disjoint random partition (`GATE_SPLIT_SEED = 778899`):** Mersenne Twister sample of `200/1000` seeds, uniform across all decimal digit positions (`chi-square 1.5–9.4` on 9 df, critical `16.9` at `p=0.05`). Earlier contiguous (`000–799`/`800–999`) and `seed % 5` splits leaked hundreds/units digits (`21.0%` and `2.6–5.4%` false-competence readings). *Applies only to `v8`+ curriculum runs (`v1`–`v7` trained on `0–999`).*
- **Reproducibility limits:** Synthetic docs (SHA-256 identical), model init, and fixed eval buffers (`999_999`, `1234`) are bit-exact across processes; training diverges at `~5e-7` after `~3` steps due to non-deterministic CUDA `scatter_reduce`/atomics — compare runs via held-out gates + confidence intervals, never step-by-step loss traces.
- **Dead-seed notes:** `SynthMathSource(seed=...)` is inert (training uses trainer RNG; eval uses `999_999`). `probe_abl.py --seed` was inert on prose before `2026-12-01` (reading the start of the train buffer); fixed in Review 4 T8 to use the run's held-out eval buffer (`--seed` now applies to synthetic buffers only).

## Recorded Run Seeds (`config.json` is authoritative)

| run | seed | steps | notes |
| --- | --- | --- | --- |
| `v6-scalar-stop/*`, `v7-*/*`, `ladder/stage0-a0` | `1337` | `2000–2400` | `d_outer=160` |
| `v10-0`, `v10-a`, `v10-b`, `v11-r1`, `v11-r3` | `1337` | `5000–8000` | `v11-r1-s2` used `1338` |
| `flat-pointer`, `start-at-end-s1337`, `seed-1337..1341` | `1337` / `1337–1341` | `40000` / `200000` | `eval_seed=1234`, `d=256` |
| `step1*` (`chunked_pointer`), `v13-step3/cp-*` | `1337` / `1234` / `778899` | `4000–30000` | `seed+100003` pass RNG |
| `step2-1s-*`, `v13-ov-d384-*`, `v14-d384-*` | `1337` | `5000–15000` | `999_999` `probe_abl` (`fineweb_{400,11500}mb.eval.npy`) |
| `v15a*`–`v17*` pretrain & post-train | `1337` | `500–74000` | `replay=seed+7919` (`9256`); `eval_rpg` `1234`; `sample_panel` `1337` |
