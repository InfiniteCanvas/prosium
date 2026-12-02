# prosium v5 — specification

Status: **SUPERSEDED (user decision, 2026-11-27): the donor-adoption path is abandoned.
Everything is trained from scratch; do not run this retrofit.** See
[v5-train-plan.md](v5-train-plan.md) for the run that replaces it. The audit below stays
because the retrofit's failures are what motivated the from-scratch design.

**spec, written while the v4 token twin finishes.** Builds on v4 (v4-spec.md) and
its measured findings. Decisions marked **[user]** were taken by the user.

> **AUDIT 2026-11-27 — does NOT check out as written; do not launch.**
> See [v5-audit.md](v5-audit.md) for the full audit. Four blocking findings: (1) §3
> `loop_pos` is v4's `inject` renamed and its premise is a √d units error (the parameter
> grew 2.8×, it did not shrink); (2) §2's "task gradient through `b`" does not exist —
> detaching `w` removes *all* task gradient from the router, and v2's regime was forward
> `w=1` + backward `dp`, so v5 is a third, untested regime; (3) §5's bar uses the wrong
> bytes/token divisor (~2.9, not 4.01), "matched steps" is a 4–5× data mismatch, and
> d=2000 is 2× outside the byte arm's training context, so the rule is not evaluable;
> (4) §4's wall clock is 2.7× stale (measured 1.76 s/step ⇒ 10k ≈ 4.9 h, R=2 ≈ 3 h).
> Inline annotations below; §8 lists the corrections. The cheapest sound next experiment
> is in v5-audit.md §6A (4-arm dechunk ablation), not this run.

## 0. The one-paragraph version

Same donor (Qwen3.5-0.8B), same byte-first 2-stage chunker, same boundary norms. Three
changes, each aimed at a v4 measurement: **detach the dechunk weight from the task
gradient** so the router is shaped by selection (v2's regime, which preserved names);
**R = 2** instead of 4 (the four gates were 97% correlated — one job done four times);
**10,000 steps** instead of 2,000 (recall was near zero at 4% of v3's budget). Plus a
**loop-position embedding** so the two passes are genuinely different, and **name splitting
logged during training** so entity regressions are seen at step 500, not after the run.

## 1. What v4 measured, and what each v5 change is for

| v4 measurement | v5 change | what it targets |
| --- | --- | --- |
| names split **100%**, 1.42× more than words (v2: 1.1%, 0.05×) **[user]** | **detach `w=p` from task grad** | names split **< words split** |
| four loop gates **97.4% correlated**; loop contributes **0.000** nats to loss **[user]** | **R = 2** | two passes that differ, not four clones |
| recall margin **+0.04** at d=50 (v3: +2.3); 2,000 steps = 4% of v3 **[user]** | **10,000 steps** | recall margin > 0.5 at d ≥ 500 |
| model **shrank `inject` 0.02 → 0.0017**, suppressing what distinguished passes | **loop-position embedding** | passes stay distinguishable |
| entity regressions found only **post-hoc** | **name-split probe in the eval loop** | see it at step 500 |

> **Audit 2026-11-27 (S1):** the `inject` row is wrong in both directions. The formula
> `randn·(0.02/√d)` gives elementwise RMS 6.25e-4 at d=1024 (per-row L2 0.02); the trained
> checkpoints measure elementwise 1.445e-3 at step 500 and 1.743e-3 at 2,000 — the
> parameter **grew 2.8×**, it did not shrink. "0.02 → 0.0017" compares the intended
> per-row 0.02 with the measured elementwise 0.0017. The passes were clones because the
> perturbation was ~0.1% of `m`, not because it was learned down. See v5-audit.md S1.

## 2. The detached dechunk — exactly what changes

```python
# v4 (current): w = p, gradient flows to the router through w
w = dechunk_weight(p_sel)                           # forward AND backward use p

# v5: forward uses p, the task gradient does NOT reach the router through w
w = p_sel.detach() + (p_sel - p_sel.detach()).zero_()   # == p_sel.detach() in both
```

Simplest correct form: **`w = p_sel.detach()`**. The forward value is still the router's
confidence (the v2→v3 bug stays fixed), and the task loss reaches the router *only* through
the chunk *selection* `b` — which is the straight-through path that was active in v2.

What the router still receives:
- the **task gradient through `b`** (selection pressure — what made v2 find name boundaries);
- the **load-balancing** and **rate** losses (unchanged);
- **not** the task gradient through `p` (the v3/v4 shortcut).

> **Audit 2026-11-27 (S2): the first bullet above is wrong; bullets 2–3 hold.** `b` is used
> only as `bool()`/long indices (`hnet2.py:117-136`, `:161-177`), so the task-loss graph
> never consumes it; the straight-through `b = b_hard + (p-p.detach())` is differentiable
> only into the aux losses. Measured on the real modules: with `w=p`, task-only router grads
> are 0.0041/0.00038/0.00033; with `w=p.detach()` they are **None**. v2's weight was
> `p + (1-p).detach()` — forward **1.0**, backward **dp** — so v2 *did* get task gradient
> through the dechunk weight (inconsistently with its forward); v5 removes it entirely.
> Detach is therefore a third regime, not v2's. The §2 risk paragraph below states the
> consequence correctly: the router becomes shaped by aux/rate alone, which is why "names
> split < words split" would not by itself mean name awareness. See v5-audit.md S2 and §6A
> for the 2×2 that separates forward weighting from the gradient path.

**Risk:** with the task gradient through `p` gone, `p` is shaped only by the aux/rate
losses. If `p` drifts so that the forward `w = p` mutes chunks unintentionally, the model
could lose signal. `scale_trace` watches for exactly this (`inner_in`, `head_in`).

## 3. Loop-position embedding

```python
self.loop_pos = nn.Parameter(torch.randn(n_loops, d) * (0.02 / math.sqrt(d)))
...
h_in = self.loop_norm(m + self.loop_pos[r])        # replaces inject[r]
```

Additive to the input, scaled to the donor's native 0.02. Unlike `inject`, it is not a
learned *update* the model can shrink toward zero to collapse the passes; it is part of what
the pass sees. With R=2 there are two of them, distinct from step 0.

> **Audit 2026-11-27 (S1): this is a no-op and the rationale is false.** The formula, the
> placement (`loop_norm(m + x[r])`) and the scale are byte-for-byte v4's `inject`
> (`retro.py:106,193`); `grep -rn loop_pos experiments/` returns nothing. It is an
> `nn.Parameter` and `train_retro.py:151` gives it `weight_decay=0.1`, exactly like
> `inject` — so it *is* a learned update the model can shrink. If a per-pass signal is
> wanted, make it a **non-learned buffer** (or fixed sinusoid) added *after* `loop_norm`
> at a real fraction of `h_in` (start ~0.25–0.5×) and log its per-loop RMS. See
> v5-audit.md S1/§6A.

## 4. Training configuration

| | v4 | **v5** |
| --- | --- | --- |
| mode | byte-first | byte-first |
| dechunk weight | `w = p`, grad flows | **`w = p.detach()`** |
| R | 4 | **2** |
| loop periods | 3 of 6 | 3 of 6 |
| steps | 2,000 | **10,000** |
| loop distinguishing | `inject` (got shrunk) | **loop-position embedding** |
| eval every | 250 | 250, **+ name-split probe** |
| est. wall-clock | 2.6 h | **~9–13 h** (R=2 is ~30% cheaper than R=4; 4.7 s/step × 10k) |

> **Audit 2026-11-27 (S4): the wall-clock is stale by 2.7×.** The actual v4-byte run
> measured **1.76 s/step** (mean 9.21 KB/s at 16,384 B/step; 2,000 steps in 59.7 min,
> `runs/v4-byte/log.jsonl` + ckpt mtimes). 10,000 steps at that pace is **4.9 h**, R=2
> (60→36 looped layer-passes) ≈ **3 h** — plus probe cost, which is unbudgeted. "R=2 is
> ~30% cheaper" is also untraceable: the only ~30% figure in the docs is loop_periods 4→2
> (v4-spec §13). See v5-audit.md S4.

Control: **the v4 token twin** (once it finishes). Same donor, same steps budget is not
matched (500 vs 10,000) — the comparison is **at matched steps** on the twin's 500, per
v4-spec §13, and the twin's gates-vs-step curve is the R=2 reference.

## 5. What gets measured — revised after the v4 control comparison (§18 of v4-spec)

The first draft of this table was written before the token twin had run. The twin set the
bar: **recall margin +2.13 nats/byte at d=500 in 500 steps**, flat to d=2000. Three targets
change as a result, and the decision rule becomes chunker-only.

| metric | v4 byte | **twin (control)** | **v5 target** |
| --- | --- | --- | --- |
| recall margin @ d=500, nats/byte | +0.001 | **+2.13** | **within 0.3 of the twin** — not an absolute number |
| recall margin @ d=2000 | −0.001 | +2.08 | within 0.3 of the twin |
| names split (paired) | 100% (1.42× words) | n/a | **< words split** |
| stage-1 keep | 0.19–0.22 | n/a | hold 0.15–0.25 |
| `inner_in` RMS | 0.011 by end | n/a | > 0.015 — no late drift |
| gate corr (loop 0 vs 1) | 0.974 | **0.994** | **observed, not a success criterion** (see below) |
| loop contribution to loss | 0.000 nats | not measured | observed |
| heldout bpb | 1.789 | 5.34 (token units) | regression check only |

### Why the loop targets are demoted

The twin's gates opened **10× wider** than the byte arm's (0.024 vs 0.002) and its passes
stayed **99.4% correlated**. The loop's cloning is therefore not caused by the byte arm's
chunker and will not be fixed by changing the chunker. "Gate corr < 0.8" is not a v5
success criterion; if R=2's gates still correlate, that is a finding about looping at 0.8B,
to be recorded, not a reason to re-tune the chunker.

### The decision rule — chunker-only

**v5 succeeds if: names split < words split AND recall margin is within 0.3 of the twin at
both distances.**

> **Audit 2026-11-27 (S3): the rule above is not evaluable.**
> - The twin's "+2.13 nats/byte" is 8.52 nats/token ÷ 4.01, but the probe scores only
>   tokens *inside the fact*, which cover ~2.9-3.0 bytes each (4 facts measured: 29 bytes /
>   10 scored tokens), so the fact-correct twin margin is **~2.8–2.9 nats/byte**, not 2.13
>   (two tokenizations: 2.84 and 2.94). The byte arm's control loss is 2.622/2.700
>   nats/byte, so "within 0.3 of the twin" demands ≥2.5–2.6 — **92–99% of the byte arm's
>   entire ceiling** (seen ≤0.02–0.08 nats/byte); at d=500 the target can exceed the 2.622
>   ceiling. One stated unit (and ideally margin/control) is needed.
> - "Matched steps" is not matched data: a byte step is 16,384 bytes, a twin step 16,384
>   tokens ≈ 65.7 kB. v4's actual pair was **data-matched** (byte 2,000 steps = 32.8 MB =
>   twin 500 steps); v5 at 500 steps = 8.2 MB (4× less), at 10,000 = 163.8 MB (5× more),
>   and the spec never says which checkpoint is judged.
> - d=2000 is ~2,057 B, **2× outside** the byte arm's 1,024-byte training window, and half
>   the twin's ~4.2 kB context — it measures length extrapolation, not recall.
> - detach + R=2 + 10,000 steps + `loop_pos` + two probes change together, so one verdict
>   cannot attribute a miss.

Each miss has a named next lever, and the recall fallback has changed:

| miss | next lever | **not** |
| --- | --- | --- |
| names ≥ words | rate-loss weight; then a reconstruction loss on the chunk stream | more steps |
| recall > 0.3 below the twin | **the chunker's design** — try a single-stage chunker into the donor; then the reconstruction loss | ~~go to 46k steps~~ |
| names fixed, recall still zero | the detach fixed the symptom, not the cause: the chunk is losing the information, not misplacing the boundary | — |

**Why "46k steps" was removed as the recall fallback:** the twin cleared recall in 500
steps. A 10,000-step byte arm that still fails recall is not under-trained relative to its
control; it is losing information the control preserves. More steps would not address that.

### New risk the detach introduces, and its check

Detaching `w` from the task gradient removes the router's shortcut — and with it the task's
only feedback about whether a chunk *preserved* what the donor needs. The router is then
shaped by selection pressure and the rate loss alone, with nothing telling it "this chunk
lost the name." So the **recall probe runs inside the eval loop every 500 steps**, alongside
the name-split probe. If names stop splitting while recall stays at zero, the detach has
fixed the symptom and not the cause, and the named fallback is the reconstruction loss.

## 6. Held in reserve (not v5)

- **Freeze the period after pass 1**, forcing pass 2 to be a correction. Only if R=2 still
  clones.
- **Larger donor (Gemma-4-E2B).** Only after the recipe works at 0.8B; it's a 6-day run.
- **Vision.** v4.1+; unaffected by anything here.

## 7. Order of work

1. v4 token twin finishes → record its gates-vs-step curve and recall (the control).
2. Implement: `w = p.detach()`, `loop_pos` replacing `inject`, R=2 default, name-split
   probe in the eval loop. Re-run the **exactness test** (must still pass — gates are still
   zero-init; `loop_pos` does not affect the R=1 identity path).
3. A **300-step plumbing run** to confirm the name-split probe works in-loop and nothing
   OOMs. One job on the GPU.
4. The **10,000-step run**. Checkpoints every 500. One job on the GPU.
5. Run §5. Report whichever way it goes.

## 8. Audit, 2026-11-27 — the spec does not check out as written

Full report and evidence: [v5-audit.md](v5-audit.md). Summary of what must change before
this run could be launched:

1. **§2 must be rewritten.** Detach removes *all* task gradient from the router (there is no
   task path through `b`); v2 was forward `w=1` + backward `dp`, so v5 is a third regime.
   Either test the 2×2 of (forward weight × task gradient) in v5-audit.md §6A, or state
   plainly that the run tests a rate-only router.
2. **§3 must become a real signal or be dropped.** `loop_pos` as written is `inject`
   renamed; the "model shrank inject" evidence is a units error (it grew 2.8×). Use a
   fixed buffer after `loop_norm` if the passes need distinguishing.
3. **§5 must be re-derived.** One unit (fact-correct ~2.9 bytes/scored token, or
   margin/control), data-matched comparison points, d=2000 dropped or both arms trained at
   2,048 bytes, and either a joint verdict or one change per run.
4. **§4's wall clock** is 3 h, not 9–13 h; probes must be implemented and their cost
   budgeted.
5. `R=2` / `loop_periods=3` are CLI flags, not defaults (`--n-loops 2 --loop-periods 3`);
   the exactness test cannot detect any of these changes — add a byte-mode
   forward/backward assertion instead.

The cheapest sound next step is the 4-arm dechunk ablation in v5-audit.md §6A (hours, not
days), not this run.
