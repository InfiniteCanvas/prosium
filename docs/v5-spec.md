# prosium v5 — specification

Status: **spec, written while the v4 token twin finishes.** Builds on v4 (v4-spec.md) and
its measured findings. Decisions marked **[user]** were taken by the user.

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

Control: **the v4 token twin** (once it finishes). Same donor, same steps budget is not
matched (500 vs 10,000) — the comparison is **at matched steps** on the twin's 500, per
v4-spec §13, and the twin's gates-vs-step curve is the R=2 reference.

## 5. What gets measured — with the targets committed in advance

| metric | v4 | **v5 target** |
| --- | --- | --- |
| names split (paired) | 100% (1.42× words) | **< words split** |
| recall margin @ d=500 | −0.00 | **> 0.5 nats** |
| recall margin @ d=2000 | −0.00 | **> 0.3 nats** |
| gate correlation (loop 0 vs 1) | 0.974 (R=4) | **< 0.8** — two passes doing different things |
| loop contribution to loss | 0.000 nats | **> 0.01 nats** — the loop is doing work |
| stage-1 keep | 0.19–0.22 | hold 0.15–0.25 |
| `inner_in` RMS | 0.011 by end | **> 0.015** — no late drift |
| heldout bpb | 1.789 | regression check only |

**Decision rule for v5:** success = names < words AND recall margin > 0.5 at d=500 AND
gate corr < 0.8. A miss on names alone means the detached gradient wasn't enough — next
lever is the rate loss weight, not more steps. A miss on recall alone at 10k steps means the
model is still under-trained — go to 46k, matching v3. A miss on gate corr means R=2 clones
too — hold §6's freeze-first-pass idea.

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
