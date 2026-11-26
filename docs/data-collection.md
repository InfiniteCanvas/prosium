# Data collection plan

Written while the corpus is being assembled. Read this **before** downloading.

## Why this shape

Three corpora with three different jobs. Do not mix them up.

| Corpus | Job | Size needed | Where it goes |
| --- | --- | --- | --- |
| Broad text | competence + world knowledge | 8–20B tokens | pretrain |
| Gutenberg | literary *voice*, long-form | ~1.5–2B tokens (all of it) | anneal |
| Your novels | the voice you actually want | 10–50 MB | late anneal / SFT |
| Dialogue sets | format + register | ~30 MB total | SFT only |

Key asymmetry: **voice needs very little data; competence needs a lot.**
A few megabytes of prose you love can move style. Nothing you can collect can teach
a model what a sword is if it never read anything.

## 0. Where the bytes live

Bulk corpora are on the **external drive**, not the SSD:

    /media/chaana/Data/prosium/data/      <- real files (USB4, ntfs3, ~770 MB/s)
    data/raw       -> symlink
    data/processed -> symlink
    data/private   <- stays on the SSD, small and private by design

Two hazards this layout creates, both handled in the scripts:

- **It is a USB drive.** Unplug it and `data/processed` is an empty mountpoint; a naive
  `rm -rf data/processed/*` or a "fresh" download then writes to the SSD invisibly.
  Run `tools/collect/check_mount.sh` before any job that writes there.
- **NTFS has no POSIX modes or ownership.** `chmod` is a no-op, so nothing there can be a
  secret. That is why `data/private/` (novels, preferences) does not go on the drive.

Free space: 178 GB at time of writing (206 GB before the Gutenberg pull). FineWeb-Edu at 8–20B tokens needs ~3–8 GB; the
dialogues ~30 MB. The drive is not the constraint for the training corpora — the GPU and
the schedule are.

## 1. The broad corpus (pretrain)

Use **FineWeb-Edu**, not The Pile.

- The Pile is ~18% PubMed/GitHub/arXiv — formal and code-like, i.e. the register we are
  trying to get *away* from.
- FineWeb-Edu is quality-filtered and prose-dense, which is what we want.

Target: **8–20B tokens**. This is the expensive stage and the one that sets whether the
model is competent at all.

### How big is that on disk (measured, 2026-11-24)

The `sample/` directories are the official downsamples and they are **not token-labelled in
their sizes**, which is the easy way to get this wrong:

| Split | parquet on disk | rows | ≈ tokens |
| --- | --- | --- | --- |
| `sample/10BT` | 28.5 GB | ~5.2M | 10B |
| `sample/100BT` | 286 GB | ~52M | 100B |
| `sample/350BT` | ~1 TB | — | 350B |
| full `data/` repo | **6.19 TB** | ~1.3B docs | ~1.3T |

Calibration, measured rather than assumed: dataset `token_count` reconciles with a real
GPT-2 tokenisation to within 0.01% (0.2153 tok/byte), so the column is trustworthy.
Per shard: 2.15 GB parquet → 5.2M tokens, i.e. **~0.41 GB of parquet per billion tokens**,
in 726 row groups of ~5 MB (1000 docs each).

So: **8B tokens ≈ 3.3 GB on disk, 20B ≈ 8.2 GB.** The full 1.3T corpus is the only
TB-scale thing here, and we never need it.

**In BYTES — the unit our model trains on — these figures are 4.64× larger.** The table is
in GPT-2 tokens (0.2153 tok/byte). `sample/10BT` is 10B GPT-2 tokens = **46 GB of bytes**,
not 28.5 GB. Storage planning must use the byte figure; the token figure is what the
`token_count` column reports. (Drive: 94 GB free as of 2026-11-26, so 10BT fits with ~48 GB
headroom.)

The cheap way to take it — no need to ever hold a shard whole:

    # stream row groups straight from the CDN, keep only what you want
    python tools/collect/stream_parquet.py --repo HuggingFaceFW/fineweb-edu \
        --shards "sample/10BT/{i:03d}_00000.parquet" --n 14 --max-tokens 8e9 \
        --out data/processed/fineweb_edu.jsonl

A row group is the unit of transfer: 5 MB in, 7 MB out, O(row group) memory. Streaming
`sample/10BT` end to end pulls ~28 GB (not 2×) if you filter by `int_score` as you go.
Storage lives on the external drive — see §0.

## 2. Gutenberg (anneal)

Use `nikolina-p/gutenberg_clean_en` — 34.7k books, **8.96 GB**, headers/footers stripped,
deduped by book ID, English only. Verified on the dataset card.

That is ~2B bytes ≈ ~1.5–2B BPE tokens. Budget it accordingly; do not assume 15 GB.

Run it **whole, once, short**. This stage sets voice. Too long and you trade away the
world knowledge the pretrain stage bought (catastrophic forgetting).

## 3. Your novels (the important one)

### The size reality

20 novels ≈ 20 × 400 KB ≈ **8 MB**. Comparable to the entire dialogue SFT set.
That is enough to *steer* but it overfits within a few hundred steps and the model will
start quoting passages instead of absorbing style.

So collect for **register coverage**, not volume:

- 3–5 exemplars of each voice you care about (hard-boiled, lyrical, comic, spare, gothic …)
- a handful of **strong** exemplars beats a large undifferentiated pile
- if a novel is 600 KB of the same register, you usually need a representative slice,
  not the whole thing

### Format

- Plain UTF-8 text, one document per file.
- Strip formatting cruft (page numbers, headers/footers, chapter furniture, OCR debris).
- **Normalise** curly quotes/dashes to ASCII consistently across the whole corpus —
  the model must not learn that “ vs " is a style signal that only exists in your novels.
- Keep paragraph breaks. They carry rhythm.
- Store under `data/private/` and keep it **out of git** (see `.gitignore`).

### Provenance — record it per file

    data/private/meta.jsonl
    {"file":"the_sea_and_the_shark.txt","title":"...","author":"...","year":1974,
     "register":"spare","heldout":false}

### Hold out whole works

Reserve **2–3 novels entirely** as a held-out set. Then you can measure whether the model
learned *style* or memorised passages:

- compute loss on held-out novels vs training novels
- grep generated samples for long verbatim overlaps with training text

This is the overfitting check that actually matters, and it costs nothing if you plan for
it now.

### Copyright

Personal training on works you own is one thing; **distributing weights trained on
in-copyright text is another**. Decide the endgame now (private model vs. released) so the
corpus choice does not have to be undone later.

## 4. Dialogue sets — SFT only, never pretrain

| Dataset | Size | Use |
| --- | --- | --- |
| `chimbiwide/NPC-Dialogue_v2` | 1,688 convs, 20 MB | SFT seed. Gemini-2.0 generated. |
| `agentlans/multi-character-dialogue` | 10k entries, 8.8 MB | SFT seed. GPT-4 generated; author flags "cliché writing". |
| `MiniMaxAI/role-play-bench` | 1,485 EN dialogues | **EVAL ONLY. Do not train on it.** |

All of these are generated by *other* models. Training on them teaches you their voice,
which is the thing we are trying to escape. Use them for **format and turn structure**,
in small quantity, with diversity monitoring.

## 5. Preference data (for the later RL step)

You said you would tune by hand later. Start the log now — it costs nothing and it is
what turns a pile of judgments into a signal.

    data/private/preferences.jsonl
    {"id":"...","prompt":"...","chosen":"...","rejected":"...",
     "why":"spare > florid here; the second one explains the joke",
     "date":"2026-11-24"}

Record **why**, not just which. Your stated taste will drift as you read more, and the
rationale is the only thing that stays legible afterwards.

Two constraints from production evidence (MiniMax M2-her blog):
- They saw **entropy degradation from RLHF, overfitting by the second epoch**, and had to
  early-stop on a diversity metric. At our scale the window is narrower. The diversity
  metric is therefore a *safeguard for this step*, not polish.
- RL steers a competent model's distribution; it cannot teach prose to a model that has
  none. Base first.

## Sanity numbers to keep in view

| | tokens | @200M params | @300M | @400M |
| --- | --- | --- | --- | --- |
| Gutenberg only | ~1.75B | 8.8× | 5.8× | 4.4× |
| FineWeb-Edu 8B | 8B | 40× | 27× | 20× |
| FineWeb-Edu 20B | 20B | 100× | 67× | 50× |

Rule of thumb: ≥20× tokens/param is healthy; <10× wastes parameters.
Gutenberg alone cannot carry a base. That is the entire argument for the broad stage.