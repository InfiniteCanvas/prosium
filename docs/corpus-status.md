# Corpus status

Last updated: 2026-12-02 (environment notes reconciled with `pyproject.toml` / `uv.lock`; FineWeb-Edu pull status aligned).
Plan (archived): [archive/specs/data-collection.md](archive/specs/data-collection.md). Numbers here are measured, not estimated;
anything I could not measure is labelled as such.

## What exists on disk

Storage: `data/raw` and `data/processed` are symlinks into
`/media/chaana/Data/prosium/data/` (external USB4 drive, ntfs3, ~770 MB/s; `experiments/train/data_v5.py` also falls back to `/media/chaana/Data1/prosium/data/processed` for reads if udisks2 renames the mountpoint).
Run `tools/collect/check_mount.sh` before any job that writes there — see
[archive/specs/data-collection.md §0](archive/specs/data-collection.md).

| Corpus | File | Documents | Size | Stage |
| --- | --- | --- | --- | --- |
| Gutenberg (raw) | `processed/gutenberg_docs.jsonl` | 38,026 | 15.1 GB | as shipped |
| Gutenberg (boilerplate stripped) | `processed/gutenberg_clean.jsonl` | 38,026 | 15.1 GB | ready |
| Gutenberg (typography normalised) | `processed/gutenberg_norm.jsonl` | 38,026 | 14.86 B chars / 14 GB | **use this one** |
| Dialogue — NPC-Dialogue_v2 | `processed/sft/npc_dialogue_sft.jsonl` | 1,689 convs | 9.3 MB | SFT only |
| Dialogue — multi-character | `processed/sft/multi_character_dialogue_sft.jsonl` | 13,874 convs | 28.7 MB | SFT only |
| Ambient NPC dialogue (teacher-generated) | `tools/sft/data/prosium_ambient_seed_54.jsonl` | 54 gold seed rows | 97 KB | fixture, never trained on |
| Ambient NPC dialogue output | `processed/sft/ambient_npc_*.jsonl` (via `tools/sft/gen_prosium_ambient.py`) | 0 generated | — | SFT only; rows carry `"split": "sft_only"` |
| Novels | `private/novels/in/` | 0 | — | **waiting on you** |
| **FineWeb-Edu 10BT** | `data/processed/fineweb_edu.jsonl` | **downloaded 2026-11-26** — 9.67M docs, 45.97 GB of text bytes (43.7 GiB jsonl), 0 bad lines. **Not** the documented filtered pull: all 14 shards kept 100% of rows and `int_score` was not retained (see below). **Not** typography-normalised. For the v5 from-scratch scale-up; Gutenberg stays as eval |

Gutenberg characters: 14,870,785,340 raw → 14,860,438,953 after cleaning (0.07% removed),
→ 14,860,483,965 after normalisation.

**Token count caveat, and it contradicts the plan.** §2 budgets "~1.5–2B BPE tokens" for
this corpus. At the 0.2153 tok/byte measured for real English text (§1 calibration) the
corpus is **3.2B tokens**, not 1.5–2B — the plan's estimate assumed a higher chars/token
ratio than English actually tokenises at. The plan's *conclusion* is unaffected (Gutenberg
cannot carry a base either way), but the ratio in the "Sanity numbers" table is ~1.6×
optimistic and should be recomputed before it is used to argue about a training schedule.

## What the cleaning actually did

The dataset is called `gutenberg_clean_en`, so I sampled 4,000 documents before trusting
it. It strips the `*** START OF ... ***` / `*** END OF ... ***` envelope but **not** the
credits inside it:

- 3,672 / 4,000 documents (92%) began with a `Produced by ...` / `E-text prepared by ...`
  paragraph,
- 3,163 / 4,000 carried a standalone `End of the Project Gutenberg EBook of ...` trailer.

Over the full corpus: 35,944 documents had boundary boilerplate removed, 29,825 had a
trailer removed. This matters more than tidiness — the credits are byte-identical across
thousands of books, so they are prime regurgitation material, and they would have been
the first hit in every verbatim-overlap check in §3.

The end-marker rule is paragraph-anchored (`^\s*End of (the )?Project Gutenberg`). Checked
against the sample: it fired 3,163 times and **never once mid-sentence**, so a bare `grep`
for `End of the Project Gutenberg` gives a false confidence of 100% recall against a
loose rule that would also cut prose.

## Typography (§3 invariant)

Quotes/dashes are normalised by one shared table in `tools/collect/normalise.py`, so the
Gutenberg corpus, the novels and the dialogue sets cannot drift apart. Mapping is by
explicit codepoint and touches punctuation only — accented letters are left alone
(on the sample, 68,640 non-ASCII *letters* correctly survived, while 177k curly quotes and
dashes were folded).

Raw distribution on a 300-doc sample, before normalisation:

| char | count | what it is |
| --- | --- | --- |
| `’` U+2019 | 62,016 | right single quote |
| `“` U+201C | 47,529 | left double quote |
| `”` U+201D | 47,302 | right double quote |
| `—` U+2014 | 18,672 | em dash |
| `‘` U+2018 | 10,322 | left single quote |
| `–` U+2013 | 1,706 | en dash |

Non-ASCII was ~0.115% of characters overall.

## FineWeb-Edu: downloaded (10BT), with caveats

The full `data/` repo is 6.19 TB (~1.3T tokens) — the TBs are the whole corpus, which we
never need. The `sample/` splits are the usable ones and are *not* named after their disk
size:

| Split | on disk | tokens |
| --- | --- | --- |
| `sample/10BT` | 28.5 GB | 10B |
| `sample/100BT` | 286 GB | 100B |
| `sample/350BT` | ~1 TB | 350B |

**8B tokens ≈ 3.3 GB; 20B tokens ≈ 8.2 GB.** ~0.41 GB of parquet per billion tokens, in
2.15 GB shards of 726 row groups (5 MB / 1000 docs each).

Calibration: the dataset's own `token_count` column reconciles with a real GPT-2
tokenisation to within 0.01% (0.2153 tok/byte), so sizing off that column is safe.

How to take it without ever holding a shard whole:

    ./tools/collect/check_mount.sh
    python tools/collect/stream_parquet.py --repo HuggingFaceFW/fineweb-edu \
        --shards "sample/10BT/{i:03d}_00000.parquet" --n 14 \
        --max-tokens 8e9 --min-int-score 4 --keep-cols int_score,score,url \
        --out data/processed/fineweb_edu.jsonl

Streaming is what makes this cheap: a 726k-doc shard is read row-group by row-group over
ranged HTTP, so 8B tokens costs ~7 GB of transfer and O(5 MB) of memory. `--max-tokens`
stops mid-shard, and reruns resume by id.

### What was actually pulled — audit 2026-11-27

- The command above was **not** the one that ran. `runs/fineweb_pull.log` shows
  `kept_total == rows` for every shard (726,000/726,000 … 182,101/182,101), and the jsonl
  records carry only `{id, text}`. The corpus is the **unfiltered** 10BT (9.97B GPT-2
  tokens) and `int_score` was not retained, so it cannot be filtered offline. Commit
  8d8df69's "Pulled with the fixed score filter" is false.
- Measured `int_score` on the source parquet: 3 for 86.8% of docs, 4 for 13.1%, 5 for
  0.07%. `>=4` would keep 13.2% of docs / 13.6% of tokens ≈ **6.25 GB, not 46 GB** — so
  "46 GB" and "filtered by int_score" are mutually exclusive.
- **Typography was not normalised.** In a 20,000-doc sample, 12,735 docs (64%) contain
  curly quotes/dashes and 0.26% of characters are non-ASCII, while the Gutenberg eval is
  ASCII-normalised. AGENTS.md requires `tools/collect/normalise.py` for a new corpus;
  normalise before training or measure and state the distribution shift.
- **Dedup arithmetic is inconsistent.** "0.05% exact dups (~44.1 GB unique)" in commit
  8d8df69: 0.05% of 9.672M docs × 4,753 B ≈ 23 MB, so unique is ≈45.95 GB; 44.1 GB would
  imply ~1.87 GB (4.07%) of duplicated bytes.

## The dialogue sets (§4 — SFT only, never pretrain)

Enforced structurally: output goes to `processed/sft/`, and every record carries
`"split": "sft_only"`.

- `role-play-bench` is **not downloaded at all**. It is eval-only; a file on disk becomes
  training data the moment someone globs a directory.
- `multi-character-dialogue` is not multi-turn chat: its `conversation` is a flat list of
  `{"from": <character name>, ...}` with **no user role**, so it is a 3-character script.
  The collector keeps `speakers` explicit rather than pretending one of them is the user.
- It also contains a lone UTF-16 surrogate (`can\ud8217t`) in one record — a GPT-4
  artifact that makes the record un-encodable as UTF-8. Handled in `fetch_dialogue.py`;
  without the fix the whole file write crashes rather than the one record.

## Not done, and why

1. **Novels (§3).** The pipeline, templates and holdout design are ready; the texts are
   your call. Drop files in `data/private/novels/in/`, run `ingest_novels.py --dry-run`,
   then for real. Nothing in this repo invents a book.
2. **`preferences.jsonl` (§5).** The format is specified in the plan; it stays empty until
   you start judging output, which is the only honest way to fill it.
3. **Tokenisation / packing.** Deliberately not done: the model is byte-level (`README.md`).

## Commands

    ./tools/collect/check_mount.sh                              # always first; refuses if drive is unplugged
    uv run python tools/collect/stream_parquet.py --help        # any HF parquet repo, streamed + filtered
    uv run python tools/collect/clean_gutenberg.py              # Gutenberg boilerplate out
    uv run python tools/collect/normalise.py --in X --out Y     # one typography table for every corpus
    uv run python tools/collect/fetch_dialogue.py               # dialogue sets -> sft/
    uv run python tools/collect/ingest_novels.py --dry-run      # novels -> private/novels/out + meta.jsonl
    uv run python tools/collect/make_split.py --in X --out Y    # whole-work heldout, written as a manifest

(All scripts run via `uv` using the pinned `[collect]` extra in `pyproject.toml` + `uv.lock`.)

## Operational caveats

- **The drive is a single USB device.** It is the only copy of 15 GB of Gutenberg and ~44 GiB of FineWeb-Edu. If it
  fails, the corpora are reproducible from HuggingFace while the datasets stay on the Hub.
- **`normalise.py` is single-threaded** and takes ~15 min for 15 GB. Fine now; it will be
  the bottleneck when novels and FineWeb slices are added to it.
## Agent skills installed (2026-11-25)

Global, via `npx skills add nvidia/skills --global` — source `NVIDIA/skills`, pinned at
commit `f889e852`. Canonical copy in `~/.agents/skills/`, symlinked into each agent dir,
tracked in `~/.agents/.skill-lock.json`. Not vendored into this repo, by intent: they are
maintained upstream and mirrored daily.

| Skill | Verdict for prosium |
| --- | --- |
| `dgx-spark-skills` | **Uses us.** Already corrected the hardware record, see `findings.md` §1. |
| `nemotron-customize` | Read for the Curator curation step (language ID + score, word-count, domain gates). Not adopted yet — see below. |
| `nemo-automodel-model-onboarding` | Reference only: a five-phase checklist for custom architectures, worth comparing against the sweep before writing model code. |
| `nemo-mbridge-perf-sequence-packing` | Reference only: packing for variable-length documents. |
| `nemo-automodel-distributed-training` | **Installed for other projects, not this one.** Our guidance says avoid it on 1 GPU. |

Deliberately not installed: the ~60 `nemo-mbridge-perf-moe-*` skills (we are dense, single
GPU), `data-designer` (synthetic tabular/dataset generation, not prose corpora), `rag-*`,
`nemo-retriever*`, `fastgen-*` (diffusion/image/video).

Two caveats worth keeping in view:

- The collection is written for **multi-GPU clusters** — Slurm, SkyPilot, FSDP2/Megatron,
  Dynamo on Kubernetes. `nemotron-customize` additionally requires a checkout of the
  Nemotron repo with `src/nemotron/steps/` and `uv`; we have neither. Treat these as
  reference for concepts, not runbooks, until we run that stack.
- None of these are a data-curation tool for *prose*. `nemotron-customize` routes a
  minimal `read JSONL -> language/domain/length gates -> write JSONL` step through NeMo
  Curator (Ray + FastText models). For FineWeb-Edu that duplicates the `int_score` column
  already shipped with the data; it earns its place only when filtering corpora that have
  no score column (novels, novel-derived text).

## Pending corpus: Japanese light novels (English translations)

**Not yet available.** The user has roughly **100 GB** of Japanese light novels translated into
English on a separate external drive that is **not currently connected**. Recorded here so
the plan does not have to be re-derived later.

Status: deferred by the user, to be revisited. No files, no paths, nothing ingested.

### If and when it is connected

Treat it as a **late-anneal / SFT corpus, not pretraining**, for two reasons:

1. **Licence.** These are translations of in-copyright works. Gutenberg is public domain;
   this is not. The project's stated endgame is a *private* model with weights never
   distributed, which permits personal training — but the corpus must live in
   `data/private/` permanently (already gitignored) and must never leak into a shipped
   artifact. Any future change of endgame invalidates this corpus.

2. **Translationese.** Machine/fan-translated Japanese carries a systematic signature in
   English: "As expected of…", "It can't be helped", "the moment that…", stacked relative
   clauses, "—said X, while Y". If that dominates, the model learns *translated-Japanese
   in English* — a voice, and not the requested one. This is the same failure the plan
   warns about in §4 (training on another model's output teaches you its voice).

Correspondingly, **measure before ingesting into any training mixture**:

- Run a sample through the same `tools/collect/normalise.py` table as every other corpus.
- Count the tell-tale constructions over ~200 sampled passages to estimate the density.
- Report it before deciding the mixture weight. If heavy, use it at most as a small SFT
  flavour; if light, it is a good late-anneal candidate for register (dialogue-heavy,
  character-driven, high named-entity density — the closest public-ish match to roleplay).

Motivation is *not* volume: the existing 14.88 GB Gutenberg corpus already carries a
100–150M model at a healthy byte budget (see the data-budget section above). The value
would be **register and entity density**, not more tokens.

### Explicitly not the base model

The current byte-level baseline is meant to be a clean Gutenberg reference point. Do not
mix the novels in, even after the drive is connected, without first measuring
translationese and replacing the baseline with a version that records the mixture.

---

## Corpus audit 2026-11-25: what is actually in the corpus

Triggered by a sample that appeared to contain Gutenberg boilerplate
(`"so he began to suck and pay it to the following sum"`). Audited the whole corpus
(38,026 documents, 14.86 B characters).

### RETRACTION: "the following sum" is not boilerplate

It appears in 1,265 documents (3.3%), and I assumed it was Project Gutenberg boilerplate
leaking through the cleaner. **It is ordinary English**: "the following summary", "the
following summer", "the following sums". The phrase in the sample was the *model* producing
garbled-but-plausible English, not residue. There is no boilerplate problem here.

The same applies to two other patterns I initially suspected:

| pattern | docs | verdict |
| --- | --- | --- |
| "the following sum" | 1,265 (3.3%) | ordinary English — not a defect |
| "Produced by" | 172 (0.5%) | ordinary English ("Effects Produced by Acids") — not a defect |
| "transcribed from" | 426 (1.1%) | ordinary English in most cases — not a defect |

### What IS real residue, and how much

| pattern | docs | share |
| --- | --- | --- |
| "Transcriber's Note" | 10,293 (27.1%) | front matter, mostly legitimate book content |
| "Project Gutenberg" (any) | 552 (1.45%) | genuine boilerplate (copyright notices, editor's notes) |
| "Internet Archive" | 175 (0.46%) | genuine transcriber notes |
| "COPYRIGHTED Project Gutenberg" | 20 (0.05%) | genuine boilerplate |

Total character volume of the real patterns: **0.002% of the corpus**. Not worth a retrain.

### A real bug found and fixed: 92 documents are double-encoded

Some Gutenberg documents had their UTF-8 bytes read as Latin-1/Windows-1252 and written
back as UTF-8, so `dégoûtant` reads as `dÃ©goÃ"tant`. **92 documents (0.24%)** are affected.

Fixed in `tools/collect/normalise.py` (`repair_mojibake`), applied span by span rather than
by round-tripping whole documents — 71 of the affected documents mix encodings and cannot
be round-tripped, and a whole-document cp1252 trip turns the Windows-1252 mangling of an
em-dash into a replacement character.

**The repair was nearly shipped broken.** A rule for "a lead byte whose continuation was
lost" looked reasonable but `â` is a legitimate letter — it occurs in ordinary French
("sâges", "châteaux", "Tâvita") — so the rule rewrote **11,404 documents (30% of the
corpus)**, deleting real accented letters. Caught by measuring the number of documents
changed and the number of legitimate non-ASCII characters deleted, before applying it
anywhere. The final rule changes 92 documents and deletes **zero** legitimate characters.

### Decision: do not re-clean and retrain

92 documents out of 38,026 is 0.24% of documents and a far smaller share of characters.
The fix is in the pipeline, so future corpora are clean. Re-cleaning would cost a 5.5 h
retrain for a change that cannot measurably move a bpb. Recorded, not acted on.

### A finding worth keeping: table layout is in the text

The corpus contains **1.09 M** `─` (box-drawing horizontal) and **0.58 M** `│` (vertical)
characters — 1.67 M characters (0.011%) of pure table borders from the Gutenberg HTML
tables, plus 0.33 M `©` copyright signs. Small, but it is layout noise rather than prose,
and it is a plausible source of the model's occasional non-prose output. A future cleaning
pass could strip table markup entirely.
