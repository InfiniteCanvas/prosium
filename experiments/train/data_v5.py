"""Mixed FineWeb-Edu + Gutenberg corpus for v5 from scratch.

Why a new loader: `data.ByteCorpus` is built around one JSONL with Gutenberg work-id
holdout. v5 trains on **two** corpora (user decision 2026-11-27), in a 50/50 byte mix, and
FineWeb needs two things the old loader does not do:

  * typography normalisation at load time. The FineWeb pull is not normalised (AGENTS.md
    requires `tools/collect/normalise.py` for a new corpus, and the Gutenberg eval is
    normalised); applying the shared table here means the byte distribution matches;
  * a deterministic hash split. FineWeb ids are uuids, so the Gutenberg `work_id` holdout
    is meaningless for them. 0.2% of documents (by blake2b of the id) form the in-domain
    heldout buffer.

The Gutenberg side keeps the committed split: heldout *works* are excluded from training
and form the cross-domain eval buffer plus the prose used by the recall/entity probes.

Buffers are materialised as uint8 numpy arrays (1 byte per training position) because the
model is byte-level; 11.5 GB per corpus is the default quota (enough for ~4 days at the
measured small-model rate). They can be cached under `--cache-dir` so a restart does not
re-parse 61 GB of JSONL.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

import os

import numpy as np

DOC_SEP = b" "

ROOT = Path(__file__).resolve().parents[2]

# The corpora live on an external drive behind `data/processed`. If that symlink is broken (drive
# mounted elsewhere, or unmounted) every caller fails with a bare FileNotFoundError that names a
# relative path and explains nothing. This is the fallback list: if `data/processed/<name>` does
# not exist, the first existing `<dir>/<name>` here is used instead. `tools/collect/check_mount.sh`
# is still the guard for anything that WRITES under data/; this only rescues reads.
_DATA_ROOTS = [
    ROOT / "data/processed",
    Path("/media/chaana/Data1/prosium/data/processed"),
]


def data_path(name: str) -> str:
    """Resolve a corpus file under `data/processed`, falling back to a mounted copy."""
    for root in _DATA_ROOTS:
        cand = root / name
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(
        f"{name} not found under any of {[str(r) for r in _DATA_ROOTS]}; "
        f"is the external drive mounted at data/processed? (see tools/collect/check_mount.sh)")


def _resolve(path, name: str):
    """If the caller's path does not exist, try `data_path(name)`; else keep the path."""
    if path is None or not Path(path).exists():
        return data_path(name)
    return path


def cache_path(file: str) -> Path:
    """Resolve a cached buffer under `data/processed/v5cache` (same fallback as data_path)."""
    return Path(data_path(f"v5cache/{file}"))

# the shared typography table lives with the collectors
_TOOLS = Path(__file__).resolve().parents[2] / "tools" / "collect"
sys.path.insert(0, str(_TOOLS))
from normalise import normalise  # noqa: E402


def _hash_id(doc_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(), "little")


def work_id(doc_id: str) -> str:
    """Gutenberg ids are `<text_number>-<part>`; the work is the text number."""
    return str(doc_id).split("-")[0]


def load_heldout_works(split_path: str | Path | None) -> set[str]:
    if split_path is None:
        return set()
    p = Path(split_path)
    if not p.exists():
        raise FileNotFoundError(f"heldout split manifest not found: {p}")
    return set(json.loads(p.read_text()).get("heldout_works", []))


def _read_jsonl(path: str | Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except Exception:
                continue


class MixedCorpus:
    """FineWeb-Edu + Gutenberg, 50/50 by sampled batches.

    Attributes:
        bufs:      {"fineweb": uint8 array, "gutenberg": uint8 array} training buffers
        weights:   sampling probability per source (0.5/0.5)
        eval_bufs: {"fineweb": heldout uint8, "gutenberg": heldout uint8}
        probe_docs: list[bytes] of heldout Gutenberg excerpts (>=4 KB) for the probes
    """

    def __init__(
        self,
        fineweb_path: str | Path,
        gutenberg_path: str | Path,
        split_path: str | Path | None,
        fineweb_bytes: int = 11_500_000_000,
        gutenberg_bytes: int = 11_500_000_000,
        code_path: str | Path | None = None,
        math_path: str | Path | None = None,
        code_bytes: int = 0,
        math_bytes: int = 0,
        synth_bytes: int = 0,
        epub_npy: str | Path | None = None,
        epub_eval_npy: str | Path | None = None,
        epub_frac: float = 0.0,
        source_weights: dict[str, float] | None = None,
        eval_bytes: int = 64_000_000,
        min_doc_bytes: int = 2048,
        seed: int = 0,
        cache_dir: str | Path | None = None,
        verbose: bool = True,
    ):
        self.bufs: dict[str, np.ndarray] = {}
        self.eval_bufs: dict[str, np.ndarray] = {}
        self.probe_docs: list[bytes] = []
        self.seed = seed
        self.last_batch_fracs: dict[str, float] = {}
        if not (0.0 <= epub_frac <= 1.0):
            raise ValueError(f"epub_frac must be in [0, 1], got {epub_frac}")

        # a zero quota means the source is absent, not empty: building it anyway costs a
        # pass over the whole JSONL. A curriculum stage that trains on synthetic maths alone
        # must not spend forty minutes caching prose it will never sample.
        if fineweb_bytes > 0:
            self.bufs["fineweb"], self.eval_bufs["fineweb"] = self._fineweb(
                fineweb_path, fineweb_bytes, eval_bytes, min_doc_bytes, cache_dir, verbose)
        if gutenberg_bytes > 0:
            (self.bufs["gutenberg"], self.eval_bufs["gutenberg"],
             self.probe_docs) = self._gutenberg(
                gutenberg_path, split_path, gutenberg_bytes, eval_bytes, min_doc_bytes,
                cache_dir, verbose)

        # v3: code and mathematics. Weights come from the requested byte counts, so the
        # mixture is set by the quota rather than a constant, and a run that asks for none
        # of them behaves exactly as before.
        sizes = {}
        if fineweb_bytes > 0:
            sizes["fineweb"] = fineweb_bytes
        if gutenberg_bytes > 0:
            sizes["gutenberg"] = gutenberg_bytes
        extras = []
        if code_path and code_bytes > 0:
            sizes["code"] = code_bytes
            extras.append(("code", code_path, code_bytes))
        if math_path and math_bytes > 0:
            sizes["math"] = math_bytes
            extras.append(("math", math_path, math_bytes))
        for name, path, quota in extras:
            self.bufs[name], self.eval_bufs[name] = self._jsonl_source(
                name, path, quota, eval_bytes, min_doc_bytes, cache_dir, verbose)

        # v3 curriculum: synthetic mathematics, generated on the fly. There is no stored
        # corpus and no buffer to sample: every batch is fresh documents from the generator,
        # so a stage-1 run cannot memorise a fixed set or exhaust it. Only the evaluation
        # buffer is materialised, from a fixed seed, so held-out numbers stay comparable.
        self.synth = None
        if synth_bytes > 0:
            from synth_math import SynthMathSource
            self.synth = SynthMathSource(seed=seed, eval_bytes=eval_bytes)
            self.eval_bufs["synth"] = self.synth.eval_buf
            sizes["synth"] = synth_bytes
        available = set(self.bufs)
        if self.synth is not None:
            available.add("synth")
        total = float(sum(v for k, v in sizes.items() if k in available))
        base_weights = {k: v / total for k, v in sizes.items() if k in available} if total > 0 else {}

        want_epub = epub_frac > 0.0 or (
            source_weights is not None and float(source_weights.get("epub", 0.0)) > 0.0
        )
        if want_epub:
            if not epub_npy or not Path(epub_npy).exists():
                raise FileNotFoundError(
                    f"epub sampling requested (epub_frac={epub_frac}, source_weights={source_weights}) "
                    f"requires valid --epub-npy, got {epub_npy}"
                )
            ebuf = self._load_npy(epub_npy)
            self.bufs["epub"] = ebuf
            if verbose:
                print(f"MixedCorpus epub: train {ebuf.nbytes/1e6:.1f} MB", flush=True)

        if source_weights is not None:
            import math
            available_all = set(self.bufs)
            if self.synth is not None:
                available_all.add("synth")
            cleaned: dict[str, float] = {}
            for k, w in source_weights.items():
                fw = float(w)
                if not math.isfinite(fw) or fw < 0.0:
                    raise ValueError(f"source_weights[{k!r}] must be finite and >= 0, got {w}")
                if fw > 0.0:
                    if k not in available_all:
                        raise ValueError(
                            f"source_weights references unavailable source {k!r}; "
                            f"available={sorted(available_all)}"
                        )
                    cleaned[k] = fw
            tot = sum(cleaned.values())
            if tot <= 0.0:
                raise ValueError("source_weights must have positive total weight")
            self.weights = {k: v / tot for k, v in cleaned.items()}
            self._per_seq_mix = True
            self._exact_multi_mix = True
        else:
            if epub_frac > 0.0:
                if base_weights and epub_frac < 1.0:
                    self.weights = {k: v * (1.0 - epub_frac) for k, v in base_weights.items()}
                    self.weights["epub"] = float(epub_frac)
                else:
                    self.weights = {"epub": 1.0}
            else:
                self.weights = base_weights
            self._per_seq_mix = ("epub" in self.weights)
            self._exact_multi_mix = False

        if epub_eval_npy:
            ep = Path(epub_eval_npy)
            if not ep.exists():
                raise FileNotFoundError(f"--epub-eval-npy not found: {ep}")
            eeval = self._load_npy(ep)
            self.eval_bufs["epub"] = eeval
            if verbose:
                print(f"MixedCorpus epub eval: {eeval.nbytes/1e6:.1f} MB", flush=True)

        if verbose:
            print("MixedCorpus weights: " + " ".join(
                f"{k}={v:.3f}" for k, v in self.weights.items()), flush=True)

    @staticmethod
    def _load_npy(path: str | Path) -> np.ndarray:
        arr = np.load(path) if os.environ.get("PROSIUM_CACHE_EAGER") == "1" else np.load(path, mmap_mode="r")
        if arr.ndim != 1 or arr.dtype != np.uint8:
            raise ValueError(f"expected 1D uint8 .npy at {path}, got shape={arr.shape}, dtype={arr.dtype}")
        return arr

    # ------------------------------------------------------------------ sources
    def _fineweb(self, path, quota, eval_bytes, min_doc_bytes, cache_dir, verbose):
        cache = self._cache(cache_dir, f"fineweb_{quota // 1_000_000}mb")
        if cache is not None:
            train, ev = cache
            if verbose:
                print(f"MixedCorpus fineweb: cache {train.nbytes/1e9:.2f} GB, "
                      f"eval {ev.nbytes/1e6:.0f} MB", flush=True)
            return train, ev
        path = _resolve(path, "fineweb_edu.jsonl")
        docs: list[bytes] = []
        evdocs: list[bytes] = []
        total = ev_total = 0
        n_docs = n_eval = 0
        # 25% of docs -> ~11.5 GB of the 45.97 GB text at the default quota
        keep_mod = 4
        # Hash first, normalise only the kept documents: normalise() is ~20 MB/s (it
        # regex-scans every doc for mojibake), JSON parsing is ~1 GB/s. Doing it on all
        # 46 GB took ~40 min; on the 25% kept sample it is ~10 min.
        for r in _read_jsonl(path):
            h = _hash_id(r["id"])
            is_eval = h % 1000 < 2                  # 0.2% heldout
            if not is_eval and h % keep_mod != 0:   # 25% training sample
                continue
            b = normalise(r.get("text") or "").encode("utf-8")
            if len(b) < min_doc_bytes:
                continue
            if is_eval:
                if ev_total < eval_bytes:
                    evdocs.append(b)
                    ev_total += len(b) + len(DOC_SEP)
                    n_eval += 1
                continue
            docs.append(b)
            total += len(b) + len(DOC_SEP)
            n_docs += 1
            if total >= quota:
                break
        train = np.frombuffer(DOC_SEP.join(docs), dtype=np.uint8)
        ev = np.frombuffer(DOC_SEP.join(evdocs), dtype=np.uint8)
        if verbose:
            print(f"MixedCorpus fineweb: {n_docs} docs, {train.nbytes/1e9:.2f} GB | "
                  f"heldout {n_eval} docs, {ev.nbytes/1e6:.0f} MB", flush=True)
        self._cache_write(cache_dir, f"fineweb_{quota // 1_000_000}mb", train, ev)
        return train, ev

    def _gutenberg(self, path, split_path, quota, eval_bytes, min_doc_bytes,
                   cache_dir, verbose):
        name = f"gutenberg_{quota // 1_000_000}mb"
        cache = self._cache(cache_dir, name)
        if cache is not None:
            train, ev = cache
            probe = self._probe_from_cache(cache_dir, name)
            if probe is None:
                path = _resolve(path, "gutenberg_norm.jsonl")
                split_path = _resolve(split_path, "splits/gutenberg_split.json")
                probe = self._probe_from_source(path, split_path)
                self._probe_to_cache(cache_dir, name, probe)
            if verbose:
                print(f"MixedCorpus gutenberg: cache {train.nbytes/1e9:.2f} GB, "
                      f"eval {ev.nbytes/1e6:.0f} MB, probe docs {len(probe)}", flush=True)
            return train, ev, probe
        path = _resolve(path, "gutenberg_norm.jsonl")
        split_path = _resolve(split_path, "splits/gutenberg_split.json")
        heldout = load_heldout_works(split_path)
        docs: list[bytes] = []
        evdocs: list[bytes] = []
        total = ev_total = 0
        n_docs = n_eval = 0
        for r in _read_jsonl(path):
            b = (r.get("text") or "").encode("utf-8")
            if len(b) < min_doc_bytes:
                continue
            if work_id(r["id"]) in heldout:
                if ev_total < eval_bytes:
                    evdocs.append(b)
                    ev_total += len(b) + len(DOC_SEP)
                    n_eval += 1
                continue
            docs.append(b)
            total += len(b) + len(DOC_SEP)
            n_docs += 1
            if total >= quota:
                break
        train = np.frombuffer(DOC_SEP.join(docs), dtype=np.uint8)
        ev = np.frombuffer(DOC_SEP.join(evdocs), dtype=np.uint8)
        probe = [d[:16384] for d in evdocs if len(d) >= 4096][:48]
        if verbose:
            print(f"MixedCorpus gutenberg: {n_docs} docs, {train.nbytes/1e9:.2f} GB | "
                  f"heldout {n_eval} docs, {ev.nbytes/1e6:.0f} MB | probe {len(probe)}",
                  flush=True)
        name = f"gutenberg_{quota // 1_000_000}mb"
        self._cache_write(cache_dir, name, train, ev)
        self._probe_to_cache(cache_dir, name, probe)
        return train, ev, probe

    def _jsonl_source(self, name, path, quota, eval_bytes, min_doc_bytes, cache_dir,
                      verbose):
        """A {id, text} JSONL corpus, cached like the two prose sources.

        0.2% of documents are held out by a hash of the id, so the split is stable across
        runs and across cache rebuilds.
        """
        cache = self._cache(cache_dir, f"{name}_{quota // 1_000_000}mb")
        if cache is not None:
            train, ev = cache
            if verbose:
                print(f"MixedCorpus {name}: cache {train.nbytes/1e9:.2f} GB, "
                      f"eval {ev.nbytes/1e6:.0f} MB", flush=True)
            return train, ev
        docs: list[bytes] = []
        evdocs: list[bytes] = []
        total = ev_total = 0
        n_docs = n_eval = 0
        for r in _read_jsonl(path):
            b = (r.get("text") or "").encode("utf-8")
            if len(b) < min_doc_bytes:
                continue
            h = _hash_id(str(r.get("id", "")))
            if h % 1000 < 2:
                if ev_total < eval_bytes:
                    evdocs.append(b)
                    ev_total += len(b) + len(DOC_SEP)
                    n_eval += 1
                continue
            docs.append(b)
            total += len(b) + len(DOC_SEP)
            n_docs += 1
            if total >= quota:
                break
        train = np.frombuffer(DOC_SEP.join(docs), dtype=np.uint8)
        ev = np.frombuffer(DOC_SEP.join(evdocs), dtype=np.uint8)
        if verbose:
            print(f"MixedCorpus {name}: {n_docs} docs, {train.nbytes/1e9:.2f} GB | "
                  f"heldout {n_eval} docs, {ev.nbytes/1e6:.0f} MB", flush=True)
        self._cache_write(cache_dir, f"{name}_{quota // 1_000_000}mb", train, ev)
        return train, ev

    @staticmethod
    def _probe_from_source(path, split_path, n=48, cap=16384):
        """Heldout Gutenberg excerpts for the probes, read directly from the corpus.

        The eval buffer cannot be split back into documents when it was loaded from the
        cache (DOC_SEP is a single space), so the probe excerpts are cached separately;
        this is the fallback that rebuilds them if the cache predates that file.
        """
        heldout = load_heldout_works(split_path)
        out = []
        if not heldout:
            return out
        for r in _read_jsonl(path):
            if work_id(r["id"]) in heldout:
                b = (r.get("text") or "").encode("utf-8")
                if len(b) >= 4096:
                    out.append(b[:cap])
                    if len(out) >= n:
                        break
        return out

    @staticmethod
    def _probe_cache_path(cache_dir, name):
        return Path(cache_dir) / f"{name}.probe.pkl" if cache_dir else None

    @classmethod
    def _probe_from_cache(cls, cache_dir, name):
        p = cls._probe_cache_path(cache_dir, name)
        if p is not None and p.exists():
            try:
                with open(p, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return None
        return None

    @classmethod
    def _probe_to_cache(cls, cache_dir, name, probe):
        p = cls._probe_cache_path(cache_dir, name)
        if p is not None and probe:
            try:
                with open(p, "wb") as f:
                    pickle.dump(probe, f)
            except Exception:
                pass

    # ------------------------------------------------------------------ cache
    @staticmethod
    def _cache(cache_dir, name):
        if not cache_dir:
            return None
        d = Path(cache_dir)
        f, e = d / f"{name}.train.npy", d / f"{name}.eval.npy"
        if not (f.exists() and e.exists()):
            return None
        try:
            # mmap, not a copy. The corpora are 10.4 + 13.75 GB and np.load used to put
            # all of it in anonymous memory: a single training job held 26 GB, and a
            # second memory-resident job - even a 39M-param search arm - pushed the box
            # into swap and starved the trainer (2026-11-30: a 3.5-day run reached step
            # 100 with bpb 7.68 against an arm's 3.52 before it was killed). As a memmap
            # the pages live in the reclaimable page cache instead, so they are shared
            # between readers and given back under pressure. get_batch() slices and
            # np.stack copies, so nothing downstream changes.
            if os.environ.get("PROSIUM_CACHE_EAGER") == "1":
                return np.load(f), np.load(e)
            return np.load(f, mmap_mode="r"), np.load(e, mmap_mode="r")
        except Exception:
            return None

    @staticmethod
    def _cache_write(cache_dir, name, train, ev):
        if not cache_dir:
            return
        d = Path(cache_dir)
        try:
            # mkdir is INSIDE the try: with the data drive missing, `data/processed` is a symlink
            # to a nonexistent target, and mkdir(parents=True) fails with FileExistsError on the
            # broken link. The cache is optional - never let it kill the run, and never let it
            # create `data/processed` as a real directory on the SSD.
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{name}.train.npy", train)
            np.save(d / f"{name}.eval.npy", ev)
        except Exception as e:                       # cache is optional, never fatal
            print(f"warn: buffer cache not written: {e}", file=sys.stderr)

    # ------------------------------------------------------------------ batches
    def get_batch(self, batch_size, block_size, rng: random.Random, device="cuda"):
        """One batch; legacy batch-level mix, or exact per-sequence mix when epub/source_weights is active."""
        import torch
        if not self._per_seq_mix:
            r = rng.random()
            acc = 0.0
            src = next(iter(self.weights))
            for k, w in self.weights.items():
                acc += w
                if r <= acc:
                    src = k
                    break
            self.last_batch_fracs = {k: (1.0 if k == src else 0.0) for k in self.weights}
            if src == "synth":
                # fresh documents for this batch; slice windows out of them
                # Independent windows - see the note in curriculum.py. The old form gave every
                # example the same ~2.3 KB of text at four offsets.
                stride = block_size + 1 + 64
                buf = self.synth.sample_bytes(batch_size * stride, rng)
                starts = [i * stride + rng.randrange(64) for i in range(batch_size)]
                x = np.stack([buf[s:s + block_size] for s in starts])
                y = np.stack([buf[s + 1:s + 1 + block_size] for s in starts])
                return (torch.from_numpy(x.astype(np.int64)).to(device),
                        torch.from_numpy(y.astype(np.int64)).to(device))
            buf = self.bufs[src]
            n = len(buf) - block_size - 1
            if n <= 0:
                raise ValueError(f"{src} buffer smaller than block_size")
            starts = [rng.randrange(n) for _ in range(batch_size)]
            x = np.stack([buf[s:s + block_size] for s in starts])
            y = np.stack([buf[s + 1:s + 1 + block_size] for s in starts])
            return (torch.from_numpy(x.astype(np.int64)).to(device),
                    torch.from_numpy(y.astype(np.int64)).to(device))

        if self._exact_multi_mix:
            items = list(self.weights.items())
            exacts = [batch_size * w for _, w in items]
            floors = [int(e) for e in exacts]
            rem = batch_size - sum(floors)
            fracs = [e - f for e, f in zip(exacts, floors)]
            counts_list = list(floors)
            if rem > 0:
                fsum = sum(fracs)
                u = rng.random()
                acc = 0.0
                picked = 0
                scale = (rem / fsum) if fsum > 0.0 else 0.0
                for i, fr in enumerate(fracs):
                    acc += fr
                    if picked < rem and (u + picked) < acc * scale + 1e-12:
                        counts_list[i] += 1
                        picked += 1
                while picked < rem:
                    counts_list[-1] += 1
                    picked += 1
            rows: list[tuple[np.ndarray, np.ndarray]] = []
            counts: dict[str, int] = {}
            for (src, _), cnt in zip(items, counts_list):
                counts[src] = cnt
                if cnt <= 0:
                    continue
                if src == "synth":
                    for _ in range(cnt):
                        stride = block_size + 1 + 64
                        sbuf = self.synth.sample_bytes(stride, rng)
                        s = rng.randrange(64)
                        rows.append((sbuf[s:s + block_size], sbuf[s + 1:s + 1 + block_size]))
                else:
                    buf = self.bufs[src]
                    n = len(buf) - block_size - 1
                    if n <= 0:
                        raise ValueError(f"{src} buffer smaller than block_size")
                    for _ in range(cnt):
                        s = rng.randrange(n)
                        rows.append((buf[s:s + block_size], buf[s + 1:s + 1 + block_size]))
            rng.shuffle(rows)
            x = np.stack([xr for xr, _ in rows])
            y = np.stack([yr for _, yr in rows])
            self.last_batch_fracs = {k: counts.get(k, 0) / batch_size for k in self.weights}
            return (torch.from_numpy(x.astype(np.int64)).to(device),
                    torch.from_numpy(y.astype(np.int64)).to(device))

        w_epub = self.weights["epub"]
        exact = batch_size * w_epub
        n_epub = int(exact) + (1 if rng.random() < (exact - int(exact)) else 0)
        n_epub = min(batch_size, max(0, n_epub))
        n_other = batch_size - n_epub

        rows: list[tuple[np.ndarray, np.ndarray]] = []
        counts: dict[str, int] = {k: 0 for k in self.weights}
        if n_epub > 0:
            ebuf = self.bufs["epub"]
            en = len(ebuf) - block_size - 1
            if en <= 0:
                raise ValueError("epub buffer smaller than block_size")
            for _ in range(n_epub):
                s = rng.randrange(en)
                rows.append((ebuf[s:s + block_size], ebuf[s + 1:s + 1 + block_size]))
            counts["epub"] = n_epub

        if n_other > 0:
            other_items = [(k, w) for k, w in self.weights.items() if k != "epub" and w > 0]
            other_tot = sum(w for _, w in other_items)
            other_norm = [(k, w / other_tot) for k, w in other_items]
            for _ in range(n_other):
                r = rng.random()
                acc = 0.0
                src = other_norm[0][0]
                for k, w in other_norm:
                    acc += w
                    if r <= acc:
                        src = k
                        break
                counts[src] = counts.get(src, 0) + 1
                if src == "synth":
                    stride = block_size + 1 + 64
                    sbuf = self.synth.sample_bytes(stride, rng)
                    s = rng.randrange(64)
                    rows.append((sbuf[s:s + block_size], sbuf[s + 1:s + 1 + block_size]))
                else:
                    buf = self.bufs[src]
                    n = len(buf) - block_size - 1
                    if n <= 0:
                        raise ValueError(f"{src} buffer smaller than block_size")
                    s = rng.randrange(n)
                    rows.append((buf[s:s + block_size], buf[s + 1:s + 1 + block_size]))

        rng.shuffle(rows)
        x = np.stack([xr for xr, _ in rows])
        y = np.stack([yr for _, yr in rows])
        self.last_batch_fracs = {k: c / batch_size for k, c in counts.items()}
        return (torch.from_numpy(x.astype(np.int64)).to(device),
                torch.from_numpy(y.astype(np.int64)).to(device))

    def iter_sequential(self, source: str, batch_size, block_size, device="cuda"):
        import torch
        buf = self.eval_bufs[source]
        step = batch_size * block_size
        for start in range(0, len(buf) - block_size - 1, step):
            xs, ys = [], []
            for b in range(batch_size):
                s = start + b * block_size
                if s + block_size + 1 >= len(buf):
                    break
                xs.append(buf[s:s + block_size])
                ys.append(buf[s + 1:s + 1 + block_size])
            if not xs:
                break
            yield (torch.from_numpy(np.stack(xs).astype(np.int64)).to(device),
                   torch.from_numpy(np.stack(ys).astype(np.int64)).to(device))

    def stats(self):
        return {k: {"bytes": int(len(v))} for k, v in self.bufs.items()}