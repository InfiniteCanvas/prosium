"""Mixed byte-level corpora loader (FineWeb-Edu, Gutenberg, LN-EPUB, code, math)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np

DOC_SEP = b" "
ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOTS = [ROOT / "data/processed", Path("/media/chaana/Data1/prosium/data/processed")]

sys.path.insert(0, str(ROOT / "tools" / "collect"))
from normalise import normalise  # noqa: E402


def data_path(name: str) -> str:
    for root in _DATA_ROOTS:
        cand = root / name
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(f"{name} not found under {[str(r) for r in _DATA_ROOTS]} (check tools/collect/check_mount.sh)")


def _resolve(path, name: str):
    return data_path(name) if (path is None or not Path(path).exists()) else path


def cache_path(file: str) -> Path:
    return Path(data_path(f"v5cache/{file}"))


def _hash_id(doc_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(), "little")


def work_id(doc_id: str) -> str:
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
    """Multi-domain uint8 corpus mixer with deterministic heldout splits and mmap caches."""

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

        sizes: dict[str, int] = {}
        if fineweb_bytes > 0:
            self.bufs["fineweb"], self.eval_bufs["fineweb"], _ = self._load_jsonl_domain(
                "fineweb", fineweb_path, fineweb_bytes, eval_bytes, min_doc_bytes, cache_dir, verbose,
                fallback_name="fineweb_edu.jsonl", keep_mod=4, do_normalise=True,
            )
            sizes["fineweb"] = fineweb_bytes
        if gutenberg_bytes > 0:
            self.bufs["gutenberg"], self.eval_bufs["gutenberg"], self.probe_docs = self._load_jsonl_domain(
                "gutenberg", gutenberg_path, gutenberg_bytes, eval_bytes, min_doc_bytes, cache_dir, verbose,
                fallback_name="gutenberg_norm.jsonl", split_path=split_path, want_probe=True,
            )
            sizes["gutenberg"] = gutenberg_bytes
        for name, path, quota in [("code", code_path, code_bytes), ("math", math_path, math_bytes)]:
            if path and quota > 0:
                self.bufs[name], self.eval_bufs[name], _ = self._load_jsonl_domain(
                    name, path, quota, eval_bytes, min_doc_bytes, cache_dir, verbose
                )
                sizes[name] = quota

        self.synth = None
        if synth_bytes > 0:
            from synth_tasks import SynthMathSource
            self.synth = SynthMathSource(seed=seed, eval_bytes=eval_bytes)
            self.eval_bufs["synth"] = self.synth.eval_buf
            sizes["synth"] = synth_bytes

        available = set(self.bufs) | ({"synth"} if self.synth is not None else set())
        total = float(sum(v for k, v in sizes.items() if k in available))
        base_weights = {k: v / total for k, v in sizes.items() if k in available} if total > 0 else {}

        want_epub = epub_frac > 0.0 or (source_weights is not None and float(source_weights.get("epub", 0.0)) > 0.0)
        if want_epub:
            if not epub_npy or not Path(epub_npy).exists():
                raise FileNotFoundError(f"valid --epub-npy required, got {epub_npy}")
            ebuf = self._load_npy(epub_npy)
            self.bufs["epub"] = ebuf
            if verbose:
                print(f"MixedCorpus epub: train {ebuf.nbytes/1e6:.1f} MB", flush=True)

        if source_weights is not None:
            available_all = set(self.bufs) | ({"synth"} if self.synth is not None else set())
            cleaned: dict[str, float] = {}
            for k, w in source_weights.items():
                fw = float(w)
                if not math.isfinite(fw) or fw < 0.0:
                    raise ValueError(f"source_weights[{k!r}] must be finite >= 0, got {w}")
                if fw > 0.0:
                    if k not in available_all:
                        raise ValueError(f"source_weights references unavailable {k!r}; available={sorted(available_all)}")
                    cleaned[k] = fw
            tot = sum(cleaned.values())
            if tot <= 0.0:
                raise ValueError("source_weights must have positive total weight")
            self.weights = {k: v / tot for k, v in cleaned.items()}
            self._per_seq_mix, self._exact_multi_mix = True, True
        else:
            if epub_frac > 0.0:
                self.weights = ({k: v * (1.0 - epub_frac) for k, v in base_weights.items()} | {"epub": float(epub_frac)}) if (base_weights and epub_frac < 1.0) else {"epub": 1.0}
            else:
                self.weights = base_weights
            self._per_seq_mix, self._exact_multi_mix = ("epub" in self.weights), False

        if epub_eval_npy:
            ep = Path(epub_eval_npy)
            if not ep.exists():
                raise FileNotFoundError(f"--epub-eval-npy not found: {ep}")
            self.eval_bufs["epub"] = self._load_npy(ep)
            if verbose:
                print(f"MixedCorpus epub eval: {self.eval_bufs['epub'].nbytes/1e6:.1f} MB", flush=True)
        if verbose:
            print("MixedCorpus weights: " + " ".join(f"{k}={v:.3f}" for k, v in self.weights.items()), flush=True)

    @staticmethod
    def _load_npy(path: str | Path) -> np.ndarray:
        arr = np.load(path) if os.environ.get("PROSIUM_CACHE_EAGER") == "1" else np.load(path, mmap_mode="r")
        if arr.ndim != 1 or arr.dtype != np.uint8:
            raise ValueError(f"expected 1D uint8 .npy at {path}, got shape={arr.shape}, dtype={arr.dtype}")
        return arr

    def _load_jsonl_domain(
        self, name: str, path, quota: int, eval_bytes: int, min_doc_bytes: int,
        cache_dir, verbose: bool, *, fallback_name: str | None = None,
        split_path=None, keep_mod: int = 1, do_normalise: bool = False, want_probe: bool = False,
    ):
        cname = f"{name}_{quota // 1_000_000}mb"
        cache = self._cache(cache_dir, cname)
        if cache is not None:
            train, ev = cache
            probe: list[bytes] = []
            if want_probe:
                probe = self._probe_from_cache(cache_dir, cname)
                if probe is None:
                    probe = self._probe_from_source(
                        _resolve(path, fallback_name or ""), _resolve(split_path, "splits/gutenberg_split.json")
                    )
                    self._probe_to_cache(cache_dir, cname, probe)
            if verbose:
                extra = f", probe docs {len(probe)}" if want_probe else ""
                print(f"MixedCorpus {name}: cache {train.nbytes/1e9:.2f} GB, eval {ev.nbytes/1e6:.0f} MB{extra}", flush=True)
            return train, ev, probe

        src_path = _resolve(path, fallback_name) if fallback_name else path
        heldout = load_heldout_works(_resolve(split_path, "splits/gutenberg_split.json")) if split_path is not None else None
        docs: list[bytes] = []
        evdocs: list[bytes] = []
        total = ev_total = n_docs = n_eval = 0
        for r in _read_jsonl(src_path):
            rid = str(r.get("id", ""))
            if heldout is not None:
                is_eval = work_id(rid) in heldout
            else:
                h = _hash_id(rid)
                is_eval = (h % 1000 < 2)
                if not is_eval and keep_mod > 1 and (h % keep_mod != 0):
                    continue
            txt = r.get("text") or ""
            b = (normalise(txt) if do_normalise else txt).encode("utf-8")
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
        probe = ([d[:16384] for d in evdocs if len(d) >= 4096][:48]) if want_probe else []
        if verbose:
            pmsg = f" | probe {len(probe)}" if want_probe else ""
            print(f"MixedCorpus {name}: {n_docs} docs, {train.nbytes/1e9:.2f} GB | heldout {n_eval} docs, {ev.nbytes/1e6:.0f} MB{pmsg}", flush=True)
        self._cache_write(cache_dir, cname, train, ev)
        if want_probe:
            self._probe_to_cache(cache_dir, cname, probe)
        return train, ev, probe

    @staticmethod
    def _probe_from_source(path, split_path, n=48, cap=16384):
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

    @staticmethod
    def _cache(cache_dir, name):
        if not cache_dir:
            return None
        d = Path(cache_dir)
        f, e = d / f"{name}.train.npy", d / f"{name}.eval.npy"
        if not (f.exists() and e.exists()):
            return None
        try:
            mode = None if os.environ.get("PROSIUM_CACHE_EAGER") == "1" else "r"
            return np.load(f, mmap_mode=mode), np.load(e, mmap_mode=mode)
        except Exception:
            return None

    @staticmethod
    def _cache_write(cache_dir, name, train, ev):
        if not cache_dir:
            return
        try:
            d = Path(cache_dir)
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{name}.train.npy", train)
            np.save(d / f"{name}.eval.npy", ev)
        except Exception as e:
            print(f"warn: buffer cache not written: {e}", file=sys.stderr)

    def _sample_one(self, src: str, block_size: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
        if src == "synth":
            sbuf = self.synth.sample_bytes(block_size + 65, rng)
            s = rng.randrange(64)
            return sbuf[s:s + block_size], sbuf[s + 1:s + 1 + block_size]
        buf = self.bufs[src]
        n = len(buf) - block_size - 1
        if n <= 0:
            raise ValueError(f"{src} buffer smaller than block_size")
        s = rng.randrange(n)
        return buf[s:s + block_size], buf[s + 1:s + 1 + block_size]

    @staticmethod
    def _pick_source(items: list[tuple[str, float]], rng: random.Random) -> str:
        r, acc = rng.random(), 0.0
        for k, w in items:
            acc += w
            if r <= acc:
                return k
        return items[0][0]

    def get_batch(self, batch_size, block_size, rng: random.Random, device="cuda"):
        import torch
        if not self._per_seq_mix:
            src = self._pick_source(list(self.weights.items()), rng)
            self.last_batch_fracs = {k: (1.0 if k == src else 0.0) for k in self.weights}
            if src == "synth":
                stride = block_size + 65
                buf = self.synth.sample_bytes(batch_size * stride, rng)
                starts = [i * stride + rng.randrange(64) for i in range(batch_size)]
                x = np.stack([buf[s:s + block_size] for s in starts])
                y = np.stack([buf[s + 1:s + 1 + block_size] for s in starts])
            else:
                rows = [self._sample_one(src, block_size, rng) for _ in range(batch_size)]
                x, y = np.stack([xr for xr, _ in rows]), np.stack([yr for _, yr in rows])
            return torch.from_numpy(x.astype(np.int64)).to(device), torch.from_numpy(y.astype(np.int64)).to(device)

        rows: list[tuple[np.ndarray, np.ndarray]] = []
        counts: dict[str, int] = {k: 0 for k in self.weights}
        if self._exact_multi_mix:
            items = list(self.weights.items())
            exacts = [batch_size * w for _, w in items]
            counts_list = [int(e) for e in exacts]
            rem = batch_size - sum(counts_list)
            if rem > 0:
                fracs = [e - f for e, f in zip(exacts, counts_list)]
                fsum, u, acc, picked = sum(fracs), rng.random(), 0.0, 0
                scale = (rem / fsum) if fsum > 0.0 else 0.0
                for i, fr in enumerate(fracs):
                    acc += fr
                    if picked < rem and (u + picked) < acc * scale + 1e-12:
                        counts_list[i] += 1
                        picked += 1
                while picked < rem:
                    counts_list[-1] += 1
                    picked += 1
            for (src, _), cnt in zip(items, counts_list):
                counts[src] = cnt
                for _ in range(cnt):
                    rows.append(self._sample_one(src, block_size, rng))
        else:
            exact = batch_size * self.weights["epub"]
            n_epub = min(batch_size, max(0, int(exact) + (1 if rng.random() < (exact - int(exact)) else 0)))
            counts["epub"] = n_epub
            for _ in range(n_epub):
                rows.append(self._sample_one("epub", block_size, rng))
            other_items = [(k, w) for k, w in self.weights.items() if k != "epub" and w > 0]
            otot = sum(w for _, w in other_items)
            onorm = [(k, w / otot) for k, w in other_items]
            for _ in range(batch_size - n_epub):
                src = self._pick_source(onorm, rng)
                counts[src] = counts.get(src, 0) + 1
                rows.append(self._sample_one(src, block_size, rng))

        rng.shuffle(rows)
        x, y = np.stack([xr for xr, _ in rows]), np.stack([yr for _, yr in rows])
        self.last_batch_fracs = {k: c / batch_size for k, c in counts.items()}
        return torch.from_numpy(x.astype(np.int64)).to(device), torch.from_numpy(y.astype(np.int64)).to(device)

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
            yield torch.from_numpy(np.stack(xs).astype(np.int64)).to(device), torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)

    def stats(self):
        return {k: {"bytes": int(len(v))} for k, v in self.bufs.items()}


def main():
    ap = argparse.ArgumentParser(description="Build and cache v5 MixedCorpus uint8 buffers.")
    ap.add_argument("--fineweb", default=str(ROOT / "data/processed/fineweb_edu.jsonl"))
    ap.add_argument("--gutenberg", default=str(ROOT / "data/processed/gutenberg_norm.jsonl"))
    ap.add_argument("--split", default=str(ROOT / "data/processed/splits/gutenberg_split.json"))
    ap.add_argument("--fineweb-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--gutenberg-bytes", type=int, default=11_500_000_000)
    ap.add_argument("--eval-bytes", type=int, default=64_000_000)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    ap.add_argument("--no-cache", action="store_true", help="build without writing cache")
    args = ap.parse_args()
    c = MixedCorpus(
        args.fineweb, args.gutenberg, args.split,
        fineweb_bytes=args.fineweb_bytes, gutenberg_bytes=args.gutenberg_bytes,
        eval_bytes=args.eval_bytes, cache_dir=None if args.no_cache else args.cache_dir,
    )
    print("stats:", c.stats(), flush=True)
    print("probe docs:", len(c.probe_docs), flush=True)


if __name__ == "__main__":
    main()
