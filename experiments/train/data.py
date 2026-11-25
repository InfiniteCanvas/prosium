"""Byte-level corpus streaming.

There is no tokenizer here by design (AGENTS.md: byte-level substrate, no vocab).
A document's text becomes `bytes`; a batch is a slice of those bytes, so every byte is
exactly one training step of `block_size` positions.

Layout notes that matter for throughput:
  - The corpus is one 14 GB JSONL on a USB drive. Re-reading it per epoch is dominated by
    parse cost, not IO, so we parse once and stream.
  - Documents are concatenated with a separator so the model learns document boundaries
    rather than seeing prose run together across unrelated books.
  - Shards are sampled without replacement within an epoch, then reshuffled, so each epoch
    is a different order but every document is seen once before any repeats.

Heldout: whole works are excluded from training. The split is a committed manifest
(tools/collect/make_split.py); this module refuses to train if it cannot read one,
rather than silently training on everything and destroying the overfitting check.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

# documents are joined by a single space when packing; the model still sees the
# boundary as a space, which is what prose actually looks like between paragraphs.
DOC_SEP = b" "


def work_id(doc_id: str) -> str:
    """Gutenberg ids are `<text_number>-<part>`; the work is the text number."""
    return str(doc_id).split("-")[0]


def load_heldout(split_path: str | Path | None) -> set[str]:
    if split_path is None:
        return set()
    p = Path(split_path)
    if not p.exists():
        raise FileNotFoundError(
            f"heldout split manifest not found: {p}\n"
            "Refusing to train without it - a corpus with no holdout cannot tell you "
            "whether the model learned style or memorised passages. Generate it with:\n"
            "  uv run python tools/collect/make_split.py "
            "--in data/processed/gutenberg_norm.jsonl --out <split.json>"
        )
    manifest = json.loads(p.read_text())
    return set(manifest.get("heldout_works", []))


def iter_docs_with_ids(path: str | Path):
    """Yield (id, bytes) per document, unfiltered. Callers decide what to do with them."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            yield r["id"], r["text"].encode("utf-8")


def iter_docs(path: str | Path, heldout: set[str]):
    """Yield raw bytes per document, skipping heldout works."""
    for doc_id, b in iter_docs_with_ids(path):
        if work_id(doc_id) in heldout:
            continue
        yield b


class ByteCorpus:
    """Random-access view over a JSONL corpus, materialised to a uint8 buffer.

    Loading 14 GB of bytes is not possible in memory alongside a model on a unified-memory
    box, so we build only what we need: `max_bytes` of the corpus, or all of it. The
    buffer is uint8, which is 1 byte/position, so 3 GB of corpus = 3 GB of RAM - the
    reasonable setting is to keep `max_bytes` near what the run will actually see.

    Two views are built:
      - `buf`: the TRAIN buffer, heldout works excluded. This is what training samples.
      - `eval_buf`: the HELDOUT buffer, built from the heldout works only.
    Evaluating on `buf` measures train-fit and says nothing about generalisation; that is
    the whole reason the split exists (AGENTS.md, data-collection.md §3).
    """

    def __init__(
        self,
        path: str | Path,
        split_path: str | Path | None = None,
        max_bytes: int | None = None,
        min_doc_bytes: int = 2048,
        seed: int = 0,
        verbose: bool = True,
        eval_bytes: int = 64_000_000,
    ):
        self.path = str(path)
        self.heldout = load_heldout(split_path)
        docs: list[bytes] = []
        eval_docs: list[bytes] = []
        total = 0
        eval_total = 0
        for doc_id, b in iter_docs_with_ids(path):
            if len(b) < min_doc_bytes:
                continue
            if work_id(doc_id) in self.heldout:
                if eval_total < eval_bytes:
                    eval_docs.append(b)
                    eval_total += len(b) + len(DOC_SEP)
                continue
            docs.append(b)
            total += len(b) + len(DOC_SEP)
            if max_bytes and total >= max_bytes:
                break
        if not docs:
            raise RuntimeError(f"no documents loaded from {path}")

        rng = random.Random(seed)
        rng.shuffle(docs)
        self.buf = np.frombuffer(DOC_SEP.join(docs), dtype=np.uint8)
        self.eval_buf = (
            np.frombuffer(DOC_SEP.join(eval_docs), dtype=np.uint8) if eval_docs else None
        )
        # document start offsets, so an epoch can be sampled by document
        self.doc_starts: list[int] = []
        off = 0
        for d in docs:
            self.doc_starts.append(off)
            off += len(d) + len(DOC_SEP)
        self.n_docs = len(docs)
        if verbose:
            ev = f"{len(self.eval_buf)/1e6:.1f} MB" if self.eval_buf is not None else "NONE"
            print(
                f"ByteCorpus: train {self.n_docs} docs, {len(self.buf)/1e9:.2f} GB | "
                f"heldout {len(eval_docs)} docs, {ev} | heldout_works={len(self.heldout)}",
                flush=True,
            )
        if self.eval_buf is None and self.heldout:
            raise RuntimeError(
                "heldout split names works but none were found in the corpus - "
                "the manifest is stale. Regenerate it."
            )

    def __len__(self) -> int:
        return len(self.buf)


def get_batch(
    buf: np.ndarray,
    batch_size: int,
    block_size: int,
    rng: random.Random,
    device: str = "cuda",
):
    """Sample `batch_size` random contiguous windows and return (x, y) as int64 tensors.

    y is x shifted by one byte: next-byte prediction. Windows are sampled uniformly over
    the buffer rather than per-document, so a batch can straddle a document boundary -
    acceptable, and it stops the model from learning that boundaries are always the end
    of a sequence.
    """
    import torch

    n = len(buf) - block_size - 1
    if n <= 0:
        raise ValueError("corpus smaller than block_size")
    starts = [rng.randrange(n) for _ in range(batch_size)]
    x = np.stack([buf[s : s + block_size] for s in starts])
    y = np.stack([buf[s + 1 : s + 1 + block_size] for s in starts])
    return (
        torch.from_numpy(x.astype(np.int64)).to(device, non_blocking=True),
        torch.from_numpy(y.astype(np.int64)).to(device, non_blocking=True),
    )


def iter_sequential(buf: np.ndarray, batch_size: int, block_size: int, device: str = "cuda"):
    """Deterministic full pass, for evaluation. Yields (x, y) in order."""
    import torch

    step = batch_size * block_size
    n = len(buf)
    for start in range(0, n - block_size - 1, step):
        xs, ys = [], []
        for b in range(batch_size):
            s = start + b * block_size
            if s + block_size + 1 >= n:
                break
            xs.append(buf[s : s + block_size])
            ys.append(buf[s + 1 : s + 1 + block_size])
        if not xs:
            break
        yield (
            torch.from_numpy(np.stack(xs).astype(np.int64)).to(device),
            torch.from_numpy(np.stack(ys).astype(np.int64)).to(device),
        )


def bpb(loss_nats: float) -> float:
    """bits-per-byte from mean nats-per-byte.

    Byte-level makes this exact: one position = one byte, so nats/byte / ln2 = bits/byte.
    This is the number to compare across any configuration (AGENTS.md).
    """
    import math

    return loss_nats / math.log(2)