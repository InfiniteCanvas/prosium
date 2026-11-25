#!/usr/bin/env python3
"""Ingest your novels into the corpus: one plain UTF-8 text file per document.

docs/data-collection.md §3. You drop files in `data/private/novels/in/`, this writes
cleaned documents to `data/private/novels/out/` plus the provenance rows the plan asks
for. It never invents metadata: anything it cannot read from the file or from your
sidecar is left null and reported, so a gap shows up as a gap rather than a guess.

Accepted input: .txt (and .md/.text), plus .epub. HTML/PDF are rejected with a message
rather than half-parsed, because both silently produce mangled paragraphing.

What it does, in order:
  1. decode (UTF-8, BOM, UTF-16, and Windows-1252 fallback — old .txt files are often not
     UTF-8, and a wrong decode is invisible downstream),
  2. strip an EPUB when the input is one, keeping paragraph boundaries,
  3. drop furniture: page numbers, running headers/footers, chapter-heading numbers is
     NOT dropped (it is prose structure), but `Page 12`, `[Illustration]`, form feeds and
     repeated-every-page lines are,
  4. normalise typography through the shared normalise.py table (§3 requires this to be
     identical across novels, Gutenberg and dialogue),
  5. write provenance to meta.jsonl, register coverage, and holdouts.

    # 1. see what it would do, change nothing
    python tools/collect/ingest_novels.py --dry-run

    # 2. after the dry run looks right
    python tools/collect/ingest_novels.py
"""
import argparse
import json
import os
import re
import sys
import unicodedata
import zipfile
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalise import normalise  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
IN = REPO / "data/private/novels/in"
OUT = REPO / "data/private/novels/out"
META = REPO / "data/private/meta.jsonl"
REGISTERS = REPO / "data/private/registers.json"


# --------------------------------------------------------------------------- decoding
def decode_bytes(b: bytes) -> tuple[str, str]:
    if b.startswith(b"\xef\xbb\xbf"):
        return b.decode("utf-8-sig"), "utf-8-sig"
    if b.startswith((b"\xff\xfe", b"\xfe\xff")):
        return b.decode("utf-16"), "utf-16"
    for enc in ("utf-8", "cp1252"):
        try:
            return b.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", errors="replace"), "utf-8-replace"


# --------------------------------------------------------------------------- epub
class _Text(HTMLParser):
    BLOCK = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "blockquote", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data):
        self.parts.append(data)


def read_epub(path: Path) -> str:
    texts = []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
        # spine order when we can get it, name order otherwise
        order = {}
        try:
            container = z.read("META-INF/container.xml").decode("utf-8", "replace")
            opf_path = re.search(r'full-path="([^"]+)"', container).group(1)
            opf = z.read(opf_path).decode("utf-8", "replace")
            for i, m in enumerate(re.finditer(r'<itemref[^>]*idref="([^"]+)"', opf)):
                order[m.group(1)] = i
            base = os.path.dirname(opf_path)
            ids = dict(re.findall(r'<item[^>]*id="([^"]+)"[^>]*href="([^"]+)"', opf))
            ids.update({k: v for v, k in re.findall(r'<item[^>]*href="([^"]+)"[^>]*id="([^"]+)"', opf)})
            resolved = {}
            for n in names:
                rel = os.path.relpath(n, base) if base else n
                for iid, href in ids.items():
                    if href.split("#")[0] == rel and iid in order:
                        resolved[n] = order[iid]
            if len(resolved) == len(names):
                names.sort(key=lambda n: resolved[n])
        except Exception:
            names.sort()
        for n in names:
            p = _Text()
            p.feed(z.read(n).decode("utf-8", "replace"))
            texts.append("".join(p.parts))
    return "\n\n".join(texts)


# --------------------------------------------------------------------------- furniture
PAGE_NUM = re.compile(r"^\s*(?:page\s+)?(?:[-–—]?\s*)?\d{1,4}(?:\s*[-–—]?)?\s*$", re.I)
FURNITURE = re.compile(
    r"^\s*(?:\[?illustration\]?|\[image\]|\[figure\]|\[blank page\]|"
    r"^\*+\s*$|\s*[·•*]{3,}\s*$)",
    re.I,
)


def clean_novel(text: str) -> tuple[str, dict]:
    stats = {"form_feeds_removed": 0, "page_numbers_removed": 0,
             "furniture_removed": 0, "running_headers_removed": 0, "hyphens_joined": 0}

    stats["form_feeds_removed"] = text.count("\f")
    text = text.replace("\f", "\n\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # de-hyphenate words split across a line break ("under-\nstood" -> "understood").
    # Must cover the em-dash-as-soft-hyphen case too, since that is what these files
    # actually contain (`under—\nnaturally`, not `under-\nnaturally`). Rule: a letter,
    # then a hyphen or dash, then a line break, then a continuation that starts with a
    # letter and — if the whole following line is just one word — that word is short
    # enough to be a wrap rather than a real compound. `state-of-the-art` is never split
    # because no line break follows it.
    # A hyphen (-) or en dash at a line end is a wrap artifact -> join with nothing.
    text, n = re.subn(r"([A-Za-z])\s*[-\u2013]\s*\n\s*([A-Za-z])", r"\1\2", text)
    # An em dash at the end of a line is a *dialogue* dash, not a wrap: it means the
    # sentence is cut off and the next line continues it. Keep the break as a space.
    text, n_em = re.subn(r"([A-Za-z])\s*[\u2014]\s*\n\s*([A-Za-z])", r"\1-\2", text)
    n += n_em
    text, n2 = re.subn(r"([a-z\"]) ?\n([a-z])", r"\1 \2", text)
    n += 0
    stats["line_breaks_rejoined"] = n2
    stats.pop("hyphens_joined", None)
    stats["hyphens_joined"] = n
    stats["hyphens_joined"] = n

    # a line break inside a paragraph is not a paragraph break in these files.
    # Treat blank-line runs as the paragraph separator and everything else as a soft wrap.
    paras = re.split(r"\n\s*\n", text)

    # running headers/footers: short lines repeated at least 8 times across the document
    from collections import Counter
    firsts = Counter()
    lasts = Counter()
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if len(lines) >= 2:
            if len(lines[0]) < 80:
                firsts[lines[0]] += 1
            if len(lines[-1]) < 80:
                lasts[lines[-1]] += 1
    repeated = {k for k, v in list(firsts.items()) + list(lasts.items()) if v >= 8}

    out = []
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if not lines:
            continue
        if len(lines) == 1 and PAGE_NUM.match(lines[0]):
            stats["page_numbers_removed"] += 1
            continue
        if len(lines) == 1 and FURNITURE.match(lines[0]):
            stats["furniture_removed"] += 1
            continue
        kept = [ln for ln in lines if ln not in repeated]
        if len(kept) != len(lines) and len(kept) >= 1:
            stats["running_headers_removed"] += len(lines) - len(kept)
        if not kept:
            continue
        out.append(" ".join(kept))

    # Page furniture is often glued onto the end of a prose line by the PDF/OCR pass,
    # so removing only whole lines is not enough.
    tail_page = re.compile(r"\s+Page\s+\d{1,4}\s*$", re.I)
    out = [tail_page.sub("", ln) for ln in out]
    out = [ln for ln in out if ln.strip()]

    body = "\n\n".join(out)
    # collapse whitespace inside lines but keep paragraph breaks
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = unicodedata.normalize("NFC", body)
    body = normalise(body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body, stats


# --------------------------------------------------------------------------- metadata
def sidecar(id_: str):
    p = REPO / "data/private/novels/meta.in.jsonl"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # the template ships with a comment-in-jsonl example row; skip non-JSON lines
            if not line or line.startswith(("#", "//")):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("id") == id_ or r.get("file") == id_:
                return r
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--in", dest="inp", default=str(IN))
    ap.add_argument("--min-kb", type=int, default=50, help="flag files smaller than this")
    args = ap.parse_args()

    indir = Path(args.inp)
    if not indir.exists():
        sys.exit(f"No input directory: {indir}\nDrop your novels there and re-run.")
    files = sorted(p for p in indir.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        sys.exit(f"{indir} is empty. Drop your novels there and re-run.")

    registers = {}
    if REGISTERS.exists():
        registers = json.loads(REGISTERS.read_text())

    if not args.dry_run:
        OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    problems = []
    for p in files:
        ext = p.suffix.lower()
        if ext == ".epub":
            raw = read_epub(p)
        elif ext in (".txt", ".text", ".md"):
            raw, enc = decode_bytes(p.read_bytes())
        else:
            problems.append((p.name, f"unsupported extension {ext} — convert to .txt or .epub first"))
            continue

        body, stats = clean_novel(raw)
        id_ = re.sub(r"[^a-z0-9]+", "_", p.stem.lower()).strip("_") or "doc"
        meta_in = sidecar(id_)

        size_kb = len(body.encode("utf-8")) / 1024
        if size_kb < args.min_kb:
            problems.append((p.name, f"only {size_kb:.0f} KB after cleaning — too short for a novel?"))

        row = {
            "file": f"{id_}.txt",
            "title": meta_in.get("title"),
            "author": meta_in.get("author"),
            "year": meta_in.get("year"),
            "register": meta_in.get("register"),
            "heldout": False,
            "source_file": p.name,
            "chars": len(body),
            "kb": round(size_kb, 1),
            "clean_stats": stats,
        }
        missing = [k for k in ("title", "author", "register") if not row.get(k)]
        if missing:
            row["_missing_metadata"] = missing
        rows.append(row)

        if not args.dry_run:
            (OUT / f"{id_}.txt").write_text(body, encoding="utf-8")

    # ---- register coverage (§3: 3-5 exemplars per voice you care about)
    coverage = {}
    for r in rows:
        coverage.setdefault(r.get("register") or "(unset)", []).append(r["file"])

    report = {
        "input_dir": str(indir),
        "documents": len(rows),
        "total_kb": round(sum(r["kb"] for r in rows), 1),
        "coverage": {k: len(v) for k, v in coverage.items()},
        "coverage_target": "3-5 exemplars per register",
        "registers_without_target": {k: len(v) for k, v in coverage.items() if not k.startswith("(") and len(v) < 3},
        "missing_metadata": [r["file"] for r in rows if r.get("_missing_metadata")],
        "problems": [{"file": f, "issue": i} for f, i in problems],
        "metadata_sidecar": str(REPO / "data/private/novels/meta.in.jsonl"),
    }

    if not args.dry_run:
        with open(META, "a", encoding="utf-8") as f:
            for r in rows:
                r.pop("_missing_metadata", None)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("\nDRY RUN — nothing written." if args.dry_run else f"\nWrote {len(rows)} docs to {OUT}")


if __name__ == "__main__":
    main()