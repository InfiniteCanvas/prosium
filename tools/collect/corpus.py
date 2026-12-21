#!/usr/bin/env python3
"""Corpus collection, cleaning, splitting, and binary packing CLI."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/collect"))
from normalise import TABLE, normalise  # noqa: E402

UA = "prosium-datacollect/0.1"


def _already_ids(out: Path, id_key: str = "id") -> set[str]:
    seen: set[str] = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(json.loads(line)[id_key])
                except Exception:
                    continue
    return seen


# --------------------------------------------------------------------------- clean-gutenberg
LEADING_DROP = re.compile(
    r"^(?:E-?text prepared by|Produced by|Transcribed from|Transcriber'?s Note|"
    r"Note:|This e-?text was|This eBook is for the use|The Project Gutenberg eBook|"
    r"Project Gutenberg'?s|Release Date|Posting Date|Credits:|Language:|"
    r"Character set encoding|Charset:|Encoding:|Copyright|HTML version|"
    r"See http|Images of the original|Illustrations? (?:by|from)|Cover art|"
    r"Digitized by|Scanned (?:by|at)|from page images|"
    r"\[?Illustration|Text (?:enclosed|in) (?:by|curly)|Curly brackets are|"
    r"Superscripted|This book (?:was|is) produced|Text in |"
    r"[A-Za-z' ]{0,40}(?:is|are) (?:in )?italics)",
    re.I,
)
TRAILING_MARK = re.compile(
    r"^\s*(?:End of (?:the )?Project Gutenberg|End of Project Gutenberg|THE END OF (?:THE )?PROJECT|\*\*\* ?END)",
    re.I | re.M,
)


def clean_gutenberg_text(text: str) -> tuple[str, int, bool]:
    paras = text.split("\n\n")
    dropped_head = 0
    while paras and dropped_head < 8:
        p = paras[0].strip()
        if not p:
            paras.pop(0)
            continue
        if len(p.encode("utf-8")) > 600 or not LEADING_DROP.match(p):
            break
        paras.pop(0)
        dropped_head += 1
    body = "\n\n".join(paras)
    m = TRAILING_MARK.search(body)
    dropped_tail = bool(m)
    if m:
        body = body[: m.start()]
    body = re.sub(r"\n{3,}", "\n\n", body.strip("\n"))
    return body.strip(), dropped_head, dropped_tail


def cmd_clean_gutenberg(args) -> int:
    docs = dropped_any = tail_fixed = empty = chars_before = chars_after = 0
    t0 = time.time()
    with open(args.inp, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            raw = r["text"]
            body, nh, nt = clean_gutenberg_text(raw)
            chars_before += len(raw)
            dropped_any += bool(nh or nt)
            tail_fixed += bool(nt)
            if len(body) < args.min_chars:
                empty += 1
                continue
            chars_after += len(body)
            out.write(json.dumps({"id": r["id"], "text": body}, ensure_ascii=False) + "\n")
            docs += 1
    print(json.dumps({
        "docs_out": docs, "docs_with_boundary_fix": dropped_any,
        "docs_with_tail_fix": tail_fixed, "docs_dropped_too_short": empty,
        "chars_before": chars_before, "chars_after": chars_after,
        "seconds": round(time.time() - t0, 1),
    }), flush=True)
    return 0


# --------------------------------------------------------------------------- fetch-codemath
CODE_REPO = "codeparrot/codeparrot-clean"
MATH_REPO = "open-web-math/open-web-math"


def _hf_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def _math_shard_name(i: int) -> str:
    req = urllib.request.Request(f"https://huggingface.co/api/datasets/{MATH_REPO}/tree/main/data", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        files = sorted(e["path"] for e in json.load(r) if e["path"].endswith(".parquet"))
    if i >= len(files):
        raise SystemExit(f"only {len(files)} math shards")
    return files[i]


def _write_norm_record(f, ident: str, text: str, source: str) -> int:
    b = normalise(text).encode("utf-8")
    if len(b) < 2048:
        return 0
    f.write(json.dumps({"id": ident, "text": b.decode("utf-8", "ignore"), "source": source}) + "\n")
    return len(b)


def cmd_fetch_codemath(args) -> int:
    out = Path(args.out_dir)
    if args.dry_run:
        for repo, shard, what in ((CODE_REPO, "file-000000000001.json.gz", "code"), (MATH_REPO, _math_shard_name(0), "math")):
            req = urllib.request.Request(_hf_url(repo, shard), method="HEAD", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                print(f"{what:5} {repo}/{shard[:48]} {int(r.headers.get('Content-Length', 0))/1e6:.0f} MB")
        return 0

    import pyarrow.parquet as pq
    t0, verbose = time.time(), not args.quiet

    # Code shards
    code_out, code_target = out / "code.jsonl", int(args.code_gb * 1e9)
    seen_c, code_total = _already_ids(code_out), 0
    with code_out.open("a", encoding="utf-8") as f:
        i = 1
        while code_total < code_target and i <= 60:
            name = f"file-{i:012d}.json.gz"
            try:
                with urllib.request.urlopen(urllib.request.Request(_hf_url(CODE_REPO, name), headers={"User-Agent": UA}), timeout=120) as r:
                    buf = gzip.decompress(r.read())
            except Exception as e:
                if verbose:
                    print(f"  skipped {name}: {e}", flush=True)
                i += 1
                continue
            for line in buf.decode("utf-8", "ignore").splitlines():
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                ident = "c-" + hashlib.sha1((rec.get("repo_name", "") + rec.get("path", "") + str(rec.get("copies", ""))).encode()).hexdigest()[:20]
                if ident in seen_c:
                    continue
                seen_c.add(ident)
                code_total += _write_norm_record(f, ident, rec.get("content") or "", "code")
                if code_total >= code_target:
                    break
            f.flush()
            i += 1

    # Math shards
    math_out, math_target = out / "math.jsonl", int(args.math_gb * 1e9)
    seen_m, math_total = _already_ids(math_out), 0
    with math_out.open("a", encoding="utf-8") as f:
        i = 0
        while math_total < math_target:
            try:
                name = _math_shard_name(i)
            except SystemExit:
                break
            try:
                local = out / ".tmp_math.parquet"
                with urllib.request.urlopen(urllib.request.Request(_hf_url(MATH_REPO, name), headers={"User-Agent": UA}), timeout=180) as r, local.open("wb") as g:
                    while chunk := r.read(1 << 20):
                        g.write(chunk)
                for batch in pq.ParquetFile(local).iter_batches(batch_size=512, columns=["text", "url"]):
                    for txt, u in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                        if not txt:
                            continue
                        ident = "m-" + hashlib.sha1((u or txt[:64]).encode()).hexdigest()[:20]
                        if ident in seen_m:
                            continue
                        seen_m.add(ident)
                        math_total += _write_norm_record(f, ident, txt, "math")
                        if math_total >= math_target:
                            break
                    if math_total >= math_target:
                        break
                local.unlink(missing_ok=True)
                f.flush()
            except Exception as e:
                print(f"  math shard {i} failed: {e}", flush=True)
            i += 1

    print(f"code {code_total/1e9:.2f} GB  math {math_total/1e9:.2f} GB in {(time.time()-t0)/60:.1f} min")
    return 0


# --------------------------------------------------------------------------- fetch-dialogue
def _fix_surrogates(s):
    if not isinstance(s, str):
        return s
    return "".join("\u2019" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in s)


def cmd_fetch_dialogue(args) -> int:
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.raw, exist_ok=True)
    got = {}
    for repo, path, fname in [
        ("chimbiwide/NPC-Dialogue_v2", "npc_dialogue.jsonl", "npc_dialogue.jsonl"),
        ("agentlans/multi-character-dialogue", "train.jsonl.gz", "multi_char_train.jsonl.gz"),
    ]:
        dest = os.path.join(args.raw, fname)
        if not (os.path.exists(dest) and os.path.getsize(dest) > 1024):
            url = _hf_url(repo, path)
            for attempt in range(5):
                r = subprocess.run(["curl", "-sSL", "--fail", "--max-time", "1800", "-o", dest + ".part", url], capture_output=True)
                if r.returncode == 0:
                    os.replace(dest + ".part", dest)
                    break
                if attempt == 4:
                    raise RuntimeError(f"download failed: {repo}/{path}: {r.stderr.decode()[:300]}")
        got[repo] = dest

    n1 = n2 = 0
    with open(got["chimbiwide/NPC-Dialogue_v2"], encoding="utf-8") as f, open(os.path.join(args.out, "npc_dialogue_sft.jsonl"), "w", encoding="utf-8") as o:
        for line in f:
            msgs = json.loads(line).get("messages") or []
            turns = [{"role": m.get("role"), "content": _fix_surrogates((m.get("content") or "").strip())} for m in msgs]
            system = turns.pop(0)["content"] if (turns and turns[0]["role"] == "user" and "Enter roleplay mode" in turns[0]["content"]) else None
            if sum(1 for t in turns if t["role"] == "assistant") < 2:
                continue
            o.write(json.dumps({"source": "chimbiwide/NPC-Dialogue_v2", "split": "sft_only", "system": system, "messages": turns, "generator": "gemini-2.0"}, ensure_ascii=False) + "\n")
            n1 += 1

    with gzip.open(got["agentlans/multi-character-dialogue"], "rt", encoding="utf-8") as f, open(os.path.join(args.out, "multi_character_dialogue_sft.jsonl"), "w", encoding="utf-8") as o:
        for line in f:
            r = json.loads(line)
            conv = r.get("conversation") or []
            if len(conv) < 4:
                continue
            o.write(json.dumps({
                "source": "agentlans/multi-character-dialogue", "split": "sft_only",
                "setting": _fix_surrogates(r.get("setting")),
                "characters": {k: _fix_surrogates(v) for k, v in (r.get("characters") or {}).items()} if isinstance(r.get("characters"), dict) else r.get("characters"),
                "setting_after": _fix_surrogates(r.get("setting after interaction")),
                "speakers": list(dict.fromkeys(c.get("from") for c in conv)),
                "conversation": [{"speaker": _fix_surrogates(c.get("from")), "text": _fix_surrogates((c.get("message") or "").strip())} for c in conv],
                "generator": "gpt-4",
            }, ensure_ascii=False) + "\n")
            n2 += 1
    print(json.dumps({"NPC-Dialogue_v2": n1, "multi-character-dialogue": n2}), flush=True)
    return 0


# --------------------------------------------------------------------------- gen-synth-math
def cmd_gen_synth_math(args) -> int:
    sys.path.insert(0, str(ROOT / "experiments/train"))
    from synth_tasks import SynthMathGenerator
    gen = SynthMathGenerator(mod=args.mod)
    rng, target, out = random.Random(args.seed), int(args.gb * 1e9), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = n = 0
    with out.open("w", encoding="utf-8") as f:
        while total < target:
            doc = gen.doc(rng)
            f.write(json.dumps({"id": f"s-{n:09d}", "text": doc, "source": "synth"}) + "\n")
            total += len(doc) + 1
            n += 1
    print(f"wrote {out} {total/1e9:.2f} GB, {n} docs")
    return 0


# --------------------------------------------------------------------------- ingest-novels
class _HTMLText(HTMLParser):
    BLOCK = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "blockquote", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, _attrs):
        if tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data):
        self.parts.append(data)


def _read_epub(path: Path) -> str:
    texts = []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
        try:
            opf_path = re.search(r'full-path="([^"]+)"', z.read("META-INF/container.xml").decode("utf-8", "replace")).group(1)
            opf = z.read(opf_path).decode("utf-8", "replace")
            order = {m.group(1): i for i, m in enumerate(re.finditer(r'<itemref[^>]*idref="([^"]+)"', opf))}
            base = os.path.dirname(opf_path)
            ids = dict(re.findall(r'<item[^>]*id="([^"]+)"[^>]*href="([^"]+)"', opf))
            ids.update({k: v for v, k in re.findall(r'<item[^>]*href="([^"]+)"[^>]*id="([^"]+)"', opf)})
            resolved = {
                n: order[iid]
                for n in names
                for iid, href in ids.items()
                if href.split("#")[0] == (os.path.relpath(n, base) if base else n) and iid in order
            }
            if len(resolved) == len(names):
                names.sort(key=lambda n: resolved[n])
        except Exception:
            names.sort()
        for n in names:
            p = _HTMLText()
            p.feed(z.read(n).decode("utf-8", "replace"))
            texts.append("".join(p.parts))
    return "\n\n".join(texts)


def _clean_novel(text: str) -> tuple[str, dict]:
    stats = {"form_feeds_removed": text.count("\f"), "page_numbers_removed": 0, "furniture_removed": 0, "running_headers_removed": 0}
    text = text.replace("\f", "\n\n").replace("\r\n", "\n").replace("\r", "\n")
    text, n = re.subn(r"([A-Za-z])\s*[-\u2013]\s*\n\s*([A-Za-z])", r"\1\2", text)
    text, n_em = re.subn(r"([A-Za-z])\s*[\u2014]\s*\n\s*([A-Za-z])", r"\1-\2", text)
    text, n2 = re.subn(r"([a-z\"]) ?\n([a-z])", r"\1 \2", text)
    stats["hyphens_joined"] = n + n_em
    stats["line_breaks_rejoined"] = n2

    paras = re.split(r"\n\s*\n", text)
    firsts, lasts = Counter(), Counter()
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if len(lines) >= 2:
            if len(lines[0]) < 80:
                firsts[lines[0]] += 1
            if len(lines[-1]) < 80:
                lasts[lines[-1]] += 1
    repeated = {k for k, v in list(firsts.items()) + list(lasts.items()) if v >= 8}

    page_num = re.compile(r"^\s*(?:page\s+)?(?:[-–—]?\s*)?\d{1,4}(?:\s*[-–—]?)?\s*$", re.I)
    furniture = re.compile(r"^\s*(?:\[?illustration\]?|\[image\]|\[figure\]|\[blank page\]|^\*+\s*$|\s*[·•*]{3,}\s*$)", re.I)
    tail_page = re.compile(r"\s+Page\s+\d{1,4}\s*$", re.I)
    out = []
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if not lines:
            continue
        if len(lines) == 1 and page_num.match(lines[0]):
            stats["page_numbers_removed"] += 1
            continue
        if len(lines) == 1 and furniture.match(lines[0]):
            stats["furniture_removed"] += 1
            continue
        kept = [ln for ln in lines if ln not in repeated]
        if len(kept) != len(lines) and kept:
            stats["running_headers_removed"] += len(lines) - len(kept)
        if kept:
            out.append(tail_page.sub("", " ".join(kept)))
    body = normalise(unicodedata.normalize("NFC", re.sub(r"[ \t]{2,}", " ", "\n\n".join(ln for ln in out if ln.strip()))))
    return re.sub(r"\n{3,}", "\n\n", body).strip(), stats


def cmd_ingest_novels(args) -> int:
    indir = Path(args.inp)
    if not indir.exists():
        raise SystemExit(f"No input directory: {indir}")
    files = sorted(p for p in indir.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"{indir} is empty.")
    out_dir, meta_path = ROOT / "data/private/novels/out", ROOT / "data/private/meta.jsonl"
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_p = ROOT / "data/private/novels/meta.in.jsonl"
    sidecars = []
    if sidecar_p.exists():
        for ln in sidecar_p.read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.strip().startswith(("#", "//")):
                try:
                    sidecars.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass

    rows, problems = [], []
    for p in files:
        ext = p.suffix.lower()
        if ext == ".epub":
            raw = _read_epub(p)
        elif ext in (".txt", ".text", ".md"):
            b = p.read_bytes()
            raw = b.decode("utf-8-sig") if b.startswith(b"\xef\xbb\xbf") else (b.decode("utf-16") if b.startswith((b"\xff\xfe", b"\xfe\xff")) else b.decode("utf-8", errors="replace"))
        else:
            problems.append((p.name, f"unsupported extension {ext}"))
            continue
        body, stats = _clean_novel(raw)
        id_ = re.sub(r"[^a-z0-9]+", "_", p.stem.lower()).strip("_") or "doc"
        meta_in = next((r for r in sidecars if r.get("id") == id_ or r.get("file") == id_), {})
        kb = len(body.encode("utf-8")) / 1024
        if kb < args.min_kb:
            problems.append((p.name, f"only {kb:.0f} KB"))
        rows.append({"file": f"{id_}.txt", "title": meta_in.get("title"), "author": meta_in.get("author"),
                     "year": meta_in.get("year"), "register": meta_in.get("register"), "heldout": False,
                     "source_file": p.name, "chars": len(body), "kb": round(kb, 1), "clean_stats": stats})
        if not args.dry_run:
            (out_dir / f"{id_}.txt").write_text(body, encoding="utf-8")
    if not args.dry_run:
        with open(meta_path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"documents": len(rows), "total_kb": round(sum(r["kb"] for r in rows), 1), "problems": problems}, indent=1))
    return 0


# --------------------------------------------------------------------------- make-split
def cmd_make_split(args) -> int:
    sizes: dict[str, int] = {}
    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            w = str(r["id"]).split("-")[0]
            sizes[w] = sizes.get(w, 0) + len(r["text"])
    works = sorted(sizes)
    if len(works) <= args.n_heldout:
        raise SystemExit(f"only {len(works)} works; cannot hold out {args.n_heldout}")
    works_by_size = sorted(works, key=lambda w: sizes[w])
    rng = random.Random(args.seed)
    if args.frac_heldout:
        target = args.frac_heldout * sum(sizes.values())
        shuffled = works_by_size[:]
        rng.shuffle(shuffled)
        heldout, acc = [], 0
        for w in shuffled:
            if acc >= target:
                break
            heldout.append(w)
            acc += sizes[w]
        heldout.sort()
        ho = acc
    else:
        lo, hi = int(len(works_by_size) * 0.25), int(len(works_by_size) * 0.75)
        heldout = sorted(rng.sample(works_by_size[lo:hi], args.n_heldout))
        ho = sum(sizes[w] for w in heldout)
    total = sum(sizes.values())
    manifest = {
        "corpus": args.inp, "seed": args.seed,
        "rule": f"whole works, uniformly sampled until {args.frac_heldout*100:.1f}% of bytes" if args.frac_heldout else "whole works from interquartile band",
        "n_works": len(works), "n_heldout_works": len(heldout), "heldout_works": heldout,
        "heldout_chars": ho, "heldout_pct": round(ho / total * 100, 3), "train_works": len(works) - len(heldout),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in ("n_works", "n_heldout_works", "heldout_works", "heldout_pct", "train_works")}, indent=1))
    return 0


# --------------------------------------------------------------------------- pack-ln
def cmd_pack_ln(args) -> int:
    inp, cache_dir, audit_out = Path(args.inp), Path(args.cache_dir), Path(args.audit_out)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ws_re = re.compile(r"\s+")
    exact_hashes: set[bytes] = set()
    near_map: dict[tuple[bytes, bytes], int] = {}
    unique_docs: list[tuple[str, str, bytes] | None] = []
    malformed = total_records = skipped_short = exact_dups = near_dups = 0

    with open(inp, "r", encoding="utf-8") as f:
        for idx_l, line in enumerate(f):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                malformed += 1
                continue
            total_records += 1
            doc_id = str(rec.get("id") or f"doc_{idx_l}")
            norm_text = normalise(rec.get("text") or "")
            norm_b = norm_text.encode("utf-8")
            if len(norm_b) < 2048:
                skipped_short += 1
                continue
            exact_h = hashlib.blake2b(norm_b, digest_size=16).digest()
            if exact_h in exact_hashes:
                exact_dups += 1
                continue
            stripped = norm_text.strip()
            near_key = None
            if len(stripped) >= 1024:
                oh = hashlib.blake2b(ws_re.sub(" ", stripped[:1024].lower())[:512].encode("utf-8"), digest_size=16).digest()
                ms = len(stripped) // 2
                mh = hashlib.blake2b(ws_re.sub(" ", stripped[ms : ms + 1024].lower())[:512].encode("utf-8"), digest_size=16).digest()
                near_key = (oh, mh)
                if near_key in near_map:
                    near_dups += 1
                    pi = near_map[near_key]
                    if len(norm_b) > len(unique_docs[pi][2]):
                        gk = doc_id.split("/")[0].strip() if "/" in doc_id else doc_id
                        unique_docs[pi] = (gk, doc_id, norm_b)
                        exact_hashes.add(exact_h)
                    continue
            exact_hashes.add(exact_h)
            gk = doc_id.split("/")[0].strip() if "/" in doc_id else doc_id
            unique_docs.append((gk, doc_id, norm_b))
            if near_key is not None:
                near_map[near_key] = len(unique_docs) - 1

    kept = [d for d in unique_docs if d is not None]
    total_b = sum(len(d[2]) for d in kept)
    by_group: dict[str, list[tuple[str, bytes]]] = {}
    for g, did, b in kept:
        by_group.setdefault(g, []).append((did, b))
    max_share = max((sum(len(b) for _, b in v) for v in by_group.values()), default=0) / max(total_b, 1)
    unit_map = by_group if (len(by_group) >= 50 and max_share < 0.05) else {did: [(did, b)] for _, did, b in kept}

    units = sorted(unit_map)
    rng = random.Random(args.seed)
    rng.shuffle(units)
    eval_units, acc, target_eval = [], 0, 0.02 * total_b
    for u in units:
        ub = sum(len(b) for _, b in unit_map[u])
        if acc + ub < target_eval or abs((acc + ub) - target_eval) < abs(acc - target_eval):
            eval_units.append(u)
            acc += ub
        if acc >= target_eval:
            break
    eval_set = set(eval_units)
    train_items = [it for u in units if u not in eval_set for it in unit_map[u]]
    eval_items = [it for u in eval_units for it in unit_map[u]]
    rng.shuffle(train_items)
    rng.shuffle(eval_items)

    train_arr = np.frombuffer(b" ".join(b for _, b in train_items), dtype=np.uint8).copy()
    eval_arr = np.frombuffer(b" ".join(b for _, b in eval_items), dtype=np.uint8).copy()
    eligible = [b for _, b in eval_items if len(b) >= 2048]
    chunks_64k = []
    for i in range(32):
        doc = eligible[i % len(eligible)]
        ms = len(doc) - 2048
        st = rng.randint(min(1024, len(doc) // 4, ms), ms) if ms > 0 else 0
        nl = doc.find(b"\n", st, min(len(doc), st + 128))
        if nl != -1 and nl + 1 <= ms:
            st = nl + 1
        chunks_64k.append(doc[st : st + 2048])
    probe_arr = np.frombuffer(b"".join(chunks_64k), dtype=np.uint8).copy()

    for name, arr in [("ln_epub_train.npy", train_arr), ("ln_epub_eval.npy", eval_arr), ("ln_epub_eval_64k.npy", probe_arr)]:
        p = cache_dir / name
        tmp = p.with_name(f".{p.stem}.tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, p)

    audit = {"total": total_records, "malformed": malformed, "skipped_short": skipped_short, "exact_dups": exact_dups,
             "near_dups": near_dups, "unique_kept": len(kept), "train_bytes": int(train_arr.nbytes),
             "eval_bytes": int(eval_arr.nbytes), "elapsed_s": round(time.time() - t0, 2)}
    audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Packed {len(kept)} docs: train={train_arr.nbytes:,}B eval={eval_arr.nbytes:,}B")
    return 0


# --------------------------------------------------------------------------- stream-parquet
class RemoteFile:
    closed = False

    def __init__(self, url: str, size: int, retries: int = 6):
        self.url, self.size, self.pos, self.retries = url, size, 0, retries
        self.stats = {"requests": 0, "bytes": 0}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def close(self): pass

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        n = (self.size - self.pos) if (n is None or n < 0) else n
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(self.retries):
            try:
                out = subprocess.run(["curl", "-sS", "--fail", "--max-time", "300", "-r", f"{self.pos}-{end}", self.url], capture_output=True, check=True).stdout
                self.pos += len(out)
                self.stats["requests"] += 1
                self.stats["bytes"] += len(out)
                return out
            except subprocess.CalledProcessError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(min(2 ** attempt, 30))
        return b""


def cmd_stream_parquet(args) -> int:
    import pyarrow.parquet as pq
    seen = _already_ids(Path(args.out), args.id_col)
    keep_cols = [c for c in args.keep_cols.split(",") if c]
    tokens = docs = 0
    t0 = time.time()
    with open(args.out, "a" if seen else "w", encoding="utf-8") as out:
        for i in range(args.start, args.start + args.n):
            path = args.shards.format(i=i)
            try:
                req = urllib.request.Request(_hf_url(args.repo, path), method="HEAD", headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    cdn, size = r.url, int(r.headers["Content-Length"])
                pf = pq.ParquetFile(RemoteFile(cdn, size))
            except Exception as e:
                print(f"shard {path}: skipped ({e})", file=sys.stderr)
                continue
            cols = [c for c in dict.fromkeys([args.text_col, args.id_col, "token_count"] + keep_cols + ["int_score", "language_score"]) if c in pf.schema_arrow.names]
            stop = False
            for rg in range(pf.metadata.num_row_groups):
                try:
                    batch = pf.read_row_group(rg, columns=cols)
                except Exception:
                    continue
                for row in batch.to_pylist():
                    if args.min_int_score is not None and (row.get("int_score") is None or row.get("int_score") < args.min_int_score):
                        continue
                    if args.min_language_score is not None and (row.get("language_score") is None or row.get("language_score") < args.min_language_score):
                        continue
                    if args.min_text_bytes and len((row.get("text") or "").encode("utf-8")) < args.min_text_bytes:
                        continue
                    did = row.get(args.id_col)
                    if did in seen:
                        continue
                    seen.add(did)
                    rec = {args.id_col: did, "text": row.get(args.text_col) or "", **{c: row.get(c) for c in keep_cols}}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    docs += 1
                    tokens += row.get("token_count") or 0
                    if args.max_tokens and tokens >= args.max_tokens:
                        stop = True
                        break
                out.flush()
                if stop:
                    break
            if stop:
                break
    print(json.dumps({"docs": docs, "tokens": tokens, "seconds": round(time.time() - t0, 1)}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Corpus collection, cleaning, splitting & packing CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("clean-gutenberg")
    p.add_argument("--in", dest="inp", default="data/processed/gutenberg_docs.jsonl")
    p.add_argument("--out", default="data/processed/gutenberg_clean.jsonl")
    p.add_argument("--min-chars", type=int, default=200)
    p.set_defaults(fn=cmd_clean_gutenberg)

    p = sub.add_parser("fetch-codemath")
    p.add_argument("--code-gb", type=float, default=6.0)
    p.add_argument("--math-gb", type=float, default=4.0)
    p.add_argument("--out-dir", default=str(ROOT / "data/processed"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(fn=cmd_fetch_codemath)

    p = sub.add_parser("fetch-dialogue")
    p.add_argument("--out", default="data/processed/sft")
    p.add_argument("--raw", default="data/raw/dialogue")
    p.set_defaults(fn=cmd_fetch_dialogue)

    p = sub.add_parser("gen-synth-math")
    p.add_argument("--gb", type=float, default=2.0)
    p.add_argument("--out", default=str(ROOT / "data/processed/synth_math.jsonl"))
    p.add_argument("--mod", type=int, default=1000)
    p.add_argument("--seed", type=int, default=12345)
    p.set_defaults(fn=cmd_gen_synth_math)

    p = sub.add_parser("ingest-novels")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--in", dest="inp", default=str(ROOT / "data/private/novels/in"))
    p.add_argument("--min-kb", type=int, default=50)
    p.set_defaults(fn=cmd_ingest_novels)

    p = sub.add_parser("make-split")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--n-heldout", type=int, default=3)
    p.add_argument("--frac-heldout", type=float, default=None)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_make_split)

    p = sub.add_parser("pack-ln")
    p.add_argument("--in", dest="inp", default="/mnt/cloud/gdrive/ai/ln_pretrain.jsonl")
    p.add_argument("--cache-dir", default=str(ROOT / "data/processed/v5cache"))
    p.add_argument("--audit-out", default=str(ROOT / "runs/v15-prep/ln_epub_audit.json"))
    p.add_argument("--seed", type=int, default=778899)
    p.set_defaults(fn=cmd_pack_ln)

    p = sub.add_parser("stream-parquet")
    p.add_argument("--repo", required=True)
    p.add_argument("--shards", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--text-col", default="text")
    p.add_argument("--id-col", default="id")
    p.add_argument("--keep-cols", default="")
    p.add_argument("--max-tokens", type=float, default=0)
    p.add_argument("--min-int-score", type=int, default=None)
    p.add_argument("--min-language-score", type=float, default=None)
    p.add_argument("--min-text-bytes", type=int, default=0)
    p.set_defaults(fn=cmd_stream_parquet)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
