#!/usr/bin/env python3
"""Strip leading Gutenberg credits paragraphs and trailing end-of-ebook boilerplate (no body reflow).

Usage:
    python tools/collect/clean_gutenberg.py --in IN.jsonl --out OUT.jsonl
"""
import argparse
import json
import re
import sys
import time

# a paragraph that is *entirely* a credit/notice line, anchored at its start
LEADING_DROP = re.compile(
    r"^(?:"
    r"E-?text prepared by|Produced by|Transcribed from|Transcriber'?s Note|"
    r"Note:|This e-?text was|This eBook is for the use|The Project Gutenberg eBook|"
    r"Project Gutenberg'?s|Release Date|Posting Date|Credits:|Language:|"
    r"Character set encoding|Charset:|Encoding:|Copyright|HTML version|"
    r"See http|Images of the original|Illustrations? (?:by|from)|Cover art|"
    r"Digitized by|Scanned (?:by|at)|from page images|"
    r"\[?Illustration|Text (?:enclosed|in) (?:by|curly)|Curly brackets are|"
    r"Superscripted|This book (?:was|is) produced|Text in |"
    r"[A-Za-z' ]{0,40}(?:is|are) (?:in )?italics"
    r")",
    re.I,
)
LEADING_DROP_MAX_BYTES = 600  # a "drop" paragraph longer than this is probably prose

TRAILING_MARK = re.compile(
    r"^\s*(?:End of (?:the )?Project Gutenberg|End of Project Gutenberg|"
    r"THE END OF (?:THE )?PROJECT|\*\*\* ?END)",
    re.I | re.M,
)

# A credit block often runs several paragraphs; walk forward at most this many.
LEADING_MAX_PARAS = 8


def clean(text: str):
    paras = text.split("\n\n")
    # ---- leading credit run
    dropped_head = 0
    while paras and dropped_head < LEADING_MAX_PARAS:
        p = paras[0].strip()
        if not p:
            paras.pop(0)
            continue
        if len(p.encode("utf-8")) > LEADING_DROP_MAX_BYTES:
            break
        if LEADING_DROP.match(p):
            paras.pop(0)
            dropped_head += 1
            continue
        break

    body = "\n\n".join(paras)

    # ---- trailing marker
    dropped_tail = False
    m = TRAILING_MARK.search(body)
    if m:
        body = body[: m.start()]
        dropped_tail = True

    body = body.strip("\n")
    # collapse the runs of blank lines the cuts can leave behind
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip(), dropped_head, dropped_tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/processed/gutenberg_docs.jsonl")
    ap.add_argument("--out", default="data/processed/gutenberg_clean.jsonl")
    ap.add_argument("--min-chars", type=int, default=200, help="drop docs shorter than this after cleaning")
    args = ap.parse_args()

    docs = dropped_any = tail_fixed = empty = 0
    chars_before = chars_after = 0
    t0 = time.time()
    with open(args.inp, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            raw = r["text"]
            body, nh, nt = clean(raw)
            chars_before += len(raw)
            if nh or nt:
                dropped_any += 1
            tail_fixed += bool(nt)
            if len(body) < args.min_chars:
                empty += 1
                continue
            chars_after += len(body)
            out.write(json.dumps({"id": r["id"], "text": body}, ensure_ascii=False) + "\n")
            docs += 1
            if docs % 5000 == 0:
                print(f"  {docs} docs, {time.time()-t0:.0f}s", flush=True)

    print(json.dumps({
        "docs_out": docs,
        "docs_with_boundary_fix": dropped_any,
        "docs_with_tail_fix": tail_fixed,
        "docs_dropped_too_short": empty,
        "chars_before": chars_before,
        "chars_after": chars_after,
        "chars_removed_pct": round((chars_before - chars_after) / max(chars_before, 1) * 100, 3),
        "seconds": round(time.time() - t0, 1),
    }), flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    main()