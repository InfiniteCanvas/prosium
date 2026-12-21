#!/usr/bin/env python3
"""Shared corpus typography normaliser (curly quotes/dashes/NBSP -> ASCII, accented letters preserved).

Usage:
    python tools/collect/normalise.py --in IN.jsonl --out OUT.jsonl
    python tools/collect/normalise.py --in PREFIX --report-only
"""
import argparse
import json
import re
import sys
import time

# Deliberately explicit. Only typographic punctuation, never letters.
QUOTE_MAP = {
    0x2018: "'",  # ‘
    0x2019: "'",  # ’
    0x201A: "'",  # ‚
    0x201B: "'",  # ‛
    0x2032: "'",  # ′
    0x201C: '"',  # “
    0x201D: '"',  # ”
    0x201E: '"',  # „
    0x201F: '"',  # ‟
    0x2033: '"',  # ″
    0x00AB: '"',  # «
    0x00BB: '"',  # »
    0x2039: "'",  # ‹
    0x203A: "'",  # ›
}
DASH_MAP = {
    0x2010: "-",  # ‐
    0x2011: "-",  # ‑
    0x2012: "-",  # ‒
    0x2013: "-",  # –
    0x2014: "-",  # —
    0x2015: "-",  # ―
    0x2212: "-",  # −
    0x2053: "~",  # 〜
}
SPACE_MAP = {
    0x00A0: " ",  # no-break space
    0x2007: " ",  # figure space
    0x2009: " ",  # thin space
    0x200A: " ",  # hair space
    0x202F: " ",  # narrow no-break space
    0x2002: " ",  # en space
    0x2003: " ",  # em space
}
ELLIPSIS_MAP = {
    0x2026: "...",  # …
}
STRIP_MAP = {
    0x00AD: None,  # soft hyphen
    0x200B: None,  # zero width space
    0x200C: None,
    0x200D: None,
    0xFEFF: None,  # BOM
    0x200E: None,
    0x200F: None,
}
TABLE = {**QUOTE_MAP, **DASH_MAP, **SPACE_MAP, **ELLIPSIS_MAP, **STRIP_MAP}

# what we touch, for the report
GROUPS = {"quotes": QUOTE_MAP, "dashes": DASH_MAP, "spaces": SPACE_MAP,
          "ellipsis": ELLIPSIS_MAP, "strip": STRIP_MAP}


def normalise(text: str) -> str:
    return repair_mojibake(text.translate(TABLE))


# Span-by-span mojibake repair (avoids corrupting mixed-encoding docs or valid French `â`, e.g. `châteaux`).
MOJIBAKE_SPAN = re.compile(
    r"[ÃÂâ][\x80-¿]{1,3}"        # lead byte + continuations (recoverable)
    r"|ï¿½"                        # double-encoded U+FFFD replacement char
    r"|â€[\x80-¿]"                 # cp1252-mangled 3-byte sequence
)
_LOST = {"ï¿½": "\ufffd"}


def _repair_span(m: "re.Match[str]") -> str:
    s = m.group(0)
    if s in _LOST:
        return _LOST[s]
    for enc in ("cp1252", "latin-1"):
        try:
            r = s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        # decline if the result still looks like mojibake
        if any(c in "ÃÂâï¿½" or 0x80 <= ord(c) <= 0xBF for c in r):
            continue
        return r
    return s


def repair_mojibake(text: str) -> str:
    """Repair double-encoded spans. See the note above for why this is span-level."""
    if not MOJIBAKE_SPAN.search(text):
        return text
    return MOJIBAKE_SPAN.sub(_repair_span, text)


def report(path, limit=None):
    counts = {}
    n = 0
    letters = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            n += 1
            text = json.loads(line)["text"]
            for ch in text:
                o = ord(ch)
                if o < 128:
                    continue
                if o in TABLE:
                    counts[o] = counts.get(o, 0) + 1
                else:
                    letters += 1
            if limit and n >= limit:
                break
    print(json.dumps({
        "docs": n,
        "mapped": {f"U+{o:04X} {chr(o)!r}": c for o, c in sorted(counts.items(), key=lambda x: -x[1])[:15]},
        "left_alone_non_ascii_chars": letters,
    }, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.report_only:
        report(args.inp, args.limit or None)
        return
    if not args.out:
        sys.exit("--out is required unless --report-only")

    n = 0
    removed = 0
    t0 = time.time()
    with open(args.inp, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as o:
        for line in f:
            r = json.loads(line)
            before = len(r["text"])
            r["text"] = normalise(r["text"])
            removed += before - len(r["text"])
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
            if args.limit and n >= args.limit:
                break
            if n % 5000 == 0:
                print(f"  {n} docs, {time.time()-t0:.0f}s", flush=True)
    print(json.dumps({"docs": n, "chars_removed": removed, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()