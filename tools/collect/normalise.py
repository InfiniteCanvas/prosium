#!/usr/bin/env python3
"""Normalise typography corpus-wide, so `"` never becomes a style signal.

docs/data-collection.md §3: "Normalise curly quotes/dashes to ASCII consistently across
the whole corpus — the model must not learn that “ vs " is a style signal that only
exists in your novels."

Measured on the raw Gutenberg corpus: non-ASCII is only ~0.115% of characters, and the
top offenders are exactly the ones the plan names — “ ” ’ ‘ and U+00A0 — followed by
accented letters (é ...) that must be *left alone*, because they are spelling, not
typography. So this maps punctuation only, by explicit codepoint, and never folds
anything else.

The same function is meant to run on the novels (§3), the dialogue sets (§4) and later
on any generated data used for comparison, so the mapping has to be one shared definition
and not a per-corpus judgement call.

    python tools/collect/normalise.py --in data/processed/gutenberg_clean.jsonl \
        --out data/processed/gutenberg_norm.jsonl

    # report only, to see what a corpus does and does not contain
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


# --- mojibake repair -------------------------------------------------------------
#
# A small number of Gutenberg documents are double-encoded: their UTF-8 bytes were read
# as Latin-1/Windows-1252 and written back out as UTF-8. The result reads as
# "It is-dÃ©goÃ"tant" where the original was "dégoûtant".
#
# The repair is done SPAN BY SPAN rather than by round-tripping the whole document.
# A whole-document round trip fails on mixed-encoding documents (71 of the 104 affected
# documents contain characters outside Latin-1), and using cp1252 for the whole document
# turns the Windows-1252 mangling of an em-dash into a replacement character.
#
# Measured on the current corpus: 1,052 documents contain a mojibake marker, but only 88
# actually change - the rest are legitimate text that merely looks similar (for example
# "Effects Produced by Acids" contains no mojibake at all). The repair declines every span
# it cannot decode confidently, so it cannot corrupt correct text.
MOJIBAKE_SPAN = re.compile(
    r"[ÃÂâ][\x80-¿]{1,3}"        # a lead byte plus its continuation(s): recoverable
    r"|ï¿½"                        # UTF-8 bytes EF BF BD: an already-lost character
    r"|â€[\x80-¿]"                 # cp1252 rendering of a 3-byte sequence
)
#
# NOTE: a rule for "a lead byte whose continuation byte was lost" (e.g. a stray "Ã"
# before an ASCII character) was tried and REMOVED. It looks reasonable but "â" is a
# legitimate letter - it appears in ordinary French ("sâges", "châteaux", "Tâvita") - so the
# rule corrupted 11,404 documents (30% of the corpus). The recoverable-span rule below
# changed only 88 documents and leaves legitimate text alone. Stray lead bytes are left
# as they are: a few wrong characters are much cheaper than a third of the corpus.

# "ï¿½" is the double-encoded form of U+FFFD, a replacement character that the source
# document already contained. The original character is unrecoverable, so the honest
# repair is to restore the single replacement character rather than three mojibake chars.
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