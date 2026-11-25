#!/usr/bin/env python3
"""Collect the dialogue sets from docs/data-collection.md §4 into SFT-shaped JSONL.

These are SFT-only, never pretrain. That is enforced by where the output goes:
`data/processed/sft/`, never the pretrain stream, and every record carries
`"split": "sft_only"` so a later corpus-assembly step can filter on it.

Measured facts about each set (probed 2026-11-24, not assumed from the cards):

  chimbiwide/NPC-Dialogue_v2      npc_dialogue.jsonl, 1688 rows, one row =
                                  {"messages": [{"role":"user"/"assistant","content":...}]}
                                  16 turns each; turn 0 is a roleplay system prompt
                                  carrying the character bio, not a user utterance.
  agentlans/multi-character-dialogue
                                  train.jsonl.gz, {"setting", "characters", "conversation",
                                  "setting after interaction"}; conversation is a flat list of
                                  {"from": <character name>, "message": ...} — no "user" role
                                  at all, so it is a 3-speaking-character script, and the
                                  author's own card warns "cliché writing". Use it for turn
                                  structure, not voice, exactly as §4 says.
  MiniMaxAI/role-play-bench       ***EVAL ONLY***. Deliberately not downloaded here.

    python tools/collect/fetch_dialogue.py --out data/processed/sft
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import urllib.request

UA = "prosium-datacollect/0.1"
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def fetch(repo, path, dest):
    """Whole-file download to `dest`, skipping if present and non-trivial."""
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return dest
    url = HF.format(repo=repo, path=path)
    for attempt in range(5):
        r = subprocess.run(["curl", "-sSL", "--fail", "--max-time", "1800", "-o", dest + ".part", url],
                           capture_output=True)
        if r.returncode == 0:
            os.replace(dest + ".part", dest)
            return dest
        if attempt == 4:
            raise RuntimeError(f"download failed: {repo}/{path}: {r.stderr.decode()[:300]}")
    return dest


def _fix_surrogates(s):
    """Repair lone UTF-16 surrogates.

    Observed in agentlans/multi-character-dialogue: exactly one record contains
    `\\ud8217` where `’` (U+2019) was meant — a GPT-4 generation artifact. A lone
    surrogate cannot be encoded as UTF-8, so it silently breaks any downstream writer.
    Any lone surrogate is mapped to a right single quote — that is what every observed
    instance intended. Note the artifact is `can\\ud8217t`, i.e. the byte encoding the
    quote was folded into the *following* source character ('t'), so the digit that
    survives belongs to the original codepoint, not the text. Cosmetic only: it is one
    character in one record out of ~14k, and quote normalisation (normalise.py) is a
    separate corpus-wide pass anyway.
    """
    if not isinstance(s, str):
        return s
    return "".join(
        "\u2019" if 0xD800 <= ord(ch) <= 0xDFFF else ch
        for ch in s
    )


def convert_npc(src, out):
    """NPC-Dialogue_v2 -> one conversation per record, keeping the system prompt separate."""
    n = 0
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as o:
        for line in f:
            r = json.loads(line)
            msgs = r.get("messages") or []
            if not msgs:
                continue
            turns = [{"role": m.get("role"), "content": _fix_surrogates((m.get("content") or "").strip())}
                     for m in msgs]
            # turn 0 is the roleplay system prompt (contains the character bio)
            system = None
            if turns and turns[0]["role"] == "user" and "Enter roleplay mode" in turns[0]["content"]:
                system = turns.pop(0)["content"]
            if sum(1 for t in turns if t["role"] == "assistant") < 2:
                continue
            o.write(json.dumps({
                "source": "chimbiwide/NPC-Dialogue_v2",
                "split": "sft_only",
                "system": system,
                "messages": turns,
                "generator": "gemini-2.0",
            }, ensure_ascii=False) + "\n")
            n += 1
    return n


def convert_multi(src, out):
    """multi-character-dialogue -> multi-speaker script; speakers are names, not roles."""
    n = 0
    with gzip.open(src, "rt", encoding="utf-8") as f, open(out, "w", encoding="utf-8") as o:
        for line in f:
            r = json.loads(line)
            conv = r.get("conversation") or []
            if len(conv) < 4:
                continue
            names = [c.get("from") for c in conv]
            o.write(json.dumps({
                "source": "agentlans/multi-character-dialogue",
                "split": "sft_only",
                "setting": _fix_surrogates(r.get("setting")),
                "characters": {k: _fix_surrogates(v) for k, v in (r.get("characters") or {}).items()}
                              if isinstance(r.get("characters"), dict) else r.get("characters"),
                "setting_after": _fix_surrogates(r.get("setting after interaction")),
                # explicit: these are character names, there is no "user" turn in this set
                "speakers": list(dict.fromkeys(names)),
                "conversation": [{"speaker": _fix_surrogates(c.get("from")),
                                  "text": _fix_surrogates((c.get("message") or "").strip())}
                                 for c in conv],
                "generator": "gpt-4",
            }, ensure_ascii=False) + "\n")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/sft")
    ap.add_argument("--raw", default="data/raw/dialogue")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.raw, exist_ok=True)

    specs = [
        ("chimbiwide/NPC-Dialogue_v2", "npc_dialogue.jsonl", "npc_dialogue.jsonl"),
        ("agentlans/multi-character-dialogue", "train.jsonl.gz", "multi_char_train.jsonl.gz"),
    ]
    got = {}
    for repo, path, fname in specs:
        local = os.path.join(args.raw, fname)
        print(f"fetching {repo}/{path}", flush=True)
        got[repo] = fetch(repo, path, local)
        print(f"  -> {local} ({os.path.getsize(local)/1e6:.1f} MB)", flush=True)

    n1 = convert_npc(got["chimbiwide/NPC-Dialogue_v2"], os.path.join(args.out, "npc_dialogue_sft.jsonl"))
    n2 = convert_multi(got["agentlans/multi-character-dialogue"],
                       os.path.join(args.out, "multi_character_dialogue_sft.jsonl"))
    print(json.dumps({"NPC-Dialogue_v2": n1, "multi-character-dialogue": n2,
                      "eval_only_not_downloaded": ["MiniMaxAI/role-play-bench"]}), flush=True)


if __name__ == "__main__":
    main()