#!/usr/bin/env bash
# Refuse to run data jobs when the external drive is not actually mounted.
# Without this, `data/processed` is an empty mountpoint and everything silently
# downloads onto the SSD instead. Run me first in any job that writes under data/.
set -euo pipefail

MP=/media/chaana/Data
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if ! mountpoint -q "$MP"; then
    echo "FATAL: $MP is not mounted." >&2
    echo "  data/raw and data/processed are symlinks into it; writing now would" >&2
    echo "  fill the SSD through an empty mountpoint instead." >&2
    echo "  Plug the drive in and wait for it to automount, then re-run." >&2
    exit 1
fi

for d in raw processed; do
    link="$ROOT/data/$d"
    if [ ! -L "$link" ]; then
        echo "FATAL: $link is a real directory, not a symlink to the drive." >&2
        echo "  Something recreated it locally. Move its contents to the drive and re-link." >&2
        exit 1
    fi
    target="$(readlink -f "$link")"
    case "$target" in
        "$MP"/*) ;;
        *) echo "FATAL: $link resolves outside the drive ($target)." >&2; exit 1 ;;
    esac
    [ -d "$target" ] || { echo "FATAL: $target missing on the drive." >&2; exit 1; }
done

avail_gb=$(df -BG --output=avail "$MP" | tail -1 | tr -dc '0-9')
echo "ok: drive mounted, ${avail_gb}G free, data/{raw,processed} -> $MP/prosium/data"