#!/usr/bin/env bash
# Populate the local models cache that docker.yml bakes into the image.
#
# The canonical bundle lives on the VAST share, which is reachable from an
# interactive Windows session but is NOT mounted inside WSL — and the runner is
# a systemd service with no Windows logon, so it cannot authenticate to SMB.
# This script is therefore run BY A HUMAN (or a Task Scheduler task that has a
# session), copying the tree onto ext4 where the build can reach it without
# credentials and at ~5 GB/s instead of ~367 MB/s over SMB.
#
# Point vars.MODELS_CACHE_DIR at $DEST so the workflow picks it up. Re-run after
# retraining; models change rarely, so a stale cache is the normal state between
# retrains and is safe.
#
#   scripts/sync_models_cache.sh [SOURCE] [DEST]
#
set -euo pipefail


# Digest of the SOURCE tree: sorted "relpath<TAB>size<TAB>mtime" lines, hashed.
# Cheap (no content reads, so it does not stream 6.6 GB over SMB) and stable,
# because it is always computed against the source, never the copy.
#
# Metadata, not content, ON PURPOSE. size+mtime is precisely the signal rsync
# itself uses to decide whether to transfer a file, so a metadata digest is
# exactly as strong as the sync it is guarding — a content digest would report
# drift that the rsync beside it would then decline to act on. Going content-based
# means --checksum too, which reads both sides in full: ~18 s over SMB plus the
# local pass, on every build, to catch a case that requires a file to be replaced
# with different bytes at identical size AND its mtime deliberately restored.
# Set BFS2_MODELS_STRICT_DIGEST=1 to pay that cost when it matters.
tree_digest() {
    if [ "${BFS2_MODELS_STRICT_DIGEST:-}" = "1" ]; then
        ( cd "$1" && find . -type f ! -name .sync-manifest.json -print0 \
            | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1 )
    else
        ( cd "$1" && find . -type f ! -name .sync-manifest.json \
            -printf '%P\t%s\t%T@\n' | LC_ALL=C sort | sha256sum | cut -d' ' -f1 )
    fi
}

# `--digest <dir>` prints the tree digest and exits. The workflow uses this to
# verify the bundle it staged, so both sides run ONE implementation — otherwise
# BFS2_MODELS_STRICT_DIGEST would change the algorithm here and not there, and
# every build would fail on a spurious mismatch.
if [ "${1:-}" = "--digest" ]; then
    [ -d "${2:-}" ] || { echo "usage: $0 --digest <dir>" >&2; exit 2; }
    tree_digest "$2"
    exit 0
fi

SOURCE="${1:-${BFS2_MODELS_SOURCE:-/mnt/vast_models}}"
DEST="${2:-${MODELS_CACHE_DIR:-$HOME/bfs2-models-cache}}"

if [ ! -d "$SOURCE" ]; then
    cat >&2 <<MSG
error: models source not readable: $SOURCE

The canonical bundle is \\\\allen\\aics\\lumenoid\\bfs_models\\models, which is not
mounted in WSL by default. Mount it first, e.g.:

    sudo mkdir -p /mnt/vast_models
    sudo mount -t drvfs '\\\\allen\\aics\\lumenoid\\bfs_models\\models' /mnt/vast_models

then re-run. Or pass an already-reachable path as the first argument.
MSG
    exit 1
fi

mkdir -p "$DEST"
echo "syncing  $SOURCE  ->  $DEST"
# --delete so retired checkpoints do not accumulate in the image the way they
# did in the per-checkout models/ trees (those had grown to 14 GB / 72 files
# against the canonical 6.6 GB / 28).
PRE=$(tree_digest "$SOURCE")
rsync -a --delete ${BFS2_MODELS_STRICT_DIGEST:+--checksum} --info=progress2 "$SOURCE/" "$DEST/"
POST=$(tree_digest "$SOURCE")
COPIED=$(tree_digest "$DEST")

# Three-way check before the manifest is written. The manifest is the build's
# only evidence that the cache matches the canonical tree, so it must never
# record a digest that was not actually copied:
#   PRE != POST    someone wrote to the share mid-rsync; the copy is a blend of
#                  two states and its digest matches neither.
#   COPIED != POST rsync did not faithfully reproduce the source (truncated
#                  transfer, full disk, permissions).
# Abort without a manifest in both cases — the build then fails closed with
# "no .sync-manifest.json" rather than trusting a stale or partial cache.
if [ "$PRE" != "$POST" ]; then
    echo "error: $SOURCE changed during the sync (pre=$PRE post=$POST); re-run" >&2
    exit 1
fi
if [ "$COPIED" != "$POST" ]; then
    echo "error: copy does not match source (copied=$COPIED source=$POST); re-run" >&2
    exit 1
fi

# Written last, so an interrupted rsync leaves no manifest rather than one that
# lies. rsync --delete removes any previous manifest, since it is absent from
# the source tree.
python3 - "$SOURCE" "$DEST" "$POST" <<'PYEOF'
import json, os, subprocess, sys, datetime
source, dest, digest = sys.argv[1], sys.argv[2], sys.argv[3]
files = [os.path.join(r, f) for r, _, fs in os.walk(dest) for f in fs
         if os.path.join(r, f) != os.path.join(dest, ".sync-manifest.json")]
json.dump({
    "source": source,
    "synced_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "digest": digest,
    "files": len(files),
    "bytes": sum(os.path.getsize(f) for f in files),
}, open(os.path.join(dest, ".sync-manifest.json"), "w"), indent=2)
print("wrote .sync-manifest.json")
PYEOF

echo
echo "cache ready: $DEST  ($(du -sh "$DEST" | cut -f1), $(find "$DEST" -type f ! -name .sync-manifest.json | wc -l) files)"
echo "set the repo variable so CI bakes it in:"
echo "    gh variable set MODELS_CACHE_DIR --repo derekthirstrup/BFS --body '$DEST'"
