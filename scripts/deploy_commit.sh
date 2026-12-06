#!/usr/bin/env bash
# Deploy one commit of this repository as a git-less copy with a COMMIT file.
#
# The cluster code_* directories are plain copies without .git; tesseract.py
# then reads the commit hash from DEST/COMMIT into every run's metadata
# (common/provenance.py). Only committed content is deployed (git archive),
# so the copy is exactly the named commit.
#
# usage: scripts/deploy_commit.sh DEST [COMMIT-ISH]     (default COMMIT-ISH: HEAD)
#   DEST must not exist or be an empty directory. To deploy to the cluster,
#   deploy locally and copy DEST across (rsync -a DEST/ host:/path/code_x/).
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: $0 DEST [COMMIT-ISH]" >&2
    exit 2
fi
dest=$1
rev=${2:-HEAD}
repo=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
hash=$(git -C "$repo" rev-parse --verify --quiet "${rev}^{commit}") || {
    echo "error: $rev is not a commit in $repo" >&2
    exit 1
}
if [ -e "$dest" ] && [ -n "$(ls -A "$dest")" ]; then
    echo "error: $dest exists and is not empty" >&2
    exit 1
fi
if [ "$rev" = HEAD ] && [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
    echo "warning: uncommitted changes in $repo are NOT deployed (deploying $hash)" >&2
fi

mkdir -p "$dest"
git -C "$repo" archive --format=tar "$hash" | tar -x -C "$dest"
{
    echo "$hash"
    echo "deployed_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "source: $repo ($rev)"
} > "$dest/COMMIT"
echo "deployed $hash to $dest"
