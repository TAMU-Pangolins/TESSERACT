#!/usr/bin/env bash
# Deploy one commit of this repository as a git-less copy with a COMMIT file.
#
# The cluster code_* directories are plain copies without .git; tesseract.py
# then reads the commit hash from DEST/COMMIT into every run's metadata
# (common/provenance.py), and checks the copy against DEST/MANIFEST (the
# blob hash of every file, from git ls-tree), so a copy patched in place
# later is recorded as dirty. Only committed content is deployed (git
# archive), so the copy is exactly the named commit, plus the gitignored HFB
# level-density dataset, copied from HFB_SRC and verified (DATA_MANIFEST).
#
# usage: scripts/deploy_commit.sh DEST [COMMIT-ISH]     (default COMMIT-ISH: HEAD)
#   DEST must not exist or be an empty directory. To deploy to the cluster,
#   deploy locally and copy DEST to a fresh directory there, or use
#   rsync -a --delete DEST/ host:/path/code_x/ so no stale files survive.
#   HFB_SRC (default: REPO/data/densities/level-densities-hfb) is the HFB
#   dataset to copy; the deploy refuses if it is missing or incomplete.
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

# The HFB level-density dataset (data/densities/level-densities-hfb: the 102
# z008-z109.tab and 92 z009-z100.cor files from download_data.py) is
# gitignored, so git archive omits it. Without it a TALYS-continuum truth
# silently used the wrong discrete-level cut (n_high) for every summed exit
# width (2026-12-18); nucres now raises instead. Copy it from HFB_SRC and
# verify the copy is complete and byte-identical to the source.
hfb_rel=data/densities/level-densities-hfb
hfb_src=${HFB_SRC:-$repo/$hfb_rel}
hfb_files=()
for z in $(seq 8 109); do hfb_files+=("$(printf 'z%03d.tab' "$z")"); done
for z in $(seq 9 100); do hfb_files+=("$(printf 'z%03d.cor' "$z")"); done
hfb_missing=0
for f in "${hfb_files[@]}"; do [ -f "$hfb_src/$f" ] || hfb_missing=$((hfb_missing + 1)); done
if [ ! -d "$hfb_src" ] || [ "$hfb_missing" -ne 0 ]; then
    echo "error: HFB dataset $hfb_src is missing or incomplete ($hfb_missing of ${#hfb_files[@]}" \
         "files absent; need z008-z109.tab and z009-z100.cor); run python download_data.py" \
         "or set HFB_SRC to a complete copy" >&2
    exit 1
fi

mkdir -p "$dest"
git -C "$repo" archive --format=tar "$hash" | tar -x -C "$dest"
mkdir -p "$dest/$hfb_rel"
dest_abs=$(cd "$dest" && pwd)
( cd "$hfb_src" && cp -p "${hfb_files[@]}" "$dest_abs/$hfb_rel/" ) || {
    echo "error: copying the HFB dataset to $dest/$hfb_rel failed" >&2
    exit 1
}
if [ -f "$hfb_src/.tesseract-hfb-v1" ]; then cp -p "$hfb_src/.tesseract-hfb-v1" "$dest/$hfb_rel/"; fi
hfb_copied=$(find "$dest/$hfb_rel" -maxdepth 1 -type f -name 'z*' | wc -l)
for f in "${hfb_files[@]}"; do
    if ! cmp -s "$hfb_src/$f" "$dest/$hfb_rel/$f"; then
        echo "error: HFB dataset copy failed verification ($f differs from $hfb_src)" >&2
        exit 1
    fi
done
if [ "$hfb_copied" -ne "${#hfb_files[@]}" ]; then
    echo "error: HFB dataset copy has $hfb_copied files, expected ${#hfb_files[@]}" >&2
    exit 1
fi
( cd "$dest/$hfb_rel" && sha256sum "${hfb_files[@]}" ) > "$dest/DATA_MANIFEST"
git -C "$repo" ls-tree -r -z "$hash" > "$dest/MANIFEST"   # NUL-separated "<mode> blob <sha1>\t<path>"
{
    echo "$hash"
    echo "deployed_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "source: $repo ($rev)"
    echo "hfb_data: $hfb_src (${#hfb_files[@]} files, sha256 in DATA_MANIFEST, paths relative to $hfb_rel)"
} > "$dest/COMMIT"
echo "deployed $hash to $dest"
