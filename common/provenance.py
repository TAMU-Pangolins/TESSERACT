"""
Code provenance for run metadata: which commit produced a result, whether
the working tree had uncommitted changes, the resolved configuration and the
key package versions.

The commit is looked up in this order:

1. git, but only if ``code_dir`` is itself the top of a git work tree that
   tracks ``tesseract.py`` (a copy inside, or extracted at the top of, some
   other repository must not report that repository's HEAD);
2. a ``COMMIT`` file in ``code_dir`` (first token of its first line), as
   written by ``scripts/deploy_commit.sh`` for the git-less cluster copies.
   The copy is then checked against the ``MANIFEST`` written next to it
   (``git ls-tree -r -z`` of the commit): ``dirty`` is True if any listed file
   is missing or differs (e.g. patched in place), None without a MANIFEST;
3. otherwise ``"unknown"``.

``dirty`` never counts untracked (unlisted) files, even ones that get imported.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

COMMIT_FILE = 'COMMIT'
MANIFEST_FILE = 'MANIFEST'
DRIVER = 'tesseract.py'
VERSIONED_PACKAGES = ('numpy', 'scipy', 'pandas', 'mpmath')


def _git(code_dir: Path, *args: str) -> str:
    result = subprocess.run(['git', '-C', str(code_dir), *args], capture_output=True, text=True,
                            timeout=20, check=True)
    return result.stdout.strip()


def _blob_sha1(path: Path, mode: str) -> str:
    """git's blob hash of a file (or of a symlink's target text, mode 120000)."""
    data = os.readlink(path).encode() if mode == '120000' else path.read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def manifest_dirty(code_dir) -> "bool | None":
    """True if a file listed in MANIFEST is missing or differs; False if all match; None without MANIFEST."""
    code_dir = Path(code_dir)
    manifest = code_dir / MANIFEST_FILE
    if not manifest.is_file():
        return None
    for line in manifest.read_bytes().decode('utf-8', errors='surrogateescape').split('\0'):
        info, _, rel = line.partition('\t')
        parts = info.split()
        if len(parts) != 3 or parts[1] != 'blob':
            continue           # submodules and malformed lines
        path = code_dir / rel
        if not (path.is_symlink() or path.is_file()):
            return True
        if _blob_sha1(path, parts[0]) != parts[2]:
            return True
    return False


def code_commit(code_dir) -> dict:
    """
    {'commit', 'dirty', 'commit_source'} for the code in ``code_dir``.

    ``dirty`` is True if tracked files differ from the commit (untracked files
    are ignored), False for a clean tree or a deployed copy that matches its
    MANIFEST, and None when the commit is unknown or a COMMIT-file copy has no
    MANIFEST to check against.
    """
    code_dir = Path(code_dir).resolve()
    try:
        top = Path(_git(code_dir, 'rev-parse', '--show-toplevel')).resolve()
        if top == code_dir and _git(code_dir, 'ls-files', '--', DRIVER):
            commit = _git(code_dir, 'rev-parse', 'HEAD')
            dirty = bool(_git(code_dir, 'status', '--porcelain', '--untracked-files=no'))
            return {'commit': commit, 'dirty': dirty, 'commit_source': 'git'}
    except (OSError, subprocess.SubprocessError):
        pass
    commit_file = code_dir / COMMIT_FILE
    if commit_file.is_file():
        tokens = commit_file.read_text(errors='replace').split()
        if tokens:
            return {'commit': tokens[0], 'dirty': manifest_dirty(code_dir), 'commit_source': f'{COMMIT_FILE} file'}
    return {'commit': 'unknown', 'dirty': None, 'commit_source': 'unknown'}


def package_versions() -> dict:
    """Python and key numerical package versions ("not installed" if absent)."""
    versions = {'python': platform.python_version()}
    for name in VERSIONED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = 'not installed'
    return versions


def config_digest(config) -> str:
    """sha256 of the canonical JSON form of a configuration (key order does not matter)."""
    text = json.dumps(config, sort_keys=True, default=str, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def provenance_record(code_dir, config) -> dict:
    """Everything recorded per run invocation, except the config itself (stored once by digest)."""
    return {**code_commit(code_dir),
            'versions': package_versions(),
            'config_sha256': config_digest(config),
            'host': socket.gethostname(),
            'utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
