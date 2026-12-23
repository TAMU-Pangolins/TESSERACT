"""Atomic, verified writes for pipeline outputs.

Every pipeline stage skips work whose output file already exists, so an
output that was opened but never completed (the job was evicted or killed
mid-write, the file system filled) must never appear at its final path.
Outputs are written to a temporary file in the same directory, flushed and
fsynced, then renamed into place with os.replace; readers see either the old
file or the complete new one. The written file is then read back and checked,
and any failure raises.
"""

from __future__ import annotations

import errno
import os
import signal
import socket
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np


class OutputWriteError(OSError):
    """An output file could not be written completely."""


# errno values that report a failure of the host or its file systems, never
# of the inputs or the parameters: an NFS server or disk that stopped
# answering (EIO, ESTALE), a node out of memory or processes (ENOMEM, and
# EAGAIN from fork), a full system file table (ENFILE). Disk full (ENOSPC,
# EDQUOT) is left out: it lasts until someone frees space, so a retry would
# only fail again later.
ENVIRONMENT_ERRNOS = frozenset({errno.EIO, errno.ESTALE, errno.ENOMEM, errno.EAGAIN, errno.ENFILE})


def is_environment_error(exc: BaseException) -> bool:
    """True if *exc* is an OSError whose errno is in ENVIRONMENT_ERRNOS."""
    return isinstance(exc, OSError) and exc.errno in ENVIRONMENT_ERRNOS


# Exit status for a host or file-system failure (EX_TEMPFAIL): retry the job.
EXIT_HOST_FAILURE = 75


def run_exiting_on_host_failure(main: Callable[[], object]) -> None:
    """Call *main*; an is_environment_error OSError exits EXIT_HOST_FAILURE
    (tesseract.py passes it on, so the job is requeued), anything else
    propagates unchanged."""
    import sys
    try:
        main()
    except OSError as exc:
        if not is_environment_error(exc):
            raise
        print(f"ERROR: host or file-system failure: {exc!r}. Exit {EXIT_HOST_FAILURE}, "
              "retry the job.", file=sys.stderr, flush=True)
        raise SystemExit(EXIT_HOST_FAILURE)


def _fsync_dir(directory: Path) -> None:
    """Persist the rename itself (best effort: not every file system allows it)."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextmanager
def atomic_open(path, mode: str = "wb", verify: Optional[Callable[[Path], None]] = None,
                allow_empty: bool = False, **kwargs):
    """Open a temporary file beside *path*; on success fsync it and rename it to *path*.

    *verify*, if given, is called with the closed temporary file's path before
    the rename and raises if the content is not acceptable; an empty file is
    an error unless *allow_empty*. If the body or *verify* raises, the
    temporary file is removed and *path* is untouched.
    """
    path = Path(path)
    # Unique per host, process and thread (/data is NFS, shared by every node).
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}."
                         f"{threading.get_ident()}.tmp")
    try:
        with open(tmp, mode, **kwargs) as fh:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        if tmp.stat().st_size == 0 and not allow_empty:
            raise OutputWriteError(f"nothing was written for {path}.")
        if verify is not None:
            verify(tmp)
        size = tmp.stat().st_size
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    _fsync_dir(path.parent)
    if path.stat().st_size != size:
        raise OutputWriteError(f"{path} changed size during the rename ({size} bytes written).")


def exit_on_sigterm() -> None:
    """Turn SIGTERM (condor eviction/removal) into SystemExit in the main thread,
    so atomic_open's cleanup (and every other finally) runs."""
    def handler(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, handler)


def npz_is_complete(path, required_keys: Optional[Iterable[str]] = None) -> bool:
    """True if *path* is a non-empty, readable .npz holding every key in *required_keys*."""
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        # Open the file here: np.load leaks its own handle when the archive is bad.
        with open(path, "rb") as fh, np.load(fh, allow_pickle=True) as data:
            names = set(data.files)
            missing = set(required_keys or ()) - names
            if missing:
                return False
            for name in names:   # decompress every member: catches a truncated archive
                data[name]
        return True
    except OSError:
        raise            # I/O error (EIO, ESTALE, EACCES): not evidence that the file is incomplete
    except Exception:    # EOFError, BadZipFile, ValueError, UnpicklingError: damaged or empty
        return False


def atomic_savez(path, required_keys: Optional[Iterable[str]] = None, **arrays) -> None:
    """np.savez(path, **arrays) atomically, verified before it replaces *path*.

    *required_keys* defaults to every key in *arrays*. Raises (and leaves
    *path* as it was) if the archive is empty, unreadable or missing a key.
    """
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"atomic_savez needs a .npz path, got {path}")
    keys = list(arrays) if required_keys is None else list(required_keys)

    def verify(tmp: Path) -> None:
        if not npz_is_complete(tmp, keys):
            raise OutputWriteError(f"{path}: the written archive is empty, unreadable or "
                                   f"incomplete (expected keys {sorted(keys)}).")

    with atomic_open(path, "wb", verify=verify) as fh:
        np.savez(fh, **arrays)
    if not npz_is_complete(path, keys):
        raise OutputWriteError(f"{path} is unreadable or incomplete after writing.")


def table_is_complete(path, delimiter: str = ",") -> bool:
    """True if *path* is a non-empty numeric text table with at least one row."""
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        table = np.loadtxt(path, delimiter=delimiter, ndmin=2)
        return table.shape[0] > 0 and table.shape[1] > 0
    except OSError:
        raise
    except Exception:
        return False


def atomic_savetxt(path, data, delimiter: str = ",", **kwargs) -> None:
    """np.savetxt(path, data, ...) atomically, verified to read back with every row."""
    path = Path(path)
    expected = np.atleast_2d(np.asarray(data)).shape[0]

    def verify(tmp: Path) -> None:
        try:
            n_rows = np.loadtxt(tmp, delimiter=delimiter, ndmin=2).shape[0]
        except Exception as exc:
            raise OutputWriteError(f"{path} could not be read back: {exc}") from exc
        if n_rows == 0 or n_rows != expected:
            raise OutputWriteError(f"{path} has {n_rows} rows, expected {expected}.")

    with atomic_open(path, "wb", verify=verify) as fh:
        np.savetxt(fh, data, delimiter=delimiter, **kwargs)


def atomic_copyfile(src, dst) -> None:
    """Copy *src* to *dst* atomically (temporary file + fsync + rename), checking the size."""
    src, dst = Path(src), Path(dst)
    expected = src.stat().st_size

    def verify(tmp: Path) -> None:
        if tmp.stat().st_size != expected:
            raise OutputWriteError(f"{dst}: copied {tmp.stat().st_size} of {expected} bytes.")

    with open(src, "rb") as fin, atomic_open(dst, "wb", verify=verify, allow_empty=True) as fout:
        while True:
            chunk = fin.read(1 << 20)
            if not chunk:
                break
            fout.write(chunk)
