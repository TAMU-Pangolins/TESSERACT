#!/usr/bin/env python3
"""
Tabulate TALYS phenomenological level densities for TESSERACT.

For every nucleus and every requested ldmodel this runs TALYS (1.95) once,
with the nucleus as the target of a low-energy neutron reaction and
`filedensity y`, and copies the spin- and parity-resolved table TALYS writes
(nldZZZAAA.tab) and its parameter summary (ldZZZAAA.tot) to

    <out>/talys-ld<N>/nldZZZAAA.tab
    <out>/talys-ld<N>/ldZZZAAA.tot

which is where `level_density_source = talys_ld<N>` looks for them
(`nucres.hfb_adapter.resolve_talys_ld_path`). A nucleus's level-density
parameters do not depend on the reaction it appears in, so the target-role
table is the one TALYS uses for that nucleus as a compound or residual.

The TALYS table runs from Ex = 0.25 to 200 MeV, which covers S_alpha +
10 MeV for the light nuclei TESSERACT treats.

Example
-------
    python scripts/make_talys_ld_tables.py --talys /path/to/talys \\
        --ldmodel 1 2 --nuclei 22Mg 25Al 26Si --workdir /dev/shm/ld_tables
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nucres.read_qvals import ELEMENT_SYMBOLS, split_nuclide_token  # noqa: E402

DEFAULT_OUT = ROOT / "data" / "densities"

# Compound and residual nuclei of the XRB (a,p), STARLIB alpha-induced and
# EXFOR-analogue reactions TESSERACT is run on, plus the level-density
# benchmark nuclei.
DEFAULT_NUCLEI = (
    # XRB (a,p) on 14O ... 38Ca: compound, then residual
    "18Ne 22Mg 26Si 30S 34Ar 38Ca 42Ti "
    "17F 21Na 25Al 29P 33Cl 37K 41Sc "
    # STARLIB alpha-induced on 14C, 14N, 15N, 15O, 16O, 18O, 20Ne, 22Ne, 24Mg
    "18O 18F 19F 19Ne 20Ne 22Ne 24Mg 26Mg 28Si 25Mg "
    # EXFOR analogues: compound, then residual
    "21Ne 23Na 27Al 31P 32S 38Ar 43Sc 44Ti 45Sc "
    "21Ne 22Na 26Al 30P 37Ar 42Ca 44Sc "
    # benchmark (ENSDF tier-A and mirror) nuclei
    "30Si 34S 36Ar 40Ca"
).split()


def parse_nucleus(token: str) -> tuple[int, int, str]:
    """'22Mg' -> (12, 22, 'mg')."""
    A, symbol = split_nuclide_token(token)
    if A is None or symbol not in ELEMENT_SYMBOLS:
        raise ValueError(f"Cannot parse nucleus {token!r}; use e.g. 22Mg.")
    return ELEMENT_SYMBOLS[symbol], int(A), symbol.lower()


def talys_input(symbol: str, A: int, ldmodel: int, energy_mev: float) -> str:
    return (
        "projectile n\n"
        f"element {symbol}\n"
        f"mass {A}\n"
        f"energy {energy_mev:g}\n"
        f"ldmodel {ldmodel}\n"
        "outdensity y\n"
        "filedensity y\n"
    )


def run_one(talys: str, Z: int, A: int, symbol: str, ldmodel: int, out_dir: Path,
            workdir: Path, energy_mev: float, timeout: float) -> Path:
    """Run TALYS for one nucleus and model; return the copied nld table."""
    stem = f"{Z:03d}{A:03d}"
    run_dir = Path(tempfile.mkdtemp(prefix=f"ld{ldmodel}_{stem}_", dir=workdir))
    try:
        (run_dir / "talys.inp").write_text(talys_input(symbol, A, ldmodel, energy_mev))
        with open(run_dir / "talys.inp") as fin, open(run_dir / "talys.out", "w") as fout:
            subprocess.run([talys], stdin=fin, stdout=fout, stderr=subprocess.STDOUT,
                           cwd=run_dir, timeout=timeout, check=False)
        nld = run_dir / f"nld{stem}.tab"
        if not nld.is_file():
            tail = (run_dir / "talys.out").read_text(errors="replace")[-2000:]
            raise RuntimeError(f"TALYS wrote no {nld.name} for {A}{symbol} "
                               f"(ldmodel {ldmodel}). Output tail:\n{tail}")
        dest = out_dir / f"talys-ld{ldmodel}"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(nld, dest / nld.name)
        tot = run_dir / f"ld{stem}.tot"
        if tot.is_file():
            shutil.copy2(tot, dest / tot.name)
        return dest / nld.name
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--talys", default="talys", help="TALYS executable (default: talys on PATH).")
    p.add_argument("--ldmodel", type=int, nargs="+", default=[1, 2], choices=(1, 2),
                   help="TALYS level-density models to tabulate (default: 1 2).")
    p.add_argument("--nuclei", nargs="+", default=None,
                   help="Nuclei such as 22Mg 25Al (default: the built-in list).")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"Output root; tables go to <out>/talys-ld<N>/ (default: {DEFAULT_OUT}).")
    p.add_argument("--workdir", type=Path, default=None,
                   help="Scratch directory for the TALYS runs (default: $TMPDIR).")
    p.add_argument("--energy-mev", type=float, default=1.0,
                   help="Incident neutron energy of the dummy reaction (default: 1).")
    p.add_argument("--timeout", type=float, default=300.0, help="Seconds per TALYS run.")
    args = p.parse_args(argv)

    talys = shutil.which(args.talys)
    if talys is None:
        p.error(f"TALYS executable not found: {args.talys}")
    workdir = args.workdir or Path(tempfile.gettempdir())
    workdir.mkdir(parents=True, exist_ok=True)
    nuclei = list(dict.fromkeys(args.nuclei or DEFAULT_NUCLEI))  # keep order, drop repeats

    failed = []
    for token in nuclei:
        Z, A, symbol = parse_nucleus(token)
        for ldmodel in args.ldmodel:
            try:
                path = run_one(talys, Z, A, symbol, ldmodel, args.out, workdir,
                               args.energy_mev, args.timeout)
                print(f"{token:>6s} ldmodel {ldmodel}: {path}", flush=True)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                failed.append((token, ldmodel))
                print(f"{token:>6s} ldmodel {ldmodel}: FAILED: {exc}", file=sys.stderr, flush=True)
    if failed:
        print(f"{len(failed)} run(s) failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
