#!/usr/bin/env python3
"""
Check that two study directories that should be paired really share ladders.

For every target and run present in either study, compares the Resonant
Contribution tables of the two RatesMC inputs

    <study>/<tag>/resonances/<reaction>/RUN_<j>/<reaction>.in

row by row on resonance energy (Ecm, keV) and spin (Jr), and the run seeds
recorded in <reaction>_meta.json. Widths are not compared: cl0/cl2 and
sf/emp arms are expected to differ there. One sequential pass, read-only,
pausing 1 s every 500 files.

Exit status 0 if every compared run matches, 1 if any mismatch or a run
missing from one side was found.

Usage (from the repository root):
    python -m post_processing.study_analysis.check_pairing STUDY_A STUDY_B [--runs 100] [--target TAG ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from post_processing.study_analysis import readers
from post_processing.study_analysis.extract import _Pacer

_RUN = re.compile(r'^RUN_(\d+)$')


def reaction_dirs(study: Path, tags=None):
    """{(tag, reaction): reaction dir} under study/<tag>/resonances/<reaction>."""
    out = {}
    for tag_dir in sorted(p for p in Path(study).iterdir() if p.is_dir()):
        if tags and tag_dir.name not in tags:
            continue
        res = tag_dir / 'resonances'
        if res.is_dir():
            for rx in sorted(p for p in res.iterdir() if p.is_dir()):
                out[(tag_dir.name, rx.name)] = rx
    return out


def run_indices(reaction_dir: Path, runs=None):
    found = sorted(int(m.group(1)) for p in reaction_dir.iterdir() if (m := _RUN.match(p.name)))
    return [j for j in found if runs is None or j < runs]


def _seeds(reaction_dir: Path):
    meta = reaction_dir / f'{reaction_dir.name}_meta.json'
    if not meta.exists():
        return {}
    with open(meta) as fh:
        runs = json.load(fh).get('resonance', {}).get('runs', {})
    return {k: v.get('seed') for k, v in runs.items()}


def compare_tables(a, b, tol_kev=0.0):
    """None if (Ecm, Jr) agree row by row, else a short description of the first difference."""
    ea, eb = np.asarray(a['Ecm'], float), np.asarray(b['Ecm'], float)
    ja, jb = np.asarray(a['Jr'], float), np.asarray(b['Jr'], float)
    if ea.size != eb.size:
        return f"{ea.size} vs {eb.size} resonances"
    bad = np.flatnonzero((np.abs(ea - eb) > tol_kev) | (ja != jb))
    if bad.size:
        k = bad[0]
        return (f"{bad.size} rows differ; first at row {k + 1}: "
                f"E {ea[k]:.6g} vs {eb[k]:.6g} keV, J {ja[k]:g} vs {jb[k]:g}")
    return None


def check_pairing(study_a, study_b, runs=None, tags=None, tol_kev=0.0, pace=None):
    """
    Compare every (target, run) of two studies. Returns a list of
    (tag, reaction, run, problem) and a {(tag, reaction): n_identical} count.
    """
    pace = pace or _Pacer()
    dirs_a, dirs_b = reaction_dirs(study_a, tags), reaction_dirs(study_b, tags)
    problems, identical = [], {}
    for key in sorted(set(dirs_a) | set(dirs_b)):
        tag, rx = key
        if key not in dirs_a or key not in dirs_b:
            problems.append((tag, rx, None, f"target missing from study {'A' if key not in dirs_a else 'B'}"))
            continue
        da, db = dirs_a[key], dirs_b[key]
        seeds_a, seeds_b = _seeds(da), _seeds(db)
        identical[key] = 0
        for j in sorted(set(run_indices(da, runs)) | set(run_indices(db, runs))):
            fa, fb = da / f'RUN_{j}' / f'{rx}.in', db / f'RUN_{j}' / f'{rx}.in'
            sa, sb = seeds_a.get(str(j)), seeds_b.get(str(j))
            if sa is not None and sb is not None and sa != sb:
                problems.append((tag, rx, j, f"seed {sa} vs {sb}"))
                continue
            ta = readers.read_resonance_table(fa)
            pace()
            tb = readers.read_resonance_table(fb)
            pace()
            if ta is None or tb is None:
                problems.append((tag, rx, j, f"input missing from study {'A' if ta is None else 'B'}"))
                continue
            diff = compare_tables(ta, tb, tol_kev)
            if diff:
                problems.append((tag, rx, j, diff))
            else:
                identical[key] += 1
    return problems, identical


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('study_a', type=Path)
    parser.add_argument('study_b', type=Path)
    parser.add_argument('--runs', type=int, help='Only runs 0..N-1.')
    parser.add_argument('--target', action='append', help='Target tag (e.g. 22Mg_ap_25Al); repeat. Default: all.')
    parser.add_argument('--tol-kev', type=float, default=0.0, help='Energy tolerance (default: exact).')
    parser.add_argument('--max-report', type=int, default=50, help='Mismatches printed (all are counted).')
    args = parser.parse_args(argv)
    problems, identical = check_pairing(args.study_a, args.study_b, args.runs, args.target, args.tol_kev)
    for (tag, rx), n in identical.items():
        n_bad = sum(1 for p in problems if p[:2] == (tag, rx))
        print(f"{tag:16s} {rx:20s} identical {n:4d}  problems {n_bad:4d}")
    for tag, rx, j, what in problems[:args.max_report]:
        print(f"MISMATCH {tag} {rx} RUN_{j}: {what}" if j is not None else f"MISMATCH {tag} {rx}: {what}")
    if len(problems) > args.max_report:
        print(f"... {len(problems) - args.max_report} more")
    print('PAIRED' if not problems else f'NOT PAIRED: {len(problems)} problem(s)')
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
