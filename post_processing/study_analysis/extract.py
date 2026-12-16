#!/usr/bin/env python3
"""
One sequential, read-only pass over fit-versus-truth study directories that
writes compact per-run CSVs for analyse.py.

Layout read (one study directory per arm):

    <arm dir>/<tag>/resonances/<reaction>/<reaction>_meta.json
    <arm dir>/<tag>/resonances/<reaction>/RUN_<j>/RatesMC.out       truth (header-parsed)
    <arm dir>/<tag>/resonances/<reaction>/RUN_<j>/RatesMC.cont.top  component shares
    <arm dir>/<tag>/resonances/<reaction>/RUN_<j>/<reaction>.in     only for cluster-state matching
    <arm dir>/<tag>/talys_opt/<setting>/RUN_<j>/*.npz               fits

Outputs in --out: truth.csv, states.csv, fits.csv.
  truth.csv  arm,target,run,seed,layout,truth_<T9>...,top_<T9>...
             (top = largest single-component share of the truth rate;
             layout 'truncated' = a RatesMC.out cut short, a failed truth)
  states.csv boosted alpha-cluster states (theta2 > theta2_before) and their
             rate share f_<T9>, matched to the .in row by E (2 eV) and J
  fits.csv   arm,target,setting,run,status,e_lo,chi2,fit_<T9>...,sigma_floor,objective,n_at_bound
             status 'ok' or why the npz gave no rate; a run with a truth row
             but no fits.csv row has no npz at all. sigma_floor (mb),
             objective and n_at_bound (parameters at a bound) come from the
             npz; NaN / 'log' for files written before they were saved.

An unknown RatesMC.out header aborts the pass (it would otherwise be read
silently wrong). Pauses 1 s every 500 files to stay gentle on shared disks.

Usage (from the repository root):
    python -m post_processing.study_analysis.extract --out /data/.../analysis \\
        --arm ld1_cl0=/data/.../study_sf_ld1_cl0 --arm ld1_cl2=/data/.../study_sf_ld1_cl2
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

from post_processing.study_analysis import readers

XRB_TARGETS = [("14O", "14O_ap_17F", "14O(a,p)17F"), ("18Ne", "18Ne_ap_21Na", "18Ne(a,p)21Na"),
               ("22Mg", "22Mg_ap_25Al", "22Mg(a,p)25Al"), ("26Si", "26Si_ap_29P", "26Si(a,p)29P"),
               ("30S", "30S_ap_33Cl", "30S(a,p)33Cl"), ("34Ar", "34Ar_ap_37K", "34Ar(a,p)37K"),
               ("38Ca", "38Ca_ap_41Sc", "38Ca(a,p)41Sc")]
DEFAULT_T9 = (0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)
EXACT_KEV, NEAR_KEV = 2e-3, 1.0      # cluster-state -> .in row matching windows


class _Pacer:
    """Sleep briefly every `every` file reads (shared NFS etiquette)."""

    def __init__(self, every=500, pause=1.0):
        self.every, self.pause, self.count = every, pause, 0

    def __call__(self):
        self.count += 1
        if self.every and self.count % self.every == 0:
            time.sleep(self.pause)


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}" if np.isfinite(value) else "nan"
    return str(value)


def match_states(states, table):
    """
    Match boosted cluster states to rows of the run's resonance table.
    Returns [(state, row index or -1, 'exact'|'near'|'none')].
    """
    out = []
    for s in states:
        idx, how = -1, 'none'
        if table is not None and len(table['Ecm']):
            Er, Jr = np.asarray(table['Ecm'], float), np.asarray(table['Jr'], float)
            same = np.flatnonzero(np.abs(Jr - s['J']) < 1e-6)
            if same.size:
                k = same[np.argmin(np.abs(Er[same] - 1e3 * s['E_MeV']))]
                gap = abs(Er[k] - 1e3 * s['E_MeV'])
                if gap < EXACT_KEV:
                    idx, how = int(k), 'exact'
                elif gap < NEAR_KEV:
                    idx, how = int(k), 'near'
        out.append((s, idx, how))
    return out


def discover_settings(talys_dir: Path):
    try:
        return sorted(e.name for e in os.scandir(talys_dir) if e.is_dir())
    except FileNotFoundError:
        return []


def extract(arms, targets, out_dir, runs=100, t9s=DEFAULT_T9, settings=None, pace=None, log=print):
    """Walk every (target, arm) and write truth.csv, states.csv and fits.csv to out_dir."""
    pace = pace or _Pacer()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tcols = [f"{t:g}" for t in t9s]
    with open(out_dir / 'truth.csv', 'w', newline='') as ft, \
         open(out_dir / 'states.csv', 'w', newline='') as fs, \
         open(out_dir / 'fits.csv', 'w', newline='') as ff:
        wt, ws, wf = csv.writer(ft), csv.writer(fs), csv.writer(ff)
        wt.writerow(['arm', 'target', 'run', 'seed', 'layout'] + [f'truth_{c}' for c in tcols]
                    + [f'top_{c}' for c in tcols])
        ws.writerow(['arm', 'target', 'run', 'E_MeV', 'J', 'l', 'theta2', 'theta2_before', 'match']
                    + [f'f_{c}' for c in tcols])
        wf.writerow(['arm', 'target', 'setting', 'run', 'status', 'e_lo', 'chi2'] + [f'fit_{c}' for c in tcols]
                    + ['sigma_floor', 'objective', 'n_at_bound', 'observable', 'rate_source'])
        for short, tag, reaction in targets:
            for arm, study in arms.items():
                res_dir = Path(study) / tag / 'resonances' / reaction
                meta_path = res_dir / f'{reaction}_meta.json'
                meta = {}
                if meta_path.exists():
                    pace()
                    meta = readers.load_json(meta_path).get('resonance', {}).get('runs', {})
                n_truth = 0
                for j in range(runs):
                    run_dir = res_dir / f'RUN_{j}'
                    try:
                        truth = readers.read_truth_rates(run_dir / 'RatesMC.out', t9s)
                    except readers.TruncatedTableError:
                        truth = ('truncated', {t: np.nan for t in t9s})    # a failed truth, not a NaN rate
                    if truth is None:
                        continue
                    pace()
                    layout, rates = truth
                    top = readers.read_top_fractions(run_dir / 'RatesMC.cont.top', t9s)
                    if top is not None:
                        pace()
                    run_meta = meta.get(str(j)) or {}
                    wt.writerow([arm, short, j, run_meta.get('seed', ''), layout]
                                + [_fmt(rates[t]) for t in t9s]
                                + [_fmt(readers.top_share(top[t]) if top else np.nan) for t in t9s])
                    n_truth += 1
                    boosted = [s for s in (run_meta.get('cluster_states') or {}).get('states', [])
                               if s['theta2'] > s['theta2_before']]
                    if not boosted:
                        continue
                    table = readers.read_resonance_table(run_dir / f'{reaction}.in')
                    pace()
                    for s, idx, how in match_states(boosted, table):
                        f = [(top[t].get(f'Res{idx + 1}', 0.0) if (top and idx >= 0) else np.nan) for t in t9s]
                        ws.writerow([arm, short, j, _fmt(float(s['E_MeV'])), _fmt(float(s['J'])), s.get('l', -1),
                                     _fmt(float(s['theta2'])), _fmt(float(s['theta2_before'])), how]
                                    + [_fmt(v) for v in f])
                n_fit = 0
                talys_dir = Path(study) / tag / 'talys_opt'
                for setting in (settings or discover_settings(talys_dir)):
                    for j in range(runs):
                        try:
                            npz = sorted(e.path for e in os.scandir(talys_dir / setting / f'RUN_{j}')
                                         if e.name.endswith('.npz'))
                        except FileNotFoundError:
                            continue
                        if not npz:
                            continue
                        pace()
                        fit = readers.read_fit(npz[0], t9s)
                        wf.writerow([arm, short, setting, j, fit['status'], _fmt(fit['e_lo']), _fmt(fit['chi2'])]
                                    + [_fmt(fit['fit'][t]) for t in t9s]
                                    + [_fmt(fit['sigma_floor']), fit['objective'], _fmt(fit['n_at_bound']),
                                       fit['observable'], fit['rate_source']])
                        n_fit += fit['status'] == 'ok'
                for fh in (ft, fs, ff):
                    fh.flush()
                log(f"{time.strftime('%T')} {short} {arm}: truth {n_truth}, fits ok {n_fit}", flush=True)


def _parse_arm(text):
    name, sep, path = text.partition('=')
    if not sep:
        raise argparse.ArgumentTypeError(f"--arm expects NAME=DIR, got {text!r}")
    return name, path


def _parse_target(text):
    parts = text.split(':')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"--target expects SHORT:TAG:REACTION, got {text!r}")
    return tuple(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True, help='Output directory for the CSVs.')
    parser.add_argument('--arm', action='append', type=_parse_arm, required=True,
                        help='NAME=STUDY_DIR; repeat. NAME carries the ladder token (ld1, ld2, hfb, ref).')
    parser.add_argument('--target', action='append', type=_parse_target,
                        help='SHORT:TAG:REACTION, e.g. 22Mg:22Mg_ap_25Al:22Mg(a,p)25Al; default: the 7 XRB (a,p) targets.')
    parser.add_argument('--setting', action='append', help='Fit setting directory; default: all found per arm/target.')
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--t9', type=float, nargs='+', default=list(DEFAULT_T9))
    args = parser.parse_args(argv)
    extract(dict(args.arm), args.target or XRB_TARGETS, args.out, runs=args.runs,
            t9s=tuple(args.t9), settings=args.setting)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
