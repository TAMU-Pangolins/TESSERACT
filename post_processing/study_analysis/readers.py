"""
Header-based readers for the files a fit-versus-truth study produces.

Every reader locates columns by their header names and raises on a layout
it does not recognise, instead of reading whatever sits in a column position
(a 2.11 RatesMC.out has "Classical Rate" where a 2.3 file has the median).
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root: nucres, extract_resonance_data
from nucres.ratesmc_output import read_ratesmc_out  # noqa: E402
from extract_resonance_data import extract_data  # noqa: E402

# Canonical column tuples (nucres.ratesmc_output names) of the RatesMC.out
# layouts this analysis knows. Anything else is refused.
RATESMC_LAYOUTS = {
    ('T9', 'low', 'median', 'high', 'fu'): 'RatesMC 2.2+',
    ('T9', 'low', 'classical', 'median', 'mean', 'high', 'mu', 'sigma', 'ad'): 'RatesMC 2.11',
}
CONT_TOP_HEADER = '# T9 component fraction'
DATA_FLOOR_MB = 1e-10    # talys_opt_with_unc.py drops bins with y_exp <= this from the fit
T9_TOLERANCE = 1e-6


class UnknownLayoutError(ValueError):
    """A file whose header does not match any layout this analysis knows."""


class TruncatedTableError(ValueError):
    """A RatesMC.out whose temperature grid stops below the requested T9 (e.g. a killed job)."""


def load_json(path, tries: int = 3, pause: float = 1.0):
    """
    json.load with a short retry on a decode error: <reaction>_meta.json is
    rewritten while studies run, and code older than the atomic replace in
    tesseract.py truncates it before writing. Raises after the last try.
    """
    for attempt in range(tries):
        try:
            with open(path, encoding='utf-8') as fh:
                return json.load(fh)
        except json.JSONDecodeError:
            if attempt == tries - 1:
                raise
            time.sleep(pause)


def _at_temperatures(T: np.ndarray, values: np.ndarray, t9s: Iterable[float]) -> Dict[float, float]:
    """Value at each requested T9 (exact grid match only); NaN if absent or <= 0."""
    out = {}
    for t in t9s:
        i = int(np.argmin(np.abs(T - t))) if T.size else -1
        ok = i >= 0 and abs(T[i] - t) < T9_TOLERANCE and np.isfinite(values[i]) and values[i] > 0
        out[t] = float(values[i]) if ok else np.nan
    return out


def ratesmc_layout(path) -> Tuple[str, Dict[str, np.ndarray]]:
    """Read a RatesMC.out and name its layout; raise UnknownLayoutError if unrecognised."""
    table = read_ratesmc_out(path)
    columns = tuple(table)
    if columns not in RATESMC_LAYOUTS:
        raise UnknownLayoutError(
            f"{path}: unknown RatesMC.out layout {columns}; known layouts: "
            + '; '.join(f"{v} {k}" for k, v in RATESMC_LAYOUTS.items()))
    return RATESMC_LAYOUTS[columns], table


def read_truth_rates(path, t9s: Iterable[float]) -> Optional[Tuple[str, Dict[float, float]]]:
    """
    Median rate at each T9 from a RatesMC.out, located by header.

    Returns (layout name, {T9: rate}) or None if the file does not exist.
    Raises UnknownLayoutError on an unrecognised header, TruncatedTableError
    if the grid stops below the largest requested T9, and ValueError on a
    file without a header or rate rows.
    """
    if not os.path.exists(path):
        return None
    t9s = tuple(t9s)
    layout, table = ratesmc_layout(path)
    if t9s and max(t9s) > table['T9'].max() + T9_TOLERANCE:
        raise TruncatedTableError(f"{path}: truncated, T9 grid ends at {table['T9'].max():g}.")
    return layout, _at_temperatures(table['T9'], table['median'], t9s)


def read_top_fractions(path, t9s: Iterable[float]) -> Optional[Dict[float, Dict[str, float]]]:
    """
    {T9: {component: fraction}} from a RatesMC.cont.top written by tesseract.py
    (header line '# T9 component fraction'). None if the file does not exist.
    """
    if not os.path.exists(path):
        return None
    t9s = tuple(t9s)
    out: Dict[float, Dict[str, float]] = {t: {} for t in t9s}
    seen_header = False
    with open(path, errors='replace') as handle:
        for line in handle:
            if line.startswith('#'):
                seen_header |= line.strip() == CONT_TOP_HEADER
                continue
            if not seen_header:
                raise UnknownLayoutError(f"{path}: expected header {CONT_TOP_HEADER!r} before data.")
            parts = line.split()
            if len(parts) != 3:
                raise UnknownLayoutError(f"{path}: expected 'T9 component fraction', got {line.strip()!r}.")
            t = float(parts[0])
            for tt in t9s:
                if abs(t - tt) < T9_TOLERANCE:
                    out[tt][parts[1]] = float(parts[2])
    if not seen_header:
        raise UnknownLayoutError(f"{path}: no {CONT_TOP_HEADER!r} header.")
    return out


def top_share(fractions: Optional[Dict[str, float]]) -> float:
    """Largest single-component share of the rate (NaN if nothing is listed)."""
    if not fractions:
        return np.nan
    return float(max(fractions.values()))


def read_resonance_table(path) -> Optional[Dict[str, np.ndarray]]:
    """
    Resonant Contribution table of a RatesMC input as {column: array}, located
    by the 'Ecm ...' header (Ecm in keV). None if the file does not exist.
    Raises ValueError if the section or the Ecm/Jr columns are missing.
    """
    if not os.path.exists(path):
        return None
    df = extract_data(path)
    for column in ('Ecm', 'Jr'):
        if column not in df.columns:
            raise UnknownLayoutError(f"{path}: no {column!r} column in {list(df.columns)}.")
    return {c: df[c].to_numpy() for c in df.columns}


def _fit_extras(z) -> Dict:
    """
    Fit settings and diagnostics that only newer npz files carry:
    sigma_floor (exp_sigma_floor, mb; NaN if absent), objective
    (fit_objective; 'log' for files written before it existed),
    n_at_bound (parameters at a bound; NaN if not recorded), observable
    (fit_observable: 'exclusive' TALYS channel file or 'binary' first
    emission; 'exclusive' for older files) and rate_source (which saved
    rate read_fit used: 'binary_corrected', 'integrated' or 'astro'; see
    _preferred_rate).
    """
    floor = float(z['exp_sigma_floor']) if 'exp_sigma_floor' in z.files else np.nan
    objective = str(z['fit_objective']) if 'fit_objective' in z.files else 'log'
    observable = str(z['fit_observable']) if 'fit_observable' in z.files else 'exclusive'
    if 'at_lower_bound' in z.files and 'at_upper_bound' in z.files:
        n_bound = float(np.sum(np.asarray(z['at_lower_bound'], bool) | np.asarray(z['at_upper_bound'], bool)))
    else:
        n_bound = np.nan
    return {'sigma_floor': floor, 'objective': objective, 'n_at_bound': n_bound,
            'observable': observable, 'rate_source': _preferred_rate(z)[0]}


def _preferred_rate(z):
    """
    (name, rate on the x_rate grid) for the rate a fit npz should be judged
    by: the key named by fit_rate_primary, else fit_rate_integrated (the
    rate integrated from the fitted cross section), else y_best_rate
    ('astro'). Older files have only y_best_rate, TALYS's astrorate.
    """
    shape = np.shape(z['x_rate'])
    keys = ([str(z['fit_rate_primary'])] if 'fit_rate_primary' in z.files else []) + ['fit_rate_integrated']
    for key in keys:
        if key in z.files and key.startswith('fit_rate_'):
            y = np.asarray(z[key], float)
            if y.size and y.shape == shape:
                return key[len('fit_rate_'):], y
    return 'astro', np.asarray(z['y_best_rate'], float)


def read_fit(path, t9s: Iterable[float]) -> Dict:
    """
    Fitted TALYS rate at each T9 and the lowest fitted energy from a
    talys_opt npz. The rate is the npz's primary rate (fit_rate_primary,
    e.g. the binary-corrected TALYS rate), else fit_rate_integrated (the
    Maxwellian integral of the fitted cross section), else y_best_rate.
    Returns {'status', 'fit': {T9: rate}, 'e_lo', 'chi2', 'sigma_floor',
    'objective', 'n_at_bound', 'observable', 'rate_source'} (the last five
    from _fit_extras); status is 'ok', 'unreadable' (the npz cannot be
    loaded or lacks a key) or 'no_rate' (empty rate table).
    """
    t9s = tuple(t9s)
    empty = {'fit': {t: np.nan for t in t9s}, 'e_lo': np.nan, 'chi2': np.nan,
             'sigma_floor': np.nan, 'objective': '', 'n_at_bound': np.nan,
             'observable': '', 'rate_source': ''}
    try:
        with np.load(path, allow_pickle=False) as z:
            x = np.asarray(z['x_rate'], float)
            y = _preferred_rate(z)[1]
            xe, ye = np.asarray(z['x_exp'], float), np.asarray(z['y_exp'], float)
            lo = float(z['e_fit_min'])
            hi = float(z['e_fit_max']) if 'e_fit_max' in z.files else np.inf
            floor = float(z['exp_sigma_floor']) if 'exp_sigma_floor' in z.files else 0.0
            width = float(z['bin_width']) if 'bin_width' in z.files else float(np.median(np.diff(xe)))
            chi2 = float(z['chi2'])
            extras = _fit_extras(z)
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        return {'status': f'unreadable: {type(exc).__name__}', **empty}
    if x.size == 0:
        return {'status': 'no_rate', **empty, **extras}
    if not np.isfinite(hi) or hi <= 0:
        hi = np.inf
    floor = floor if floor > 0 else DATA_FLOOR_MB
    used = np.flatnonzero((ye > floor) & (xe >= lo) & (xe <= hi))
    e_lo = float(xe[used[0]] - width / 2) if used.size else np.nan
    return {'status': 'ok', 'fit': _at_temperatures(x, y, t9s), 'e_lo': e_lo, 'chi2': chi2, **extras}


def read_x0_rates(path, t9s: Iterable[float]) -> Dict[str, Dict[float, float]]:
    """
    No-fit TALYS baseline rates (TALYS at the \\opt x0, one per target) from a
    CSV with a 'target' column and one 'x0_<T9>' column per temperature
    (other columns are ignored). Returns {target: {T9: rate}}; NaN where a
    temperature has no column. Raises UnknownLayoutError without 'target'.
    """
    import csv
    t9s = tuple(t9s)
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh))
    if not rows or 'target' not in rows[0]:
        raise UnknownLayoutError(f"{path}: expected a 'target' column and x0_<T9> columns.")
    columns = {}
    for name in rows[0]:
        if name.startswith('x0_'):
            try:
                columns[float(name[3:])] = name
            except ValueError:
                continue
    out = {}
    for r in rows:
        rates = {}
        for t in t9s:
            match = [c for tt, c in columns.items() if abs(tt - t) < T9_TOLERANCE]
            v = float(r[match[0]]) if match and r[match[0]] not in ('', None) else np.nan
            rates[t] = v if np.isfinite(v) and v > 0 else np.nan
        out[r['target']] = rates
    return out
