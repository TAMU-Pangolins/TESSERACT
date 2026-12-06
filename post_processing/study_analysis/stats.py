"""
Log-space ensemble statistics for fit-versus-truth studies.

Every rate comparison is made on ln(rate): ratios are reported as factors
(exp of a log-space percentile), never as log10 values or bare medians.

Definitions (n runs; optional ``groups`` = one target label per run):

* fit/truth quantiles: exp of the 16/50/84 % percentiles of ln(fit/truth).
* skill = 1 - Var[ln(fit/truth)] / Var[ln truth].  Skill 1 means the fit
  follows the run-to-run truth exactly (up to a constant bias); 0 means it
  does no better than a constant; < 0 means worse than a constant.
* corr = Pearson correlation of ln fit with ln truth.
* captured share (primary) = least-squares slope of ln(fit2/fit0) on
  ln(truth2/truth0) through the origin, over paired runs (arm 2 vs arm 0 on
  the same ladder). A fit that does not move scores 0, full capture 1. Runs
  whose truth does not move carry no weight, so it stays stable when most runs
  have no cluster contribution.
* captured_share_median = median ln(fit2/fit0) / median ln(truth2/truth0);
  NaN unless |median ln(truth2/truth0)| >= ln 1.1 (it blows up as the median
  truth shift approaches 0). The pre-2026-12 definition
  median[(fit2/fit0)/(truth2/truth0)] is kept only as ``legacy_ratio_share``.

Pooling over targets (``groups`` = target labels): the share, skill and corr
are the equal-weight mean over targets of the per-target value, so each target
counts once whatever its number of runs; shift factors are the geometric mean
(mean of the per-target ln). A median over 4-7 targets jumps between near-tied
targets under resampling, so its percentile CI can miss the estimate; a
precision-weighted mean would hand all the weight to a target whose fit never
moves (14O). The CI is the stratified run bootstrap, conditional on these
targets; the *_target_min/max columns give the target-to-target spread.
``skill_runweighted``/``corr_runweighted``
keep the within-target pooled form (values centred per target, then pooled),
in which a target weighs by its truth variance times its run count.

Bootstrap CIs resample runs with replacement, within each group (stratified),
and jointly across all arrays passed together (so paired quantities stay
paired). The interval is the 16-84 % percentile interval (68 %).
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sps

PERCENTILES = (16.0, 50.0, 84.0)
CI_PERCENTILES = (16.0, 84.0)
DEFAULT_N_BOOT = 1000


def log_values(values) -> np.ndarray:
    """ln of each value; NaN where the value is missing, non-finite or <= 0."""
    a = np.asarray(values, dtype=float)
    out = np.full(a.shape, np.nan)
    good = np.isfinite(a) & (a > 0)
    out[good] = np.log(a[good])
    return out


def finite_mask(*arrays) -> np.ndarray:
    """True where every array is finite (rows usable for a paired statistic)."""
    mask = np.ones(np.asarray(arrays[0]).shape, dtype=bool)
    for a in arrays:
        mask &= np.isfinite(np.asarray(a, dtype=float))
    return mask


def _demean(x: np.ndarray, groups: Optional[np.ndarray]) -> np.ndarray:
    """Centre x (..., n) on its mean along the last axis, separately per group."""
    if groups is None:
        return x - x.mean(axis=-1, keepdims=True)
    out = np.empty_like(x)
    for g in np.unique(groups):
        cols = groups == g
        out[..., cols] = x[..., cols] - x[..., cols].mean(axis=-1, keepdims=True)
    return out


def _has_spread(centred: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """False where centred values are zero up to rounding (e.g. a fit identical in every run)."""
    scale = np.max(np.abs(raw), axis=-1) + 1.0
    return np.max(np.abs(centred), axis=-1) > 1e-12 * scale


# ── statistics on (..., n) log arrays; all reduce the last axis ─────────────
def log_quantile_factor(ln_x: np.ndarray, q: float, groups=None) -> np.ndarray:
    """exp of the q-th percentile of ln_x (a factor)."""
    return np.exp(np.percentile(ln_x, q, axis=-1))


def frac_within_factor(ln_x: np.ndarray, factor: float = 2.0, groups=None) -> np.ndarray:
    """Fraction of runs with |ln x| < ln(factor)."""
    return np.mean(np.abs(ln_x) < np.log(factor), axis=-1)


def skill_score(ln_fit: np.ndarray, ln_truth: np.ndarray, groups=None) -> np.ndarray:
    """1 - Var[ln(fit/truth)] / Var[ln truth] (within-group when groups given)."""
    d = _demean(ln_fit - ln_truth, groups)
    t = _demean(ln_truth, groups)
    num = np.sum(d * d, axis=-1)
    den = np.sum(t * t, axis=-1)
    ok = _has_spread(t, ln_truth)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(ok, 1.0 - num / np.where(ok, den, 1.0), np.nan)


def log_correlation(ln_fit: np.ndarray, ln_truth: np.ndarray, groups=None) -> np.ndarray:
    """Pearson correlation of ln fit with ln truth; NaN if either has no spread."""
    f = _demean(ln_fit, groups)
    t = _demean(ln_truth, groups)
    den = np.sqrt(np.sum(f * f, axis=-1) * np.sum(t * t, axis=-1))
    ok = _has_spread(f, ln_fit) & _has_spread(t, ln_truth)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(ok, np.sum(f * t, axis=-1) / np.where(ok, den, 1.0), np.nan)


MIN_LN_TRUTH_SHIFT = np.log(1.1)


def captured_share_slope(ln_fit_shift: np.ndarray, ln_truth_shift: np.ndarray, groups=None) -> np.ndarray:
    """Slope of ln(fit2/fit0) on ln(truth2/truth0) through the origin; NaN if no truth moves."""
    num = np.sum(ln_fit_shift * ln_truth_shift, axis=-1)
    den = np.sum(ln_truth_shift * ln_truth_shift, axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def captured_share_median(ln_fit_shift: np.ndarray, ln_truth_shift: np.ndarray, groups=None,
                          min_ln_shift: float = MIN_LN_TRUTH_SHIFT) -> np.ndarray:
    """median ln(fit2/fit0) / median ln(truth2/truth0); NaN unless |median truth shift| >= min."""
    num = np.median(ln_fit_shift, axis=-1)
    den = np.median(ln_truth_shift, axis=-1)
    ok = np.abs(den) >= min_ln_shift
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(ok, num / np.where(ok, den, 1.0), np.nan)


def per_group_mean(stat: Callable) -> Callable:
    """
    Pooled form of a statistic: the equal-weight mean over groups of the
    per-group value, so each target counts once. With one group it is the
    statistic itself.
    """
    def pooled(*arrays, groups=None):
        if groups is None or np.unique(groups).size == 1:
            return stat(*arrays)
        values = np.stack([stat(*(a[..., groups == g] for a in arrays)) for g in np.unique(groups)], axis=-1)
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)    # all-NaN slices -> NaN
            return np.nanmean(values, axis=-1)
    return pooled


def per_group_range(stat: Callable, arrays, groups) -> Tuple[float, float]:
    """(min, max) of the per-group values: the target-to-target spread behind a pooled row."""
    if groups is None or np.unique(groups).size == 1:
        return np.nan, np.nan
    values = np.array([float(stat(*(np.asarray(a)[np.asarray(groups) == g] for a in arrays)))
                       for g in np.unique(groups)])
    values = values[np.isfinite(values)]
    return (float(values.min()), float(values.max())) if values.size else (np.nan, np.nan)


def legacy_ratio_share(ln_fit_shift: np.ndarray, ln_truth_shift: np.ndarray, groups=None) -> np.ndarray:
    """Legacy: median of (fit2/fit0)/(truth2/truth0). A non-moving fit scores 1/truth shift, not 0."""
    return np.exp(np.median(ln_fit_shift - ln_truth_shift, axis=-1))


def per_run_log_share(ln_fit_shift, ln_truth_shift, min_truth_shift: float = 1.1) -> np.ndarray:
    """Per-run ln(fs)/ln(ts), only for runs whose truth moved by at least min_truth_shift (either way)."""
    fs = np.asarray(ln_fit_shift, dtype=float)
    ts = np.asarray(ln_truth_shift, dtype=float)
    keep = finite_mask(fs, ts) & (np.abs(ts) >= np.log(min_truth_shift))
    return fs[keep] / ts[keep]


# ── bootstrap ────────────────────────────────────────────────────────────────
def stratified_indices(groups: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n) resampling indices; column k is always drawn from k's own group."""
    groups = np.asarray(groups)
    idx = np.empty((n_boot, groups.size), dtype=np.intp)
    for g in np.unique(groups):
        cols = np.flatnonzero(groups == g)
        idx[:, cols] = rng.choice(cols, size=(n_boot, cols.size), replace=True)
    return idx


def _interval(boot: np.ndarray) -> Tuple[float, float, float]:
    """(ci16, ci84, fraction of finite replicates); the interval uses the finite ones only."""
    boot = np.asarray(boot, dtype=float)
    finite = boot[np.isfinite(boot)]
    frac = finite.size / boot.size if boot.size else np.nan
    if finite.size == 0:
        return np.nan, np.nan, frac
    lo, hi = np.percentile(finite, CI_PERCENTILES)
    return float(lo), float(hi), frac


def bootstrap(statistics: Dict[str, Callable], arrays: Sequence, groups=None,
              n_boot: int = DEFAULT_N_BOOT,
              rng: Optional[np.random.Generator] = None) -> Dict[str, Tuple[float, float, float]]:
    """
    Paired, stratified percentile bootstrap of several statistics at once.

    ``arrays`` share one run axis and are resampled with the same indices
    (paired); each statistic is called as ``f(*arrays, groups=groups)`` on
    (n,) arrays for the estimate and on (n_boot, n) arrays for the replicates.
    Returns {name: (estimate, ci16, ci84)}; CIs are NaN with fewer than 2 runs.
    Also {name + '_boot_finite': (fraction of finite replicates, nan, nan)}:
    a statistic that is undefined in some replicates (e.g. a share whose truth
    shift crosses 0) has its CI from the finite ones only, so check this.
    """
    arrays = [np.asarray(a, dtype=float) for a in arrays]
    n = arrays[0].size
    nan3 = (np.nan, np.nan, np.nan)
    if n == 0:
        return {**{name: nan3 for name in statistics}, **{f'{name}_boot_finite': nan3 for name in statistics}}
    groups = np.zeros(n, dtype=int) if groups is None else np.asarray(groups)
    out = {name: (float(f(*arrays, groups=groups)), np.nan, np.nan) for name, f in statistics.items()}
    out.update({f'{name}_boot_finite': nan3 for name in statistics})
    if n < 2 or n_boot <= 0:
        return out
    rng = np.random.default_rng() if rng is None else rng
    idx = stratified_indices(groups, n_boot, rng)
    resampled = [a[idx] for a in arrays]
    for name, f in statistics.items():
        lo, hi, frac = _interval(f(*resampled, groups=groups))
        out[name] = (out[name][0], lo, hi)
        out[f'{name}_boot_finite'] = (frac, np.nan, np.nan)
    return out


def ratio_of_medians(ln_a, ln_b, groups_a=None, groups_b=None, n_boot: int = DEFAULT_N_BOOT,
                     rng: Optional[np.random.Generator] = None) -> Tuple[float, float, float]:
    """
    Unpaired comparison: exp(median ln a - median ln b) with independent
    (stratified) bootstrap resampling of the two samples. Use this, not a
    median of per-run ratios, when the two arms do not share ladders.
    """
    a = np.asarray(ln_a, dtype=float)
    b = np.asarray(ln_b, dtype=float)
    ka, kb = np.isfinite(a), np.isfinite(b)
    ga = np.zeros(a.size, int) if groups_a is None else np.asarray(groups_a)
    gb = np.zeros(b.size, int) if groups_b is None else np.asarray(groups_b)
    a, ga, b, gb = a[ka], ga[ka], b[kb], gb[kb]
    if a.size == 0 or b.size == 0:
        return np.nan, np.nan, np.nan
    est = float(np.exp(np.median(a) - np.median(b)))
    if a.size < 2 or b.size < 2 or n_boot <= 0:
        return est, np.nan, np.nan
    rng = np.random.default_rng() if rng is None else rng
    boot = np.exp(np.median(a[stratified_indices(ga, n_boot, rng)], axis=-1)
                  - np.median(b[stratified_indices(gb, n_boot, rng)], axis=-1))
    return (est, *_interval(boot)[:2])


def paired_ratio(ln_a, ln_b, groups=None, n_boot: int = DEFAULT_N_BOOT,
                 rng: Optional[np.random.Generator] = None) -> Dict[str, Tuple[float, float, float]]:
    """Paired comparison: 16/50/84 % factors of the per-run ratio a/b, each with a bootstrap CI."""
    a = np.asarray(ln_a, dtype=float)
    b = np.asarray(ln_b, dtype=float)
    keep = finite_mask(a, b)
    g = None if groups is None else np.asarray(groups)[keep]
    stats_ = {f'p{q:g}': (lambda d, groups, q=q: log_quantile_factor(d, q)) for q in PERCENTILES}
    return bootstrap(stats_, [a[keep] - b[keep]], groups=g, n_boot=n_boot, rng=rng)


def median_factor(ln_x, groups=None, n_boot: int = DEFAULT_N_BOOT,
                  rng: Optional[np.random.Generator] = None) -> Tuple[float, float, float]:
    """exp(median ln x) over the finite runs with a stratified bootstrap CI: (estimate, ci16, ci84)."""
    ln_x = np.asarray(ln_x, dtype=float)
    keep = np.isfinite(ln_x)
    g = None if groups is None else np.asarray(groups)[keep]
    res = bootstrap({'m': lambda x, groups: log_quantile_factor(x, 50.0)}, [ln_x[keep]],
                    groups=g, n_boot=n_boot, rng=rng)
    return res['m']


def fit_truth_summary(fit, truth, groups=None, n_boot: int = DEFAULT_N_BOOT,
                      rng: Optional[np.random.Generator] = None) -> Dict[str, Tuple[float, float, float]]:
    """
    fit/truth quantiles (p16, p50, p84), frac_within_x2, skill and corr for
    paired (fit, truth) rates, each with a stratified bootstrap CI. Runs with
    a missing or non-positive rate on either side are dropped; ``n`` is the
    number used. With several groups the quantiles are over all runs, skill
    and corr are means of the per-group values (skill_target_min/max give
    their spread), and skill_runweighted / corr_runweighted are the
    within-group pooled forms.
    """
    lf, lt = log_values(fit), log_values(truth)
    keep = finite_mask(lf, lt)
    g = None if groups is None else np.asarray(groups)[keep]
    stats_ = {f'p{q:g}': (lambda f, t, groups, q=q: log_quantile_factor(f - t, q)) for q in PERCENTILES}
    stats_['frac_within_x2'] = lambda f, t, groups: frac_within_factor(f - t, 2.0)
    stats_['skill'] = per_group_mean(skill_score)
    stats_['corr'] = per_group_mean(log_correlation)
    stats_['skill_runweighted'] = skill_score
    stats_['corr_runweighted'] = log_correlation
    out = bootstrap(stats_, [lf[keep], lt[keep]], groups=g, n_boot=n_boot, rng=rng)
    out['n'] = (int(keep.sum()), np.nan, np.nan)
    lo, hi = per_group_range(skill_score, [lf[keep], lt[keep]], g)
    out['skill_target_min'], out['skill_target_max'] = (lo, np.nan, np.nan), (hi, np.nan, np.nan)
    return out


def shift_summary(fit0, fit2, truth0, truth2, groups=None, n_boot: int = DEFAULT_N_BOOT,
                  rng: Optional[np.random.Generator] = None,
                  min_truth_shift: float = 1.1) -> Dict[str, Tuple[float, float, float]]:
    """
    Paired arm-0 -> arm-2 shifts (same runs, same ladders): truth shift and
    fit shift factors (medians), captured share (slope through the origin),
    captured_share_median (guarded ratio of medians), legacy ratio share and
    fit/truth in both arms, all with a paired stratified bootstrap CI. With
    several groups shares are the mean over groups of the per-group value and
    factors the geometric mean; captured_share_target_min/max give the spread
    of the per-group slopes. Also the 16/50/84 % of the per-run log share over all runs
    whose truth moved by at least ``min_truth_shift`` (no CI; ``n_share_runs``
    gives the count).
    """
    lf0, lf2, lt0, lt2 = (log_values(x) for x in (fit0, fit2, truth0, truth2))
    keep = finite_mask(lf0, lf2, lt0, lt2)
    g = None if groups is None else np.asarray(groups)[keep]
    fs, ts = lf2[keep] - lf0[keep], lt2[keep] - lt0[keep]
    r0, r2 = lf0[keep] - lt0[keep], lf2[keep] - lt2[keep]
    def exp_median(i):     # factor: geometric mean over groups of the per-group median
        pooled = per_group_mean(lambda *a: np.median(a[i], axis=-1))
        return lambda *a, groups: np.exp(pooled(*a, groups=groups))
    def share(f):
        return per_group_mean(lambda fs_, ts_, *_: f(fs_, ts_))
    def log_legacy(fs_, ts_):
        return np.log(legacy_ratio_share(fs_, ts_))
    stats_ = {'truth_shift': exp_median(1), 'fit_shift': exp_median(0),
              'fit_truth_arm0': exp_median(2), 'fit_truth_arm2': exp_median(3),
              'captured_share': share(captured_share_slope),
              'captured_share_median': share(captured_share_median),
              'legacy_ratio_share': lambda *a, groups: np.exp(share(log_legacy)(*a, groups=groups))}
    out = bootstrap(stats_, [fs, ts, r0, r2], groups=g, n_boot=n_boot, rng=rng)
    lo, hi = per_group_range(captured_share_slope, [fs, ts], g)
    out['captured_share_target_min'], out['captured_share_target_max'] = (lo, np.nan, np.nan), (hi, np.nan, np.nan)
    per_run = per_run_log_share(fs, ts, min_truth_shift)
    out['n'] = (int(keep.sum()), np.nan, np.nan)
    out['n_share_runs'] = (int(per_run.size), np.nan, np.nan)
    for q in PERCENTILES:
        out[f'per_run_share_p{q:g}'] = (float(np.percentile(per_run, q)) if per_run.size else np.nan, np.nan, np.nan)
    return out


# ── completion / selection ─────────────────────────────────────────────────
def failure_vs_physics(completed, failed, test: str = 'ks') -> float:
    """
    Two-sample p-value comparing a truth property of runs whose fit completed
    with runs whose fit failed: ``test='ks'`` (Kolmogorov-Smirnov, the
    default; sees selection in the tails as well as a shift) or ``'mw'``
    (two-sided Mann-Whitney; location only). NaN if either set is empty;
    1.0 if every value is identical (no information to separate them).
    A small p means the failures are selected on the physics (biasing the
    completed-run statistics), not random.
    """
    a = np.asarray(completed, dtype=float)
    b = np.asarray(failed, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return np.nan
    if np.ptp(np.concatenate([a, b])) == 0:
        return 1.0
    if test == 'ks':
        return float(sps.ks_2samp(a, b).pvalue)
    if test == 'mw':
        return float(sps.mannwhitneyu(a, b, alternative='two-sided').pvalue)
    raise ValueError(f"Unknown test {test!r}; use 'ks' or 'mw'.")
