#!/usr/bin/env python3
"""
Summary tables of a fit-versus-truth study from the CSVs written by extract.py.

Outputs (in --out):
  completion.csv       per (target, setting, arm): truth runs (and truncated,
                       failed truths), completed fits, fits with no npz (not
                       yet run or crashed without output: the files cannot tell
                       these apart) and unreadable npz files, and the
                       failure-vs-physics test: KS p (primary, Bonferroni over
                       the properties tested) and Mann-Whitney p (secondary) of
                       ln truth, top-component share and the dominant-cluster
                       flag at --t9-ref, failed vs completed runs
  fit_truth.csv        per (target | pooled, arm, setting, T9): fit/truth
                       16/50/84 % factors, fraction within x2, skill and corr,
                       each with a bootstrap 68 % CI; x0/truth (no-fit TALYS
                       baseline, with --x0) and the fraction of fits with a
                       parameter at a bound
  truth_spread.csv     per (target, arm, T9): truth-rate 16/50/84 % with CIs
  cluster_effect.csv   truly paired cl0 -> cl<N> arms on the same ladder: truth
                       and fit shifts, captured share (slope through the
                       origin), captured_share_median (guarded), legacy ratio
                       share, per run-group none/minor/dominant (cluster share
                       of the truth rate < 0.1 / 0.1-0.5 / >= 0.5), and a
                       share_flag
  arm_comparisons.csv  arm vs arm for the truth and for fit/truth; 'paired'
                       comparisons give the per-run ratio, 'unpaired' ones
                       (different ladders) the ratio of medians
  floor_systematics.csv  per (target | pooled, arm, setting family, T9,
                       exp_sigma_floor) for settings differing only in their
                       _sig token: fit/truth, skill, x0/truth (with --x0) and
                       the paired fit/fit at the lowest floor, with CIs (floor.py;
                       plot with python -m post_processing.study_analysis.floor)
  summary.md           completion flags and the headline settings

Definitions are in stats.py and pairing.py. Pooled rows use the --pool
targets and a bootstrap stratified by target. Shares, skill and corr in pooled
rows are the equal-weight mean over targets of the per-target value (each
target counts once; shift factors the geometric mean), with the per-target
min and max alongside; pooled fit/truth quantiles are over all runs.

Usage (from the repository root):
    python -m post_processing.study_analysis.analyse --in DIR --out DIR \\
        [--n-boot 1000] [--seed 0] [--t9-ref 1.0] [--headline dE0.2_Emin0_Emaxnone_sig1e-2 ...]
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from post_processing.study_analysis import floor, pairing, readers, stats

CLASS_EDGES = (0.1, 0.5)
GROUPS = ('all', 'none', 'minor', 'dominant')
P_SELECTION = 0.05
MIN_SHARE_RUNS = 5
SHARE_DISAGREE_REL = 0.25     # median vs slope share: tolerance max(CI width, this x |slope|)
MIN_FAILURES_TESTED = 10      # fewer failed runs: KS has no power, label 'underpowered'
PROPERTIES = ('ln_truth', 'top', 'dominant')


def classify(f_cl: float) -> str:
    """none (< 0.1), minor (0.1-0.5) or dominant (>= 0.5) cluster share of the truth rate."""
    if not np.isfinite(f_cl) or f_cl < CLASS_EDGES[0]:
        return 'none'
    return 'minor' if f_cl < CLASS_EDGES[1] else 'dominant'


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.5g}" if np.isfinite(value) else "nan"
    return str(value)


class Study:
    """The three per-run CSVs, indexed for lookup."""

    def __init__(self, in_dir):
        in_dir = Path(in_dir)
        truth_rows = self._read(in_dir / 'truth.csv')
        self.t9s = tuple(float(c[len('truth_'):]) for c in truth_rows[0] if c.startswith('truth_')) if truth_rows else ()
        self.truth, self.top, self.seed = {}, {}, {}
        self.truth_failed = set()     # truncated RatesMC.out: a failed truth, not a run
        for r in truth_rows:
            key = (r['arm'], r['target'], int(r['run']))
            if r.get('layout') == 'truncated':
                self.truth_failed.add(key)
                continue
            self.truth[key] = {t: _float(r[f'truth_{t:g}']) for t in self.t9s}
            self.top[key] = {t: _float(r.get(f'top_{t:g}')) for t in self.t9s}
            self.seed[key] = r['seed']
        self.fit, self.status = {}, {}
        self.sigma_floor, self.objective, self.n_at_bound = {}, {}, {}   # absent in older fits.csv
        self.observable, self.rate_source = {}, {}                       # absent in older fits.csv
        for r in self._read(in_dir / 'fits.csv'):
            key = (r['arm'], r['target'], r['setting'], int(r['run']))
            self.status[key] = r.get('status', 'ok')
            self.fit[key] = {t: _float(r[f'fit_{t:g}']) for t in self.t9s}
            self.sigma_floor[key] = _float(r.get('sigma_floor'))
            self.objective[key] = r.get('objective') or 'log'
            self.n_at_bound[key] = _float(r.get('n_at_bound'))
            self.observable[key] = r.get('observable') or 'exclusive'
            self.rate_source[key] = r.get('rate_source') or 'astro'
        self.f_cl = defaultdict(lambda: {t: 0.0 for t in self.t9s})
        self.has_states = set()
        for r in self._read(in_dir / 'states.csv'):
            self.has_states.add((r['arm'], r['target']))
            if r['match'] == 'none':
                continue
            key = (r['arm'], r['target'], int(r['run']))
            for t in self.t9s:
                v = _float(r[f'f_{t:g}'])
                if np.isfinite(v):
                    self.f_cl[key][t] += v
        self.arms = sorted({k[0] for k in self.truth} | {k[0] for k in self.fit}, key=self._arm_order(truth_rows))
        self.targets = list(dict.fromkeys([k[1] for k in self.truth] + [k[1] for k in self.fit]))
        self.settings = defaultdict(list)    # arm -> settings seen for any target
        for (a, _, s, _) in self.fit:
            if s not in self.settings[a]:
                self.settings[a].append(s)
        self.runs = sorted({k[2] for k in self.truth})

    @staticmethod
    def _read(path):
        if not Path(path).exists():
            return []
        with open(path, newline='') as fh:
            return list(csv.DictReader(fh))

    @staticmethod
    def _arm_order(rows):
        order = list(dict.fromkeys(r['arm'] for r in rows))
        return lambda a: (order.index(a) if a in order else len(order), a)

    def completed(self, arm, target, setting, run) -> bool:
        return self.status.get((arm, target, setting, run)) == 'ok'

    def paired_runs(self, a, b, target):
        """Runs with a truth row in both arms and the same (non-empty) seed; plus the seed-mismatch count."""
        runs, bad = [], 0
        for j in self.runs:
            ka, kb = (a, target, j), (b, target, j)
            if ka in self.truth and kb in self.truth:
                if self.seed[ka] and self.seed[ka] == self.seed[kb]:
                    runs.append(j)
                else:
                    bad += 1
        return runs, bad


def _row_values(result, names):
    out = []
    for name in names:
        out += list(result[name])
    return out


def _ci_header(names):
    return [h for n in names for h in (n, f'{n}_ci16', f'{n}_ci84')]


def completion_table(study, t9_ref, threshold):
    rows = []
    for target in study.targets:
        for arm in study.arms:
            truth_runs = [j for j in study.runs if (arm, target, j) in study.truth]
            for setting in study.settings[arm]:
                done = [j for j in truth_runs if study.completed(arm, target, setting, j)]
                failed = [j for j in truth_runs if not study.completed(arm, target, setting, j)]
                bad_status = sum(1 for j in failed if (arm, target, setting, j) in study.status)
                no_npz = len(failed) - bad_status
                truth_failed = sum(1 for (a, tg, _) in study.truth_failed if (a, tg) == (arm, target))
                orphans = sum(1 for (a, tg, s, j) in study.status
                              if (a, tg, s) == (arm, target, setting) and (a, tg, j) not in study.truth)
                def prop(runs, kind):
                    if kind == 'ln_truth':
                        return stats.log_values([study.truth[(arm, target, j)][t9_ref] for j in runs])
                    if kind == 'top':
                        return np.array([study.top[(arm, target, j)][t9_ref] for j in runs], float)
                    return np.array([float(study.f_cl[(arm, target, j)][t9_ref] >= CLASS_EDGES[1]) for j in runs])
                p = {(k, test): stats.failure_vs_physics(prop(done, k), prop(failed, k), test)
                     for k in PROPERTIES for test in ('ks', 'mw')}
                if (arm, target) not in study.has_states:
                    p[('dominant', 'ks')] = p[('dominant', 'mw')] = np.nan
                n = len(truth_runs)
                completion = len(done) / n if n else np.nan
                finite_p = [p[(k, 'ks')] for k in PROPERTIES if np.isfinite(p[(k, 'ks')])]
                if n == 0:
                    flag = 'no_truth'
                elif not done:
                    flag = 'no_fits'
                elif completion >= threshold:
                    flag = 'complete'
                elif finite_p and min(finite_p) < P_SELECTION / len(finite_p):   # Bonferroni
                    flag = 'selected'
                elif finite_p and len(failed) < MIN_FAILURES_TESTED:
                    flag = 'underpowered'
                elif finite_p:
                    flag = 'random_failures'
                else:
                    flag = 'untested'
                if flag in ('selected', 'underpowered', 'random_failures', 'untested') and no_npz:
                    flag += ':missing_or_crashed'    # no npz: not yet run and crashed look the same
                rows.append([target, setting, arm, n, truth_failed, len(done), len(failed), no_npz, bad_status,
                             orphans, completion] + [p[(k, 'ks')] for k in PROPERTIES]
                            + [p[(k, 'mw')] for k in PROPERTIES] + [flag])
    header = (['target', 'setting', 'arm', 'n_truth', 'n_truth_truncated', 'n_completed', 'n_failed',
               'n_failed_no_npz', 'n_failed_unreadable', 'n_fit_without_truth', 'completion']
              + [f'p_ks_{k}' for k in ('ln_truth', 'top_share', 'dominant_cluster')]
              + [f'p_mw_{k}' for k in ('ln_truth', 'top_share', 'dominant_cluster')] + ['flag'])
    return header, rows


def _pool_label(pool):
    return 'pooled:' + '+'.join(pool)


def fit_truth_table(study, pool, t9s, n_boot, rng, completion_flags, x0=None):
    names = ['p16', 'p50', 'p84', 'frac_within_x2', 'skill', 'corr', 'skill_runweighted', 'corr_runweighted']
    rows = []
    for arm in study.arms:
        for setting in study.settings[arm]:
            for t in t9s:
                cells = []
                for target in study.targets:
                    runs = [j for j in study.runs if (arm, target, j) in study.truth
                            and study.completed(arm, target, setting, j)]
                    cells.append((target, [target] * len(runs), runs))
                pooled = [(tg, g, r) for tg, g, r in cells if tg in pool and r]
                pooled_targets = [tg for tg, _, _ in pooled]
                if pooled:
                    cells.append((_pool_label(pooled_targets),
                                  sum((g for _, g, _ in pooled), []), sum((r for _, _, r in pooled), [])))
                for label, groups, runs in cells:
                    targets = groups if label.startswith('pooled:') else None
                    fit = [study.fit[(arm, g, setting, j)][t] for g, j in zip(groups, runs)]
                    tru = [study.truth[(arm, g, j)][t] for g, j in zip(groups, runs)]
                    res = stats.fit_truth_summary(fit, tru, groups=targets, n_boot=n_boot, rng=rng)
                    if x0 is not None and runs:
                        base = [x0.get(g, {}).get(t, np.nan) for g in groups]
                        x0_truth = stats.median_factor(stats.log_values(base) - stats.log_values(tru),
                                                     targets, n_boot, rng)
                    else:
                        x0_truth = (np.nan, np.nan, np.nan)
                    bound = np.array([study.n_at_bound.get((arm, g, setting, j), np.nan)
                                      for g, j in zip(groups, runs)], float)
                    bound = bound[np.isfinite(bound)]
                    flags = ([completion_flags.get((tg, setting, arm), '') for tg in pooled_targets]
                             if targets is not None else [completion_flags.get((label, setting, arm), '')])
                    flag = 'complete' if all(f == 'complete' for f in flags) else '/'.join(sorted(set(flags)))
                    rows.append([label, arm, setting, t, res['n'][0], flag] + _row_values(res, names)
                                + [res['skill_boot_finite'][0], res['skill_target_min'][0], res['skill_target_max'][0]]
                                + list(x0_truth) + [float(np.mean(bound > 0)) if bound.size else np.nan])
    return (['target', 'arm', 'setting', 'T9', 'n', 'completion_flag'] + _ci_header(names)
            + ['skill_boot_finite', 'skill_target_min', 'skill_target_max']
            + _ci_header(['x0_truth']) + ['frac_at_bound'], rows)


def truth_spread_table(study, t9s, n_boot, rng):
    names = ['p16', 'p50', 'p84']
    rows = []
    for target in study.targets:
        for arm in study.arms:
            for t in t9s:
                ln = stats.log_values([study.truth[(arm, target, j)][t] for j in study.runs
                                       if (arm, target, j) in study.truth])
                ln = ln[np.isfinite(ln)]
                res = stats.bootstrap({f'p{q:g}': (lambda x, groups, q=q: stats.log_quantile_factor(x, q))
                                       for q in stats.PERCENTILES}, [ln], n_boot=n_boot, rng=rng)
                spread = np.sqrt(res['p84'][0] / res['p16'][0]) if ln.size else np.nan
                rows.append([target, arm, t, ln.size] + _row_values(res, names) + [spread])
    return ['target', 'arm', 'T9', 'n'] + _ci_header(names) + ['spread_factor'], rows


def _without_cl(arm):
    return '_'.join(t for t in arm.lower().split('_') if not re.match(r'^cl\d+$', t))


def cluster_pairs(study, overrides):
    """(cl0 arm, cl<N> arm) pairs on the same ladder whose names differ only in the cl token."""
    pairs = []
    for a, b in combinations(study.arms, 2):
        ca, cb = pairing.cluster_setting(a), pairing.cluster_setting(b)
        if not (ca and cb) or ca == cb or not pairing.truly_paired(a, b, overrides):
            continue
        if ca != 'cl0' and cb == 'cl0':
            a, b = b, a
        elif ca != 'cl0':
            continue
        if _without_cl(a) == _without_cl(b):
            pairs.append((a, b))
    return pairs


def share_flag(res) -> str:
    """Why a share in this row should not be quoted ('' if none)."""
    flags = []
    lo, hi = res['truth_shift'][1:]
    if res['n'][0] < MIN_SHARE_RUNS:
        flags.append('few_runs')
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 1.0 <= hi:
        flags.append('truth_shift_ci_includes_1')
    median = res['captured_share_median'][0]
    slope, slope_lo, slope_hi = res['captured_share']
    if not np.isfinite(median):
        flags.append('median_share_withheld')
    elif np.isfinite(slope_lo) and np.isfinite(slope_hi):
        # Outside the slope CI by more than one CI width or a quarter of the slope,
        # whichever is larger: a narrow CI alone would flag trivial differences.
        tol = max(slope_hi - slope_lo, SHARE_DISAGREE_REL * abs(slope) if np.isfinite(slope) else 0.0)
        if not slope_lo - tol <= median <= slope_hi + tol:
            flags.append('median_share_disagrees_with_slope')
    return ';'.join(flags)


def cluster_effect_table(study, pool, t9s, n_boot, rng, overrides, min_truth_shift):
    names = ['truth_shift', 'fit_shift', 'captured_share', 'captured_share_median', 'legacy_ratio_share',
             'fit_truth_arm2', 'fit_truth_arm0']
    rows = []
    for a0, a2 in cluster_pairs(study, overrides):
        settings = [s for s in study.settings[a0] if s in study.settings[a2]]
        paired = {tg: study.paired_runs(a0, a2, tg) for tg in study.targets}
        for setting in settings:
            for t in t9s:
                per_target = {}
                for tg in study.targets:
                    runs = [j for j in paired[tg][0] if study.completed(a0, tg, setting, j)
                            and study.completed(a2, tg, setting, j)]
                    per_target[tg] = [(j, classify(study.f_cl[(a2, tg, j)][t])) for j in runs]
                pooled = [tg for tg in study.targets if tg in pool and per_target[tg]]
                labels = [(tg, [tg]) for tg in study.targets] + ([(_pool_label(pooled), pooled)] if pooled else [])
                for label, tgs in labels:
                    for group in GROUPS:
                        sel = [(tg, j) for tg in tgs for j, c in per_target[tg] if group == 'all' or c == group]
                        if not sel:
                            continue
                        g = [tg for tg, _ in sel]
                        res = stats.shift_summary(
                            [study.fit[(a0, tg, setting, j)][t] for tg, j in sel],
                            [study.fit[(a2, tg, setting, j)][t] for tg, j in sel],
                            [study.truth[(a0, tg, j)][t] for tg, j in sel],
                            [study.truth[(a2, tg, j)][t] for tg, j in sel],
                            groups=g, n_boot=n_boot, rng=rng,
                            min_truth_shift=min_truth_shift)
                        seed_bad = sum(paired[tg][1] for tg in tgs)
                        rows.append([label, a0, a2, setting, t, group, res['n'][0], seed_bad, share_flag(res)]
                                    + _row_values(res, names)
                                    + [res['captured_share_target_min'][0], res['captured_share_target_max'][0]]
                                    + [res['captured_share_boot_finite'][0], res['captured_share_median_boot_finite'][0]]
                                    + [res['n_share_runs'][0]] + [res[f'per_run_share_p{q:g}'][0] for q in stats.PERCENTILES])
    header = (['target', 'arm0', 'arm2', 'setting', 'T9', 'group', 'n_paired', 'n_seed_mismatch', 'share_flag']
              + _ci_header(names) + ['captured_share_target_min', 'captured_share_target_max']
              + ['captured_share_boot_finite', 'captured_share_median_boot_finite']
              + ['n_share_runs', 'per_run_share_p16', 'per_run_share_p50', 'per_run_share_p84'])
    return header, rows


def default_comparisons(study):
    """
    Every pair of arms with the same cluster setting (ld1 vs ld2, new vs ref),
    plus every arm without a cl token (e.g. study_emp_ld1) against every other
    arm, so emp is compared with both sf_cl0 and sf_cl2 on its ladder.
    """
    out = []
    for a, b in combinations(study.arms, 2):
        ca, cb = pairing.cluster_setting(a), pairing.cluster_setting(b)
        if ca == cb or ca is None or cb is None:
            out.append((a, b))
    return out


def arm_comparison_table(study, comparisons, t9s, n_boot, rng, overrides):
    rows = []
    for a, b in comparisons:
        label = pairing.pairing_label(a, b, overrides)
        quantities = [('truth', None)] + [('fit_truth', s) for s in study.settings[a] if s in study.settings[b]]
        for target in study.targets:
            for quantity, setting in quantities:
                for t in t9s:
                    def value(arm, j):
                        tr = study.truth.get((arm, target, j), {}).get(t, np.nan)
                        if quantity == 'truth':
                            return tr
                        if not study.completed(arm, target, setting, j):
                            return np.nan
                        return study.fit[(arm, target, setting, j)][t] / tr
                    if label == 'paired':
                        runs, bad = study.paired_runs(a, b, target)
                        la = stats.log_values([value(a, j) for j in runs])
                        lb = stats.log_values([value(b, j) for j in runs])
                        res = stats.paired_ratio(la, lb, n_boot=n_boot, rng=rng)
                        n_pair = int(stats.finite_mask(la, lb).sum())
                        rows.append([target, quantity, setting or '', t, a, b, label, n_pair, n_pair, bad,
                                     *res['p50'], res['p16'][0], res['p84'][0]])
                    else:
                        la = stats.log_values([value(a, j) for j in study.runs])
                        lb = stats.log_values([value(b, j) for j in study.runs])
                        res = stats.ratio_of_medians(la, lb, n_boot=n_boot, rng=rng)
                        rows.append([target, quantity, setting or '', t, a, b, label,
                                     int(np.isfinite(la).sum()), int(np.isfinite(lb).sum()), '', *res, np.nan, np.nan])
    header = ['target', 'quantity', 'setting', 'T9', 'arm', 'vs_arm', 'pairing', 'n_arm', 'n_vs_arm', 'n_seed_mismatch',
              'ratio', 'ratio_ci16', 'ratio_ci84', 'per_run_p16', 'per_run_p84']
    return header, rows


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(c) for c in r])


def _ci(est, lo, hi, pct=False):
    if not np.isfinite(est):
        return '–'
    k = 100 if pct else 1
    return f"{k * est:.2g} [{k * lo:.2g}, {k * hi:.2g}]" if np.isfinite(lo) else f"{k * est:.2g}"


def _range(row, index):
    lo, hi = row[index['captured_share_target_min']], row[index['captured_share_target_max']]
    return f"{100 * lo:.0f} to {100 * hi:.0f}" if np.isfinite(lo) else '–'


def summary_markdown(completion, fit_truth, cluster, comparisons, headline, t9s, threshold):
    L = ["# Fit-versus-truth study summary", "",
         "Factors with bootstrap 68 % CIs in brackets. Skill = 1 − Var[ln(fit/truth)]/Var[ln truth] "
         "(> 0: the fit tracks the run-to-run truth better than a constant). Captured share = slope of "
         "ln(fit2/fit0) on ln(truth2/truth0) through the origin over paired runs (0 = fit does not move, "
         "1 = full); the median-ratio share is shown for dominant-cluster runs only. Pooled rows: equal-weight "
         "mean over targets of the per-target value, with the range over targets.", ""]
    hc, rc = completion
    ic = {h: k for k, h in enumerate(hc)}
    flagged = [r for r in rc if r[-1].split(':')[0] in ('selected', 'underpowered', 'random_failures', 'untested')]
    no_fits = sorted({(r[0], r[2]) for r in rc if r[-1] == 'no_fits'})
    L += [f"## Completion below {threshold:.0%}", "",
          "`selected` = failed runs differ from completed runs in a truth property (KS p < 0.05 divided by "
          "the number of properties tested): the completed-run statistics are biased. `underpowered` = "
          f"fewer than {MIN_FAILURES_TESTED} failed runs, too few for the test. `random_failures` = "
          "no such evidence. `untested` = no truth property could be compared. `:missing_or_crashed` = some "
          "failed runs have no npz at all; a run not yet done and one that crashed without output cannot "
          "be told apart from the files.", ""]
    if no_fits:
        L += ["No fits at all for some settings of: " + ", ".join(f"{t} {a}" for t, a in no_fits) + ".", ""]
    if flagged:
        L += ["| target | setting | arm | completed / truth | no npz | unreadable | KS p ln truth | KS p top share "
              "| KS p dominant | flag |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in flagged:
            L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[ic['n_completed']]}/{r[ic['n_truth']]} | "
                     f"{r[ic['n_failed_no_npz']]} | {r[ic['n_failed_unreadable']]} | {_fmt(r[ic['p_ks_ln_truth']])} | "
                     f"{_fmt(r[ic['p_ks_top_share']])} | {_fmt(r[ic['p_ks_dominant_cluster']])} | {r[-1]} |")
    else:
        L.append("All cells complete.")
    hf, rf = fit_truth
    L += ["", "## Fit/truth, headline settings", "",
          "| target | arm | setting | T9 | n | median | 16–84 % | skill | corr | completion |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    i = {h: k for k, h in enumerate(hf)}
    for r in rf:
        if r[i['setting']] in headline and r[i['T9']] in t9s:
            L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:g} | {r[4]} | {_ci(*r[i['p50']:i['p50'] + 3])} | "
                     f"{_fmt(r[i['p16']])}–{_fmt(r[i['p84']])} | {_ci(*r[i['skill']:i['skill'] + 3])} | "
                     f"{_ci(*r[i['corr']:i['corr'] + 3])} | {r[5]} |")
    hcl, rcl = cluster
    j = {h: k for k, h in enumerate(hcl)}
    L += ["", "## Cluster effect (truly paired cl0 → cl2), headline settings", "",
          "| target | arms | setting | T9 | group | n | truth × | fit × | captured share % (slope) "
          "| range over targets % | median-ratio share % | legacy ratio share % | flag |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rcl:
        if r[3] in headline and r[4] in t9s and r[5] in ('all', 'dominant'):
            median_share = (_ci(*r[j['captured_share_median']:j['captured_share_median'] + 3], pct=True)
                            if r[5] == 'dominant' else '–')
            L.append(f"| {r[0]} | {r[1]}→{r[2]} | {r[3]} | {r[4]:g} | {r[5]} | {r[6]} | "
                     f"{_ci(*r[j['truth_shift']:j['truth_shift'] + 3])} | {_ci(*r[j['fit_shift']:j['fit_shift'] + 3])} | "
                     f"{_ci(*r[j['captured_share']:j['captured_share'] + 3], pct=True)} | {_range(r, j)} | {median_share} | "
                     f"{_ci(*r[j['legacy_ratio_share']:j['legacy_ratio_share'] + 3], pct=True)} | "
                     f"{r[j['share_flag']] or '–'} |")
    hcm, rcm = comparisons
    L += ["", "## Arm comparisons (truth rate)", "",
          "Unpaired = the arms do not share ladders: ratio of medians with independent bootstrap. "
          "Paired = same ladders: median per-run ratio.", "",
          "| target | arm / vs | T9 | pairing | ratio |", "|---|---|---|---|---|"]
    for r in rcm:
        if r[1] == 'truth' and r[3] in t9s:
            L.append(f"| {r[0]} | {r[4]} / {r[5]} | {r[3]:g} | {r[6]} | {_ci(r[10], r[11], r[12])} |")
    L += ["", "## Arm comparisons (fit/truth), headline settings", "",
          "| target | arm / vs | setting | T9 | pairing | ratio |", "|---|---|---|---|---|---|"]
    for r in rcm:
        if r[1] == 'fit_truth' and r[2] in headline and r[3] in t9s:
            L.append(f"| {r[0]} | {r[4]} / {r[5]} | {r[2]} | {r[3]:g} | {r[6]} | {_ci(r[10], r[11], r[12])} |")
    return "\n".join(L) + "\n"


def floor_markdown(table, t9s):
    """Pooled fit/truth and fit/fit_ref against the sensitivity floor, for summary.md ('' if no family)."""
    header, rows = table
    i = {h: k for k, h in enumerate(header)}
    sel = [r for r in rows if r[0].startswith('pooled:') and r[i['T9']] in t9s]
    if not sel:
        return ''
    L = ["", "## Rate vs data sensitivity floor (pooled)", "",
         "Settings differing only in `_sig<floor>`; fit/fit_ref = paired per-run change from the lowest floor. "
         "Per-target rows and plots: floor_systematics.csv and `python -m post_processing.study_analysis.floor`.", "",
         "| arm | family | T9 | floor (mb) | n | fit/truth | skill | x0/truth | fit/fit_ref | 16–84 % | at bound |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sel:
        L.append(f"| {r[1]} | {r[2]} | {r[3]:g} | {r[4]:g} | {r[7]} | {_ci(*r[i['p50']:i['p50'] + 3])} | "
                 f"{_ci(*r[i['skill']:i['skill'] + 3])} | {_ci(*r[i['x0_truth']:i['x0_truth'] + 3])} | "
                 f"{_ci(*r[i['fit_vs_ref']:i['fit_vs_ref'] + 3])} | "
                 f"{_fmt(r[i['fit_vs_ref_p16']])}–{_fmt(r[i['fit_vs_ref_p84']])} | {_fmt(r[i['frac_at_bound']])} |")
    return "\n".join(L) + "\n"


def analyse(in_dir, out_dir, n_boot=stats.DEFAULT_N_BOOT, seed=0, t9_ref=1.0, t9s=None, pool=None,
            headline=(), overrides=None, comparisons=None, threshold=0.95, min_truth_shift=1.1,
            summary_t9s=(0.5, 1.0, 2.0), x0_path=None):
    """Run every table; returns {table name: (header, rows)}. x0_path: CSV of no-fit baseline rates."""
    study = Study(in_dir)
    if t9_ref not in study.t9s:
        raise ValueError(f"--t9-ref {t9_ref} is not in the extracted T9 grid {study.t9s}.")
    t9s = tuple(t9s) if t9s else study.t9s
    pool = list(pool) if pool else list(study.targets)
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    tables['completion'] = completion_table(study, t9_ref, threshold)
    flags = {(r[0], r[1], r[2]): r[-1] for r in tables['completion'][1]}
    x0 = readers.read_x0_rates(x0_path, study.t9s) if x0_path else None
    tables['fit_truth'] = fit_truth_table(study, pool, t9s, n_boot, rng, flags, x0=x0)
    tables['truth_spread'] = truth_spread_table(study, t9s, n_boot, rng)
    tables['cluster_effect'] = cluster_effect_table(study, pool, t9s, n_boot, rng, overrides, min_truth_shift)
    comps = comparisons if comparisons is not None else default_comparisons(study)
    tables['arm_comparisons'] = arm_comparison_table(study, comps, t9s, n_boot, rng, overrides)
    tables['floor_systematics'] = floor.floor_systematics_table(study, pool, t9s, n_boot, rng, x0=x0)
    for name, (header, rows) in tables.items():
        write_csv(out_dir / f'{name}.csv', header, rows)
    (out_dir / 'summary.md').write_text(summary_markdown(
        tables['completion'], tables['fit_truth'], tables['cluster_effect'], tables['arm_comparisons'],
        set(headline), tuple(summary_t9s), threshold) + floor_markdown(tables['floor_systematics'], tuple(summary_t9s)))
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--in', dest='in_dir', required=True, help='Directory with truth.csv, states.csv, fits.csv.')
    parser.add_argument('--out', required=True)
    parser.add_argument('--n-boot', type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument('--seed', type=int, default=0, help='Bootstrap RNG seed (results are reproducible).')
    parser.add_argument('--t9-ref', type=float, default=1.0, help='T9 for the failure-vs-physics test.')
    parser.add_argument('--t9', type=float, nargs='+', help='T9 values to tabulate (default: all extracted).')
    parser.add_argument('--summary-t9', type=float, nargs='+', default=[0.5, 1.0, 2.0])
    parser.add_argument('--pool', nargs='+', help='Targets in the pooled rows (default: all).')
    parser.add_argument('--headline', nargs='+', default=['dE0.2_Emin0_Emaxnone_sig1e-2'],
                        help='Settings shown in summary.md (default: the pre-registered primary tag).')
    parser.add_argument('--ladder-group', action='append', help='ARM=GROUP for arms whose name has no ld token.')
    parser.add_argument('--compare', action='append', help='ARM:VS_ARM arm comparison; repeat (default: every pair with the same cl, and arms without a cl token vs all).')
    parser.add_argument('--completion-threshold', type=float, default=0.95)
    parser.add_argument('--x0', help='CSV of no-fit TALYS baseline rates (target, x0_<T9> columns): adds x0/truth.')
    parser.add_argument('--min-truth-shift', type=float, default=1.1,
                        help='Per-run log share only for runs whose truth moved by at least this factor.')
    args = parser.parse_args(argv)
    comparisons = [tuple(c.split(':', 1)) for c in args.compare] if args.compare else None
    analyse(args.in_dir, args.out, n_boot=args.n_boot, seed=args.seed, t9_ref=args.t9_ref, t9s=args.t9,
            pool=args.pool, headline=args.headline, overrides=pairing.parse_overrides(args.ladder_group),
            comparisons=comparisons, threshold=args.completion_threshold, min_truth_shift=args.min_truth_shift,
            summary_t9s=args.summary_t9, x0_path=args.x0)
    print('done', args.out)


if __name__ == '__main__':
    main()
