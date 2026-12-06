#!/usr/bin/env python3
"""
Systematic dependence of the fitted rate on the data sensitivity floor.

``exp_sigma_floor`` stands in for an experiment's sensitivity, which depends
on the apparatus and the beam intensity, so no single value is right. Fit
settings that differ only in their ``_sig<floor>`` token form a *family*
(e.g. dE0.2_Emin0_Emaxnone, dE0.2_Emin0_Emaxnone_sig1e-4,
dE0.2_Emin0_Emaxnone_sig1e-2); this module tabulates, per family, target (and
pooled), arm and T9, as a function of the floor:

* fit/truth 16/50/84 % factors and skill, each with a bootstrap 68 % CI
  (stats.fit_truth_summary);
* x0/truth, the no-fit TALYS baseline (median factor with CI), when x0 rates
  are given (readers.read_x0_rates);
* fit/fit_ref: the paired per-run ratio of the fitted rate to the fit of the
  same run at the family's lowest floor (median with CI, and the 16-84 % run
  spread), the direct measure of how much the rate moves with the floor;
* the fraction of fits with a parameter at a bound.

A setting's floor is the median exp_sigma_floor saved in its fits, else the
value in its ``_sig`` token, else the fitter's default 1e-10 mb (no token).

Plot (from the repository root):
    python -m post_processing.study_analysis.floor --table TABLES/floor_systematics.csv \\
        --arm ld1_cl0 --family dE0.2_Emin0_Emaxnone --out floor.png [--t9 0.5 1 2]
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict

import numpy as np

from post_processing.study_analysis import stats

SIG_TOKEN = re.compile(r'_sig([0-9.]+(?:[eE][+-]?[0-9]+)?)(?=_|$)')
DEFAULT_FLOOR_MB = 1e-10      # talys_opt_with_unc.py default exp_sigma_floor

NAMES = ['p16', 'p50', 'p84', 'skill', 'x0_truth', 'fit_vs_ref']
HEADER = (['target', 'arm', 'family', 'T9', 'sigma_floor', 'setting', 'is_reference', 'n']
          + [h for n in NAMES for h in (n, f'{n}_ci16', f'{n}_ci84')]
          + ['fit_vs_ref_p16', 'fit_vs_ref_p84', 'n_vs_ref', 'frac_at_bound'])


def split_setting(setting: str):
    """(family, floor in mb from the _sig token or None)."""
    m = SIG_TOKEN.search(setting)
    if not m:
        return setting, None
    return setting[:m.start()] + setting[m.end():], float(m.group(1))


def setting_floor(saved, setting) -> float:
    """Median of the saved exp_sigma_floor values of a setting's fits, else its _sig token, else the default."""
    saved = [v if v > 0 else DEFAULT_FLOOR_MB for v in saved if np.isfinite(v)]   # <= 0: only empty bins dropped
    if saved:
        return float(np.median(saved))
    _, named = split_setting(setting)
    return named if named is not None else DEFAULT_FLOOR_MB


def floor_families(study, arm):
    """{family: [(floor, setting), ...] sorted by floor} for families with >= 2 distinct floors."""
    saved = defaultdict(list)
    for (a, _, s, _), v in study.sigma_floor.items():
        if a == arm:
            saved[s].append(v)
    families = defaultdict(list)
    for setting in study.settings[arm]:
        families[split_setting(setting)[0]].append((setting_floor(saved[setting], setting), setting))
    return {f: sorted(v) for f, v in families.items() if len({fl for fl, _ in v}) >= 2}


def floor_systematics_table(study, pool, t9s, n_boot, rng, x0=None):
    """Rows of floor_systematics.csv (HEADER); x0 = {target: {T9: rate}} or None."""
    rows = []
    nan3 = (np.nan, np.nan, np.nan)
    for arm in study.arms:
        for family, members in floor_families(study, arm).items():
            ref_setting = members[0][1]
            for t in t9s:
                for floor, setting in members:
                    cells = []
                    for target in study.targets:
                        runs = [j for j in study.runs if (arm, target, j) in study.truth
                                and study.completed(arm, target, setting, j)]
                        cells.append((target, [target] * len(runs), runs))
                    pooled = [(tg, g, r) for tg, g, r in cells if tg in pool and r]
                    if pooled:
                        cells.append(('pooled:' + '+'.join(tg for tg, _, _ in pooled),
                                      sum((g for _, g, _ in pooled), []), sum((r for _, _, r in pooled), [])))
                    for label, groups, runs in cells:
                        is_pooled = label.startswith('pooled:')
                        fit = np.array([study.fit[(arm, g, setting, j)][t] for g, j in zip(groups, runs)], float)
                        tru = np.array([study.truth[(arm, g, j)][t] for g, j in zip(groups, runs)], float)
                        res = stats.fit_truth_summary(fit, tru, groups=groups if is_pooled else None,
                                                      n_boot=n_boot, rng=rng)
                        if x0 is not None and runs:
                            base = np.array([x0.get(g, {}).get(t, np.nan) for g in groups], float)
                            x0_truth = stats.median_factor(stats.log_values(base) - stats.log_values(tru),
                                                      groups if is_pooled else None, n_boot, rng)
                        else:
                            x0_truth = nan3
                        ref = np.array([study.fit[(arm, g, ref_setting, j)][t]
                                        if study.completed(arm, g, ref_setting, j) else np.nan
                                        for g, j in zip(groups, runs)], float)
                        lf, lr = stats.log_values(fit), stats.log_values(ref)
                        n_ref = int(stats.finite_mask(lf, lr).sum())
                        vs = (stats.paired_ratio(lf, lr, groups=groups if is_pooled else None, n_boot=n_boot, rng=rng)
                              if n_ref else {'p16': nan3, 'p50': nan3, 'p84': nan3})
                        bound = np.array([study.n_at_bound.get((arm, g, setting, j), np.nan)
                                          for g, j in zip(groups, runs)], float)
                        bound = bound[np.isfinite(bound)]
                        rows.append([label, arm, family, t, floor, setting, setting == ref_setting, res['n'][0]]
                                    + list(res['p16']) + list(res['p50']) + list(res['p84']) + list(res['skill'])
                                    + list(x0_truth) + list(vs['p50'])
                                    + [vs['p16'][0], vs['p84'][0], n_ref,
                                       float(np.mean(bound > 0)) if bound.size else np.nan])
    return HEADER, rows


def _read_table(table):
    if isinstance(table, tuple):
        header, rows = table
        return [dict(zip(header, r)) for r in rows]
    with open(table, newline='') as fh:
        out = []
        for r in csv.DictReader(fh):
            out.append({k: (v if k in ('target', 'arm', 'family', 'setting', 'is_reference') else float(v))
                        for k, v in r.items()})
        return out


# Categorical slots (reference palette, light mode) in fixed order by target; pooled in ink.
SERIES_COLOURS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7')
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def plot_floor_systematics(table, out_path, arm, family, t9s=None, targets=None):
    """
    Small multiples, one column per T9: top row fit/truth (median, bootstrap
    68 % CI bars) and x0/truth (dashed) against the floor; bottom row fit/fit_ref,
    the paired change from the lowest floor. One line per target, pooled in
    black. ``table`` is the (header, rows) from floor_systematics_table or the
    CSV path. Returns out_path.
    """
    import matplotlib
    import matplotlib.ticker
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [r for r in _read_table(table) if r['arm'] == arm and r['family'] == family]
    if not rows:
        raise ValueError(f"No floor-systematics rows for arm {arm!r}, family {family!r}.")
    t9s = sorted({r['T9'] for r in rows}) if t9s is None else list(t9s)
    labels = list(dict.fromkeys(r['target'] for r in rows))
    if targets is not None:
        labels = [x for x in labels if x in targets or x.startswith('pooled:')]
    per_target = [x for x in labels if not x.startswith('pooled:')]
    if len(per_target) == 1:
        labels = per_target                  # pooled over one target repeats it
    factor_labels = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')
    fig, axes = plt.subplots(2, len(t9s), figsize=(3.4 * len(t9s) + 1.2, 6.2), sharex=True, squeeze=False)
    for col, t in enumerate(t9s):
        for label in labels:
            sel = sorted((r for r in rows if r['target'] == label and abs(r['T9'] - t) < 1e-9),
                         key=lambda r: r['sigma_floor'])
            if not sel:
                continue
            pooled = label.startswith('pooled:')
            colour = INK if pooled else SERIES_COLOURS[per_target.index(label) % len(SERIES_COLOURS)]
            x = np.array([r['sigma_floor'] for r in sel])
            for ax, key in ((axes[0, col], 'p50'), (axes[1, col], 'fit_vs_ref')):
                y = np.array([r[key] for r in sel], float)
                lo = np.array([r[f'{key}_ci16'] for r in sel], float)
                hi = np.array([r[f'{key}_ci84'] for r in sel], float)
                err = np.vstack([np.where(np.isfinite(lo), y - lo, 0), np.where(np.isfinite(hi), hi - y, 0)])
                ax.errorbar(x, y, yerr=err, color=colour, lw=2.6 if pooled else 2, marker='o', ms=6,
                            capsize=2, label='pooled' if pooled else label, zorder=3 if pooled else 2)
            x0 = np.array([r['x0_truth'] for r in sel], float)
            if np.isfinite(x0).any():
                axes[0, col].plot(x, x0, color=colour, lw=1.2, ls='--', zorder=1)
        for row, ylabel in ((0, 'fit / truth  (dashed: x0 / truth)'), (1, 'fit / fit at lowest floor')):
            ax = axes[row, col]
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(factor_labels)
            ax.yaxis.set_minor_formatter(factor_labels)
            ax.axhline(1.0, color=MUTED, lw=1, zorder=0)
            ax.grid(True, which='major', color=GRID, lw=0.6)
            ax.tick_params(colors=MUTED, labelsize=8)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            if col == 0:
                ax.set_ylabel(ylabel, color=INK, fontsize=9)
        axes[0, col].set_title(f'T9 = {t:g}', color=INK, fontsize=10)
        axes[1, col].set_xlabel('exp_sigma_floor (mb)', color=INK, fontsize=9)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='center right', frameon=False, fontsize=8)
    fig.suptitle(f'{arm}  {family}: rate vs data sensitivity floor (bootstrap 68 % CI)', color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1 - 1.0 / (3.4 * len(t9s) + 1.2), 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--table', required=True, help='floor_systematics.csv written by analyse.py.')
    parser.add_argument('--arm', required=True)
    parser.add_argument('--family', required=True, help='Setting without its _sig token.')
    parser.add_argument('--out', required=True, help='Output image (e.g. floor.png).')
    parser.add_argument('--t9', type=float, nargs='+')
    parser.add_argument('--target', nargs='+', help='Targets to draw (default: all, plus pooled).')
    args = parser.parse_args(argv)
    plot_floor_systematics(args.table, args.out, args.arm, args.family, t9s=args.t9, targets=args.target)
    print('wrote', args.out)


if __name__ == '__main__':
    main()

