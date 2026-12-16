"""Verify the fit-versus-truth study analysis by injection-recovery and on real file layouts."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from post_processing.study_analysis import analyse, extract, floor, pairing, readers, stats

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'study_analysis'
NO_PAUSE = extract._Pacer(every=0)


def quadruple_design(n_quads, skill, seed=0):
    """
    Noise-free ln truth deviations t and fit errors e (mean 0) with
    Var(e)/Var(t) = 1 - skill exactly, e symmetric (median 0) and orthogonal
    to t: built from quadruples t = (a, -a, a, -a), e = (c, c, -c, -c).
    Then skill = 1 - Var(e)/Var(t) and corr(ln fit, ln truth) = 1/sqrt(2 - skill).
    """
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.2, 2.0, n_quads)
    c = rng.uniform(0.2, 2.0, n_quads)
    t = np.column_stack([a, -a, a, -a]).ravel()
    e = np.column_stack([c, c, -c, -c]).ravel()
    e *= np.sqrt((1.0 - skill) * np.sum(t * t) / np.sum(e * e))
    return t, e


class InjectionRecoveryTest(unittest.TestCase):
    def test_noise_free_bias_skill_and_correlation_are_recovered(self):
        for bias, skill in ((1.0, 1.0), (0.7, 0.4), (1.8, 0.0), (1.3, -0.5)):
            with self.subTest(bias=bias, skill=skill):
                t, e = quadruple_design(25, skill)
                truth = np.exp(-3.0 + t)
                fit = bias * truth * np.exp(e)
                res = stats.fit_truth_summary(fit, truth, n_boot=200, rng=np.random.default_rng(1))
                self.assertAlmostEqual(res['p50'][0], bias, delta=1e-6)
                self.assertAlmostEqual(res['skill'][0], skill, delta=1e-6)
                self.assertAlmostEqual(res['corr'][0], 1.0 / np.sqrt(2.0 - skill), delta=1e-6)
                self.assertEqual(res['n'][0], 100)
                lo, hi = res['p50'][1:]
                self.assertLessEqual(lo, res['p50'][0] + 1e-12)
                self.assertGreaterEqual(hi, res['p50'][0] - 1e-12)

    def test_a_constant_fit_has_zero_skill_and_no_correlation(self):
        truth = np.exp(np.random.default_rng(2).normal(0, 1.5, 80))
        res = stats.fit_truth_summary(np.full(80, 3.0), truth, n_boot=50, rng=np.random.default_rng(0))
        self.assertAlmostEqual(res['skill'][0], 0.0, delta=1e-12)
        self.assertTrue(np.isnan(res['corr'][0]))

    def test_noise_free_captured_share_is_recovered_and_a_static_fit_scores_zero(self):
        rng = np.random.default_rng(3)
        truth0 = np.exp(rng.normal(0, 1, 60))
        shift = np.exp(rng.uniform(0.3, 2.5, 60))           # truth2/truth0 per run
        fit0 = np.exp(rng.normal(0, 1, 60))
        for share in (0.0, 0.35, 1.0, 1.4):
            with self.subTest(share=share):
                res = stats.shift_summary(fit0, fit0 * shift ** share, truth0, truth0 * shift,
                                          n_boot=100, rng=np.random.default_rng(0))
                self.assertAlmostEqual(res['captured_share'][0], share, delta=1e-6)
                self.assertAlmostEqual(res['captured_share_median'][0], share, delta=1e-6)
                self.assertAlmostEqual(res['truth_shift'][0], float(np.exp(np.median(np.log(shift)))), delta=1e-9)
                self.assertAlmostEqual(res['per_run_share_p50'][0], share, delta=1e-6)
        static = stats.shift_summary(fit0, fit0, truth0, truth0 * shift, n_boot=0)
        self.assertEqual(static['captured_share'][0], 0.0)
        self.assertEqual(static['captured_share_median'][0], 0.0)
        # The legacy ratio definition calls the same static fit a non-zero share.
        self.assertAlmostEqual(static['legacy_ratio_share'][0], float(np.exp(np.median(-np.log(shift)))), delta=1e-9)
        self.assertGreater(static['legacy_ratio_share'][0], 0.05)

    def test_noisy_bias_share_and_skill_lie_within_their_bootstrap_intervals(self):
        rng = np.random.default_rng(4)
        n, bias, sigma_t, sigma_e = 400, 1.25, 1.0, 0.6
        ln_t = rng.normal(0.0, sigma_t, n)
        truth, fit = np.exp(ln_t), bias * np.exp(ln_t + rng.normal(0, sigma_e, n))
        res = stats.fit_truth_summary(fit, truth, n_boot=1000, rng=np.random.default_rng(5))
        for name, true in (('p50', bias), ('skill', 1 - sigma_e ** 2 / sigma_t ** 2)):
            est, lo, hi = res[name]
            half = (hi - lo) / 2
            self.assertLess(abs(est - true), 3 * half, name)
            self.assertGreater(half, 0, name)
        shift = np.exp(rng.uniform(0.5, 2.0, n))
        fit2 = fit * shift ** 0.5 * np.exp(rng.normal(0, 0.2, n))
        share = stats.shift_summary(fit, fit2, truth, truth * shift, n_boot=1000, rng=np.random.default_rng(6))
        est, lo, hi = share['captured_share']
        self.assertLess(abs(est - 0.5), 3 * (hi - lo) / 2)

    def test_bootstrap_68_percent_interval_covers_about_68_percent(self):
        rng = np.random.default_rng(7)
        hits, reps = 0, 300
        for _ in range(reps):
            ln_ratio = rng.normal(np.log(1.5), 0.8, 60)
            res = stats.bootstrap({'m': lambda x, groups: stats.log_quantile_factor(x, 50)},
                                  [ln_ratio], n_boot=300, rng=rng)
            hits += res['m'][1] <= 1.5 <= res['m'][2]
        self.assertGreater(hits / reps, 0.56)
        self.assertLess(hits / reps, 0.80)

    def test_pooled_skill_is_within_target(self):
        # Fits that only know each target's mean: zero skill within targets,
        # although pooling the raw values would credit the between-target spread.
        rng = np.random.default_rng(8)
        groups = np.repeat(['A', 'B'], 50)
        ln_t = np.where(groups == 'A', -10.0, 5.0) + rng.normal(0, 1, 100)
        ln_f = np.where(groups == 'A', -10.0, 5.0) + 0.0 * ln_t
        self.assertAlmostEqual(float(stats.skill_score(ln_f, ln_t, groups=groups)), 0.0, delta=1e-12)
        self.assertGreater(float(stats.skill_score(ln_f, ln_t)), 0.9)
        idx = stats.stratified_indices(groups, 20, rng)
        self.assertTrue(np.all(groups[idx] == groups[None, :]))

    def test_unpaired_ratio_of_medians(self):
        rng = np.random.default_rng(9)
        a = np.log(4.0) + np.array([-1.0, 0.0, 1.0, -2.0, 2.0])
        b = np.log(2.0) + np.array([-0.5, 0.0, 0.5])
        est, lo, hi = stats.ratio_of_medians(a, b, n_boot=500, rng=rng)
        self.assertAlmostEqual(est, 2.0, delta=1e-12)
        self.assertLess(lo, 2.0)
        self.assertGreater(hi, 2.0)
        self.assertTrue(np.isnan(stats.ratio_of_medians([], b)[0]))


def sparse_shift_scenario(rng, n, share, dominant_frac=0.3, fit_noise=0.1):
    """
    The review's scenario B: a fraction of runs has a large cluster-driven
    truth shift, the rest a shift of ~2 %; the fit captures `share` of each
    run's ln truth shift, with noise in fit2 = fit0 * shift**share.
    """
    dom = rng.random(n) < dominant_frac
    ln_ts = np.where(dom, rng.lognormal(np.log(2.0), 0.7, n), rng.normal(0.02, 0.02, n))
    ln_fs = share * ln_ts + rng.normal(0, fit_noise, n)
    truth0, fit0 = np.exp(rng.normal(-5, 1, n)), np.exp(rng.normal(-5, 1, n))
    return fit0, fit0 * np.exp(ln_fs), truth0, truth0 * np.exp(ln_ts)


class ShareEstimatorTest(unittest.TestCase):
    """The captured share when most runs have no cluster contribution, and when pooled over targets."""

    def test_slope_is_unbiased_when_most_truth_shifts_are_near_zero(self):
        rng = np.random.default_rng(20)
        slopes, raw = [], []
        for _ in range(300):
            fit0, fit2, truth0, truth2 = sparse_shift_scenario(rng, 100, 0.4)
            fs, ts = np.log(fit2 / fit0), np.log(truth2 / truth0)
            slopes.append(float(stats.captured_share_slope(fs, ts)))
            raw.append(np.median(fs) / np.median(ts))
        self.assertAlmostEqual(float(np.median(slopes)), 0.4, delta=0.02)
        self.assertLess(np.percentile(slopes, 84) - np.percentile(slopes, 16), 0.1)
        # The unguarded ratio of medians is the estimator that fails here (median ~2).
        self.assertGreater(float(np.median(raw)), 1.0)

    def test_median_share_is_withheld_and_the_row_flagged_when_the_truth_barely_moves(self):
        rng = np.random.default_rng(21)
        res = stats.shift_summary(*sparse_shift_scenario(rng, 100, 0.4), n_boot=300, rng=rng)
        self.assertTrue(np.isnan(res['captured_share_median'][0]))
        self.assertAlmostEqual(res['captured_share'][0], 0.4, delta=0.05)
        self.assertIn('median_share_withheld', analyse.share_flag(res))
        # A truth that does not move at all: the truth-shift CI includes 1.
        n = 100
        ts = rng.normal(0.0, 0.05, n)
        ts -= np.median(ts)
        fit0, truth0 = np.ones(n), np.ones(n)
        flat = stats.shift_summary(fit0, np.exp(0.4 * ts + rng.normal(0, 0.05, n)), truth0, np.exp(ts),
                                   n_boot=300, rng=rng)
        self.assertIn('truth_shift_ci_includes_1', analyse.share_flag(flat))
        self.assertTrue(np.isnan(flat['captured_share_median'][0]))
        few = stats.shift_summary(*(a[:3] for a in sparse_shift_scenario(rng, 10, 0.4, dominant_frac=1.0)),
                                  n_boot=50, rng=rng)
        self.assertIn('few_runs', analyse.share_flag(few))

    def test_noisy_homogeneous_share_lies_within_its_interval(self):
        rng = np.random.default_rng(22)
        fit0, fit2, truth0, truth2 = sparse_shift_scenario(rng, 200, 0.4, dominant_frac=1.0, fit_noise=0.3)
        res = stats.shift_summary(fit0, fit2, truth0, truth2, n_boot=1000, rng=rng)
        for name in ('captured_share', 'captured_share_median'):
            est, lo, hi = res[name]
            self.assertLess(abs(est - 0.4), 3 * (hi - lo) / 2, name)
            self.assertGreater(res[f'{name}_boot_finite'][0], 0.99)

    def test_pooled_share_counts_each_target_once(self):
        # Target A: the fit never moves (share 0), 89 runs; target B: share 0.5, 87 runs.
        rng = np.random.default_rng(23)
        parts = []
        for share, n in ((0.0, 89), (0.5, 87)):
            ln_ts = rng.lognormal(np.log(1.5), 0.5, n)
            ln_fs = share * ln_ts + rng.normal(0, 0.02, n)
            parts.append((np.ones(n), np.exp(ln_fs), np.ones(n), np.exp(ln_ts)))
        arrays = [np.concatenate([p[i] for p in parts]) for i in range(4)]
        groups = np.array(['A'] * 89 + ['B'] * 87)
        res = stats.shift_summary(*arrays, groups=groups, n_boot=300, rng=rng)
        self.assertAlmostEqual(res['captured_share'][0], 0.25, delta=0.02)
        self.assertAlmostEqual(res['captured_share_median'][0], 0.25, delta=0.02)
        lo, hi = res['captured_share'][1:]
        self.assertLess(lo, 0.25)
        self.assertGreater(hi, 0.25)

    def test_pooled_skill_is_the_mean_over_targets_and_inside_its_own_interval(self):
        # Five targets: three with skill near zero (near-tied), two clearly negative, one of them with
        # many runs and a large truth spread. A median over targets would sit on one of the near-tied
        # values and its percentile CI could miss it; the equal-weight mean must not.
        rng = np.random.default_rng(24)
        specs = [('A', 120, 3.0, 0.0), ('B', 60, 1.0, 0.0), ('C', 60, 1.0, 0.0), ('D', 60, 1.0, -0.3), ('E', 60, 1.0, -0.4)]
        ln_t, ln_f, groups = [], [], []
        for name, n, spread, skill in specs:
            t, e = quadruple_design(n // 4, skill, seed=len(groups))
            t *= spread
            e *= spread
            ln_t.append(t + rng.normal(0, 0.001, t.size))
            ln_f.append(t + e)
            groups += [name] * t.size
        ln_t, ln_f, groups = np.concatenate(ln_t), np.concatenate(ln_f), np.array(groups)
        res = stats.fit_truth_summary(np.exp(ln_f), np.exp(ln_t), groups=groups, n_boot=500, rng=rng)
        per_target = [float(stats.skill_score(ln_f[groups == g], ln_t[groups == g])) for g in 'ABCDE']
        est, lo, hi = res['skill']
        self.assertAlmostEqual(est, float(np.mean(per_target)), delta=1e-12)
        self.assertNotAlmostEqual(est, float(np.median(per_target)), delta=0.05)
        self.assertLessEqual(lo, est)
        self.assertGreaterEqual(hi, est)
        self.assertAlmostEqual(res['skill_target_min'][0], min(per_target), delta=1e-12)
        self.assertAlmostEqual(res['skill_target_max'][0], max(per_target), delta=1e-12)
        self.assertAlmostEqual(res['skill_runweighted'][0], float(stats.skill_score(ln_f, ln_t, groups=groups)))

    def test_median_share_far_from_the_slope_is_flagged(self):
        # Most runs barely move (ts ~ 0.15) and their fits move a lot, a few move strongly with a
        # small fit response: the median ratio is large while the slope is small.
        rng = np.random.default_rng(25)
        n = 100
        big = np.arange(n) < 20
        ln_ts = np.where(big, 2.0, 0.15) + rng.normal(0, 0.01, n)
        ln_fs = np.where(big, 0.6, 0.4) + rng.normal(0, 0.01, n)
        ones = np.ones(n)
        res = stats.shift_summary(ones, np.exp(ln_fs), ones, np.exp(ln_ts), n_boot=300, rng=rng)
        self.assertGreater(res['captured_share_median'][0], 2.0)
        self.assertLess(res['captured_share'][0], 0.6)
        self.assertIn('median_share_disagrees_with_slope', analyse.share_flag(res))

    def test_disagreement_tolerance_is_relative_to_the_slope(self):
        def res(slope, lo, hi, median):
            return {'truth_shift': (2.0, 1.8, 2.2), 'n': (50, np.nan, np.nan),
                    'captured_share': (slope, lo, hi), 'captured_share_median': (median, np.nan, np.nan)}
        # A narrow CI (width 0.04): 1.15 is outside one CI width but within 25 % of the slope
        self.assertEqual(analyse.share_flag(res(1.0, 0.98, 1.02, 1.15)), '')
        self.assertEqual(analyse.share_flag(res(1.0, 0.98, 1.02, 0.80)), '')
        self.assertIn('median_share_disagrees_with_slope', analyse.share_flag(res(1.0, 0.98, 1.02, 1.30)))
        self.assertIn('median_share_disagrees_with_slope', analyse.share_flag(res(1.0, 0.98, 1.02, 0.70)))
        # A wide CI keeps the CI width as the tolerance
        self.assertEqual(analyse.share_flag(res(0.4, 0.2, 0.6, 0.95)), '')
        self.assertIn('median_share_disagrees_with_slope', analyse.share_flag(res(0.4, 0.2, 0.6, 1.05)))


class FailureSelectionTest(unittest.TestCase):
    def test_failures_selected_on_the_truth_are_detected(self):
        rng = np.random.default_rng(10)
        ln_truth = rng.normal(0, 1, 100)
        order = np.argsort(ln_truth)
        self.assertLess(stats.failure_vs_physics(ln_truth[order[:80]], ln_truth[order[80:]]), 1e-4)
        random_fail = rng.permutation(100)
        self.assertGreater(stats.failure_vs_physics(ln_truth[random_fail[:80]], ln_truth[random_fail[80:]]), 0.05)

    def test_ks_detects_failures_in_both_tails_where_mann_whitney_does_not(self):
        rng = np.random.default_rng(12)
        ln_truth = rng.normal(0, 1, 400)
        order = np.argsort(ln_truth)
        failed = np.concatenate([order[:20], order[-20:]])
        done = order[20:-20]
        self.assertLess(stats.failure_vs_physics(ln_truth[done], ln_truth[failed], 'ks'), 1e-3)
        self.assertGreater(stats.failure_vs_physics(ln_truth[done], ln_truth[failed], 'mw'), 0.05)
        with self.assertRaises(ValueError):
            stats.failure_vs_physics([1.0, 2.0], [3.0], 'chi2')

    def test_degenerate_inputs(self):
        self.assertTrue(np.isnan(stats.failure_vs_physics([1.0, 2.0], [])))
        self.assertEqual(stats.failure_vs_physics([1.0, 1.0], [1.0]), 1.0)


class PairingRuleTest(unittest.TestCase):
    def test_only_arms_on_the_same_ladder_are_paired(self):
        self.assertEqual(pairing.ladder_group('ld1_cl0'), 'ld1')
        self.assertEqual(pairing.ladder_group('emp_ld2_cl2'), 'ld2')
        self.assertEqual(pairing.ladder_group('ref_cl2'), 'ref')
        self.assertTrue(pairing.truly_paired('ld1_cl0', 'ld1_cl2'))
        self.assertTrue(pairing.truly_paired('sf_ld1_cl0', 'emp_ld1_cl0'))
        self.assertTrue(pairing.truly_paired('ref_cl0', 'ref_cl2'))
        self.assertFalse(pairing.truly_paired('ld1_cl0', 'ld2_cl0'))
        self.assertFalse(pairing.truly_paired('ld1_cl0', 'ref_cl0'))
        self.assertFalse(pairing.truly_paired('emp_ld1_cl0', 'emp_ld2_cl0'))
        self.assertFalse(pairing.truly_paired('ld1_cl0', 'ld1_cl0'))
        self.assertEqual(pairing.pairing_label('ld2_cl2', 'ld1_cl2'), 'unpaired')

    def test_names_without_one_ladder_token_fail_loudly_unless_overridden(self):
        for name in ('cl0', 'ld1_ld2_cl0', 'study_main'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                pairing.ladder_group(name)
        overrides = pairing.parse_overrides(['study_main=ld1'])
        self.assertTrue(pairing.truly_paired('study_main', 'ld1_cl2', overrides))
        with self.assertRaises(ValueError):
            pairing.parse_overrides(['nogroup'])
        self.assertEqual(pairing.cluster_setting('emp_ld1_cl2'), 'cl2')


class RealArmNamesTest(unittest.TestCase):
    """Default pairing and comparisons for the eight arm names used on the cluster."""

    ARMS = ['study_sf_ld1_cl0', 'study_sf_ld1_cl2', 'study_sf_ld2_cl0', 'study_sf_ld2_cl2',
            'study_emp_ld1', 'study_emp_ld2', 'study_cl0', 'study_cl2']
    OVERRIDES = {'study_cl0': 'ref', 'study_cl2': 'ref'}

    class _Arms:
        def __init__(self, arms):
            self.arms = arms

    def test_cluster_pairs_and_emp_versus_sf_comparisons(self):
        study = self._Arms(self.ARMS)
        self.assertEqual(analyse.cluster_pairs(study, self.OVERRIDES),
                         [('study_sf_ld1_cl0', 'study_sf_ld1_cl2'), ('study_sf_ld2_cl0', 'study_sf_ld2_cl2'),
                          ('study_cl0', 'study_cl2')])
        comparisons = analyse.default_comparisons(study)
        labels = {pair: pairing.pairing_label(*pair, self.OVERRIDES) for pair in comparisons}
        for sf in ('study_sf_ld1_cl0', 'study_sf_ld1_cl2'):
            self.assertEqual(labels[(sf, 'study_emp_ld1')], 'paired')
            self.assertEqual(labels[(sf, 'study_emp_ld2')], 'unpaired')
        self.assertEqual(labels[('study_sf_ld1_cl0', 'study_sf_ld2_cl0')], 'unpaired')
        self.assertEqual(labels[('study_sf_ld1_cl0', 'study_cl0')], 'unpaired')
        self.assertEqual(labels[('study_emp_ld1', 'study_emp_ld2')], 'unpaired')
        self.assertNotIn(('study_sf_ld1_cl0', 'study_sf_ld1_cl2'), labels)   # that is the cluster effect table
        with self.assertRaises(ValueError):
            analyse.cluster_pairs(study, None)                                # study_cl0 has no ladder token

    def test_cluster_pairing_ignores_case(self):
        self.assertEqual(analyse.cluster_pairs(self._Arms(['LD1_CL0', 'LD1_CL2']), None), [('LD1_CL0', 'LD1_CL2')])


RATESMC_211 = """22Mg(a,p)25Al
Samples = 1
 T9     RRate_low       Classical Rate  Median Rate     Mean Rate       RRate_high      Log-Normal mu      Log-Normal sigma A-D Statistic
 0.5000   1.000e-10       9.000e-10       2.000e-10       0.000e+00       3.000e-10       0.0000e+00        0.0000e+00       0.000e+00
 1.0000   1.000e-06       9.000e-06       2.000e-06       0.000e+00       3.000e-06       0.0000e+00        0.0000e+00       0.000e+00
"""


class ReaderTest(unittest.TestCase):
    def test_real_ratesmc_230_output_is_read_by_header(self):
        layout, rates = readers.read_truth_rates(FIXTURES / 'RatesMC_2.3.0.out', (0.001, 0.5, 1.0, 3.0, 0.25))
        self.assertEqual(layout, 'RatesMC 2.2+')
        self.assertEqual(rates[1.0], 8.498e-04)
        self.assertEqual(rates[3.0], 1.369e+03)
        self.assertTrue(np.isnan(rates[0.001]))    # zero rate
        self.assertTrue(np.isnan(rates[0.25]))     # not on the grid

    def test_211_layout_reads_the_median_not_the_classical_rate(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'RatesMC.out'
            path.write_text(RATESMC_211)
            layout, rates = readers.read_truth_rates(path, (0.5, 1.0))
        self.assertEqual(layout, 'RatesMC 2.11')
        self.assertEqual(rates, {0.5: 2e-10, 1.0: 2e-06})

    def test_unknown_layouts_fail_loudly(self):
        bad = {'renamed column': " T9  RRate_low  Mid Rate  RRate_high  f.u.\n 1.0 1e-6 2e-6 3e-6 1.0\n",
               'extra column': " T9  RRate_low  Median Rate  RRate_high  f.u.  Mean Rate\n 1.0 1 2 3 1 2\n",
               'no header': " 1.0 1e-6 2e-6 3e-6 1.0\n"}
        with tempfile.TemporaryDirectory() as d:
            for label, text in bad.items():
                with self.subTest(label=label), self.assertRaises(ValueError):
                    path = Path(d) / 'RatesMC.out'
                    path.write_text('22Mg(a,p)25Al\n' + text)
                    readers.read_truth_rates(path, (1.0,))
            self.assertIsNone(readers.read_truth_rates(Path(d) / 'missing.out', (1.0,)))

    def test_a_truncated_table_is_a_failed_truth(self):
        text = (FIXTURES / 'RatesMC_2.3.0.out').read_text().splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'RatesMC.out'
            path.write_text(''.join(text[:9]))      # grid stops at T9 = 0.5
            with self.assertRaises(readers.TruncatedTableError):
                readers.read_truth_rates(path, (0.5, 1.0))
            self.assertEqual(readers.read_truth_rates(path, (0.3, 0.5))[1][0.5], 1.770e-09)

    def test_contribution_shares_and_resonance_table(self):
        top = readers.read_top_fractions(FIXTURES / 'RatesMC.cont.top', (0.5, 1.0, 2.0))
        self.assertEqual(top[0.5]['Res11'], 0.483)
        self.assertEqual(readers.top_share(top[1.0]), 0.3349)
        self.assertTrue(np.isnan(readers.top_share(top[2.0])))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'RatesMC.cont.top'
            path.write_text('0.5 Res1 0.2\n')
            with self.assertRaises(readers.UnknownLayoutError):
                readers.read_top_fractions(path, (0.5,))
        table = readers.read_resonance_table(FIXTURES / '22Mg(a,p)25Al_cl0.in')
        np.testing.assert_array_equal(table['Ecm'], [128.640, 367.826, 369.124, 419.885, 540.237, 557.547])
        np.testing.assert_array_equal(table['Jr'], [3, 4, 1, 0, 0, 3])

    def test_fit_npz_rates_lowest_energy_and_unreadable_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'fit.npz'
            x_exp = np.arange(0.1, 3.0, 0.2)
            np.savez(path, x_rate=np.array([0.5, 1.0, 2.0]), y_best_rate=np.array([1e-9, 0.0, 10.0]),
                     x_exp=x_exp, y_exp=np.where(x_exp > 1.0, 1.0, 1e-12), e_fit_min=0.0, e_fit_max=np.inf,
                     exp_sigma_floor=0.0, bin_width=0.2, chi2=12.5)
            fit = readers.read_fit(path, (0.5, 1.0, 2.0, 3.0))
            self.assertEqual(fit['status'], 'ok')
            self.assertEqual(fit['fit'][0.5], 1e-9)
            self.assertTrue(np.isnan(fit['fit'][1.0]) and np.isnan(fit['fit'][3.0]))
            self.assertAlmostEqual(fit['e_lo'], 1.1 - 0.1)
            self.assertEqual((fit['sigma_floor'], fit['objective']), (0.0, 'log'))     # older npz: log objective
            self.assertTrue(np.isnan(fit['n_at_bound']))
            newer = Path(d) / 'newer.npz'
            np.savez(newer, x_rate=np.array([1.0]), y_best_rate=np.array([2.0]), x_exp=x_exp, y_exp=x_exp,
                     e_fit_min=0.0, exp_sigma_floor=1e-3, bin_width=0.2, chi2=1.0, fit_objective='quasi_likelihood',
                     at_lower_bound=np.array([True, False, False]), at_upper_bound=np.array([False, True, False]))
            fit = readers.read_fit(newer, (1.0,))
            self.assertEqual((fit['sigma_floor'], fit['objective'], fit['n_at_bound']), (1e-3, 'quasi_likelihood', 2.0))
            self.assertEqual((fit['observable'], fit['rate_source']), ('exclusive', 'astro'))  # older npz
            integrated = Path(d) / 'integrated.npz'
            np.savez(integrated, x_rate=np.array([1.0, 2.0]), y_best_rate=np.array([2.0, 3.0]),
                     fit_rate_integrated=np.array([4.0, 5.0]), fit_rate_astro=np.array([2.0, 3.0]),
                     fit_observable='binary', fit_rate_source='integrate', x_exp=x_exp, y_exp=x_exp,
                     e_fit_min=0.0, bin_width=0.2, chi2=1.0)
            fit = readers.read_fit(integrated, (1.0, 2.0))
            self.assertEqual(fit['fit'], {1.0: 4.0, 2.0: 5.0})      # the integrated rate is preferred
            self.assertEqual((fit['observable'], fit['rate_source']), ('binary', 'integrated'))
            primary = Path(d) / 'primary.npz'
            np.savez(primary, x_rate=np.array([1.0, 2.0]), y_best_rate=np.array([6.0, 7.0]),
                     fit_rate_binary_corrected=np.array([6.0, 7.0]), fit_rate_integrated=np.array([4.0, 5.0]),
                     fit_rate_primary='fit_rate_binary_corrected', fit_observable='binary',
                     x_exp=x_exp, y_exp=x_exp, e_fit_min=0.0, bin_width=0.2, chi2=1.0)
            fit = readers.read_fit(primary, (1.0, 2.0))
            self.assertEqual(fit['fit'], {1.0: 6.0, 2.0: 7.0})      # the named primary rate wins
            self.assertEqual(fit['rate_source'], 'binary_corrected')
            broken = Path(d) / 'broken.npz'
            broken.write_bytes(b'not a zip')
            self.assertTrue(readers.read_fit(broken, (1.0,))['status'].startswith('unreadable'))


def _ratesmc_out(rates):
    lines = ["22Mg(a,p)25Al", "Calculated with RatesMC 2.3.0 (git hash:test)", "Samples = 1",
             " T9      RRate_low       Median Rate     RRate_high     f.u."]
    lines += [f" {t:.3f}   {r:.6e}   {r:.6e}   {r:.6e}   1.000e+00" for t, r in sorted(rates.items())]
    return "\n".join(lines) + "\n"


def _write_run(study, tag, rx, j, rates, top, fit, settings, ladder):
    run = study / tag / 'resonances' / rx / f'RUN_{j}'
    run.mkdir(parents=True, exist_ok=True)
    (run / 'RatesMC.out').write_text(_ratesmc_out(rates))
    (run / 'RatesMC.cont.top').write_text("# from RatesMC.cont\n# T9 component fraction\n"
                                          + "".join(f"{t:g} {c} {f}\n" for t, cf in top.items() for c, f in cf.items()))
    rows = "".join(f"{e:8.3f} 0.1 0 0 {jr} 1e-3 1e-6 {jr} 1e3 1 0 0 0 0 0 1 0\n" for e, jr in ladder)
    (run / f'{rx}.in').write_text("x\n****\nResonant Contribution\nnote\n"
                                  "Ecm DEcm wg Dwg Jr G1 DG1 L1 G2 DG2 L2 G3 DG3 L3 Exf Int Corr/Frac\n"
                                  + rows + "****\nUpper Limits of Resonances\n")
    for setting in settings:
        if fit is None:
            continue
        out = study / tag / 'talys_opt' / setting / f'RUN_{j}'
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f'talys_results_run{j}.npz', x_rate=np.array(sorted(fit)), y_best_rate=np.array(
            [fit[t] for t in sorted(fit)]), x_exp=np.array([1.0, 1.2]), y_exp=np.array([1.0, 1.0]),
            e_fit_min=0.0, e_fit_max=np.inf, exp_sigma_floor=0.0, bin_width=0.2, chi2=1.0)


def _write_floor_study(root, floors, bias, n=16, x0=None, seed=12):
    """A one-target study tree whose fit/truth is bias[floor] times a per-run error shared by all floors."""
    tag, rx = '22Mg_ap_25Al', '22Mg(a,p)25Al'
    rng = np.random.default_rng(seed)
    truth = np.exp(rng.normal(-5, 1, n))
    err = np.exp(rng.normal(0, 0.3, n))
    t9s = (0.5, 1.0)
    for j in range(n):
        run = root / tag / 'resonances' / rx / f'RUN_{j}'
        run.mkdir(parents=True, exist_ok=True)
        (run / 'RatesMC.out').write_text(_ratesmc_out({t: truth[j] for t in t9s}))
        for setting, fl in floors.items():
            out = root / tag / 'talys_opt' / setting / f'RUN_{j}'
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / f'talys_results_run{j}.npz', x_rate=np.array(t9s),
                     y_best_rate=np.array([truth[j] * err[j] * bias[setting]] * 2), x_exp=np.array([1.0, 1.2]),
                     y_exp=np.array([1.0, 1.0]), e_fit_min=0.0, e_fit_max=np.inf, exp_sigma_floor=fl,
                     bin_width=0.2, chi2=1.0, fit_objective='quasi_likelihood',
                     at_lower_bound=np.array([False, j % 4 == 0]), at_upper_bound=np.array([False, False]))
    (root / tag / 'resonances' / rx / f'{rx}_meta.json').write_text(
        json.dumps({'resonance': {'runs': {str(j): {'seed': j} for j in range(n)}}}))
    return tag, rx, t9s, truth, err


class FloorSystematicsTest(unittest.TestCase):
    """fit/truth, x0/truth and the paired change with the sensitivity floor, per family."""

    FLOORS = {'dE0.2_Emin0_Emaxnone': 1e-10, 'dE0.2_Emin0_Emaxnone_sig1e-4': 1e-4,
              'dE0.2_Emin0_Emaxnone_sig1e-2': 1e-2, 'dE0.5_Emin0_Emaxnone': 1e-10}
    BIAS = {'dE0.2_Emin0_Emaxnone': 1.0, 'dE0.2_Emin0_Emaxnone_sig1e-4': 1.25,
            'dE0.2_Emin0_Emaxnone_sig1e-2': 1.6, 'dE0.5_Emin0_Emaxnone': 1.0}

    def test_split_setting(self):
        self.assertEqual(floor.split_setting('dE0.2_Emin0_Emaxnone_sig1e-2'), ('dE0.2_Emin0_Emaxnone', 1e-2))
        self.assertEqual(floor.split_setting('dE0.2_sig3.5e-05_Emin2'), ('dE0.2_Emin2', 3.5e-5))
        self.assertEqual(floor.split_setting('dE0.2_Emin0_Emaxnone'), ('dE0.2_Emin0_Emaxnone', None))

    def test_extract_analyse_and_plot_recover_the_injected_floor_dependence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tag, rx, t9s, truth, err = _write_floor_study(root / 'arm', self.FLOORS, self.BIAS)
            x0_csv = root / 'x0.csv'
            x0_csv.write_text("target,x0_0.5,x0self_0.5,x0_1\n22Mg,%.17g,0,%.17g\n" % (2 * np.exp(-5), 2 * np.exp(-5)))
            extract.extract({'ld1_cl0': str(root / 'arm')}, [('22Mg', tag, rx)], root / 'csv', runs=16, t9s=t9s,
                            pace=NO_PAUSE, log=lambda *a, **k: None)
            with open(root / 'csv' / 'fits.csv') as fh:
                header = fh.readline().strip().split(',')
            self.assertEqual(header[-5:], ['sigma_floor', 'objective', 'n_at_bound', 'observable', 'rate_source'])
            tables = analyse.analyse(root / 'csv', root / 'out', n_boot=200, seed=0, x0_path=x0_csv)
            header, rows = tables['floor_systematics']
            rows = [dict(zip(header, r)) for r in rows]
            self.assertEqual({r['family'] for r in rows}, {'dE0.2_Emin0_Emaxnone'})      # dE0.5 has one floor
            for r in rows:
                with self.subTest(target=r['target'], T9=r['T9'], floor=r['sigma_floor']):
                    b = self.BIAS[r['setting']]
                    self.assertAlmostEqual(r['sigma_floor'], self.FLOORS[r['setting']])
                    self.assertAlmostEqual(r['p50'], b * float(np.exp(np.median(np.log(err)))), delta=1e-4 * b)
                    self.assertAlmostEqual(r['fit_vs_ref'], b, delta=1e-4 * b)      # paired: the run error cancels
                    self.assertAlmostEqual(r['fit_vs_ref_p16'], b, delta=1e-4 * b)
                    self.assertLessEqual(r['fit_vs_ref_ci16'], r['fit_vs_ref'] + 1e-9)
                    self.assertAlmostEqual(r['x0_truth'], float(np.exp(np.median(np.log(2 * np.exp(-5) / truth)))),
                                           delta=1e-4)
                    self.assertEqual(r['is_reference'], r['sigma_floor'] == 1e-10)
                    self.assertAlmostEqual(r['frac_at_bound'], 0.25)
                    self.assertEqual(r['n'], 16)
            ft = [dict(zip(tables['fit_truth'][0], r)) for r in tables['fit_truth'][1]]
            self.assertTrue(all(np.isfinite(r['x0_truth']) for r in ft))
            self.assertIn('Rate vs data sensitivity floor', (root / 'out' / 'summary.md').read_text())
            png = root / 'floor.png'
            floor.main(['--table', str(root / 'out' / 'floor_systematics.csv'), '--arm', 'ld1_cl0',
                        '--family', 'dE0.2_Emin0_Emaxnone', '--out', str(png)])
            self.assertGreater(png.stat().st_size, 10000)
            with self.assertRaises(ValueError):
                floor.plot_floor_systematics(tables['floor_systematics'], root / 'x.png', 'ld1_cl0', 'nope')

    def test_old_fits_csv_without_floor_columns_falls_back_to_setting_names(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'truth.csv').write_text("arm,target,run,seed,layout,truth_1\n"
                                            + "".join(f"a,X,{j},{j},RatesMC 2.2+,{1 + j}\n" for j in range(6)))
            (root / 'fits.csv').write_text("arm,target,setting,run,status,e_lo,chi2,fit_1\n" + "".join(
                f"a,X,{s},{j},ok,0,1,{(1 + j) * b}\n" for j in range(6) for s, b in (('dE1', 1.0), ('dE1_sig1e-3', 2.0))))
            tables = analyse.analyse(root, root / 'out', n_boot=50, seed=0)
            rows = [dict(zip(tables['floor_systematics'][0], r)) for r in tables['floor_systematics'][1]]
            got = {(r['target'], r['sigma_floor']): r['fit_vs_ref'] for r in rows}
            self.assertAlmostEqual(got[('X', 1e-10)], 1.0)
            self.assertAlmostEqual(got[('X', 1e-3)], 2.0)
            self.assertTrue(all(np.isnan(r['x0_truth']) and np.isnan(r['frac_at_bound']) for r in rows))

    def test_x0_reader(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x0.csv'
            path.write_text("target,x0_0.5,x0self_0.5,x0_1\n14O,1e-4,9e-5,1.7\n18Ne,3e-7,,0\n")
            x0 = readers.read_x0_rates(path, (0.5, 1.0, 2.0))
            self.assertEqual(x0['14O'][0.5], 1e-4)
            self.assertTrue(np.isnan(x0['18Ne'][1.0]) and np.isnan(x0['14O'][2.0]))
            path.write_text("name,x0_1\n14O,1\n")
            with self.assertRaises(readers.UnknownLayoutError):
                readers.read_x0_rates(path, (1.0,))


class EndToEndTest(unittest.TestCase):
    """extract -> analyse on synthetic cl0/cl2 study trees with a known captured share."""

    def test_extract_and_analyse_recover_the_injected_cluster_effect(self):
        tag, rx, setting, t9s = '22Mg_ap_25Al', '22Mg(a,p)25Al', 'dE0.2_Emin0_Emaxnone', (0.5, 1.0)
        rng = np.random.default_rng(11)
        n = 12
        truth0 = np.exp(rng.normal(-5, 1, n))
        shift = np.exp(rng.uniform(0.5, 2.0, n))
        fit0 = truth0 * np.exp(rng.normal(0, 0.3, n))
        share = 0.4
        ladder = [(400.0, 0), (650.5, 2)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            arms = {'ld1_cl0': root / 'cl0', 'ld1_cl2': root / 'cl2', 'ld2_cl0': root / 'ld2'}
            for arm, study in arms.items():
                runs = {}
                for j in range(n):
                    cl2 = arm == 'ld1_cl2'
                    scale = shift[j] if cl2 else 1.0
                    rates = {t: truth0[j] * scale * (10 if t == 1.0 else 1) for t in t9s}
                    fit = {t: fit0[j] * (shift[j] ** share if cl2 else 1.0) * (10 if t == 1.0 else 1) for t in t9s}
                    if cl2 and j == n - 1:
                        fit = None    # one failed fit in the cluster arm
                    top = {t: {'Res2': 0.9 if cl2 else 0.3, 'Res1': 0.1} for t in t9s}
                    _write_run(study, tag, rx, j, rates, top, fit, [setting], ladder)
                    states = [{'E_MeV': 0.6505, 'J': 2, 'l': 2, 'theta2': 0.5, 'theta2_before': 0.05}] if cl2 else []
                    runs[str(j)] = {'seed': 300000 + j + (7 if arm == 'ld2_cl0' else 0),
                                    'cluster_states': {'states': states}}
                if arm == 'ld1_cl2':     # a RatesMC.out cut short (killed job): a failed truth
                    _write_run(study, tag, rx, n, {0.5: 1e-5}, {}, None, [], ladder)
                meta = study / tag / 'resonances' / rx / f'{rx}_meta.json'
                meta.write_text(json.dumps({'resonance': {'runs': runs}}))
            csv_dir, out_dir = root / 'csv', root / 'out'
            extract.extract({k: str(v) for k, v in arms.items()}, [('22Mg', tag, rx)], csv_dir, runs=n + 1,
                            t9s=t9s, pace=NO_PAUSE, log=lambda *a, **k: None)
            tables = analyse.analyse(csv_dir, out_dir, n_boot=100, seed=0, t9_ref=1.0, headline=[setting])
            self.assertTrue((out_dir / 'summary.md').exists())

            header, rows = tables['completion']
            c = {(r[0], r[1], r[2]): dict(zip(header, r)) for r in rows}
            self.assertEqual(c[('22Mg', setting, 'ld1_cl0')]['flag'], 'complete')
            row = c[('22Mg', setting, 'ld1_cl2')]
            self.assertEqual((row['n_truth'], row['n_completed'], row['n_failed']), (n, n - 1, 1))
            self.assertEqual(row['flag'], 'underpowered:missing_or_crashed')    # 1 failure: KS cannot tell
            self.assertEqual((row['n_failed_no_npz'], row['n_failed_unreadable'], row['n_truth_truncated']), (1, 0, 1))
            self.assertEqual(row['p_ks_dominant_cluster'], 1.0)   # every run is dominant: nothing to separate

            header, rows = tables['cluster_effect']
            sel = [dict(zip(header, r)) for r in rows if r[0] == '22Mg' and r[4] == 1.0 and r[5] in ('all', 'dominant')]
            self.assertEqual({r['group'] for r in sel}, {'all', 'dominant'})
            for r in sel:
                self.assertEqual((r['arm0'], r['arm2'], r['n_paired']), ('ld1_cl0', 'ld1_cl2', n - 1))
                self.assertAlmostEqual(r['captured_share'], share, delta=1e-4)   # CSV rounding: 6 digits
                self.assertAlmostEqual(r['truth_shift'], float(np.exp(np.median(np.log(shift[:n - 1])))), delta=1e-4 * r['truth_shift'])

            header, rows = tables['arm_comparisons']
            labels = {(r[4], r[5]): r[6] for r in rows}
            self.assertEqual(labels[('ld1_cl0', 'ld2_cl0')], 'unpaired')
            truth_rows = [dict(zip(header, r)) for r in rows
                          if r[1] == 'truth' and r[3] == 0.5 and (r[4], r[5]) == ('ld1_cl0', 'ld2_cl0')]
            self.assertAlmostEqual(truth_rows[0]['ratio'], 1.0, delta=1e-5)

            header, rows = tables['fit_truth']
            ft = {(r[0], r[1], r[3]): dict(zip(header, r)) for r in rows if r[2] == setting}
            self.assertEqual(ft[('22Mg', 'ld1_cl2', 1.0)]['n'], n - 1)
            self.assertEqual(ft[('pooled:22Mg', 'ld1_cl0', 1.0)]['n'], n)


if __name__ == '__main__':
    unittest.main()
