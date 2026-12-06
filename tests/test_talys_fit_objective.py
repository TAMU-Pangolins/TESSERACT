"""Verify the fit objectives (log and quasi-likelihood), bin averaging, per-parameter priors and saved diagnostics."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import integrate

import talys_opt_with_unc as topt


def smooth(E):
    """A smooth, steep stand-in for a TALYS cross section (mb)."""
    E = np.asarray(E, dtype=float)
    return 50.0 / E * np.exp(-6.0 / np.sqrt(E))


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def fit_scale_model(y_exp, x_exp, objective, x0=None, slope=False, extra_script=None):
    """
    Fit y_exp with TALYS replaced by c * smooth(E) (and * E**k if slope) by
    least squares; returns the best-fit parameters and the objective.
    """
    names = ['c', 'k'] if slope else ['c']
    x0 = x0 if x0 is not None else ((1.0, 0.0) if slope else (1.0,))
    lo, hi = [1e-3, -3.0], [1e3, 3.0]
    params = [topt.OptParam(n, n, x, lo[i], hi[i]) for i, (n, x) in enumerate(zip(names, x0))]
    script = {'exp_rel_err': '0.10', 'prior_rel_std': '0', 'debug_every': '0', 'fit_objective': objective,
              'xtol': '1e-12', 'ftol': '1e-12', 'gtol': '1e-12', 'maxiter': '400', 'lsq_diff_step': '1e-6'}
    script.update(extra_script or {})
    cfg = {'opt_params': params, 'script': script}

    def talys(p, _cfg):
        k = p[1] if slope else 0.0
        return x_exp, p[0] * smooth(x_exp) * x_exp ** k

    mask = np.ones(len(x_exp), dtype=bool)
    with patch.object(topt, 'run_talys_get_xs', side_effect=talys), quiet():
        obj = topt.make_objective(cfg, x_exp, y_exp, 0.1 * y_exp, mask)
        res = topt.run_least_squares(obj, np.array(x0, dtype=float), cfg)
    return res, obj


class ObjectiveRecoversTheRightMeanTest(unittest.TestCase):
    """
    Data = smooth curve x per-bin fluctuation x_i with E[x] = 1 (Porter-Thomas
    like: the mean of two chi^2_1 draws, i.e. an exponential). The rate needs
    the arithmetic mean of the data, here 1 x the curve. The quasi-likelihood
    must find it; the log objective finds the geometric mean exp(E ln x) =
    exp(-gamma) = 0.561 instead, so the test discriminates.
    """

    N = 4000

    def data(self, seed, kind='pt'):
        rng = np.random.default_rng(seed)
        x_exp = np.linspace(1.0, 9.0, self.N)
        if kind == 'pt':
            x = rng.chisquare(2, self.N) / 2.0
        else:
            x = rng.lognormal(-0.5 * 0.7 ** 2, 0.7, self.N)        # E[x] = 1, geometric mean exp(-0.245)
        return x_exp, smooth(x_exp) * x, x

    def test_quasi_likelihood_recovers_the_arithmetic_mean_and_log_the_geometric_mean(self):
        for kind, gm_pop in (('pt', np.exp(-np.euler_gamma)), ('lognormal', np.exp(-0.5 * 0.7 ** 2))):
            with self.subTest(kind=kind):
                x_exp, y, x = self.data(1, kind)
                se_am = np.std(x) / np.sqrt(self.N)
                se_gm = np.std(np.log(x)) / np.sqrt(self.N)
                ql, obj = fit_scale_model(y, x_exp, 'quasi_likelihood')
                log, _ = fit_scale_model(y, x_exp, 'log')
                c_ql, c_log = ql.x[0], log.x[0]
                # Exact estimators for a free scale with s = TALYS(x0) proportional to the curve
                self.assertAlmostEqual(c_ql, np.mean(x), delta=1e-6)
                self.assertAlmostEqual(c_log, np.exp(np.mean(np.log(x))), delta=1e-6)
                # ... and both within 3 standard errors of their population values
                self.assertLess(abs(c_ql - 1.0), 3 * se_am)
                self.assertLess(abs(np.log(c_log / gm_pop)), 3 * se_gm)
                # The two differ by far more than the statistics
                self.assertGreater(np.log(c_ql / c_log), 10 * max(se_am, se_gm))
                np.testing.assert_allclose(obj.scale, smooth(x_exp))

    def test_unbiased_over_many_data_sets_with_a_misplaced_scale_and_a_free_slope(self):
        # s is TALYS at x0 = (0.4, 0.5): neither the right level nor the right
        # shape. The quasi-likelihood stays unbiased (its estimating equation
        # has zero mean for any fixed s); the log fit stays at the geometric mean.
        c_ql, c_log, k_ql = [], [], []
        for seed in range(20):
            x_exp, y, _ = self.data(100 + seed)
            ql, _ = fit_scale_model(y[::4], x_exp[::4], 'quasi_likelihood', x0=(0.4, 0.5), slope=True)
            log, _ = fit_scale_model(y[::4], x_exp[::4], 'log', x0=(0.4, 0.5), slope=True)
            c_ql.append(ql.x[0])
            k_ql.append(ql.x[1])
            c_log.append(log.x[0])
        mean_ql, sem_ql = np.mean(c_ql), np.std(c_ql) / np.sqrt(len(c_ql))
        self.assertLess(abs(mean_ql - 1.0), 3 * sem_ql + 0.01)
        self.assertLess(abs(np.mean(k_ql)), 3 * np.std(k_ql) / np.sqrt(len(k_ql)) + 0.01)
        self.assertLess(np.median(c_log), 0.75)


class QuasiLikelihoodResidualTest(unittest.TestCase):
    def cfg(self, **script):
        base = {'exp_rel_err': '0.10', 'prior_rel_std': '0', 'debug_every': '0',
                'fit_objective': 'quasi_likelihood'}
        base.update(script)
        return {'opt_params': [SimpleNamespace(name='p', x0=1.0, lo=0.0, hi=2.0)], 'script': base}

    def test_residual_uses_the_scale_fixed_at_x0(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([10.0, 20.0, 30.0])
        s = np.array([5.0, 10.0, 60.0])
        model = np.array([12.0, 18.0, 30.0])
        with patch.object(topt, 'run_talys_get_xs', side_effect=[(x, s), (x, model), (x, model)]) as talys:
            obj = topt.make_objective(self.cfg(), x, y, 0.1 * y, np.ones(3, bool))
            r = obj.residuals(np.array([1.2]))
            obj.residuals(np.array([1.3]))
        self.assertEqual(talys.call_count, 3)                      # one run for s, then one per evaluation
        np.testing.assert_allclose(r, (y - model) / (0.1 * s))
        np.testing.assert_allclose(obj.scale, s)
        self.assertEqual(obj.fit_objective, 'quasi_likelihood')

    def test_scale_falls_back_to_the_data_where_talys_fails_or_is_zero(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([10.0, 20.0, 30.0])
        with patch.object(topt, 'run_talys_get_xs', return_value=None), quiet():
            obj = topt.make_objective(self.cfg(), x, y, 0.1 * y, np.ones(3, bool))
        np.testing.assert_allclose(obj.scale, y)
        with patch.object(topt, 'run_talys_get_xs', return_value=(x, np.array([5.0, 0.0, np.nan]))), quiet():
            obj = topt.make_objective(self.cfg(), x, y, 0.1 * y, np.ones(3, bool))
        np.testing.assert_allclose(obj.scale, [5.0, 20.0, 30.0])

    def test_given_scale_skips_the_x0_run_and_the_prior_keeps_its_units(self):
        x = np.array([1.0, 2.0])
        y = np.array([10.0, 20.0])
        cfg = self.cfg(prior_rel_std='0.2')
        with patch.object(topt, 'run_talys_get_xs', return_value=(x, y.copy())) as talys:
            obj = topt.make_objective(cfg, x, y, 0.1 * y, np.ones(2, bool), scale=y)
            self.assertAlmostEqual(obj(np.array([1.5])), (0.5 / 0.2) ** 2)
        self.assertEqual(talys.call_count, 1)

    def test_log_is_the_default_and_unknown_objectives_are_refused(self):
        self.assertEqual(topt.fit_objective_name({}), 'log')
        self.assertEqual(topt.fit_objective_name({'fit_objective': 'QL'}), 'quasi_likelihood')
        self.assertEqual(topt.fit_objective_name({'fit_objective': 'gamma'}), 'gamma_deviance')
        with self.assertRaisesRegex(ValueError, 'fit_objective'):
            topt.fit_objective_name({'fit_objective': 'linear'})
        x = np.array([1.0, 2.0])
        y = np.array([10.0, 20.0])
        cfg = self.cfg()
        del cfg['script']['fit_objective']
        with patch.object(topt, 'run_talys_get_xs', return_value=(x, 2 * y)) as talys:
            obj = topt.make_objective(cfg, x, y, 0.1 * y, np.ones(2, bool))
            r = obj.residuals(np.array([1.0]))
        self.assertEqual(talys.call_count, 1)                      # no x0 run for the log objective
        np.testing.assert_allclose(r, -np.log(2.0) / 0.1)
        self.assertTrue(np.all(np.isnan(obj.scale)))


def coulomb_like(E, b):
    """Sub-barrier penetrability shape exp(-b / sqrt(E)) / E."""
    E = np.asarray(E, dtype=float)
    return np.exp(-b / np.sqrt(E)) / E


class PointsPerBinTest(unittest.TestCase):
    """GL3 is badly low across a wide sub-barrier bin; GL20 matches the exact average."""

    B = (36.0, 48.0, 60.0, 75.0)    # 0.9895 Z1 Z2 sqrt(mu) for alpha + 18Ne ... 38Ca

    def exact(self, lo, hi, b):
        val, _ = integrate.quad(coulomb_like, lo, hi, args=(b,), epsabs=0, epsrel=1e-12, limit=200)
        return val / (hi - lo)

    def test_defaults(self):
        self.assertEqual(topt.default_points_per_bin(0.05), 20)
        self.assertEqual(topt.default_points_per_bin(None), 3)

    def test_gl20_matches_analytic_bin_averages_and_gl3_does_not(self):
        for (lo, hi) in ((0.1, 2.1), (1.0, 3.0), (2.0, 2.5), (3.0, 3.2)):
            for b in self.B:
                with self.subTest(bin=(lo, hi), b=b):
                    exact = self.exact(lo, hi, b)
                    centre, width = np.array([(lo + hi) / 2]), hi - lo
                    E20, w20 = topt.talys_bin_grid(centre, width, 20)
                    E3, w3 = topt.talys_bin_grid(centre, width, 3)
                    q20 = topt.talys_bin_average(coulomb_like(E20, b), w20)[0] / exact
                    q3 = topt.talys_bin_average(coulomb_like(E3, b), w3)[0] / exact
                    self.assertAlmostEqual(q20, 1.0, delta=1e-3)
                    if (lo, hi) == (0.1, 2.1):
                        self.assertLess(q3, 0.92)            # x0.38-0.90 in the review
        # The GL3 deficit on the 2 MeV first bin grows with the barrier
        q3 = []
        for b in self.B:
            E3, w3 = topt.talys_bin_grid(np.array([1.1]), 2.0, 3)
            q3.append(topt.talys_bin_average(coulomb_like(E3, b), w3)[0] / self.exact(0.1, 2.1, b))
        self.assertTrue(np.all(np.diff(q3) < 0))

    def test_fixed_grid_with_20_nodes_reproduces_the_exact_averages(self):
        # The production layout: TALYS on a 0.05 MeV grid, interpolated to the
        # nodes; 20 nodes add no TALYS energies beyond the slightly wider span.
        for width in (2.0, 0.5, 0.2):
            with self.subTest(width=width):
                centres = np.arange(0.1 + width / 2, 6.0, width)
                cfg3, cfg20 = {}, {}
                topt.configure_talys_energies(cfg3, centres, width, 3, 0.05)
                topt.configure_talys_energies(cfg20, centres, width, 20, 0.05)
                self.assertLessEqual(len(cfg20['_talys_grid']), 1.1 * len(cfg3['_talys_grid']))   # node span only
                b = 48.0
                avg = topt.talys_to_bins(coulomb_like(cfg20['_talys_grid'], b), cfg20, len(centres))
                exact = np.array([self.exact(c - width / 2, c + width / 2, b) for c in centres])
                np.testing.assert_allclose(avg / exact, 1.0, atol=2e-3)


class PerParameterPriorTest(unittest.TestCase):
    def test_old_lines_parse_as_before(self):
        op = topt._parse_opt_line('T 13 25 2.167 0.1 10.0')
        self.assertEqual((op.name, op.prefix, op.x0, op.lo, op.hi), ('T_13_25', 'T 13 25', 2.167, 0.1, 10.0))
        self.assertIsNone(op.prior_rel)
        self.assertIsNone(op.prior_abs)

    def test_options_set_the_prior_and_narrow_the_bounds(self):
        op = topt._parse_opt_line('rvadjust a 1.0 0.5 10.0 prior=0.1 box=0.15')
        self.assertEqual((op.prefix, op.prior_rel), ('rvadjust a', 0.1))
        self.assertAlmostEqual(op.lo, 0.85)
        self.assertAlmostEqual(op.hi, 1.15)
        op = topt._parse_opt_line('E0 13 25 -0.04 -5.0 5.0 prior_abs=0.5 box_abs=1.0')
        self.assertEqual((op.prior_abs, op.lo, op.hi), (0.5, -1.04, 0.96))
        op = topt._parse_opt_line('E0 13 25 -4.5 -5.0 5.0 box_abs=1.0')       # the line's bounds stay hard
        self.assertEqual((op.lo, op.hi), (-5.0, -3.5))
        self.assertEqual(topt._parse_opt_line('a 13 25 3.8 1 10 prior=none').prior_rel, 0.0)

    def test_bad_options_are_refused(self):
        for line in ('T 13 25 2.1 0.1 10 width=0.1', 'T 13 25 2.1 0.1 10 prior=0.1 prior_abs=1',
                     'T 13 25 2.1 0.1 10 box=0.1 box_abs=1', 'T 13 25 2.1 0.1 10 prior=-1',
                     'T prior=0.1 13 25 2.1 0.1 10', 'T 13 25 2.1 0.1 10 prior=x'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                topt._parse_opt_line(line)

    def test_prior_widths_absolute_relative_and_global(self):
        ops = [topt._parse_opt_line('E0 13 25 -0.04 -5 5 prior_abs=0.5'),
               topt._parse_opt_line('T 13 25 2.0 0.1 10 prior=0.1'),
               topt._parse_opt_line('a 13 25 4.0 1 10'),
               topt._parse_opt_line('rvadjust a 1.0 0.5 2 prior=0')]
        np.testing.assert_allclose(topt.prior_widths(ops, 2.0, 0.1), [0.5, 0.2, 8.0, np.inf])
        # A 10 % relative prior would have frozen this E0 at a 0.01 MeV width
        np.testing.assert_allclose(topt.prior_widths(ops[:1], 0.1, 0.1), [0.5])
        self.assertAlmostEqual(topt.prior_widths([topt._parse_opt_line('E0 13 25 -0.04 -5 5')], 0.1, 0.1)[0], 0.01)

    def test_evaluator_preset(self):
        lines = ['rvadjust a 1.0 0.5 10.0', 'avadjust a 1.0 0.5 10.0', 'T 13 25 2.0 0.1 10.0',
                 'a 13 25 4.0 1.0 10.0', 'E0 13 25 -0.04 -5.0 5.0', 'E0 14 26 0.3 -5 5 prior_abs=0.2',
                 'gadjust 14 26 1.0 0.1 10.0']
        ops = [topt._parse_opt_line(x) for x in lines]
        with quiet() as out:
            got = topt.apply_fit_constraints(ops, 'evaluator', [topt._explicit_options(x) for x in lines])
        bounds = [(o.lo, o.hi) for o in got]
        np.testing.assert_allclose(bounds[:5], [(0.85, 1.15), (0.85, 1.15), (1.6, 2.4), (3.2, 4.8), (-1.04, 0.96)])
        self.assertEqual(bounds[5], (-0.7, 1.3))
        self.assertEqual(bounds[6], (0.1, 10.0))                 # not in the preset: unchanged, and reported
        self.assertIn('gadjust_14_26', out.getvalue())
        np.testing.assert_allclose(topt.prior_widths(got, 2.0, 0.1), [0.1, 0.1, 0.2, 0.4, 0.5, 0.2, 2.0])
        self.assertEqual(topt.apply_fit_constraints(ops, None), ops)
        with self.assertRaisesRegex(ValueError, 'fit_constraints'):
            topt.apply_fit_constraints(ops, 'strict')

    def test_load_config_applies_options_and_preset(self):
        text = ("[basics]\nprojectile_Z = 2\nprojectile_A = 4\ntarget_Z = 12\ntarget_A = 22\n"
                "ejectile_Z = 1\nejectile_A = 1\nresidual_Z = 13\nresidual_A = 25\n"
                "[talys]\nfit_constraints = evaluator\nfit_objective = quasi_likelihood\nldmodel = 1\n"
                "\\opt\nT 13 25 2.0 0.1 10.0   # comment\nE0 13 25 -0.04 -5.0 5.0 prior_abs=0.3\n\\opt\n")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.in'
            path.write_text(text)
            cfg = topt.load_config(str(path))
        self.assertEqual(cfg['talys_fixed'], {'ldmodel': '1'})          # neither key reaches talys.inp
        T, E0 = cfg['opt_params']
        self.assertEqual((T.prefix, T.prior_rel), ('T 13 25', 0.10))
        self.assertAlmostEqual(T.hi, 2.4)
        self.assertEqual((E0.prefix, E0.prior_abs, E0.lo, E0.hi), ('E0 13 25', 0.3, -1.04, 0.96))

    def test_objective_applies_each_parameters_own_prior(self):
        ops = [topt._parse_opt_line('E0 13 25 0.0 -5 5 prior_abs=0.5'),
               topt._parse_opt_line('T 13 25 2.0 0.1 10 prior=0')]
        cfg = {'opt_params': ops, 'script': {'prior_rel_std': '2.0', 'prior_abs_floor': '0.1', 'debug_every': '0'}}
        x = np.array([1.0, 2.0])
        y = np.array([1.0, 1.0])
        with patch.object(topt, 'run_talys_get_xs', return_value=(x, y.copy())):
            obj = topt.make_objective(cfg, x, y, 0.1 * y, np.ones(2, bool))
            r = obj.residuals(np.array([0.5, 3.0]))
        np.testing.assert_allclose(r, [0.0, 0.0, 1.0, 0.0])


class SavedDiagnosticsTest(unittest.TestCase):
    def test_least_squares_returns_the_final_jacobian(self):
        rng = np.random.default_rng(3)
        x = np.linspace(1.0, 5.0, 40)
        y = smooth(x) * rng.lognormal(0, 0.1, x.size)
        res, obj = fit_scale_model(y, x, 'quasi_likelihood', slope=True)
        self.assertEqual(res.jac.shape, (x.size, 2))
        J = np.asarray(res.jac)
        # Analytic Jacobian of r = (y - c f E^k) / (0.1 s) at the solution
        c, k = res.x
        m = smooth(x) * x ** k
        expected = np.column_stack([-m, -c * m * np.log(x)]) / (0.1 * obj.scale)[:, None]
        np.testing.assert_allclose(J, expected, rtol=1e-3, atol=1e-6 * np.abs(expected).max())

    def test_parameter_diagnostics_flag_bounds(self):
        ops = [SimpleNamespace(name='a', x0=1.0, lo=0.0, hi=10.0), SimpleNamespace(name='b', x0=1.0, lo=0.0, hi=10.0),
               SimpleNamespace(name='c', x0=1.0, lo=0.0, hi=10.0)]
        d = topt.parameter_diagnostics(ops, np.array([0.005, 5.0, 9.995]))
        self.assertEqual(list(d['at_lower_bound']), [True, False, False])
        self.assertEqual(list(d['at_upper_bound']), [False, False, True])
        self.assertEqual(d['jacobian'].shape, (0, 3))
        np.testing.assert_allclose(d['bound_distance'], [5e-4, 0.5, 5e-4])

    def test_main_saves_the_diagnostics_and_the_analysis_reader_still_reads_them(self):
        from post_processing.study_analysis import readers
        centres = np.arange(1.1, 6.0, 0.2)
        truth = 1e3 * smooth(centres)
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / 'fit_dE_0.2_run0.csv'
            data.write_text("# E,sigma| dE=0.2\n" + "".join(f"{e},{s}\n" for e, s in zip(centres, truth)))
            ops = [topt._parse_opt_line('c 1.0 0.1 10 prior=0.5'), topt._parse_opt_line('k 0.2 -2 2 prior_abs=1')]
            script = {'exp_file': str(data), 'talys_output_dir': d, 'method': 'least_squares',
                      'fit_objective': 'quasi_likelihood', 'talys_grid_step': '0.05', 'e_fit_min': '0',
                      'debug_every': '0', 'maxiter': '60', 'prior_rel_std': '2.0'}
            cfg = {'opt_params': ops, 'script': script, 'tar': 'Mg', 'proj': 'a', 'ejec': 'p', 'residual': 'Al'}

            def talys(p, c):
                E = c['_talys_grid']
                return E, p[0] * 1e3 * smooth(E) * E ** p[1]

            rate = (np.array([0.5, 1.0, 2.0]), np.array([1e-9, 1e-5, 1e-2]))
            with patch('sys.argv', ['talys_opt_with_unc.py']), \
                    patch.object(topt, 'load_config', return_value=cfg), \
                    patch.object(topt, 'run_talys_get_xs', side_effect=talys), \
                    patch.object(topt, 'run_talys_get_rate', return_value=(rate, None)), \
                    patch.object(topt, 'plot_best_fit_xs'), patch.object(topt, 'plot_reaction_rate'), quiet():
                topt.main()
            npz = Path(d) / 'RUN_0' / 'talys_results_fit_dE_0.2_run0.npz'
            with np.load(npz, allow_pickle=False) as z:
                self.assertEqual(str(z['fit_objective']), 'quasi_likelihood')
                self.assertEqual(int(z['talys_points_per_bin']), 20)
                self.assertEqual(z['fit_scale'].shape, centres.shape)
                np.testing.assert_allclose(z['fit_scale'], truth * centres ** 0.2, rtol=0.03)   # TALYS(x0) bin averages
                self.assertAlmostEqual(float(np.nansum(z['chi2_residuals'] ** 2)), float(z['chi2']), places=6)
                self.assertAlmostEqual(float(np.sum(z['prior_residuals'] ** 2)), float(z['prior']), places=6)
                np.testing.assert_allclose(z['prior_sigma'], [0.5, 1.0])
                self.assertEqual(z['jacobian'].shape, (centres.size + 2, 2))
                self.assertEqual(z['at_lower_bound'].dtype, bool)
                np.testing.assert_allclose(z['params_best'], [1.0, 0.0], atol=0.05)
                self.assertEqual(list(z['param_names']), ['c', 'k'])
            fit = readers.read_fit(npz, (0.5, 1.0, 2.0))
            self.assertEqual(fit['status'], 'ok')
            self.assertEqual(fit['fit'][1.0], 1e-5)


class GammaDevianceTest(unittest.TestCase):
    """The Gamma deviance follows the arithmetic mean like the quasi-likelihood, without depending on x0."""

    def test_recovers_the_arithmetic_mean(self):
        rng = np.random.default_rng(1)
        x_exp = np.linspace(1.0, 9.0, 4000)
        x = rng.chisquare(2, x_exp.size) / 2.0
        gd, obj = fit_scale_model(smooth(x_exp) * x, x_exp, 'gamma_deviance')
        log, _ = fit_scale_model(smooth(x_exp) * x, x_exp, 'log')
        self.assertLess(abs(gd.x[0] - 1.0), 3 * np.std(x) / np.sqrt(x.size))
        self.assertGreater(np.log(gd.x[0] / log.x[0]), 0.4)              # log: exp(-gamma) = 0.56
        self.assertTrue(np.all(np.isnan(obj.scale)))                     # no x0 run, no scale

    def test_quasi_likelihood_depends_on_x0_when_the_model_cannot_follow_the_data_and_gamma_does_not(self):
        # Data steeper than c * smooth * E^k can follow (TALYS 'too flat'), with
        # Porter-Thomas fluctuations. The fixed-s quasi-likelihood weights each
        # bin by (m/s)^2, so its answer moves with x0; the deviance does not.
        rng = np.random.default_rng(5)
        x_exp = np.linspace(1.0, 9.0, 400)
        y = smooth(x_exp) * np.exp(-0.6 * np.log(x_exp / 3.0) ** 2) * rng.chisquare(2, x_exp.size) / 2.0
        low = x_exp < 2.0                                                # the 'Gamow window'
        got = {}
        for objective in ('quasi_likelihood', 'gamma_deviance'):
            for x0 in ((1.0, 0.0), (0.3, 1.2), (3.0, -1.2)):
                res, _ = fit_scale_model(y, x_exp, objective, x0=x0, slope=True)
                c, k = res.x
                got[objective, x0] = np.sum(c * smooth(x_exp[low]) * x_exp[low] ** k)
        ql = [got['quasi_likelihood', x0] for x0 in ((1.0, 0.0), (0.3, 1.2), (3.0, -1.2))]
        gd = [got['gamma_deviance', x0] for x0 in ((1.0, 0.0), (0.3, 1.2), (3.0, -1.2))]
        self.assertGreater(max(ql) / min(ql), 1.3)
        self.assertLess(max(gd) / min(gd), 1.001)


class ReviewFixesTest(unittest.TestCase):
    def test_gamma_deviance_residual(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([10.0, 20.0, 30.0])
        m = np.array([20.0, 20.0, 10.0])
        cfg = {'opt_params': [SimpleNamespace(name='p', x0=1.0, lo=0.0, hi=2.0)],
               'script': {'exp_rel_err': '0.10', 'prior_rel_std': '0', 'debug_every': '0',
                          'fit_objective': 'gamma_deviance'}}
        with patch.object(topt, 'run_talys_get_xs', return_value=(x, m)) as talys:
            obj = topt.make_objective(cfg, x, y, 0.1 * y, np.ones(3, bool))
            r = obj.residuals(np.array([1.0]))
        self.assertEqual(talys.call_count, 1)                      # no x0 run
        u = y / m
        np.testing.assert_allclose(r ** 2, 2 * (u - 1 - np.log(u)) / 0.01)
        np.testing.assert_array_equal(np.sign(r), [-1.0, 0.0, 1.0])

    def test_box_around_an_x0_outside_the_bounds_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            topt._parse_opt_line('E0 12 22 -6 -5 5 box_abs=0.5')
        ops = [topt._parse_opt_line('E0 12 22 -6 -5 5')]                # no box: parsed as before
        with self.assertRaisesRegex(ValueError, 'outside'), quiet():
            topt.apply_fit_constraints(ops, 'evaluator')

    def test_final_jacobian_for_powell_with_a_failed_column(self):
        centres = np.arange(1.1, 4.0, 0.2)
        truth = 1e3 * smooth(centres)
        ops = [topt._parse_opt_line('c 1.0 0.1 10'), topt._parse_opt_line('k 0.0 -2 2')]
        cfg = {'opt_params': ops, 'script': {'prior_rel_std': '0', 'debug_every': '0', 'lsq_diff_step': '1e-3'}}

        def talys(p, _cfg):
            if p[1] > 0.0005:                                          # k shifted up: TALYS fails
                return None
            return centres, p[0] * 1e3 * smooth(centres) * centres ** p[1]

        with patch.object(topt, 'run_talys_get_xs', side_effect=talys), quiet():
            obj = topt.make_objective(cfg, centres, truth, 0.1 * truth, np.ones(centres.size, bool))
            J = topt.final_jacobian(obj, np.array([1.0, 0.0]), ops, cfg['script'])
            self.assertIsNone(topt.final_jacobian(obj, np.array([1.0, 1.0]), ops, cfg['script']))
        np.testing.assert_allclose(J[:, 0], -np.log1p(1e-3) / 1e-3 / 0.1, rtol=1e-9)   # forward difference of -ln(c)/0.1
        self.assertTrue(np.all(np.isnan(J[:, 1])))

    def test_main_saves_a_jacobian_for_powell_only_on_request(self):
        centres = np.arange(1.1, 4.0, 0.2)
        truth = 1e3 * smooth(centres)
        for flag, rows in (('y', centres.size), ('n', 0)):
            with self.subTest(final_jacobian=flag), tempfile.TemporaryDirectory() as d:
                data = Path(d) / 'fit_dE_0.2_run0.csv'
                data.write_text("# E,sigma| dE=0.2\n" + "".join(f"{e},{s}\n" for e, s in zip(centres, truth)))
                ops = [topt._parse_opt_line('c 1.2 0.1 10')]
                script = {'exp_file': str(data), 'talys_output_dir': d, 'method': 'Powell', 'e_fit_min': '0',
                          'debug_every': '0', 'maxiter': '40', 'prior_rel_std': '0', 'final_jacobian': flag,
                          'fit_objective': 'gamma_deviance'}
                cfg = {'opt_params': ops, 'script': script, 'tar': 'Mg', 'proj': 'a', 'ejec': 'p', 'residual': 'Al'}
                talys = lambda p, c: (c['_talys_E_cm'], p[0] * 1e3 * smooth(c['_talys_E_cm']))
                with patch('sys.argv', ['talys_opt_with_unc.py']), \
                        patch.object(topt, 'load_config', return_value=cfg), \
                        patch.object(topt, 'run_talys_get_xs', side_effect=talys), \
                        patch.object(topt, 'run_talys_get_rate', return_value=((np.array([1.0]), np.array([1.0])), None)), \
                        patch.object(topt, 'plot_best_fit_xs'), patch.object(topt, 'plot_reaction_rate'), quiet():
                    topt.main()
                with np.load(Path(d) / 'RUN_0' / 'talys_results_fit_dE_0.2_run0.npz') as z:
                    self.assertEqual(z['jacobian'].shape, (rows, 1))
                    self.assertEqual(str(z['fit_objective']), 'gamma_deviance')
                    self.assertAlmostEqual(float(z['params_best'][0]), 1.0, delta=0.01)
                    self.assertEqual(z['bound_distance'].shape, (1,))


class FailedRunCostTest(unittest.TestCase):
    def test_a_failed_run_costs_more_than_any_valid_point(self):
        # Quasi-likelihood with data 300x above TALYS(x0): valid residuals ~3e3,
        # so a fixed 1e3 per entry would make a TALYS failure look better.
        x = np.array([1.0, 2.0, 3.0])
        s = np.array([1.0, 1.0, 1.0])
        y = 300.0 * s
        cfg = {'opt_params': [SimpleNamespace(name='p', x0=1.0, lo=0.0, hi=2.0)],
               'script': {'exp_rel_err': '0.10', 'prior_rel_std': '0', 'debug_every': '0',
                          'fit_objective': 'quasi_likelihood'}}
        with patch.object(topt, 'run_talys_get_xs', side_effect=[(x, s), (x, s), None]):
            obj = topt.make_objective(cfg, x, y, 0.1 * y, np.ones(3, bool))
            valid = obj.residuals(np.array([1.0]))
            failed = obj.residuals(np.array([1.5]))
        self.assertGreater(np.sum(failed ** 2), np.sum(valid ** 2))


if __name__ == '__main__':
    unittest.main()
