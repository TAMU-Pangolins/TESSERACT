"""Verify the fit_observable (exclusive | binary) and fit_rate_source (astrorate | integrate) options.

Real TALYS 1.95 fixtures in fixtures/talys_observable:
  mg22_x0_binary.tot, mg22_x0_ap.tot   22Mg+a at the production x0 (talys.inp beside them),
                                       E_cm 0.5-10 MeV: the exit-channel check of 2026-12-15.
  mg22_x0_xs020000.tot                 the (a,2p) exclusive channel of the same run.
  closure_22Mg_xs_ap.tot               22Mg+a at x0 on the production 0.05 MeV grid (astro n),
  closure_22Mg_rate_astrorate.p        and astrorate.p from the same parameters (astro y,
                                       astrogs y): the round-1A closure pair.
The golden_exclusive.* files are the outputs of commit 7fbe619 for the
harness fit in talys_pipeline_harness.py, with the deterministic fake TALYS.
"""

import contextlib
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import talys_opt_with_unc as optimizer  # noqa: E402
import talys_pipeline_harness as harness  # noqa: E402

FIXTURES = harness.FIXTURES
NEW_DEFAULT_KEYS = {'fit_observable', 'fit_rate_source', 'fit_rate_primary', 'x_rate_astro', 'fit_rate_astro',
                    'replayed_evaluations', 'n_failed_evals', 'ended_on_failed_point'}


def configuration(ejectile='p', **script):
    return {'proj': 'a', 'ejec': ejectile, 'tar': 'Mg', 'A_tar': 22, 'script': script,
            'talys_fixed': {}, 'opt_params': [], '_exp_to_lab': 26.0 / 22.0}


def loaded_configuration(directory, extra=''):
    path = Path(directory) / 'tesseract.in'
    path.write_text(harness.CONFIG.format(exp_file='unused.csv', out_root=directory, extra=extra))
    return optimizer.load_config(str(path))


class _quiet:
    """Discard the optimizer's diagnostics."""

    def __enter__(self):
        self._redirect = contextlib.redirect_stdout(io.StringIO())
        return self._redirect.__enter__()

    def __exit__(self, *exc):
        return self._redirect.__exit__(*exc)


class TemporaryDirectoryTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def install(self, fixture, name):
        shutil.copy(FIXTURES / fixture, self.root / name)


class BinaryTotParsingTest(TemporaryDirectoryTest):
    def test_proton_column_is_read_by_header_name_from_a_real_file(self):
        self.install('mg22_x0_binary.tot', 'binary.tot')
        energy, sigma = optimizer.read_binary_tot(str(self.root), configuration(fit_observable='binary'))
        table = np.loadtxt(FIXTURES / 'mg22_x0_binary.tot', comments='#')
        np.testing.assert_array_equal(energy, table[:, 0])
        np.testing.assert_array_equal(sigma, table[:, 3])        # E gamma neutron proton ...
        self.assertEqual(len(energy), 39)
        self.assertEqual(sigma[0], 2.22256e-14)
        # Column 2 is gamma: reading it would silently fit (a,g).
        self.assertFalse(np.any(np.isclose(sigma[1:], table[1:, 1], rtol=1e-3, atol=0.0)))

    def test_binary_proton_is_exclusive_ap_plus_a2p(self):
        ap = np.loadtxt(FIXTURES / 'mg22_x0_ap.tot', comments='#')
        a2p = np.loadtxt(FIXTURES / 'mg22_x0_xs020000.tot', comments='#')
        self.install('mg22_x0_binary.tot', 'binary.tot')
        energy, sigma = optimizer.read_binary_tot(str(self.root), configuration())
        np.testing.assert_array_equal(energy, ap[:, 0])
        visible = sigma > 1e-6
        np.testing.assert_allclose(ap[visible, 1] + a2p[visible, 1], sigma[visible], rtol=0.01)

    def test_binary_tot_as_talys_xs_file_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'gamma column'):
            loaded_configuration(self.root, 'talys_xs_file = binary.tot')

    def test_other_ejectiles_select_their_own_column(self):
        self.install('mg22_x0_binary.tot', 'binary.tot')
        table = np.loadtxt(FIXTURES / 'mg22_x0_binary.tot', comments='#')
        for ejectile, column in [('g', 1), ('n', 2), ('a', 7)]:
            with self.subTest(ejectile=ejectile):
                _, sigma = optimizer.read_binary_tot(str(self.root), configuration(ejectile))
                np.testing.assert_array_equal(sigma, table[:, column])

    def test_column_follows_the_header_when_the_order_changes(self):
        lines = (FIXTURES / 'mg22_x0_binary.tot').read_text().splitlines()
        header = lines[4].lstrip('#').split()
        rows = [line.split() for line in lines[5:]]
        order = [0, 3, 1, 2, 4, 5, 6, 7]                            # proton second
        text = lines[:4] + ['# ' + ' '.join(header[i] for i in order)]
        text += [' '.join(row[i] for i in order) for row in rows]
        (self.root / 'binary.tot').write_text('\n'.join(text) + '\n')
        _, sigma = optimizer.read_binary_tot(str(self.root), configuration())
        np.testing.assert_array_equal(sigma, np.loadtxt(FIXTURES / 'mg22_x0_binary.tot', comments='#')[:, 3])

    def test_missing_binary_tot_fails_loudly(self):
        self.install('mg22_x0_ap.tot', 'ap.tot')
        cfg = configuration(fit_observable='binary')
        with self.assertRaisesRegex(optimizer.TalysOutputError, 'binary.tot.*filetotal'):
            optimizer.read_channel_xs(str(self.root), cfg)

    def test_missing_column_or_header_fails_loudly(self):
        text = (FIXTURES / 'mg22_x0_binary.tot').read_text()
        (self.root / 'binary.tot').write_text(text.replace('proton  ', 'other   '))
        with self.assertRaisesRegex(optimizer.TalysOutputError, "no 'proton' column"):
            optimizer.read_binary_tot(str(self.root), configuration())
        (self.root / 'binary.tot').write_text('\n'.join(line for line in text.splitlines()
                                                         if not line.startswith('#')))
        with self.assertRaisesRegex(optimizer.TalysOutputError, 'column header'):
            optimizer.read_binary_tot(str(self.root), configuration())

    def test_nonfinite_values_are_a_failed_run_not_an_error(self):
        text = (FIXTURES / 'mg22_x0_binary.tot').read_text()
        (self.root / 'binary.tot').write_text(text.replace('1.16408E-09', 'NaN'))
        with _quiet():
            self.assertIsNone(optimizer.read_binary_tot(str(self.root), configuration()))


class ObservableSwitchTest(TemporaryDirectoryTest):
    def test_switch_changes_the_fitted_data_vector_on_the_same_bins(self):
        self.install('mg22_x0_binary.tot', 'binary.tot')
        self.install('mg22_x0_ap.tot', 'ap.tot')
        exclusive = optimizer._ap_tot_in_exp_frame(
            optimizer.read_channel_xs(str(self.root), configuration()), configuration())
        binary = optimizer._ap_tot_in_exp_frame(
            optimizer.read_channel_xs(str(self.root), configuration(fit_observable='binary')),
            configuration(fit_observable='binary'))
        np.testing.assert_array_equal(exclusive[0], binary[0])     # same energies, same frame
        ap = np.loadtxt(FIXTURES / 'mg22_x0_ap.tot', comments='#')
        np.testing.assert_array_equal(exclusive[1], ap[:, 1])
        np.testing.assert_allclose(exclusive[0], ap[:, 0] * 22.0 / 26.0)
        # The same GL20 bin averaging on the fixed TALYS grid for both observables.
        cfg = configuration()
        centres = np.arange(1.0, 9.6, 0.5)
        cfg['_x_exp'] = centres
        optimizer.configure_talys_energies(cfg, centres, 0.5, 20, grid_step=0.25)
        cfg['_talys_grid'] = exclusive[0]
        y_exclusive = optimizer.talys_to_bins(exclusive[1], cfg, len(centres))
        y_binary = optimizer.talys_to_bins(binary[1], cfg, len(centres))
        ratio = y_exclusive / y_binary
        self.assertTrue(np.all(np.abs(ratio[centres <= 2.0] - 1.0) < 0.05))
        # (a,2p) removes most binary protons from ap.tot at the top: 0.13 at 9.8 MeV.
        self.assertTrue(np.all(ratio[centres >= 9.0] < 0.25))
        self.assertTrue(np.all(np.diff(ratio[centres >= 3.0]) < 0))

    def test_binary_requests_binary_tot_and_exclusive_input_is_unchanged(self):
        for extra, expected in [('', False), ('fit_observable = binary', True)]:
            with self.subTest(extra=extra):
                cfg = loaded_configuration(self.root, extra)
                cfg['_x_exp'] = np.array([2.0, 3.0])
                optimizer.write_talys_files(str(self.root), np.array([1.0, 2.0]), cfg)
                text = (self.root / 'talys.inp').read_text()
                self.assertEqual('filetotal y' in text, expected)

    def test_end_to_end_binary_fit_reads_the_binary_column(self):
        npz, log, _ = harness.run_pipeline(self.root, extra='fit_observable = binary')
        with np.load(npz) as saved:
            energies = saved['x_xs']
            self.assertEqual(str(saved['fit_observable']), 'binary')
            rv = saved['params_best'][0]
            exp_to_lab = loaded_configuration(self.root)['_exp_to_lab']
            expected = 400.0 * np.exp(-14.0 * rv / np.sqrt(energies * exp_to_lab))
            np.testing.assert_allclose(saved['y_xs'], expected, rtol=1e-4)   # energies printed to 6 digits
        self.assertIn('Observable  : binary (binary.tot column proton)', log.read_text())
        inputs = (self.root / 'talys_inputs.txt').read_text().split('----\n')[:-1]
        fit_inputs = [text for text in inputs if 'astro   n' in text]
        self.assertTrue(fit_inputs and all('filetotal y' in text for text in fit_inputs))

    def test_missing_binary_tot_stops_the_fit(self):
        with self.assertRaises(optimizer.TalysOutputError):
            harness.run_pipeline(self.root, extra='fit_observable = binary',
                                 env={'FAKE_TALYS_NO_BINARY': '1'})
        self.assertFalse(list(self.root.glob('talys_opt/RUN_0/*.npz')))


class DefaultGoldenTest(TemporaryDirectoryTest):
    """The default (exclusive, astrorate) path must reproduce commit 7fbe619.

    With git and the commit available (CI checks out the full history), the
    7fbe619 module is run on this machine and every output must match it byte
    for byte. Otherwise the stored golden files (made with 7fbe619 on the
    development machine) are compared to 1e-9, since the last bit of a Powell
    fit differs between platforms.
    """

    def _check_new_fields(self, saved, text):
        self.assertEqual(str(saved['fit_observable']), 'exclusive')
        self.assertEqual(str(saved['fit_rate_source']), 'astrorate')
        self.assertEqual(str(saved['fit_rate_primary']), 'fit_rate_astro')
        np.testing.assert_array_equal(saved['fit_rate_astro'], saved['y_best_rate'])
        new = [line for line in text.splitlines() if line.startswith(('Observable', 'Rate source'))]
        self.assertEqual(new, ['Observable  : exclusive (ap.tot)',
                               'Rate source : astrorate (rate table below = fit_rate_astro)'])

    @staticmethod
    def _old_lines(text):
        return ''.join(line for line in text.splitlines(keepends=True)
                       if not line.startswith(('Observable', 'Rate source')))

    def test_default_outputs_match_commit_7fbe619(self):
        for name in ('new', 'old'):
            (self.root / name).mkdir()
        npz, log, _ = harness.run_pipeline(self.root / 'new')
        text = harness.normalise_log(log.read_text(), self.root / 'new')
        reference = harness.load_reference_module()
        if reference is not None:
            ref_npz, ref_log, _ = harness.run_pipeline(self.root / 'old', module=reference)
            golden_text = harness.normalise_log(ref_log.read_text(), self.root / 'old')
            golden_inputs = (self.root / 'old' / 'talys_inputs.txt').read_text()
            exact = True
        else:
            ref_npz, golden_text = harness.GOLDEN_NPZ, harness.GOLDEN_LOG.read_text()
            golden_inputs = harness.GOLDEN_INPUTS.read_text()
            exact = False
        with np.load(npz, allow_pickle=False) as saved, np.load(ref_npz, allow_pickle=False) as golden:
            self.assertEqual(set(saved.files) - set(golden.files), NEW_DEFAULT_KEYS)
            self.assertFalse(set(golden.files) - set(saved.files))
            for key in golden.files:
                with self.subTest(key=key):
                    self.assertEqual(saved[key].dtype, golden[key].dtype)
                    self.assertEqual(saved[key].shape, golden[key].shape)
                    if exact or saved[key].dtype.kind not in 'fc':
                        self.assertEqual(saved[key].tobytes(), golden[key].tobytes())
                    else:
                        np.testing.assert_allclose(saved[key], golden[key], rtol=1e-9, atol=0)
            self._check_new_fields(saved, text)
        inputs = (self.root / 'new' / 'talys_inputs.txt').read_text()
        if exact:
            self.assertEqual(self._old_lines(text), golden_text)
            self.assertEqual(inputs, golden_inputs)
        else:
            self.assertEqual(len(self._old_lines(text).splitlines()), len(golden_text.splitlines()))
            self.assertEqual(inputs.count('----'), golden_inputs.count('----'))
            # Parameter values may differ in the last bit; the keywords may not.
            keywords = lambda text: [line.split()[0] for line in text.splitlines() if line.split()]  # noqa: E731
            self.assertEqual(keywords(inputs), keywords(golden_inputs))

    def test_reference_module_matches_the_stored_golden_files(self):
        """The stored golden files are 7fbe619's output (to 1e-9 on another platform)."""
        reference = harness.load_reference_module()
        if reference is None:
            self.skipTest('git or commit 7fbe619 unavailable')
        npz, _, _ = harness.run_pipeline(self.root, module=reference)
        with np.load(npz, allow_pickle=False) as saved, np.load(harness.GOLDEN_NPZ) as golden:
            self.assertEqual(set(saved.files), set(golden.files))
            for key in golden.files:
                if saved[key].dtype.kind in 'fc':
                    np.testing.assert_allclose(saved[key], golden[key], rtol=1e-9, atol=0)
                else:
                    self.assertEqual(saved[key].tobytes(), golden[key].tobytes())


class RateIntegrationTest(TemporaryDirectoryTest):
    def test_integrating_exclusive_ap_tot_reproduces_astrorate(self):
        cfg = loaded_configuration(self.root)
        self.install('closure_22Mg_xs_ap.tot', 'ap.tot')
        self.install('closure_22Mg_rate_astrorate.p', 'astrorate.p')
        energy, sigma = optimizer._ap_tot_in_exp_frame(optimizer.read_ap_tot(str(self.root), cfg), cfg)
        t9, astro = optimizer.read_astrorate(str(self.root), cfg)
        rate, tail = optimizer.maxwellian_rate(energy * cfg['_exp_to_cm'], sigma, t9, cfg['_mu_u'])
        ratio = astro / rate
        high = t9 >= 0.5
        self.assertLessEqual(np.max(np.abs(ratio[high] - 1.0)), 0.01)        # round-1A tolerance
        low = (t9 >= 0.3) & (t9 < 0.5)
        self.assertLessEqual(np.max(np.abs(ratio[low] - 1.0)), 0.025)        # documented low-T gap
        self.assertTrue(np.all(tail[t9 <= 3.0] < 1e-6))

    def test_constant_cross_section_matches_the_analytic_integral(self):
        mu, sigma_mb = 3.386, 50.0
        energy = np.linspace(0.01, 5.0, 400)
        t9 = np.array([0.5, 1.0, 3.0])
        rate, tail = optimizer.maxwellian_rate(energy, np.full_like(energy, sigma_mb), t9, mu)
        kt = t9 / optimizer.GK_PER_MEV
        antiderivative = lambda e: -kt * (e + kt) * np.exp(-e / kt)        # noqa: E731
        exact = (optimizer.RATE_CONSTANT / np.sqrt(mu * t9 ** 3) * sigma_mb * 1e-3
                 * (antiderivative(5.0) - antiderivative(0.01)))
        np.testing.assert_allclose(rate, exact, rtol=1e-5)          # trapezoid on 20000 points
        above = -antiderivative(5.0)                                 # sigma continued above 5 MeV
        np.testing.assert_allclose(tail, above / (above + antiderivative(5.0) - antiderivative(0.01)),
                                   rtol=1e-4)

    def test_integration_grid_extends_the_fitted_grid_down_to_emin(self):
        cfg = loaded_configuration(self.root)
        cfg['_talys_E_cm'] = np.linspace(1.0, 5.0, 41)
        grid = optimizer.integration_energies(cfg)
        self.assertAlmostEqual(grid[0], 0.1)
        self.assertAlmostEqual(grid[-1], 5.0)
        self.assertLessEqual(np.max(np.diff(grid)), 0.1 + 1e-12)            # talys_grid_step
        cfg['script'].update(rate_integrate_emin='0.3', rate_integrate_emax='8', rate_integrate_step='0.001')
        grid = optimizer.integration_energies(cfg)
        self.assertEqual((grid[0], grid[-1]), (0.3, 8.0))
        self.assertEqual(len(grid), optimizer.RATE_INTEGRATE_MAX_ENERGIES)   # TALYS energy limit

    def test_binary_factor_from_one_real_run(self):
        cfg = loaded_configuration(self.root)
        ap = np.loadtxt(FIXTURES / 'mg22_x0_ap.tot', comments='#')
        binary = np.loadtxt(FIXTURES / 'mg22_x0_binary.tot', comments='#')
        e_cm = binary[:, 0] / cfg['_exp_to_lab'] * cfg['_exp_to_cm']
        t9 = optimizer.TALYS_ASTRO_T9
        factor = optimizer.binary_correction_factor(
            optimizer.maxwellian_rate(e_cm, binary[:, 3], t9, cfg['_mu_u'])[0],
            optimizer.maxwellian_rate(e_cm, ap[:, 1], t9, cfg['_mu_u'])[0])
        self.assertTrue(np.all(np.abs(factor[t9 <= 1.0] - 1.0) <= 0.011))   # review: >= 0.99 at T9 <= 1
        self.assertAlmostEqual(factor[t9 == 3.0][0], 1.185, delta=0.01)     # review: x1.19 at T9 3
        self.assertTrue(np.all(np.diff(factor[t9 >= 0.5]) > 0))
        np.testing.assert_array_equal(optimizer.binary_correction_factor([0.0, 2.0, 1.0], [0.0, 0.0, 2.0]),
                                      [1.0, np.nan, 0.5])

    def test_binary_default_rate_is_astrorate_times_the_factor(self):
        npz, log, _ = harness.run_pipeline(self.root, extra='fit_observable = binary')
        cfg = loaded_configuration(self.root)
        with np.load(npz) as saved:
            self.assertEqual(str(saved['fit_rate_source']), 'astrorate_binary_corrected')
            self.assertEqual(str(saved['fit_rate_primary']), 'fit_rate_binary_corrected')
            np.testing.assert_array_equal(saved['y_best_rate'], saved['fit_rate_binary_corrected'])
            e_cm = saved['x_xs_integrate'] * cfg['_exp_to_cm']
            rb = optimizer.maxwellian_rate(e_cm, saved['y_xs_integrate_binary'], saved['x_rate'], cfg['_mu_u'])[0]
            rx = optimizer.maxwellian_rate(e_cm, saved['y_xs_integrate_exclusive'], saved['x_rate'], cfg['_mu_u'])[0]
            # rtol: where both unscaled integrals underflow, binary_correction_factor gives 1 and
            # the scaled factor gives the low-energy sigma ratio (1.002 for the fake TALYS).
            np.testing.assert_allclose(saved['fit_rate_binary_corrected'],
                                       saved['fit_rate_astro'] * optimizer.binary_correction_factor(rb, rx),
                                       rtol=3e-3)
            np.testing.assert_array_equal(saved['fit_rate_integrated'], rb)  # all rates are saved
            self.assertTrue(np.all(saved['fit_rate_binary_factor'] >= 1.0))
        self.assertIn('Rate source : astrorate_binary_corrected', log.read_text())

    def test_binary_corrected_rate_without_binary_tot_fails_loudly(self):
        cfg = loaded_configuration(self.root, 'fit_rate_source = astrorate_binary_corrected')
        cfg['_x_exp'] = np.linspace(1.0, 5.0, 5)
        with unittest.mock.patch.object(optimizer, 'run_talys_get_rate',
                                        return_value=((np.array([1.0]), np.array([2.0])), None)), \
             unittest.mock.patch.object(optimizer, 'run_talys_integration_xs', return_value={
                 'energy': np.linspace(0.1, 5.0, 50), 'exclusive': np.ones(50), 'binary': None,
                 'binary_error': 'no binary.tot'}), _quiet():
            x_rate, y_rate, info = optimizer.best_fit_rates(np.array([1.0, 2.0]), cfg)
        # The fit is kept with no primary rate (recoverable with --fix-rates), never lost.
        self.assertEqual((len(x_rate), len(y_rate)), (0, 0))
        np.testing.assert_array_equal(info['fit_rate_astro'], [2.0])

    def test_a_missing_binary_tot_after_the_fit_saves_the_fit_without_a_rate(self):
        npz, log, _ = harness.run_pipeline(self.root, extra='fit_rate_source = astrorate_binary_corrected',
                                           env={'FAKE_TALYS_NO_BINARY': '1'})
        with np.load(npz) as saved:
            self.assertEqual(len(saved['y_best_rate']), 0)
            self.assertTrue(len(saved['params_best']))
            self.assertTrue(len(saved['fit_rate_astro']))

    def test_factor_uses_the_common_support_and_cannot_underflow(self):
        cfg = loaded_configuration(self.root)
        ap = np.loadtxt(FIXTURES / 'mg22_x0_ap.tot', comments='#')
        binary = np.loadtxt(FIXTURES / 'mg22_x0_binary.tot', comments='#')
        exclusive = ap[:, 1].copy()
        exclusive[0] = 0.0                     # xseps zeroed the exclusive value only
        energy = binary[:, 0] / cfg['_exp_to_lab']
        out = {'energy': energy, 'exclusive': exclusive, 'binary': binary[:, 3], 'binary_error': None}
        astro = (optimizer.TALYS_ASTRO_T9.copy(), np.ones(len(optimizer.TALYS_ASTRO_T9)))
        with unittest.mock.patch.object(optimizer, 'run_talys_integration_xs', return_value=out), _quiet():
            t9, info = optimizer.integrated_rate_record(np.array([1.0, 2.0]), cfg, astro)
        factor = info['fit_rate_binary_factor']
        self.assertTrue(np.all(np.isfinite(factor)))
        self.assertTrue(np.all(np.abs(factor[t9 <= 0.5] - 1.0) < 2e-3))
        self.assertTrue(np.all(info['fit_rate_binary_factor_tail'][t9 <= 3.0] < 1e-3))
        self.assertTrue(info['fit_rate_binary_factor_ok'])
        self.assertIn('fit_rate_binary_corrected', info)
        # A factor that is not finite gives a flag and no corrected rate, never NaN in the rate.
        out['exclusive'] = np.zeros_like(exclusive)
        with unittest.mock.patch.object(optimizer, 'run_talys_integration_xs', return_value=out), \
             unittest.mock.patch.object(optimizer, 'run_talys_get_rate', return_value=(astro, None)), _quiet():
            t9, info = optimizer.integrated_rate_record(np.array([1.0, 2.0]), cfg, astro)
            cfg['script']['fit_rate_source'] = 'astrorate_binary_corrected'
            x_rate, y_rate, _ = optimizer.best_fit_rates(np.array([1.0, 2.0]), cfg)
        self.assertFalse(info['fit_rate_binary_factor_ok'])
        self.assertNotIn('fit_rate_binary_corrected', info)
        self.assertEqual((len(x_rate), len(y_rate)), (0, 0))

    def test_integrate_mode_saves_both_rates_and_uses_the_integral(self):
        npz, log, _ = harness.run_pipeline(self.root, extra='fit_observable = binary\nfit_rate_source = integrate')
        cfg = loaded_configuration(self.root)
        with np.load(npz) as saved:
            self.assertEqual(str(saved['fit_rate_primary']), 'fit_rate_integrated')
            np.testing.assert_array_equal(saved['y_best_rate'], saved['fit_rate_integrated'])
            np.testing.assert_array_equal(saved['x_rate'], saved['x_rate_astro'])
            rv = saved['params_best'][0]
            np.testing.assert_allclose(saved['fit_rate_astro'],
                                       1e3 * rv * np.exp(-3.0 / np.maximum(saved['x_rate_astro'], 0.1)),
                                       rtol=1e-5)
            expected, _ = optimizer.maxwellian_rate(saved['x_xs_integrate'] * cfg['_exp_to_cm'],
                                                    saved['y_xs_integrate'], saved['x_rate'], cfg['_mu_u'])
            np.testing.assert_array_equal(saved['fit_rate_integrated'], expected)
            self.assertAlmostEqual(float(saved['rate_integrate_emin']), 0.1, places=6)
            self.assertAlmostEqual(saved['x_xs_integrate'][0], 0.1)
            # The integrated cross section is the binary observable at the best fit.
            lab = saved['x_xs_integrate'] * cfg['_exp_to_lab']
            np.testing.assert_allclose(saved['y_xs_integrate'], 400.0 * np.exp(-14.0 * rv / np.sqrt(lab)),
                                       rtol=1e-4)
        text = log.read_text()
        self.assertIn('Rate source : integrate (rate table below = fit_rate_integrated)', text)


class OptionValidationTest(TemporaryDirectoryTest):
    def test_invalid_or_conflicting_settings_are_rejected_at_load(self):
        for extra, message in [('fit_observable = inclusive', 'fit_observable'),
                               ('fit_rate_source = talys', 'fit_rate_source'),
                               ('fit_observable = binary\ntalys_xs_file = ap.tot', 'talys_xs_file'),
                               ('fit_observable = binary\nfiletotal = n', 'filetotal'),
                               ('fit_rate_source = astrorate_binary_corrected\nfiletotal = n', 'filetotal')]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                loaded_configuration(self.root, extra)

    def test_defaults(self):
        cfg = loaded_configuration(self.root)
        self.assertEqual(optimizer.fit_observable(cfg['script']), 'exclusive')
        self.assertEqual(optimizer.fit_rate_source(cfg['script']), 'astrorate')
        cfg = loaded_configuration(self.root, 'fit_observable = Binary\nfit_rate_source = INTEGRATE')
        self.assertEqual(optimizer.fit_observable(cfg['script']), 'binary')
        self.assertEqual(optimizer.fit_rate_source(cfg['script']), 'integrate')
        cfg = loaded_configuration(self.root, 'fit_observable = binary')
        self.assertEqual(optimizer.fit_rate_source(cfg['script']), 'astrorate_binary_corrected')
        self.assertNotIn('fit_observable', cfg['talys_fixed'])

    def test_rate_recovery_skips_a_file_saved_with_other_settings(self):
        path = self.root / 'talys_results_x.npz'
        np.savez(path, x_rate=np.array([]), y_best_rate=np.array([]), param_names=np.array([]),
                 params_best=np.array([]), x_exp=np.array([1.0]), fit_observable='binary',
                 fit_rate_source='integrate')
        cfg = loaded_configuration(self.root)
        cfg['opt_params'] = []
        with _quiet():
            self.assertEqual(optimizer.fix_missing_rate(str(path), cfg, str(self.root / 'none.out')),
                             'param_mismatch')


class PlotReaderTest(TemporaryDirectoryTest):
    def test_npz_fallback_prefers_the_primary_rate_and_reads_old_files(self):
        from post_processing import plot_talys_results_new as results
        old = self.root / 'old.npz'
        np.savez(old, x_rate=np.array([1.0, 2.0]), y_best_rate=np.array([3.0, 4.0]))
        (x, y), reason = results._load_npz_rate(str(old))
        np.testing.assert_array_equal(y, [3.0, 4.0])
        self.assertIsNone(reason)
        new = self.root / 'new.npz'
        np.savez(new, x_rate=np.array([1.0, 2.0]), y_best_rate=np.array([3.0, 4.0]),
                 fit_rate_integrated=np.array([5.0, 6.0]), fit_rate_primary='fit_rate_integrated')
        (x, y), _ = results._load_npz_rate(str(new))
        np.testing.assert_array_equal(y, [5.0, 6.0])


if __name__ == '__main__':
    unittest.main()
