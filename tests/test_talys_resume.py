"""A fit resumed from its checkpoint must end where the uninterrupted fit ends.

Round-4 (2026-12-16): all 19 fits that exited "TALYS failed at best-fit
parameters" had been evicted and resumed, then landed on one host whose
TALYS processes were being killed by SIGTERM (return code -15). The fitter
scored every killed run as a bad parameter point (loss 1e99), Powell
'converged' at its start point with loss 1e99, the best-fit run was killed
too, and the checkpoint was deleted. Separately, a resumed Powell restarted
its direction set at the checkpoint's best point, so its result differed
from an uninterrupted fit (up to 3 % in rate in the round-2 control gate).

These tests run talys_opt_with_unc.main() end to end against the fake TALYS
(tests/fixtures/talys_observable/fake_talys.py) and interrupt it the way a
condor eviction does (SystemExit from the SIGTERM handler, mid-fit).
"""
import contextlib
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import talys_opt_with_unc as optimizer  # noqa: E402
import talys_pipeline_harness as harness  # noqa: E402

STEM = '22Mg_ap_25Al_integrated_xs_dE_0.2_run0'
# Enough iterations that an interrupted fit has work left to do.
POWELL = 'maxiter = 6\n'
EVALUATOR = POWELL + 'fit_constraints = evaluator\n'


class Evicted(SystemExit):
    """What the SIGTERM handler raises when condor evicts the job."""


def evict_after(n_runs):
    """run_talys_get_xs that is 'evicted' (SystemExit 143) on TALYS run n_runs + 1."""
    real = optimizer.run_talys_get_xs
    calls = {'n': 0}

    def run(params, cfg):
        calls['n'] += 1
        if calls['n'] > n_runs:
            raise Evicted(143)
        return real(params, cfg)
    return run


def talys_runs(root):
    log = Path(root) / 'talys_inputs.txt'
    return log.read_text().count('----\n') if log.exists() else 0


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        patcher = patch.object(optimizer, 'TALYS_KILL_RETRY_DELAYS', (0.0, 0.0), create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def directory(self, name):
        path = self.root / name
        path.mkdir()
        return path

    def run_dir(self, root):
        return root / 'talys_opt' / 'RUN_0'

    def uninterrupted(self, extra):
        root = self.directory('uninterrupted')
        npz, _, _ = harness.run_pipeline(root, extra=extra)
        return root, npz

    def interrupt(self, root, extra, n_runs):
        """Run the fit until it is evicted at TALYS run n_runs + 1."""
        with patch.object(optimizer, 'run_talys_get_xs', evict_after(n_runs)):
            with self.assertRaises(Evicted):
                harness.run_pipeline(root, extra=extra)
        self.assertTrue((self.run_dir(root) / 'checkpoint.json').exists())

    def assert_same_fit(self, npz, reference):
        with np.load(npz) as fit, np.load(reference) as ref:
            np.testing.assert_array_equal(fit['params_best'], ref['params_best'])
            np.testing.assert_array_equal(fit['y_best_rate'], ref['y_best_rate'])
            np.testing.assert_array_equal(fit['y_xs'], ref['y_xs'])
            self.assertEqual(float(fit['chi2']), float(ref['chi2']))
            self.assertTrue(bool(fit['resumed_from_checkpoint']))
            self.assertFalse(bool(ref['resumed_from_checkpoint']))

    def test_resumed_fit_equals_the_uninterrupted_fit(self):
        for extra in (POWELL, EVALUATOR):
            with self.subTest(extra=extra):
                self.setUp()
                ref_root, reference = self.uninterrupted(extra)
                n_total = talys_runs(ref_root)
                root = self.directory('resumed')
                self.interrupt(root, extra, n_total // 2)
                npz, _, stdout = harness.run_pipeline(root, extra=extra)
                self.assertIn(f'[checkpoint] Resuming {STEM} from ', stdout)
                self.assert_same_fit(npz, reference)
                # The interrupted half came from the log, not from TALYS
                # (TALYS ran n_total // 2 times before the eviction).
                with np.load(npz) as fit:
                    self.assertGreaterEqual(int(fit['replayed_evaluations']), n_total // 2 - 1)
                self.assertEqual(talys_runs(root), n_total)
                # Done: neither the checkpoint nor the evaluation log is left behind.
                self.assertEqual(sorted(p.name for p in self.run_dir(root).glob('*.json*')), [])

    def test_killed_talys_on_resume_keeps_the_checkpoint_and_the_retry_recovers(self):
        """The round-4 failure: every TALYS run of the resumed job is killed by SIGTERM."""
        _, reference = self.uninterrupted(POWELL)
        root = self.directory('killed')
        self.interrupt(root, POWELL, 10)
        with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()):
            harness.run_pipeline(root, extra=POWELL, env={'FAKE_TALYS_KILL': 'always'})
        # Not "TALYS failed at best-fit parameters" and no npz: a retryable stop.
        self.assertEqual(stopped.exception.code, 75)   # EXIT_TALYS_KILLED
        self.assertFalse((self.run_dir(root) / f'talys_results_{STEM}.npz').exists())
        self.assertIsNotNone(optimizer.checkpoint_load(
            str(self.run_dir(root) / 'checkpoint.json'), STEM, ['rvadjust_a', 'T_13_25']))
        self.assertTrue((self.run_dir(root) / f'evals_{STEM}.jsonl').exists())
        # The retry, on a healthy host, ends where the uninterrupted fit ends.
        npz, _, _ = harness.run_pipeline(root, extra=POWELL)
        self.assert_same_fit(npz, reference)

    def test_a_transient_kill_is_retried_without_changing_the_fit(self):
        _, reference = self.uninterrupted(POWELL)
        root = self.directory('transient')
        flag = root / 'kill_once'
        flag.write_text('')
        npz, _, stdout = harness.run_pipeline(root, extra=POWELL, env={'FAKE_TALYS_KILL': str(flag)})
        self.assertRegex(stdout, r'\[TALYS\] [0-9: -]+ killed by signal 15 \(attempt 1\)')
        self.assertFalse(flag.exists())
        with np.load(npz) as fit, np.load(reference) as ref:
            np.testing.assert_array_equal(fit['params_best'], ref['params_best'])
            np.testing.assert_array_equal(fit['y_best_rate'], ref['y_best_rate'])

    def test_resumed_parameters_are_inside_the_bounds_and_the_box(self):
        root = self.directory('box')
        self.interrupt(root, EVALUATOR, 12)
        npz, _, _ = harness.run_pipeline(root, extra=EVALUATOR)
        with np.load(npz) as fit:
            p, lo, hi = fit['params_best'], fit['param_lo'], fit['param_hi']
            # evaluator box: rvadjust 1.0 -/+ 15 %, T 2.0 -/+ 20 %, inside the \opt lines' bounds
            np.testing.assert_allclose(lo, [0.85, 1.6])
            np.testing.assert_allclose(hi, [1.15, 2.4])
            self.assertTrue(np.all((lo <= p) & (p <= hi)), (p, lo, hi))

    def test_a_log_from_another_configuration_is_not_replayed(self):
        root = self.directory('changed')
        self.interrupt(root, POWELL, 10)
        # Different data uncertainty → different objective → fingerprint mismatch.
        npz, _, _ = harness.run_pipeline(root, extra=POWELL + 'exp_rel_err = 0.2\n')
        with np.load(npz) as fit:
            self.assertEqual(int(fit['replayed_evaluations']), 0)

    def test_a_log_from_other_code_is_not_replayed(self):
        root = self.directory('other_code')
        self.interrupt(root, POWELL, 10)
        with patch.object(optimizer, '_code_identity', return_value=['another hash', None]):
            npz, _, _ = harness.run_pipeline(root, extra=POWELL)
        with np.load(npz) as fit:
            self.assertEqual(int(fit['replayed_evaluations']), 0)

    def test_a_larger_maxiter_continues_from_the_log(self):
        root = self.directory('maxiter')
        self.interrupt(root, 'maxiter = 2\n', 10)
        npz, _, _ = harness.run_pipeline(root, extra=POWELL)
        with np.load(npz) as fit:
            self.assertGreaterEqual(int(fit['replayed_evaluations']), 9)

    def assert_killed_then_recovers(self, extra, env, name):
        """The fit stops with 75 keeping its checkpoint and log; the retry equals the uninterrupted fit."""
        _, reference = self.uninterrupted(extra)
        root = self.directory(name)
        with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()):
            harness.run_pipeline(root, extra=extra, env=env)
        self.assertEqual(stopped.exception.code, 75)
        self.assertFalse((self.run_dir(root) / f'talys_results_{STEM}.npz').exists())
        self.assertTrue((self.run_dir(root) / 'checkpoint.json').exists())
        self.assertTrue((self.run_dir(root) / f'evals_{STEM}.jsonl').exists())
        npz, _, _ = harness.run_pipeline(root, extra=extra)
        with np.load(npz) as fit, np.load(reference) as ref:
            for key in ('params_best', 'y_best_rate', 'y_xs', 'chi2'):
                np.testing.assert_array_equal(fit[key], ref[key], err_msg=key)

    def test_a_killed_rate_run_stops_the_fit_with_75(self):
        self.assert_killed_then_recovers(POWELL, {'FAKE_TALYS_KILL_ASTRO': '1'}, 'rate_killed')

    def test_a_kill_inside_final_jacobian_stops_the_fit_with_75(self):
        extra = POWELL + 'final_jacobian = y\n'
        ref_root, _ = self.uninterrupted(extra)
        n_total = talys_runs(ref_root)     # fit, best fit, 1 + 2 Jacobian runs, rate
        shutil.rmtree(ref_root)
        counter = self.root / 'jac_counter'
        # Runs n_total - 1 (the last Jacobian run) and n_total (the rate) are killed.
        self.assert_killed_then_recovers(
            extra, {'FAKE_TALYS_KILL_AFTER': f'{counter}:{n_total - 2}'}, 'jac_killed')

    def test_a_crash_signal_is_a_failed_point_not_a_kill(self):
        """SIGSEGV at some parameters is TALYS failing there: scored as on 2e46df7, never exit 75."""
        env = {'FAKE_TALYS_SEGV_RV': '1.05'}
        npz, _, stdout = harness.run_pipeline(self.directory('segv'), extra=POWELL, env=env)
        self.assertIn('FAILED (returncode=-11)', stdout)
        self.assertNotIn('killed by signal', stdout)
        reference = harness.load_reference_module('2e46df7')
        if reference is None:
            self.skipTest('git or commit 2e46df7 not available')
        ref_npz, _, _ = harness.run_pipeline(self.directory('segv_2e46df7'), extra=POWELL, env=env,
                                             module=reference)
        with np.load(npz) as fit, np.load(ref_npz) as ref:
            for key in ('params_best', 'y_best_rate', 'chi2'):
                np.testing.assert_array_equal(fit[key], ref[key], err_msg=key)

    def test_least_squares_with_every_evaluation_failed_says_so(self):
        with self.assertRaises(SystemExit) as stopped:
            harness.run_pipeline(self.directory('lsq_fail'), env={'FAKE_TALYS_FAIL': '1'},
                                 extra='method = least_squares\nmaxiter = 5\n')
        self.assertIn('no TALYS evaluation succeeded', str(stopped.exception.code))


class ResumeStartTest(unittest.TestCase):
    """resume_start: where a resumed optimiser starts."""
    ops = [optimizer.OptParam('a', 'a', 1.0, 0.85, 1.15, None, None),
           optimizer.OptParam('t', 't', 2.0, 1.6, 2.4, None, None)]
    x0 = np.array([1.0, 2.0])

    def entry(self, params):
        return {'params': params, 'param_names': ['a', 't'], 'loss': 1.0, 'nfev': 9, 'timestamp': 't'}

    def test_with_an_evaluation_log_the_fit_restarts_from_x0(self):
        start, note = optimizer.resume_start(self.x0, self.ops, self.entry([1.1, 2.2]), 30)
        np.testing.assert_array_equal(start, self.x0)
        self.assertIn('replaying 30', note)

    def test_an_old_checkpoint_inside_the_box_is_the_start(self):
        start, _ = optimizer.resume_start(self.x0, self.ops, self.entry([1.1, 2.2]), 0)
        np.testing.assert_array_equal(start, [1.1, 2.2])

    def test_an_old_checkpoint_outside_the_box_is_not_used(self):
        for params in ([1.2, 2.2], [1.1, 1.5], [float('nan'), 2.0], [1.0]):
            with self.subTest(params=params):
                start, note = optimizer.resume_start(self.x0, self.ops, self.entry(params), 0)
                np.testing.assert_array_equal(start, self.x0)
                self.assertIn('outside the bounds', note)

    def test_no_checkpoint(self):
        start, note = optimizer.resume_start(self.x0, self.ops, None, 0)
        np.testing.assert_array_equal(start, self.x0)
        self.assertIsNone(note)


if __name__ == '__main__':
    unittest.main()
