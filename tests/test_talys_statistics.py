import os
import contextlib
import io
import errno
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import talys_opt_with_unc as topt
import tesseract


class _OptParam:
    def __init__(self, name="p1", x0=1.0, lo=0.0, hi=2.0):
        self.name, self.x0, self.lo, self.hi = name, x0, lo, hi


class BinAveragingHelpersTest(unittest.TestCase):
    def test_constant_cross_section_averages_to_itself(self):
        centres = np.array([1.0, 2.0, 3.0])
        for npb in (1, 3, 5):
            E, w = topt.talys_bin_grid(centres, 0.2, npb)
            avg = topt.talys_bin_average(np.full_like(E, 7.0), w)
            np.testing.assert_allclose(avg, 7.0)

    def test_linear_cross_section_averages_to_value_at_centre(self):
        centres = np.array([1.0, 2.0, 3.0])
        E, w = topt.talys_bin_grid(centres, 0.2, 5)
        avg = topt.talys_bin_average(3.0 * E, w)
        np.testing.assert_allclose(avg, 3.0 * centres, atol=1e-10)

    def test_n_per_bin_one_is_bin_centres(self):
        centres = np.array([1.0, 2.0, 3.0])
        E, w = topt.talys_bin_grid(centres, 0.2, 1)
        np.testing.assert_allclose(E, centres)
        np.testing.assert_allclose(w, 1.0)


class ChiSquarePriorScalingTest(unittest.TestCase):
    """
    chi2 must NOT be divided by dof in the objective; only chi2_red
    (reported separately) is. Dividing chi2 but not the prior would make
    the prior dof times stronger than its configured width implies.
    """

    def _cfg(self, **script_overrides):
        script = {'exp_rel_err': '0.10', 'prior_rel_std': '0.20',
                  'prior_abs_floor': '0.01', 'debug_every': '0'}
        script.update(script_overrides)
        return {'opt_params': [_OptParam()], 'script': script}

    def test_prior_is_not_scaled_by_dof(self):
        x_exp = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_exp = np.array([10.0, 20.0, 15.0, 8.0, 5.0])
        y_err = 0.1 * y_exp
        mask = np.ones(len(x_exp), dtype=bool)
        cfg = self._cfg()

        with patch.object(topt, 'run_talys_get_xs', return_value=(x_exp, y_exp.copy())):
            obj = topt.make_objective(cfg, x_exp, y_exp, y_err, mask)
            # At X0 with TALYS == y_exp, chi2 = 0 and prior = 0.
            self.assertAlmostEqual(obj(np.array([1.0])), 0.0)

            # Shift away from X0: the loss should be exactly the (undivided)
            # prior term, since chi2 is still 0.
            delta = 0.5
            prior_sigma = 0.20 * max(abs(1.0), 0.01)
            expected_prior = (delta / prior_sigma) ** 2
            total = obj(np.array([1.0 + delta]))
            self.assertAlmostEqual(total, expected_prior, places=9)

    def test_objective_equals_unnormalized_chi2_not_reduced(self):
        x_exp = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_exp = np.array([10.0, 20.0, 15.0, 8.0, 5.0])
        y_err = 0.1 * y_exp
        mask = np.ones(len(x_exp), dtype=bool)
        cfg = self._cfg()
        y_t_wrong = y_exp * 1.1  # 10% off everywhere -> nonzero chi2

        with patch.object(topt, 'run_talys_get_xs', return_value=(x_exp, y_t_wrong)):
            obj = topt.make_objective(cfg, x_exp, y_exp, y_err, mask)
            total = obj(np.array([1.0]))  # at X0, so prior = 0

        log_res = (np.log(y_exp) - np.log(y_t_wrong)) / 0.10
        dof = max(len(x_exp) - 1, 1)
        chi2 = float(np.sum(log_res ** 2))
        self.assertAlmostEqual(total, chi2, places=6)
        self.assertGreater(abs(total - chi2 / dof), 1e-3)


class LogarithmicResidualGuardTest(unittest.TestCase):
    """Logarithmic residuals for cross sections expressed in millibarns."""

    def _objective(self, experimental_cross_sections, model_cross_sections):
        configuration = {
            'opt_params': [_OptParam()],
            'script': {
                'exp_rel_err': '0.10',
                'prior_rel_std': '0',
                'debug_every': '0',
            },
        }
        energies_mev = np.linspace(2.0, 2.6, len(experimental_cross_sections))
        uncertainties = 0.10 * experimental_cross_sections
        fit_mask = np.ones(len(experimental_cross_sections), dtype=bool)
        with patch.object(
            topt,
            'run_talys_get_xs',
            return_value=(energies_mev, model_cross_sections),
        ):
            objective = topt.make_objective(
                configuration,
                energies_mev,
                experimental_cross_sections,
                uncertainties,
                fit_mask,
            )
            parameters = np.array([1.0])
            loss = objective(parameters)
            residuals = objective.residuals(parameters)
        return loss, residuals

    def test_small_positive_cross_sections_preserve_the_analytic_residual(self):
        experimental_cross_sections = np.full(4, 2e-10)
        model_cross_sections = np.full(4, 1e-10)
        loss, residuals = self._objective(
            experimental_cross_sections, model_cross_sections
        )

        expected_residual = np.log(2.0) / 0.10
        expected_loss = 4 * expected_residual ** 2
        self.assertAlmostEqual(loss, expected_loss, places=9)
        np.testing.assert_allclose(residuals, expected_residual, rtol=1e-12)
        self.assertAlmostEqual(float(residuals @ residuals), loss, places=12)

    def test_relative_residual_is_independent_of_cross_section_scale(self):
        expected_loss = 4 * (np.log(2.0) / 0.10) ** 2
        for model_cross_section in (1e-10, 1e-5, 1.0):
            with self.subTest(model_cross_section=model_cross_section):
                loss, _ = self._objective(
                    np.full(4, 2 * model_cross_section),
                    np.full(4, model_cross_section),
                )
                self.assertAlmostEqual(loss, expected_loss, places=9)

    def test_zero_and_subfloor_predictions_share_a_finite_guard(self):
        model_cross_sections = np.array([0.0, topt.FLOOR / 10, topt.FLOOR])
        loss, residuals = self._objective(
            np.ones(3), model_cross_sections
        )

        expected_residual = -np.log(topt.FLOOR) / 0.10
        np.testing.assert_allclose(residuals, expected_residual, rtol=1e-12)
        self.assertTrue(np.isfinite(loss))
        self.assertAlmostEqual(float(residuals @ residuals), loss, places=9)


class PerPointErrorColumnTest(unittest.TestCase):
    """
    The data file's third (uncertainty) column must set each point's
    sigma(ln y), not just the scalar exp_rel_err -- a point with a larger
    reported uncertainty should be downweighted relative to one with a
    smaller uncertainty, even when both differ from TALYS by the same
    relative amount.
    """

    def _cfg(self, **script_overrides):
        script = {'exp_rel_err': '0.10', 'prior_rel_std': '0.0',
                  'prior_abs_floor': '0.01', 'debug_every': '0'}
        script.update(script_overrides)
        return {'opt_params': [_OptParam()], 'script': script}

    def test_chi2_uses_per_point_sigma_not_scalar_exp_rel_err(self):
        x_exp = np.array([1.0, 2.0])
        y_exp = np.array([10.0, 10.0])
        y_err = np.array([1.0, 5.0])          # 10% and 50% relative error
        mask = np.ones(len(x_exp), dtype=bool)
        cfg = self._cfg()
        y_t = y_exp * 1.1                      # both points 10% off TALYS

        with patch.object(topt, 'run_talys_get_xs', return_value=(x_exp, y_t)):
            obj = topt.make_objective(cfg, x_exp, y_exp, y_err, mask)
            total = obj(np.array([1.0]))

        sigma_ln = y_err / y_exp               # [0.10, 0.50]
        log_res = (np.log(y_exp) - np.log(y_t)) / sigma_ln
        expected = float(np.sum(log_res ** 2))
        self.assertAlmostEqual(total, expected, places=6)

        # Using the scalar exp_rel_err for every point would give a
        # different (here, larger) chi2 -- confirming the per-point column
        # actually changes the result instead of being silently ignored.
        scalar_log_res = (np.log(y_exp) - np.log(y_t)) / 0.10
        scalar_chi2 = float(np.sum(scalar_log_res ** 2))
        self.assertGreater(abs(total - scalar_chi2), 1e-6)

    def test_nonpositive_error_column_falls_back_to_exp_rel_err(self):
        x_exp = np.array([1.0, 2.0])
        y_exp = np.array([10.0, 10.0])
        y_err = np.array([1.0, -1.0])           # second point: no usable error
        mask = np.ones(len(x_exp), dtype=bool)
        cfg = self._cfg(exp_rel_err='0.20')
        y_t = y_exp * 1.1

        with patch.object(topt, 'run_talys_get_xs', return_value=(x_exp, y_t)):
            obj = topt.make_objective(cfg, x_exp, y_exp, y_err, mask)
            total = obj(np.array([1.0]))

        sigma_ln = np.array([1.0 / 10.0, 0.20])  # point 1 from the column, point 2 the fallback
        log_res = (np.log(y_exp) - np.log(y_t)) / sigma_ln
        expected = float(np.sum(log_res ** 2))
        self.assertAlmostEqual(total, expected, places=6)


class BinAveragedComparisonTest(unittest.TestCase):
    """TALYS must be averaged over each bin before comparison, not read at the centre."""

    def test_talys_is_compared_against_its_own_bin_average(self):
        x_exp = np.array([1.0, 2.0])
        mask = np.ones(2, dtype=bool)
        width = 0.2
        E_sub, w_sub = topt.talys_bin_grid(x_exp, width, 3)

        # A steep (sub-Coulomb-like) fake cross section: centre value and
        # bin average genuinely differ for this.
        y_sub = np.exp(5.0 * E_sub)
        bin_avg = topt.talys_bin_average(y_sub, w_sub)
        centre_values = np.exp(5.0 * x_exp)
        self.assertFalse(np.allclose(bin_avg, centre_values))

        cfg = {
            'opt_params': [_OptParam()],
            'script': {'exp_rel_err': '0.10', 'prior_rel_std': '0', 'debug_every': '0'},
            '_bin_weights': w_sub,
        }

        with patch.object(topt, 'run_talys_get_xs', return_value=(E_sub, y_sub.copy())):
            # Data matching the bin average -> chi2 ~ 0.
            obj_avg = topt.make_objective(cfg, x_exp, bin_avg.copy(),
                                          0.1 * bin_avg, mask)
            self.assertLess(obj_avg(np.array([1.0])), 1e-6)

        with patch.object(topt, 'run_talys_get_xs', return_value=(E_sub, y_sub.copy())):
            # Data matching the bin CENTRE instead -> chi2 clearly nonzero,
            # proving the comparison isn't silently using centre values.
            obj_centre = topt.make_objective(cfg, x_exp, centre_values.copy(),
                                             0.1 * centre_values, mask)
            self.assertGreater(obj_centre(np.array([1.0])), 1e-3)


class ExpTableHeaderParsingTest(unittest.TestCase):
    """
    pd.read_csv(path, comment='#') with no explicit header= defaults to
    header=0, so for a file with only a '#'-prefixed header line (step 2's
    integrated-cross-section output), it silently took the first DATA row
    as column names and dropped it.
    """

    def test_hash_only_header_keeps_every_data_row(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fh:
            fh.write("# E (MeV),sigma (mb)| dE=0.2\n"
                     "1.0,2.0\n2.0,3.0\n3.0,4.0\n")
            path = fh.name
        try:
            table = topt.read_exp_table(path)
        finally:
            os.remove(path)
        self.assertEqual(len(table), 3)
        np.testing.assert_allclose(table[0], [1.0, 2.0])

    def test_real_integrated_xs_file_is_read_in_full(self):
        repo = Path(__file__).resolve().parent.parent
        path = repo / "22Mg_ap_25Al_integrated_xs_dE_0.2.csv"
        if not path.exists():
            self.skipTest("sample integrated-xs file not present in this checkout")
        with open(path) as fh:
            n_data_lines = sum(1 for ln in fh if not ln.startswith("#"))
        table = topt.read_exp_table(str(path))
        self.assertEqual(len(table), n_data_lines)

    def test_plain_text_header_without_hash_is_still_skipped(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fh:
            fh.write("E,sigma\n1.0,2.0\n2.0,3.0\n")
            path = fh.name
        try:
            table = topt.read_exp_table(path)
        finally:
            os.remove(path)
        self.assertEqual(len(table), 2)

    def test_file_with_no_header_row_keeps_all_rows(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fh:
            fh.write("1.0,2.0\n2.0,3.0\n")
            path = fh.name
        try:
            table = topt.read_exp_table(path)
        finally:
            os.remove(path)
        self.assertEqual(len(table), 2)


class CheckpointTest(unittest.TestCase):
    def test_final_talys_failure_clears_only_this_fits_checkpoint(self):
        for another_fit in (False, True):
            with self.subTest(another_fit=another_fit), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                data = root / "fit_dE_0.2_run0.csv"
                data.write_text("# E,sigma| dE=0.2\n2.0,1.0\n2.2,2.0\n")
                run_dir = root / "RUN_0"
                run_dir.mkdir()
                checkpoint = str(run_dir / "checkpoint.json")
                entry = {"params": [1.1], "param_names": ["p1"],
                         "loss": 1.0, "nfev": 3, "timestamp": "t"}
                topt.checkpoint_save(checkpoint, data.stem, entry)
                other_key = "fit_dE_0.5_run0"
                if another_fit:
                    topt.checkpoint_save(checkpoint, other_key, entry)
                cfg = {"opt_params": [_OptParam()],
                       "script": {"exp_file": str(data), "talys_output_dir": d}}
                result = SimpleNamespace(x=np.array([1.1]), fun=1.0)

                with patch("sys.argv", ["talys_opt_with_unc.py"]), \
                        patch.object(topt, "load_config", return_value=cfg), \
                        patch.object(topt, "minimize", return_value=result) as optimize, \
                        patch.object(topt, "run_talys_get_xs", return_value=None) as xs, \
                        patch.object(topt, "run_talys_get_rate") as rate, \
                        patch.object(topt, "save_results") as save, \
                        contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaises(SystemExit) as stop:
                    topt.main()

                self.assertEqual(stop.exception.code, topt.EXIT_FIT_FAILED)
                optimize.assert_called_once()
                xs.assert_called_once()
                rate.assert_not_called()
                save.assert_not_called()
                self.assertIsNone(topt.checkpoint_load(checkpoint, data.stem, ["p1"]))
                if another_fit:
                    self.assertEqual(topt.checkpoint_load(checkpoint, other_key, ["p1"]), entry)
                else:
                    self.assertFalse(Path(checkpoint).exists())

    def test_entries_per_fit_in_one_file(self):
        import json

        names = ["rvadjust_a"]
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "checkpoint.json")
            entry = lambda x: {"params": [x], "param_names": names, "loss": 1.0, "nfev": 3, "timestamp": "t"}
            topt.checkpoint_save(path, "fit_dE_0.2", entry(1.1))
            topt.checkpoint_save(path, "fit_dE_0.5", entry(1.2))
            self.assertEqual(topt.checkpoint_load(path, "fit_dE_0.2", names)["params"], [1.1])
            self.assertEqual(topt.checkpoint_load(path, "fit_dE_0.5", names)["params"], [1.2])
            self.assertIsNone(topt.checkpoint_load(path, "fit_dE_0.5", ["other"]))  # \opt changed
            topt.checkpoint_clear(path, "fit_dE_0.2")
            self.assertIsNone(topt.checkpoint_load(path, "fit_dE_0.2", names))
            self.assertEqual(sorted(json.loads(Path(path).read_text())), ["fit_dE_0.5"])
            topt.checkpoint_clear(path, "fit_dE_0.5")
            self.assertFalse(Path(path).exists())                 # removed when empty

    def test_old_single_fit_checkpoint_is_not_resumed(self):
        import json

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "checkpoint.json"
            path.write_text(json.dumps({"params": [1.4], "loss": 2.0, "nfev": 5, "timestamp": "t"}))
            self.assertIsNone(topt.checkpoint_load(str(path), "fit_dE_0.2", ["rvadjust_a"]))

    def test_failed_fit_does_not_poison_the_next_fit(self):
        """A fit whose entry is never saved (e.g. the run crashed before a
        best was found) must not leave anything another fit in the same
        run directory could accidentally resume from."""
        names = ["rvadjust_a"]
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "checkpoint.json")
            topt.checkpoint_save(path, "fit_dE_0.2",
                                 {"params": [9.9], "param_names": names,
                                  "loss": 1.0, "nfev": 1, "timestamp": "t"})
            # fit_dE_0.5 never wrote an entry (e.g. its best-fit TALYS run
            # failed before any checkpoint was saved).
            self.assertIsNone(topt.checkpoint_load(path, "fit_dE_0.5", names))
            # fit_dE_0.2's own entry is unaffected.
            self.assertEqual(topt.checkpoint_load(path, "fit_dE_0.2", names)["params"], [9.9])


def _opt_block(input_file, run, dE, chi2, param):
    return (
        "=" * 72 + "\n"
        f"Date/Time   : 2026-10-01 00:00:00\nInput file  : {input_file}\n"
        f"Reaction    : 22Mg(α,p)25Al\nBin width   : dE = {dE} MeV\nRun index   : {run}\n"
        + "-" * 72 + "\nOptimizer   : Powell  (converged=True, nfev=10)\n"
        f"Min reduced chi-square: {chi2}\n" + "-" * 72 + "\nOptimized parameters:\n"
        f"  rvadjust_a = {param:+.6g}\n" + "-" * 72 + "\nCross sections  E[MeV]  sigma[mb]:\n"
        "  2.0e+00  1.0e-03\n" + "-" * 72 + "\nReaction rates  T9[GK]  rate[cm3/s/mol]:\n"
        + "".join(f"  {t:.6e}  {1e-5 * t ** 3:.6e}\n" for t in (0.5, 1.0, 1.5, 2.0, 3.0))
        + "=" * 72 + "\n\n"
    )


class FitRecordDedupTest(unittest.TestCase):
    """
    talys_optimization.out is append-only: a re-run or a resumed job appends
    a further block for the same fit instead of replacing the old one. The
    ratio, parameter-grid, and results-plotting scripts must count that fit
    once (its newest block), not once per appended block.
    """

    def test_reruns_are_counted_once(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import plot_talys_param_grid as grid
        import plot_rate_ratio_wide as ratio
        from post_processing import plot_talys_results_new as results

        a = "out/22Mg_ap_25Al_integrated_xs_dE_0.2_run0.csv"
        b = "out/22Mg_ap_25Al_integrated_xs_dE_0.5_run0.csv"
        text = (_opt_block(a, 0, 0.2, 5.0, 1.1) + _opt_block(b, 0, 0.5, 4.0, 1.2)
                + _opt_block(a, 0, 0.2, 3.0, 1.3))      # re-run of fit a
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "talys_optimization.out"
            path.write_text(text)
            g = grid.parse_talys_optimization(path)
            self.assertEqual(len(g), 2)
            self.assertEqual([r["params"]["rvadjust_a"] for r in g], [1.3, 1.2])  # newest kept
            self.assertEqual(len(ratio.parse_talys_rate_records(path)), 2)
            self.assertEqual(len(results.parse_talys_opt_out(str(path))), 2)


# ── A failed fit must reach Condor as a non-zero exit status ──────────────
# A full or over-quota scratch disk stops the fit (it is not scored as a bad
# parameter point), keeps the checkpoint and exits with EXIT_SCRATCH, which
# tesseract.py passes on so that Condor starts the job again.

def _completed(returncode, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class RunTalysTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.inp = Path(self.tmp.name) / "talys.inp"
        self.inp.write_text("projectile a\n")

    def run_talys(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return topt.run_talys(self.tmp.name, str(self.inp), **kw)

    def test_full_disk_message_from_talys_raises(self):
        for message in ("Fortran runtime error: Cannot open file 'ecis.incin': "
                        "No space left on device",
                        "write error: Disk quota exceeded"):
            with self.subTest(message=message), \
                    patch.object(topt.subprocess, "run", return_value=_completed(2, stdout=message)):
                with self.assertRaises(topt.ScratchSpaceError):
                    self.run_talys()

    def test_full_disk_oserror_raises(self):
        for code in (errno.ENOSPC, errno.EDQUOT):
            with self.subTest(errno=code), \
                    patch.object(topt.subprocess, "run", side_effect=OSError(code, "full")):
                with self.assertRaises(topt.ScratchSpaceError):
                    self.run_talys()

    def test_other_failures_still_return_false(self):
        with patch.object(topt.subprocess, "run",
                          return_value=_completed(1, stdout="Fortran runtime error: bad input")):
            self.assertFalse(self.run_talys())
        with patch.object(topt.subprocess, "run", side_effect=OSError(errno.EACCES, "denied")):
            self.assertFalse(self.run_talys())

    def test_success_returns_true(self):
        with patch.object(topt.subprocess, "run", return_value=_completed(0)):
            self.assertTrue(self.run_talys())


class ObjectiveTest(unittest.TestCase):
    def make(self):
        cfg = {"opt_params": [_OptParam()], "script": {"debug_every": "0"}}
        x = np.array([1.0, 2.0])
        return topt.make_objective(cfg, x, np.array([1.0, 1.0]), np.zeros(2),
                                   np.ones(2, dtype=bool))

    def test_failed_talys_run_is_still_a_penalty(self):
        obj = self.make()
        with patch.object(topt, "run_talys_get_xs", return_value=None):
            self.assertEqual(obj(np.array([1.0])), topt.BIG)

    def test_full_disk_is_not_scored_as_a_penalty(self):
        obj = self.make()
        with patch.object(topt, "run_talys_get_xs",
                          side_effect=topt.ScratchSpaceError("full")):
            with self.assertRaises(topt.ScratchSpaceError):
                obj(np.array([1.0]))
            with self.assertRaises(topt.ScratchSpaceError):
                obj.residuals(np.array([1.0]))


class FitScriptExitTest(unittest.TestCase):
    """talys_opt_with_unc.main()/cli() with the optimiser and TALYS mocked."""

    def run_fit(self, root, xs, rate=(None, None)):
        data = root / "fit_dE_0.2_run0.csv"
        data.write_text("# E,sigma| dE=0.2\n2.0,1.0\n2.2,2.0\n")
        (root / "RUN_0").mkdir(exist_ok=True)
        checkpoint = str(root / "RUN_0" / "checkpoint.json")
        entry = {"params": [1.1], "param_names": ["p1"], "loss": 1.0, "nfev": 3,
                 "timestamp": "t"}
        topt.checkpoint_save(checkpoint, data.stem, entry)
        cfg = {"opt_params": [_OptParam()],
               "script": {"exp_file": str(data), "talys_output_dir": str(root),
                          "talys_points_per_bin": "1"}}
        result = SimpleNamespace(x=np.array([1.1]), fun=1.0)
        xs_kw = {"side_effect": xs} if isinstance(xs, BaseException) else {"return_value": xs}
        with patch("sys.argv", ["talys_opt_with_unc.py"]), \
                patch.object(topt, "load_config", return_value=cfg), \
                patch.object(topt, "minimize", return_value=result), \
                patch.object(topt, "run_talys_get_xs", **xs_kw), \
                patch.object(topt, "run_talys_get_rate", side_effect=rate) as rate_mock, \
                patch.object(topt, "save_results") as save, \
                patch.object(topt, "write_optimization_output"), \
                patch.object(topt, "plot_best_fit_xs"), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                status = topt.cli()
            except SystemExit as exc:
                status = exc.code
        kept = topt.checkpoint_load(checkpoint, data.stem, ["p1"])
        return status, kept, save, rate_mock

    def test_full_disk_at_best_fit_exits_scratch_and_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            status, kept, save, _ = self.run_fit(
                Path(d), OSError(errno.ENOSPC, "No space left on device"))
            self.assertEqual(status, topt.EXIT_SCRATCH)
            self.assertIsNotNone(kept)
            save.assert_not_called()

    def test_full_disk_at_best_fit_rate_exits_scratch(self):
        with tempfile.TemporaryDirectory() as d:
            status, kept, save, _ = self.run_fit(
                Path(d), (np.array([2.0, 2.2]), np.array([1.0, 2.0])),
                rate=topt.ScratchSpaceError("full"))
            self.assertEqual(status, topt.EXIT_SCRATCH)
            self.assertIsNotNone(kept)
            save.assert_not_called()

    def test_talys_failure_at_best_fit_exits_fit_failed(self):
        with tempfile.TemporaryDirectory() as d:
            status, kept, save, rate = self.run_fit(Path(d), None)
            self.assertEqual(status, topt.EXIT_FIT_FAILED)
            self.assertIsNone(kept)          # not resumed at the failing parameters
            save.assert_not_called()
            rate.assert_not_called()

    def test_other_errors_are_not_turned_into_scratch(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                self.run_fit(Path(d), ValueError("bug"))


class TesseractStep3Test(unittest.TestCase):
    def test_exit_status_constant_matches_the_fit_script(self):
        self.assertEqual(tesseract._EXIT_SCRATCH, topt.EXIT_SCRATCH)

    def test_failed_fits_are_returned_and_the_loop_goes_on(self):
        files = [Path(f"/x/r_integrated_xs_dE_{dE}_run0.csv") for dE in ("0.1", "0.2", "0.3")]
        codes = iter([topt.EXIT_SCRATCH, 0, topt.EXIT_FIT_FAILED])
        with patch.object(tesseract.subprocess, "run",
                          side_effect=lambda cmd: SimpleNamespace(returncode=next(codes))) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            failed = tesseract.step3_talys_opt({"talys_output_dir": "/tmp/none"}, files, "in")
        self.assertEqual(run.call_count, 3)
        self.assertEqual(failed, [(files[0].name, topt.EXIT_SCRATCH),
                                  (files[2].name, topt.EXIT_FIT_FAILED)])

    def test_exit_status_prefers_scratch_so_condor_retries(self):
        self.assertEqual(tesseract._talys_exit_status([]), 0)
        self.assertEqual(tesseract._talys_exit_status([("a", 3)]), 1)
        self.assertEqual(tesseract._talys_exit_status([("a", 3), ("b", 75)]), 75)



# ── The last least-squares Jacobian in the checkpoint ─────────────────────
# An evicted least-squares fit resumes at the checkpoint's Jacobian point and
# does not repeat the 1 + N_opt TALYS runs of that Jacobian.

class _Evicted(Exception):
    pass


class _FakeTalys:
    """Cross section exp(p1 * E + p2) on the data grid; records every call."""

    def __init__(self, x, evict_at=None):
        self.x, self.evict_at, self.calls = x, evict_at, []

    def __call__(self, params, cfg):
        params = np.asarray(params, dtype=float)
        if self.evict_at is not None and len(self.calls) + 1 == self.evict_at:
            raise _Evicted()
        self.calls.append(params.copy())
        return self.x, np.exp(params[0] * self.x + params[1])


class LsqJacobianCheckpointTest(unittest.TestCase):
    X = np.linspace(1.0, 3.0, 12)

    def cfg(self):
        return {"opt_params": [_OptParam("p1", 1.0, 0.0, 3.0), _OptParam("p2", 0.0, -2.0, 2.0)],
                "script": {"debug_every": "0", "maxiter": "60", "xtol": "1e-10",
                           "ftol": "1e-10", "prior_rel_std": "0"}}

    def make(self, cfg, y_exp, checkpoint=None):
        return topt.make_objective(cfg, self.X, y_exp, np.zeros_like(y_exp),
                                   np.ones_like(y_exp, dtype=bool),
                                   checkpoint_path=checkpoint, checkpoint_key="fit")

    def fit(self, fake, y_exp, checkpoint=None, resume=None, seed=None):
        cfg = self.cfg()
        obj = self.make(cfg, y_exp, checkpoint)
        if seed is not None:
            obj.seed_best(*seed)
        x0 = np.array([1.0, 0.0])
        with patch.object(topt, "run_talys_get_xs", side_effect=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            return topt.run_least_squares(obj, x0, cfg, checkpoint_path=checkpoint,
                                          checkpoint_key="fit", resume=resume)

    def y_exp(self, p1=1.3, p2=0.4):
        return np.exp(p1 * self.X + p2)

    def evicted_checkpoint(self, d, y_exp):
        path = str(Path(d) / "checkpoint.json")
        with self.assertRaises(_Evicted):
            self.fit(_FakeTalys(self.X, evict_at=6), y_exp, checkpoint=path)
        return path, topt.checkpoint_load(path, "fit", ["p1", "p2"])

    def test_resumed_fit_skips_the_saved_jacobian_and_ends_at_the_same_point(self):
        y = self.y_exp()
        full = self.fit(_FakeTalys(self.X), y)
        with tempfile.TemporaryDirectory() as d:
            path, ckpt = self.evicted_checkpoint(d, y)
            self.assertIn("lsq", ckpt)
            x_saved = np.asarray(ckpt["lsq"]["x"])
            fake = _FakeTalys(self.X)
            resumed = self.fit(fake, y, checkpoint=path, resume=ckpt["lsq"],
                               seed=(ckpt["loss"], np.asarray(ckpt["params"])))
        # neither the saved point nor its finite-difference probes are run again
        self.assertFalse(any(np.array_equal(p, x_saved) for p in fake.calls))
        steps = 1e-2 * np.maximum(np.abs(x_saved), 1.0)
        probes = [x_saved + np.eye(2)[i] * steps[i] for i in range(2)]
        self.assertFalse(any(np.allclose(p, q, rtol=0, atol=1e-15)
                             for p in fake.calls for q in probes))
        np.testing.assert_allclose(resumed.x, full.x, rtol=1e-6)
        np.testing.assert_allclose(resumed.x, [1.3, 0.4], rtol=1e-6)

    def test_jacobian_for_other_residuals_is_recomputed(self):
        with tempfile.TemporaryDirectory() as d:
            path, ckpt = self.evicted_checkpoint(d, self.y_exp())
            fake = _FakeTalys(self.X)
            other = self.y_exp(p1=1.1)          # different data, different fingerprint
            self.fit(fake, other, checkpoint=path, resume=ckpt["lsq"])
        np.testing.assert_array_equal(fake.calls[0], [1.0, 0.0])   # starts at x0 as before

    def test_changed_diff_step_or_bad_record_is_not_used(self):
        cfg = self.cfg()
        obj = self.make(cfg, self.y_exp())
        good = {"x": [1.0, 0.0], "r": [0.0] * obj.n_resid, "J": [[0.0, 0.0]] * obj.n_resid,
                "diff_step": 1e-2, "fingerprint": obj.fingerprint}
        lo, hi = np.array([0.0, -2.0]), np.array([3.0, 2.0])
        self.assertIsNotNone(topt._lsq_resume_record(good, obj, 2, lo, hi, 1e-2))
        for bad in ({**good, "diff_step": 1e-3}, {**good, "x": [5.0, 0.0]},
                    {**good, "J": [[0.0]] * obj.n_resid}, {**good, "fingerprint": "x"},
                    {**good, "r": [float("nan")] * obj.n_resid}, {"x": [1.0, 0.0]}, None):
            with self.subTest(bad=str(bad)[:40]):
                self.assertIsNone(topt._lsq_resume_record(bad, obj, 2, lo, hi, 1e-2))

    def test_fingerprint_follows_the_data(self):
        cfg = self.cfg()
        a = self.make(cfg, self.y_exp()).fingerprint
        self.assertEqual(a, self.make(cfg, self.y_exp()).fingerprint)
        self.assertNotEqual(a, self.make(cfg, self.y_exp(p2=0.5)).fingerprint)

    def test_best_point_save_keeps_the_jacobian(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "checkpoint.json")
            topt.checkpoint_update(path, "fit", {"lsq": {"x": [1.0]}, "loss": 9.0})
            topt.checkpoint_update(path, "fit", {"params": [1.0], "param_names": ["p1"],
                                                 "loss": 2.0})
            entry = topt.checkpoint_load(path, "fit", ["p1"])
        self.assertEqual(entry["lsq"], {"x": [1.0]})
        self.assertEqual(entry["loss"], 2.0)

    def test_seeded_best_loss_is_not_overwritten_by_a_worse_point(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "checkpoint.json")
            obj = self.make(self.cfg(), self.y_exp(), checkpoint=path)
            obj.seed_best(1e-12, np.array([1.3, 0.4]))
            with patch.object(topt, "run_talys_get_xs", side_effect=_FakeTalys(self.X)):
                obj(np.array([1.0, 0.0]))
            self.assertFalse(Path(path).exists())


if __name__ == "__main__":
    unittest.main()
