"""Outputs are written atomically, and lost or partial outputs are never treated as done."""

import contextlib
import errno
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from common import atomic_io
import talys_opt_with_unc as optimizer
import tesseract


def _fit_arrays():
    return {key: np.arange(3.0) for key in tesseract.TALYS_NPZ_KEYS}


class AtomicWriteTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dir = Path(self.temporary.name)

    def configuration(self):
        return {'script': {'exp_file': 'experiment.csv'},
                'opt_params': [SimpleNamespace(name='alphald')]}

    def save(self):
        x = np.array([1.0, 2.0])
        optimizer.save_results(self.configuration(), x, x, x, x, x, x, x, np.array([1.0]),
                               out_dir=str(self.dir), y_bin=x, fit_info={'chi2': 1.0})
        return self.dir / 'talys_results_experiment.npz'

    def test_fit_results_are_complete_with_no_temporary_file_left(self):
        path = self.save()
        self.assertTrue(atomic_io.npz_is_complete(path, tesseract.TALYS_NPZ_KEYS + ('chi2',)))
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), [path.name])

    def test_a_failed_write_raises_and_leaves_no_output(self):
        with patch.object(np, 'savez', side_effect=OSError('No space left on device')):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_a_write_that_produces_nothing_raises_and_leaves_no_output(self):
        with patch.object(np, 'savez', lambda *args, **kwargs: None):
            with self.assertRaises(atomic_io.OutputWriteError):
                self.save()
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_a_truncated_archive_is_rejected_and_the_previous_file_kept(self):
        path = self.save()
        before = path.read_bytes()
        real_savez = np.savez

        def truncated(fh, **arrays):
            real_savez(fh, **arrays)
            fh.seek(0)
            fh.truncate(100)

        with patch.object(np, 'savez', truncated):
            with self.assertRaises(atomic_io.OutputWriteError):
                self.save()
        self.assertEqual(path.read_bytes(), before)

    def run_main(self, checkpoint=None):
        """talys_opt_with_unc.main() on a 1-parameter fit with TALYS replaced by c * smooth(E)."""
        centres = np.arange(1.1, 4.0, 0.2)
        smooth = lambda E: 50.0 / E * np.exp(-6.0 / np.sqrt(E))
        data = self.dir / 'fit_dE_0.2_run0.csv'
        data.write_text("# E,sigma| dE=0.2\n" + "".join(f"{e},{1e3 * smooth(e)}\n" for e in centres))
        ops = [optimizer._parse_opt_line('c 1.2 0.1 10')]
        script = {'exp_file': str(data), 'talys_output_dir': str(self.dir), 'method': 'Powell',
                  'e_fit_min': '0', 'debug_every': '0', 'maxiter': '20', 'prior_rel_std': '0'}
        cfg = {'opt_params': ops, 'script': script, 'tar': 'Mg', 'proj': 'a', 'ejec': 'p', 'residual': 'Al'}
        if checkpoint:
            (self.dir / 'RUN_0').mkdir(exist_ok=True)
            optimizer.checkpoint_save(str(self.dir / 'RUN_0' / 'checkpoint.json'), data.stem, checkpoint)
        talys = lambda p, c: (c['_talys_E_cm'], p[0] * 1e3 * smooth(c['_talys_E_cm']))
        with patch('sys.argv', ['talys_opt_with_unc.py']), \
                patch.object(optimizer, 'load_config', return_value=cfg), \
                patch.object(optimizer, 'run_talys_get_xs', side_effect=talys), \
                patch.object(optimizer, 'run_talys_get_rate',
                             return_value=((np.array([1.0]), np.array([1.0])), None)), \
                patch.object(optimizer, 'plot_best_fit_xs'), patch.object(optimizer, 'plot_reaction_rate'), \
                contextlib.redirect_stdout(io.StringIO()):
            optimizer.main()
        return self.dir / 'RUN_0' / 'talys_results_fit_dE_0.2_run0.npz'

    def test_fitter_main_fails_when_the_save_fails(self):
        npz = self.dir / 'RUN_0' / 'talys_results_fit_dE_0.2_run0.npz'
        with patch.object(np, 'savez', lambda *args, **kwargs: None):
            with self.assertRaises(atomic_io.OutputWriteError):
                self.run_main()
        self.assertFalse(npz.exists())
        self.assertEqual([p.name for p in (self.dir / 'RUN_0').glob('*.tmp')], [])
        with patch.object(np, 'savez', side_effect=OSError(28, 'No space left on device')):
            with self.assertRaises(OSError):
                self.run_main()
        self.assertFalse(npz.exists())

    def test_fit_records_whether_it_resumed_from_a_checkpoint(self):
        with np.load(self.run_main()) as fresh:
            self.assertFalse(bool(fresh['resumed_from_checkpoint']))
            self.assertEqual(int(fresh['checkpoint_nfev']), 0)
        entry = {'params': [1.05], 'param_names': ['c'], 'loss': 1.0, 'nfev': 37, 'timestamp': 't'}
        with np.load(self.run_main(checkpoint=entry)) as resumed:
            self.assertTrue(bool(resumed['resumed_from_checkpoint']))
            self.assertEqual(int(resumed['checkpoint_nfev']), 37)

    def test_text_tables_are_verified(self):
        path = self.dir / 'xs.csv'
        atomic_io.atomic_savetxt(path, np.column_stack(([1.0, 2.0], [3.0, 4.0])), header='E,s')
        self.assertTrue(atomic_io.table_is_complete(path))
        with patch.object(np, 'savetxt', lambda fh, *args, **kwargs: fh.write(b'# header only\n')):
            with self.assertRaises(atomic_io.OutputWriteError):
                atomic_io.atomic_savetxt(self.dir / 'other.csv', np.ones((2, 2)))
        self.assertFalse((self.dir / 'other.csv').exists())
        (self.dir / 'empty.csv').write_text('')
        self.assertFalse(atomic_io.table_is_complete(self.dir / 'empty.csv'))

    def test_copies_are_complete_or_absent(self):
        src = self.dir / 'RatesMC.out'
        src.write_text('rates\n' * 1000)
        atomic_io.atomic_copyfile(src, self.dir / 'R.out')
        self.assertEqual((self.dir / 'R.out').read_bytes(), src.read_bytes())
        with patch.object(atomic_io.os, 'fsync', side_effect=OSError('I/O error')):
            with self.assertRaises(OSError):
                atomic_io.atomic_copyfile(src, self.dir / 'S.out')
        self.assertFalse((self.dir / 'S.out').exists())
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ['R.out', 'RatesMC.out'])

    def test_npz_completeness(self):
        empty = self.dir / 'empty.npz'
        empty.write_bytes(b'')
        self.assertFalse(atomic_io.npz_is_complete(empty))
        good = self.dir / 'good.npz'
        np.savez(good, a=np.ones(4))
        self.assertTrue(atomic_io.npz_is_complete(good, ['a']))
        self.assertFalse(atomic_io.npz_is_complete(good, ['a', 'b']))
        cut = self.dir / 'cut.npz'
        cut.write_bytes(good.read_bytes()[:-30])
        self.assertFalse(atomic_io.npz_is_complete(cut, ['a']))
        self.assertFalse(atomic_io.npz_is_complete(self.dir / 'absent.npz'))

    def test_an_io_error_is_not_mistaken_for_an_incomplete_file(self):
        good = self.dir / 'good.npz'
        np.savez(good, a=np.ones(4))
        with patch.object(np, 'load', side_effect=OSError(5, 'Input/output error')):
            with self.assertRaises(OSError):
                atomic_io.npz_is_complete(good, ['a'])
        self.assertTrue(good.exists())

    def test_temporary_names_are_unique_per_thread(self):
        import threading
        names = []
        real_open = open
        # All four threads hold their temporary file open at once, so a thread
        # id cannot be reused by a later thread.
        barrier = threading.Barrier(4, timeout=10)

        def spy(file, *args, **kwargs):
            handle = real_open(file, *args, **kwargs)
            if str(file).endswith('.tmp'):
                names.append(Path(file).name)
                barrier.wait()
            return handle

        with patch('builtins.open', spy):
            threads = [threading.Thread(target=atomic_io.atomic_copyfile,
                                        args=(__file__, self.dir / 'copy.py')) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(len(set(names)), 4)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ['copy.py'])

    def test_sigterm_removes_the_temporary_file(self):
        # A condor eviction sends SIGTERM; the leaf scripts turn it into SystemExit(143).
        script = (
            "import os, sys, time\n"
            "from common.atomic_io import atomic_open, exit_on_sigterm\n"
            "exit_on_sigterm()\n"
            "with atomic_open(sys.argv[1], 'w') as fh:\n"
            "    fh.write('partial')\n"
            "    fh.flush()\n"
            "    print('writing', flush=True)\n"
            "    time.sleep(30)\n"
        )
        target = self.dir / 'out.npz'
        root = Path(__file__).resolve().parent.parent
        proc = subprocess.Popen([sys.executable, '-c', script, str(target)], cwd=root,
                                stdout=subprocess.PIPE, text=True,
                                env=dict(os.environ, PYTHONPATH=str(root)))
        self.assertEqual(proc.stdout.readline().strip(), 'writing')
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=20), 143)
        proc.stdout.close()
        self.assertEqual(list(self.dir.iterdir()), [])

FAKE_FITTER = """
import argparse, os, sys
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--input'); p.add_argument('--exp-file'); p.add_argument('--output-dir')
p.add_argument('--fix-missing-rates', action='store_true')
a = p.parse_args()
Path(a.output_dir).mkdir(parents=True, exist_ok=True)
Path(a.output_dir, 'calls.txt').open('a').write(
    a.exp_file + (':rate' if a.fix_missing_rates else '') + '\\n')
mode = os.environ['FAKE_FIT_MODE']
run_dir = Path(a.output_dir) / 'RUN_0'
run_dir.mkdir(parents=True, exist_ok=True)
npz = run_dir / f'talys_results_{Path(a.exp_file).stem}.npz'
keys = %r
if a.fix_missing_rates:
    if mode == 'killed':
        sys.exit(75)
    if mode == 'ok':
        data = dict(np.load(npz))
        data['x_rate'] = data['y_best_rate'] = np.arange(3.0)
        np.savez(npz, **data)
    sys.exit(0)
if mode == 'norate':
    np.savez(npz, **{k: np.arange(3.0) for k in keys if k not in ('x_rate', 'y_best_rate')},
             x_rate=np.array([]), y_best_rate=np.array([]))
if mode == 'fail':
    sys.exit(1)
if mode == 'killed':
    sys.exit(75)
if mode == 'empty':
    npz.write_bytes(b'')
if mode == 'ok':
    np.savez(npz, **{k: np.arange(3.0) for k in keys})
"""


class PipelineFailureTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dir = Path(self.temporary.name)
        (self.dir / 'talys_opt_with_unc.py').write_text(FAKE_FITTER % (tesseract.TALYS_NPZ_KEYS,))
        self.exp = self.dir / 'xs_run0.csv'
        self.exp.write_text('1.0,2.0\n')
        self.out = self.dir / 'talys_opt'
        self.npz = tesseract._talys_npz_path(self.exp, out_root=str(self.out))
        patcher = patch.object(tesseract, '_SCRIPT_DIR', self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(tesseract, '_PYTHON', sys.executable)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fit(self, mode):
        with patch.dict('os.environ', {'FAKE_FIT_MODE': mode}):
            return tesseract.step3_talys_opt({'talys_output_dir': str(self.out)}, [self.exp],
                                             'tesseract.in', run_idx=0)[0]

    def fit_killed(self, mode):
        with patch.dict('os.environ', {'FAKE_FIT_MODE': mode}):
            return tesseract.step3_talys_opt({'talys_output_dir': str(self.out)}, [self.exp],
                                             'tesseract.in', run_idx=0)[1]

    def calls(self):
        path = self.out / 'calls.txt'
        return path.read_text().split() if path.exists() else []

    def test_a_fitter_that_exits_nonzero_is_reported(self):
        self.assertEqual(self.fit('fail'), [self.exp.name])
        self.assertEqual(self.fit_killed('fail'), [])

    def test_a_fitter_stopped_by_killed_talys_is_reported_as_retryable(self):
        self.assertEqual(self.fit('killed'), [self.exp.name])
        self.assertEqual(self.fit_killed('killed'), [self.exp.name])

    def test_a_fitter_that_exits_zero_without_a_complete_npz_is_reported(self):
        self.assertEqual(self.fit('none'), [self.exp.name])
        self.assertEqual(self.fit('empty'), [self.exp.name])

    def test_a_successful_fit_is_not_reported_and_is_skipped_on_resume(self):
        self.assertEqual(self.fit('ok'), [])
        self.assertEqual(self.fit('fail'), [])      # complete npz: the fitter is not called
        self.assertEqual(len(self.calls()), 1)

    def test_an_npz_without_a_rate_table_is_not_a_completed_fit(self):
        """C3 clw2 22Mg run 2 (2026-12-18): a fit saved without a rate table was
        skipped as 'already had results' and the job exited 0."""
        self.assertEqual(self.fit('norate'), [self.exp.name])    # fresh fit, no rate: failed
        self.assertFalse(tesseract.npz_has_rate(self.npz))
        # The next invocation reruns only the rate step, and it fails again: still
        # failed (exit 3, never requeued), the fit is kept and not redone.
        self.assertEqual(self.fit('still'), [self.exp.name])
        self.assertEqual(self.fit_killed('killed'), [self.exp.name])   # a host failure there: 75
        self.assertTrue(atomic_io.npz_is_complete(self.npz, tesseract.TALYS_NPZ_KEYS))
        self.assertEqual(list(self.npz.parent.glob('*.incomplete*')), [])
        # Recovered: done, and skipped afterwards.
        self.assertEqual(self.fit('ok'), [])
        self.assertTrue(tesseract.npz_has_rate(self.npz))
        self.assertEqual(self.fit('fail'), [])
        name = str(self.exp)
        self.assertEqual(self.calls(), [name, name + ':rate', name + ':rate', name + ':rate'])

    def test_a_fitter_that_cannot_be_started_because_of_the_host_is_retryable(self):
        def eio(*args, **kwargs):
            raise OSError(errno.EIO, 'Input/output error', 'python')
        with patch.object(tesseract.subprocess, 'run', eio):
            self.assertEqual(self.fit_killed('ok'), [self.exp.name])

    def test_a_host_failure_anywhere_exits_75(self):
        for error, code in ((errno.EIO, 75), (errno.ESTALE, 75)):
            with self.subTest(error=error), \
                    patch.object(tesseract, 'main', side_effect=OSError(error, 'x')), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as stopped:
                tesseract._main_exit_on_host_failure()
            self.assertEqual(stopped.exception.code, code)
        with patch.object(tesseract, 'main', side_effect=OSError(errno.ENOSPC, 'x')), \
                self.assertRaises(OSError):
            tesseract._main_exit_on_host_failure()

    def test_the_python_steps_exit_75_on_a_host_failure(self):
        """build_ratesmc_input.py and generate_cross_sections_vectorized.py run
        main() through run_exiting_on_host_failure (review 7, D7)."""
        root = Path(__file__).resolve().parent.parent
        for script in ('build_ratesmc_input.py', 'generate_cross_sections_vectorized.py'):
            with self.subTest(script=script):
                self.assertIn('run_exiting_on_host_failure(main)', (root / script).read_text())
        def eio():
            raise OSError(errno.EIO, 'Input/output error')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
            atomic_io.run_exiting_on_host_failure(eio)
        self.assertEqual(stopped.exception.code, 75)
        with self.assertRaises(FileNotFoundError):
            atomic_io.run_exiting_on_host_failure(lambda: open(self.dir / 'absent'))

    def test_an_empty_or_truncated_npz_is_not_treated_as_a_completed_fit(self):
        self.npz.parent.mkdir(parents=True)
        for content in (b'', b'PK\x03\x04truncated'):
            self.npz.write_bytes(content)
            self.assertEqual(self.fit('ok'), [])
            self.assertTrue(atomic_io.npz_is_complete(self.npz, tesseract.TALYS_NPZ_KEYS))
            self.npz.unlink()
        self.assertEqual(len(self.calls()), 2)
        kept = sorted(p.name for p in self.npz.parent.glob('*.incomplete*'))
        self.assertEqual(kept, [self.npz.name + '.incomplete', self.npz.name + '.incomplete.1'])

    def test_pipeline_exits_nonzero_when_a_fit_fails(self):
        outputs = self.dir / 'outputs'
        (outputs / 'R' / 'RUN_0').mkdir(parents=True)
        (outputs / 'R' / 'RUN_0' / 'R.in').write_text('ladder\n')
        config = self.dir / 'tesseract.in'
        config.write_text(f'[basics]\nreaction = R\n[resonance]\noutput_dir = {outputs}\n'
                          f'runs = 1\n[talys]\nexp_file = {self.exp}\n'
                          f'talys_output_dir = {self.out}\n')
        del_resonance = patch.object(tesseract, 'step1_build_ratesmc')
        del_resonance.start()
        self.addCleanup(del_resonance.stop)
        with patch.object(sys, 'argv', ['tesseract.py', '--input', str(config), '--run-idx', '0']), \
             patch.dict('os.environ', {'FAKE_FIT_MODE': 'none'}), \
             self.assertRaises(SystemExit) as raised:
            tesseract.main()
        self.assertEqual(raised.exception.code, tesseract.EXIT_FIT_FAILED)

        # Every failure was TALYS killed by a signal: the retryable status.
        with patch.object(sys, 'argv', ['tesseract.py', '--input', str(config), '--run-idx', '0']), \
             patch.dict('os.environ', {'FAKE_FIT_MODE': 'killed'}), \
             self.assertRaises(SystemExit) as raised:
            tesseract.main()
        self.assertEqual(raised.exception.code, tesseract.EXIT_TALYS_KILLED)
        self.assertEqual(tesseract.EXIT_TALYS_KILLED, optimizer.EXIT_TALYS_KILLED)

        with patch.object(sys, 'argv', ['tesseract.py', '--input', str(config), '--run-idx', '0']), \
             patch.dict('os.environ', {'FAKE_FIT_MODE': 'ok'}):
            tesseract.main()      # completes normally


class IntegrationResumeTest(unittest.TestCase):
    def test_an_empty_integrated_table_is_regenerated(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            reaction = '22Mg(a,p)25Al'
            stem = tesseract.file_stem(reaction)
            unint = d / f'{reaction}_xs_unintegrated_parallel_run0.txt'
            integrated = d / f'{stem}_integrated_xs_dE_0.2_run0.csv'
            unint.write_text('1.0,2.0\n')
            integrated.write_text('')
            commands = []

            def run(cmd):
                commands.append(cmd)
                return SimpleNamespace(returncode=0)

            with patch.object(tesseract.subprocess, 'run', run), \
                 patch.object(tesseract, '_merge_stage_run_meta'):
                tesseract.step2_generate_xs({'reaction': reaction}, {'output_dir': str(d)},
                                            {'dE': '0.2', 'output_dir': str(d),
                                             'unint_output_dir': str(d)}, 1, run_idx=0)
            self.assertEqual(len(commands), 1)
            self.assertIn('--skip-unintegrated', commands[0])
            self.assertNotIn('--skip-integrated', commands[0])


if __name__ == '__main__':
    unittest.main()
