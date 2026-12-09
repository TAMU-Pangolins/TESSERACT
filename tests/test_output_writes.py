"""Outputs are written atomically, and lost or partial outputs are never treated as done."""

from pathlib import Path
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

    def test_fitter_entry_point_fails_when_the_save_fails(self):
        # main() ends with save_results; any exception there exits non-zero.
        with patch.object(optimizer, 'atomic_savez', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.save()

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


FAKE_FITTER = """
import argparse, os, sys
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--input'); p.add_argument('--exp-file'); p.add_argument('--output-dir')
a = p.parse_args()
Path(a.output_dir).mkdir(parents=True, exist_ok=True)
Path(a.output_dir, 'calls.txt').open('a').write(a.exp_file + '\\n')
mode = os.environ['FAKE_FIT_MODE']
run_dir = Path(a.output_dir) / 'RUN_0'
run_dir.mkdir(parents=True, exist_ok=True)
npz = run_dir / f'talys_results_{Path(a.exp_file).stem}.npz'
if mode == 'fail':
    sys.exit(1)
if mode == 'empty':
    npz.write_bytes(b'')
if mode == 'ok':
    np.savez(npz, **{k: np.arange(3.0) for k in %r})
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
                                             'tesseract.in', run_idx=0)

    def calls(self):
        path = self.out / 'calls.txt'
        return path.read_text().split() if path.exists() else []

    def test_a_fitter_that_exits_nonzero_is_reported(self):
        self.assertEqual(self.fit('fail'), [self.exp.name])

    def test_a_fitter_that_exits_zero_without_a_complete_npz_is_reported(self):
        self.assertEqual(self.fit('none'), [self.exp.name])
        self.assertEqual(self.fit('empty'), [self.exp.name])

    def test_a_successful_fit_is_not_reported_and_is_skipped_on_resume(self):
        self.assertEqual(self.fit('ok'), [])
        self.assertEqual(self.fit('fail'), [])      # complete npz: the fitter is not called
        self.assertEqual(len(self.calls()), 1)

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
        self.assertIn('fit(s) failed', str(raised.exception.code))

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
