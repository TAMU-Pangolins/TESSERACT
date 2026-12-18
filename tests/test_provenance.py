"""Verify run provenance: git and COMMIT-file commit lookup, the deploy script and run metadata."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from common import provenance

REPO = Path(__file__).resolve().parent.parent
DEPLOY = REPO / 'scripts' / 'deploy_commit.sh'
HFB_FILES = ([f'z{z:03d}.tab' for z in range(8, 110)]
             + [f'z{z:03d}.cor' for z in range(9, 101)])


class CommitLookupTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = self.root / 'repo'
        (self.repo / 'scripts').mkdir(parents=True)
        shutil.copy(DEPLOY, self.repo / 'scripts' / 'deploy_commit.sh')
        (self.repo / 'tesseract.py').write_text('# driver\n')
        self._git('init', '-q')
        self._git('add', '.')
        self._git('-c', 'user.name=Provenance test', '-c', 'user.email=test@example.invalid',
                  'commit', '-q', '-m', 'Fixture commit')
        self.head = self._git('rev-parse', 'HEAD')
        self.hfb = self.root / 'hfb'
        self.hfb.mkdir()
        for name in HFB_FILES:
            (self.hfb / name).write_text(f'{name}\n')

    def _git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), *args], text=True).strip()

    def _deploy(self, dest, *rev, hfb_src=None):
        env = dict(os.environ, HFB_SRC=str(hfb_src or self.hfb))
        return subprocess.run(['bash', str(self.repo / 'scripts' / 'deploy_commit.sh'), str(dest), *rev],
                              capture_output=True, text=True, env=env)

    def test_git_checkout_reports_head_and_tracked_changes_only(self):
        self.assertEqual(provenance.code_commit(self.repo),
                         {'commit': self.head, 'dirty': False, 'commit_source': 'git'})
        (self.repo / 'notes.txt').write_text('untracked\n')
        self.assertFalse(provenance.code_commit(self.repo)['dirty'])
        (self.repo / 'tesseract.py').write_text('# edited\n')
        self.assertTrue(provenance.code_commit(self.repo)['dirty'])

    def test_deployed_copy_has_the_commit_file_and_no_git(self):
        dest = self.root / 'code_x'
        result = self._deploy(dest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((dest / 'tesseract.py').is_file())
        self.assertFalse((dest / '.git').exists())
        self.assertEqual((dest / 'COMMIT').read_text().splitlines()[0], self.head)
        self.assertEqual(provenance.code_commit(dest),
                         {'commit': self.head, 'dirty': False, 'commit_source': 'COMMIT file'})

    def test_manifest_catches_a_copy_patched_or_pruned_in_place(self):
        (self.repo / 'scripts' / 'link.py').symlink_to('../tesseract.py')
        self._git('add', '.')
        self._git('-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-q', '-m', 'link')
        dest = self.root / 'code_z'
        self.assertEqual(self._deploy(dest).returncode, 0)
        self.assertIs(provenance.manifest_dirty(dest), False)
        (dest / 'extra_untracked.py').write_text('x = 1\n')          # unlisted files are not checked
        self.assertIs(provenance.manifest_dirty(dest), False)
        (dest / 'tesseract.py').write_text('# patched on the cluster\n')
        self.assertEqual(provenance.code_commit(dest)['dirty'], True)
        (dest / 'tesseract.py').write_text('# driver\n')
        self.assertIs(provenance.manifest_dirty(dest), False)
        (dest / 'tesseract.py').unlink()
        self.assertIs(provenance.manifest_dirty(dest), True)
        (dest / 'MANIFEST').unlink()
        self.assertEqual(provenance.code_commit(dest)['dirty'], None)   # COMMIT alone cannot be checked

    def test_a_copy_at_the_top_of_an_unrelated_repository_is_not_trusted_to_git(self):
        other = self.root / 'other'
        other.mkdir()
        subprocess.check_call(['git', '-C', str(other), 'init', '-q'])
        (other / 'README').write_text('unrelated\n')
        subprocess.check_call(['git', '-C', str(other), 'add', 'README'])
        subprocess.check_call(['git', '-C', str(other), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                               'commit', '-q', '-m', 'unrelated'])
        shutil.copy(self.repo / 'tesseract.py', other / 'tesseract.py')      # untracked there
        self.assertEqual(provenance.code_commit(other)['commit_source'], 'unknown')

    def test_a_copy_inside_another_repository_does_not_report_that_repository(self):
        dest = self.repo / 'deployments' / 'code_y'
        (self.repo / 'tesseract.py').write_text('# uncommitted\n')
        result = self._deploy(dest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('NOT deployed', result.stderr)
        self.assertEqual((dest / 'tesseract.py').read_text(), '# driver\n')
        self.assertEqual(provenance.code_commit(dest)['commit_source'], 'COMMIT file')
        (dest / 'COMMIT').unlink()
        self.assertEqual(provenance.code_commit(dest),
                         {'commit': 'unknown', 'dirty': None, 'commit_source': 'unknown'})

    def test_deploy_refuses_a_non_empty_destination_and_an_unknown_revision(self):
        dest = self.root / 'busy'
        dest.mkdir()
        (dest / 'file').write_text('x')
        self.assertEqual(self._deploy(dest).returncode, 1)
        self.assertEqual(self._deploy(self.root / 'new', 'no-such-rev').returncode, 1)
        self.assertFalse((self.root / 'new').exists())

    def test_deploy_copies_and_records_the_hfb_dataset(self):
        dest = self.root / 'code_h'
        result = self._deploy(dest)
        self.assertEqual(result.returncode, 0, result.stderr)
        copy = dest / 'data' / 'densities' / 'level-densities-hfb'
        self.assertEqual(sorted(p.name for p in copy.iterdir()), sorted(HFB_FILES))
        for name in HFB_FILES:
            self.assertEqual((copy / name).read_bytes(), (self.hfb / name).read_bytes())
        manifest = (dest / 'DATA_MANIFEST').read_text().splitlines()
        self.assertEqual(len(manifest), len(HFB_FILES))
        self.assertEqual(manifest[0].split()[1], 'z008.tab')
        self.assertIn(f'hfb_data: {self.hfb} (194 files', (dest / 'COMMIT').read_text())
        self.assertIs(provenance.manifest_dirty(dest), False)   # data files are not in MANIFEST

    def test_deploy_refuses_a_missing_or_incomplete_hfb_dataset(self):
        (self.hfb / 'z013.cor').unlink()
        result = self._deploy(self.root / 'code_i')
        self.assertEqual(result.returncode, 1)
        self.assertIn('missing or incomplete (1 of 194', result.stderr)
        self.assertFalse((self.root / 'code_i').exists())
        result = self._deploy(self.root / 'code_j', hfb_src=self.root / 'no-such-dir')
        self.assertEqual(result.returncode, 1)
        self.assertFalse((self.root / 'code_j').exists())


class RecordTest(unittest.TestCase):
    def test_record_contents_and_order_independent_config_digest(self):
        config = {'sections': {'basics': {'reaction': 'x', 'E_min_mev': '0.1'}}}
        record = provenance.provenance_record(REPO, config)
        for key in ('commit', 'dirty', 'commit_source', 'host', 'utc', 'config_sha256'):
            self.assertIn(key, record)
        for package in ('python', 'numpy', 'scipy'):
            self.assertRegex(record['versions'][package], r'^\d+\.\d+')
        reordered = {'sections': {'basics': {'E_min_mev': '0.1', 'reaction': 'x'}}}
        self.assertEqual(provenance.config_digest(reordered), record['config_sha256'])
        self.assertNotEqual(provenance.config_digest({'sections': {}}), record['config_sha256'])


class PipelineMetadataTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.out = Path(self.temporary.name) / 'outputs'

    def test_every_run_and_step_records_provenance_next_to_the_stage_metadata(self):
        import tesseract

        raw = {'_global': {}, 'basics': {'reaction': 'R'}, 'talys': {'_opt_lines': ['a 1']}}
        record, config = tesseract._code_provenance(raw, 'tesseract.in', '/usr/bin/python3')
        self.assertNotIn('_global', config['sections'])
        self.assertEqual(config['sections']['talys']['_opt_lines'], ['a 1'])
        tesseract._record_provenance('R', str(self.out), range(2), ['resonance', 'talys'], record, config)
        tesseract._merge_stage_data('R', str(self.out), 'resonance', 0, {'c': 1}, {'seed': 5})
        later = dict(record, commit='0' * 40, config_sha256='f' * 64)
        tesseract._record_provenance('R', str(self.out), [1], ['talys'], later, {'other': True})
        meta = json.loads((self.out / 'R' / 'R_meta.json').read_text())
        self.assertEqual(meta['resonance']['runs']['0'], {'seed': 5})
        prov = meta['provenance']
        self.assertEqual(prov['configs'][record['config_sha256']], config)
        self.assertEqual(prov['configs']['f' * 64], {'other': True})
        self.assertEqual(prov['runs']['0']['talys']['commit'], record['commit'])
        self.assertEqual(prov['runs']['1']['resonance']['commit'], record['commit'])
        self.assertEqual(prov['runs']['1']['talys']['commit'], '0' * 40)

    def test_require_clean_code_refuses_unknown_or_dirty_code(self):
        import tesseract

        raw = {'basics': {'reaction': 'R', 'require_clean_code': 'true'}}
        with tempfile.TemporaryDirectory() as bare:
            with patch.object(tesseract, '_SCRIPT_DIR', Path(bare)), self.assertRaises(SystemExit):
                tesseract._code_provenance(raw, 'tesseract.in', 'python')
            (Path(bare) / 'COMMIT').write_text('abc123\n')
            with patch.object(tesseract, '_SCRIPT_DIR', Path(bare)), self.assertRaises(SystemExit):
                tesseract._code_provenance(raw, 'tesseract.in', 'python')     # no MANIFEST: unverifiable
            driver = Path(bare) / 'tesseract.py'
            driver.write_text('# driver\n')
            sha = provenance._blob_sha1(driver, '100644')
            (Path(bare) / 'MANIFEST').write_bytes(f'100644 blob {sha}\ttesseract.py\0'.encode())
            with patch.object(tesseract, '_SCRIPT_DIR', Path(bare)):
                record, _ = tesseract._code_provenance(raw, 'tesseract.in', 'python')
            self.assertEqual((record['commit'], record['dirty']), ('abc123', False))
            driver.write_text('# patched\n')
            with patch.object(tesseract, '_SCRIPT_DIR', Path(bare)), self.assertRaises(SystemExit):
                tesseract._code_provenance(raw, 'tesseract.in', 'python')

    def test_metadata_is_replaced_atomically_for_lock_free_readers(self):
        import tesseract

        stop, errors = threading.Event(), []
        path = self.out / 'R' / 'R_meta.json'
        tesseract._merge_stage_data('R', str(self.out), 'resonance', 0, {}, {'seed': 0})

        def write():
            for j in range(150):
                tesseract._merge_stage_data('R', str(self.out), 'resonance', j, {'pad': 'x' * 2000}, {'seed': j})
            stop.set()
        writer = threading.Thread(target=write)
        writer.start()
        while not stop.is_set():
            try:
                json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                errors.append(exc)
        writer.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(json.loads(path.read_text())['resonance']['runs']), 150)
        self.assertEqual([p.name for p in path.parent.iterdir() if p.name.endswith('.tmp')], [])


if __name__ == '__main__':
    unittest.main()
