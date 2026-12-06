"""Verify the ladder-pairing integrity check on real and deliberately broken RatesMC inputs."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import tempfile
import unittest

from post_processing.study_analysis import check_pairing
from post_processing.study_analysis.extract import _Pacer

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'study_analysis'
TAG, RX = '22Mg_ap_25Al', '22Mg(a,p)25Al'


class PairingCheckTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # Real cl0/cl2 inputs of one run: same ladder, cluster-boosted G1 in cl2.
        for arm, source in (('A', 'cl0'), ('B', 'cl2')):
            for j in range(3):
                run = self.root / arm / TAG / 'resonances' / RX / f'RUN_{j}'
                run.mkdir(parents=True)
                shutil.copy(FIXTURES / f'{RX}_{source}.in', run / f'{RX}.in')
            self._meta(arm, {str(j): {'seed': 300000 + j} for j in range(3)})

    def _meta(self, arm, runs):
        path = self.root / arm / TAG / 'resonances' / RX / f'{RX}_meta.json'
        path.write_text(json.dumps({'resonance': {'runs': runs}}))

    def _input(self, arm, j):
        return self.root / arm / TAG / 'resonances' / RX / f'RUN_{j}' / f'{RX}.in'

    def _check(self):
        return check_pairing.check_pairing(self.root / 'A', self.root / 'B', pace=_Pacer(every=0))

    def test_cluster_arms_with_different_widths_but_the_same_ladder_pass(self):
        problems, identical = self._check()
        self.assertEqual(problems, [])
        self.assertEqual(identical, {(TAG, RX): 3})
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(check_pairing.main([str(self.root / 'A'), str(self.root / 'B')]), 0)
        self.assertIn('PAIRED', out.getvalue())

    def test_energy_spin_count_seed_and_missing_mismatches_are_reported(self):
        text = self._input('B', 0).read_text()
        self._input('B', 0).write_text(text.replace(' 369.124 0.369  0   0  1', ' 369.125 0.369  0   0  1'))
        self._input('B', 1).write_text(text.replace(' 540.237 0.540  0   0  0', ' 540.237 0.540  0   0  2'))
        self._input('A', 2).unlink()
        run3 = self._input('A', 3)
        run3.parent.mkdir()
        shutil.copy(FIXTURES / f'{RX}_cl0.in', run3)
        self._meta('B', {'0': {'seed': 300000}, '1': {'seed': 300001}, '2': {'seed': 300002}, '3': {'seed': 1}})
        self._meta('A', {'0': {'seed': 300000}, '1': {'seed': 300001}, '2': {'seed': 300002}, '3': {'seed': 2}})
        problems, identical = self._check()
        by_run = {p[2]: p[3] for p in problems}
        self.assertIn('E 369.124 vs 369.125', by_run[0])
        self.assertIn('J 0 vs 2', by_run[1])
        self.assertIn('missing from study A', by_run[2])
        self.assertIn('seed 2 vs 1', by_run[3])
        self.assertEqual(identical, {(TAG, RX): 0})
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(check_pairing.main([str(self.root / 'A'), str(self.root / 'B')]), 1)
        self.assertIn('NOT PAIRED: 4', out.getvalue())

    def test_resonance_count_and_missing_target(self):
        lines = self._input('B', 0).read_text().splitlines(keepends=True)
        self._input('B', 0).write_text(''.join(l for l in lines if not l.startswith(' 557.547')))
        (self.root / 'B' / '14O_ap_17F' / 'resonances' / '14O(a,p)17F').mkdir(parents=True)
        problems, _ = self._check()
        self.assertIn((TAG, RX, 0, '6 vs 5 resonances'), problems)
        self.assertIn(('14O_ap_17F', '14O(a,p)17F', None, 'target missing from study A'), problems)
        self.assertTrue(check_pairing.compare_tables({'Ecm': [1.0], 'Jr': [1]}, {'Ecm': [1.0005], 'Jr': [1]}, 1e-3)
                        is None)


if __name__ == '__main__':
    unittest.main()
