"""Verify dimensionless per-resonance integration selection and fixed defaults."""

import unittest

class IntWidthCutoffTest(unittest.TestCase):
    def test_nonfinite_and_negative_cutoffs_are_rejected(self):
        from nucres.ratesmc_export import RatesMCExportOptions
        for cutoff in [-0.1, float('nan'), float('inf')]:
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, 'cutoff'):
                RatesMCExportOptions(int_width_cutoff=cutoff)

    def test_exact_cutoff_uses_analytical_integration(self):
        self.assertEqual(self._row(9999.0, int_width_cutoff=0.01).Int, 0)

    def _row(self, Gamma_o, **opts):
        from nucres.ratesmc_export import RatesMCExportOptions, resonance_to_row
        from nucres.resonance import Resonance

        res = Resonance(E_r=1.0e6, J=1.0, s1=0.0, s2=0.0, m1=1.0, m2=1.0,
                        Gamma_i=1.0, Gamma_o=Gamma_o)
        return resonance_to_row(res, RatesMCExportOptions(**opts))

    def test_flag_set_by_total_width_over_energy(self):
        # E_r = 1 MeV; Gamma_tot/E_r = (1 eV + Gamma_o) / 1e6 eV
        self.assertEqual(self._row(2.0e4, int_width_cutoff=0.01).Int, 1)   # ~0.02 > 0.01
        self.assertEqual(self._row(5.0e3, int_width_cutoff=0.01).Int, 0)   # ~0.005 < 0.01

    def test_cutoff_overrides_int_flag_and_default_is_unchanged(self):
        self.assertEqual(self._row(5.0e3, int_flag=1, int_width_cutoff=0.01).Int, 0)
        self.assertEqual(self._row(5.0e3, int_flag=1).Int, 1)
        self.assertEqual(self._row(2.0e4, int_flag=0).Int, 0)


def _res(E_keV, Gamma_o=1.0, theta2=None):
    from nucres.resonance import Resonance
    return Resonance(E_r=E_keV * 1e3, J=1.0, s1=0.0, s2=0.0, m1=1.0, m2=1.0,
                     Gamma_i=1.0, Gamma_o=Gamma_o, theta2_i=theta2)


def _flags(resonances, **opts):
    from nucres.ratesmc_export import RatesMCExportOptions, resonances_to_rows
    return [row.Int for row in resonances_to_rows(resonances, RatesMCExportOptions(**opts))]


class HybridIntegrationRuleTest(unittest.TestCase):
    """Int = 1 if Gamma/E > cutoff, or theta^2 >= int_theta2_min, or among the int_lowest_n lowest."""

    def test_defaults(self):
        from nucres.ratesmc_export import RatesMCExportOptions
        opts = RatesMCExportOptions()
        self.assertEqual((opts.int_theta2_min, opts.int_lowest_n), (0.1, 20))

    def test_theta2_criterion_selects_narrow_cluster_states(self):
        narrow = [_res(1000.0, theta2=t) for t in (0.2, 0.1, 0.05, None)]
        self.assertEqual(_flags(narrow, int_width_cutoff=0.01, int_lowest_n=0), [1, 1, 0, 0])
        self.assertEqual(_flags(narrow, int_width_cutoff=0.01, int_lowest_n=0,
                                int_theta2_min=float("inf")), [0, 0, 0, 0])

    def test_lowest_n_criterion_ranks_positive_energies(self):
        energies = [900.0, 300.0, -50.0, 500.0, 100.0]
        flags = _flags([_res(E) for E in energies], int_width_cutoff=0.01, int_lowest_n=2,
                       int_flag=1)
        # the two lowest positive energies (100, 300 keV); the subthreshold
        # row keeps int_flag, as under the width rule alone
        self.assertEqual(flags, [0, 1, 1, 0, 1])
        self.assertEqual(_flags([_res(E) for E in energies], int_width_cutoff=0.01,
                                int_lowest_n=10), [1, 1, 1, 1, 1])

    def test_width_criterion_still_applies(self):
        self.assertEqual(_flags([_res(1000.0, Gamma_o=2.0e4)], int_width_cutoff=0.01,
                                int_lowest_n=0, int_theta2_min=float("inf")), [1])

    def test_disabling_both_criteria_restores_the_width_rule_exactly(self):
        import numpy as np
        rng = np.random.default_rng(1)
        res = [_res(float(E), Gamma_o=float(G), theta2=float(t))
               for E, G, t in zip(rng.uniform(10, 5000, 200), 10 ** rng.uniform(-3, 5, 200),
                                  rng.uniform(0, 1, 200))]
        old = [1 if (1.0 + r.Gamma_o) / r.E_r > 0.01 else 0 for r in res]
        self.assertEqual(_flags(res, int_width_cutoff=0.01, int_theta2_min=float("inf"),
                                int_lowest_n=0), old)
        self.assertNotEqual(_flags(res, int_width_cutoff=0.01), old)

    def test_extremely_narrow_resonances_stay_analytical(self):
        # A ~3e-14 eV total width at 0.7 MeV (Gamma/E ~ 4e-20) hung RatesMC's
        # numerical integration for > 12 h: the theta^2 and lowest-n criteria
        # must not force such a row to Int = 1.
        from nucres.resonance import Resonance
        tiny = Resonance(E_r=7.0e5, J=10.0, s1=0.0, s2=0.0, m1=1.0, m2=1.0,
                         Gamma_i=1.0e-14, Gamma_o=2.0e-14, theta2_i=0.5)
        self.assertEqual(_flags([tiny], int_width_cutoff=0.01), [0])
        self.assertEqual(_flags([tiny], int_width_cutoff=0.01, int_min_width_ratio=0.0), [1])
        with self.assertRaises(ValueError):
            from nucres.ratesmc_export import RatesMCExportOptions
            RatesMCExportOptions(int_min_width_ratio=-1.0)

    def test_without_a_cutoff_int_flag_rules(self):
        res = [_res(100.0, theta2=0.9), _res(200.0)]
        self.assertEqual(_flags(res, int_flag=0), [0, 0])
        self.assertEqual(_flags(res, int_flag=1), [1, 1])

    def test_invalid_criteria_are_rejected(self):
        from nucres.ratesmc_export import RatesMCExportOptions
        for kw in ({"int_theta2_min": -0.1}, {"int_theta2_min": float("nan")},
                   {"int_lowest_n": -1}, {"int_lowest_n": 2.5}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                RatesMCExportOptions(**kw)


class HybridRulePlumbingTest(unittest.TestCase):
    def test_conversion_records_entrance_theta2(self):
        from build_ratesmc_input import (_convert_reduced_to_partial_widths,
                                         _parse_template_metadata)
        from pathlib import Path
        template = Path(__file__).resolve().parent.parent / "input" / "22Mg(a,p)25Al.txt"
        metadata = _parse_template_metadata(template.read_text().splitlines())
        res = _res(1000.0)
        res = res.__class__(**{**res.__dict__, "Gamma_i": 250.0, "L1": 0, "L2": 1})
        out = _convert_reduced_to_partial_widths([res], metadata, 0, 1, entrance_wigner_eV=1000.0)
        self.assertAlmostEqual(out[0].theta2_i, 0.25)
        # with a unitarity cap, theta^2 is that of the scaled width RatesMC sees
        capped = _convert_reduced_to_partial_widths(
            [res], metadata, 0, 1, entrance_wigner_eV=1000.0, unitarity_limit=1e-12,
            spacing_eV=lambda r: 1.0, gamma_i_mean_eV=250.0)
        self.assertLess(capped[0].theta2_i, 0.25)
        self.assertIsNone(_convert_reduced_to_partial_widths([res], metadata, 0, 1)[0].theta2_i)

    def test_cli_defaults_and_template_wigner_limit(self):
        from argparse import Namespace
        from pathlib import Path
        from unittest.mock import patch
        import build_ratesmc_input as builder
        import tesseract
        from nucres.ratesmc_export import RatesMCExportOptions

        with patch("sys.argv", ["build_ratesmc_input.py", "--template", "t", "--output", "o"]):
            args = builder.parse_args()
        self.assertEqual((args.int_theta2_min, args.int_lowest_n), (0.1, 20))
        template = Path(__file__).resolve().parent.parent / "input" / "22Mg(a,p)25Al.txt"
        rx = tesseract.load_reaction_params(template)
        opts = RatesMCExportOptions(int_width_cutoff=0.01)
        w = builder._entrance_wigner_eV(Namespace(entrance_wigner_eV=None, cluster_wigner_eV=None),
                                        template, opts)
        self.assertAlmostEqual(w, tesseract._wigner_limit_ev(rx.M_proj, rx.M_targ, rx.R0_fm))
        self.assertEqual(builder._entrance_wigner_eV(Namespace(entrance_wigner_eV=5.0), template, opts), 5.0)
        self.assertIsNone(builder._entrance_wigner_eV(
            Namespace(entrance_wigner_eV=5.0), template, RatesMCExportOptions()))
