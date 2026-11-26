"""Strength-function entrance-width model, summed-l factor, and their interplay
with the alpha-cluster component and the unitarity cap."""
import unittest
from dataclasses import replace
from argparse import Namespace
from pathlib import Path

import numpy as np

from build_ratesmc_input import (
    _convert_reduced_to_partial_widths,
    _entrance_settings,
    _parse_template_metadata,
)
from nucres.generator import HFBSamplerConfig, _allowed_L_values, synthesize_sigma_from_hfb
from nucres.resonance import Resonance, penetrability_P_l_mev

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "densities" / "level-densities-hfb"
W_EV = 1.0e6     # entrance Wigner limit used to convert theta^2 (eV)
S_ALPHA = 0.09

TEMPLATE_TEXT = """22Mg(a,p)25Al
12    ! Ztarget
2     ! Zproj
0.0   ! Jproj
0.0   ! Jtarget
4     ! Aproj
22    ! Atarget
****************************************************************************************************************
Resonant Contribution
Ecm     DEcm    wg      Dwg     J     G1        DG1        L1    G2      DG2      L2   G3  DG3  L3  Exf   Int
****************************************************************************************************************
Upper Limits of Resonances
****************************************************************************************************************
1000 ! Number of random samples
"""


def _cfg(**overrides):
    """alpha + 24Mg -> 28Si: 0+ target, l = J unique."""
    kw = dict(
        Z=14, data_root=DATA_ROOT, A=28, pi=0, s1=0.0, s2=0.0,
        projectile_parity=1, target_parity=1,
        Gamma_i_mean_eV=0.018 * W_EV, Gamma_o_mean_eV=0.5, delta_E_mev=0.05,
        E_min_mev=0.1, E_max_mev=6.0, n_density_points=601,
        n_sigma_points=64, U_offset_mev=10.0, seed=11,
        widths_are_reduced=True, use_hfb_corrections=True,
    )
    kw.update(overrides)
    return HFBSamplerConfig(**kw)


def _sf(**overrides):
    kw = dict(entrance_width_model="strength_function", entrance_strength=S_ALPHA)
    kw.update(overrides)
    return _cfg(**kw)


def _D_eV(spec, res):
    rho = np.interp(res.E_r * 1e-6, spec.rho_energy_MeV, spec.channel_rho[(res.J, res.parity)])
    return 1e6 / rho


def _sig(spec):
    return [(r.E_r, r.J, r.parity, r.L1, r.Gamma_i, r.Gamma_o) for r in spec.resonances]


class DefaultUnchangedTest(unittest.TestCase):
    def test_default_is_theta2_without_per_level_mean(self):
        cfg = HFBSamplerConfig(Z=14)
        self.assertEqual(cfg.entrance_width_model, "theta2")
        self.assertFalse(cfg.entrance_sum_l)
        a = synthesize_sigma_from_hfb(_cfg())
        b = synthesize_sigma_from_hfb(_cfg(entrance_width_model="theta2", entrance_sum_l=False))
        self.assertEqual(_sig(a), _sig(b))
        self.assertTrue(all(r.Gamma_i_mean is None for r in a.resonances))
        self.assertEqual(a.metadata["entrance_width_model"], "theta2")
        self.assertIsNone(a.metadata["entrance_strength"])

    def test_build_settings_default_to_theta2(self):
        meta = _parse_template_metadata(TEMPLATE_TEXT.splitlines())
        s = _entrance_settings(Namespace(E_min_mev=0.1, E_max_mev=2.0), meta, Path("x"), 0.0, 0.0, 1)
        self.assertEqual(s["entrance_width_model"], "theta2")
        self.assertIsNone(s["entrance_strength"])
        self.assertFalse(s["entrance_sum_l"])
        self.assertIsNone(s["_l_values"])
        self.assertNotIn("entrance_penetrability", s)

    def test_cap_conversion_unchanged_without_per_level_mean(self):
        meta = _parse_template_metadata(TEMPLATE_TEXT.splitlines())
        res = Resonance(E_r=1.0e6, J=1.0, s1=0.0, s2=0.0, m1=1.0, m2=1.0,
                        Gamma_i=2.5, Gamma_o=4.0, L1=1, L2=1, parity=-1)
        p1 = penetrability_P_l_mev(1, 2, 12, 4, 22, 1.0)
        D = 0.01 * 4 * np.pi * p1 * 1e3
        out = _convert_reduced_to_partial_widths(
            [res], meta, 0, 1, convert_exit=False, unitarity_limit=1.0,
            spacing_eV=lambda r: D, gamma_i_mean_eV=1e3)[0]
        self.assertAlmostEqual(out.Gamma_i / (2 * 2.5 * p1), 0.01)


class StrengthFunctionMeanTest(unittest.TestCase):
    def test_per_level_mean_is_s_times_D(self):
        spec = synthesize_sigma_from_hfb(_sf())
        self.assertGreater(len(spec.resonances), 50)
        for r in spec.resonances:
            self.assertAlmostEqual(r.Gamma_i_mean / (S_ALPHA * _D_eV(spec, r)), 1.0, places=9)
        self.assertEqual(spec.metadata["entrance_width_model"], "strength_function")
        self.assertEqual(spec.metadata["entrance_strength"], S_ALPHA)

    def test_no_fluctuation_gives_exactly_s_times_D(self):
        spec = synthesize_sigma_from_hfb(_sf(Gamma_i_dof=np.inf))
        for r in spec.resonances:
            self.assertAlmostEqual(r.Gamma_i * 1.0 / _D_eV(spec, r), S_ALPHA, places=12)

    def test_realised_mean_matches_s(self):
        # Porter-Thomas draws: <gamma^2 / D> over many levels -> s.
        x = []
        for seed in range(8):
            spec = synthesize_sigma_from_hfb(_sf(seed=seed))
            x += [r.Gamma_i / _D_eV(spec, r) for r in spec.resonances]
        x = np.array(x)
        self.assertGreater(x.size, 1000)
        self.assertAlmostEqual(x.mean() / S_ALPHA, 1.0, delta=4 * np.sqrt(2.0 / x.size))

    def test_paired_with_theta2_run(self):
        # Same levels and the same chi-square draws; only the mean changes.
        a = synthesize_sigma_from_hfb(_cfg())
        b = synthesize_sigma_from_hfb(_sf())
        self.assertEqual(len(a.resonances), len(b.resonances))
        for ra, rb in zip(a.resonances, b.resonances):
            self.assertEqual((ra.E_r, ra.J, ra.parity, ra.Gamma_o), (rb.E_r, rb.J, rb.parity, rb.Gamma_o))
            self.assertAlmostEqual(rb.Gamma_i / ra.Gamma_i, rb.Gamma_i_mean / (0.018 * W_EV), places=9)

    def test_theta2_ceiling(self):
        spec = synthesize_sigma_from_hfb(_sf(entrance_theta2_max=0.05, entrance_wigner_eV=W_EV))
        self.assertTrue(all(r.Gamma_i_mean <= 0.05 * W_EV * (1 + 1e-12) for r in spec.resonances))
        self.assertGreater(spec.metadata["n_entrance_theta2_ceiling"], 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            synthesize_sigma_from_hfb(_cfg(entrance_width_model="strength_function"))
        with self.assertRaises(ValueError):
            synthesize_sigma_from_hfb(_sf(widths_are_reduced=False))
        with self.assertRaises(ValueError):
            synthesize_sigma_from_hfb(_cfg(entrance_width_model="bogus"))
        with self.assertRaises(ValueError):
            synthesize_sigma_from_hfb(_cfg(entrance_sum_l=True))   # no penetrability
        meta = _parse_template_metadata(TEMPLATE_TEXT.splitlines())
        with self.assertRaises(ValueError):
            _entrance_settings(Namespace(entrance_width_model="strength_function", s_alpha=None,
                                         E_min_mev=0.1, E_max_mev=2.0), meta, Path("x"), 0.0, 0.0, 1)


class ClusterNotRescaledTest(unittest.TestCase):
    def test_cluster_theta2_is_absolute(self):
        kw = dict(cluster_density=3.0, cluster_window_mev=4.0, cluster_wigner_eV=W_EV)
        off = synthesize_sigma_from_hfb(_sf())
        on = synthesize_sigma_from_hfb(_sf(**kw))
        states = on.metadata["cluster_states"]["states"]
        self.assertGreater(len(states), 0)
        boosted = {s["E_MeV"]: s for s in states}
        for r_off, r_on in zip(off.resonances, on.resonances):
            # The statistical mean (used by the cap) is the strength-function one either way.
            self.assertEqual(r_off.Gamma_i_mean, r_on.Gamma_i_mean)
            s = boosted.get(r_on.E_r * 1e-6)
            if s is None:
                self.assertEqual(r_off.Gamma_i, r_on.Gamma_i)
            else:
                # theta^2_before is the strength-function draw; the cluster theta^2 is
                # applied as an absolute value, not multiplied by s D / <gamma^2>.
                self.assertAlmostEqual(s["theta2_before"] * W_EV, r_off.Gamma_i)
                self.assertAlmostEqual(r_on.Gamma_i, max(s["theta2"], s["theta2_before"]) * W_EV)


class CapTest(unittest.TestCase):
    def _res(self, gamma_i, mean):
        return Resonance(E_r=1.0e6, J=1.0, s1=0.0, s2=0.0, m1=1.0, m2=1.0,
                         Gamma_i=gamma_i, Gamma_o=4.0, L1=1, L2=1, parity=-1, Gamma_i_mean=mean)

    def test_cap_uses_the_per_level_mean(self):
        meta = _parse_template_metadata(TEMPLATE_TEXT.splitlines())
        p1 = penetrability_P_l_mev(1, 2, 12, 4, 22, 1.0)
        D = 1.0e4
        mean = S_ALPHA * D

        def conv(res, limit=1.0):
            return _convert_reduced_to_partial_widths(
                [res], meta, 0, 1, convert_exit=False, unitarity_limit=limit,
                spacing_eV=lambda r: D, gamma_i_mean_eV=123.0, entrance_wigner_eV=W_EV)[0]

        T = 4 * np.pi * S_ALPHA * p1          # transmission of the strength-function mean
        stat = conv(self._res(0.7 * mean, mean), limit=T / 4)
        self.assertAlmostEqual(stat.Gamma_i / (2 * 0.7 * mean * p1), 0.25)
        # Below the cap nothing changes (T = 4 pi s P_l independent of D).
        free = conv(self._res(0.7 * mean, mean), limit=10 * T)
        self.assertAlmostEqual(free.Gamma_i, 2 * 0.7 * mean * p1)
        # A cluster-boosted width on the same level gets the same factor, and the
        # hybrid-Int theta^2 is the one after scaling.
        boosted = conv(self._res(0.45 * W_EV, mean), limit=T / 4)
        self.assertAlmostEqual(boosted.Gamma_i / (2 * 0.45 * W_EV * p1), 0.25)
        self.assertAlmostEqual(boosted.theta2_i, 0.45 * 0.25)


class OddTargetSumLTest(unittest.TestCase):
    """alpha + 23Na (3/2+) -> 27Al: J^pi formed by two entrance l."""

    @staticmethod
    def pen(l, E):
        return 0.5 ** l * E

    def _odd(self, **overrides):
        kw = dict(Z=13, A=27, s1=0.0, s2=1.5, E_max_mev=4.0, U_offset_mev=10.09,
                  entrance_sum_l=True, entrance_penetrability=self.pen)
        kw.update(overrides)
        return _sf(**kw)

    def test_mean_scaled_by_sum_of_penetrabilities(self):
        spec = synthesize_sigma_from_hfb(self._odd())
        n_multi = 0
        for r in spec.resonances:
            ls = _allowed_L_values(r.J, 0.0, 1.5, r.parity, 1)
            self.assertEqual(r.L1, ls[0])
            factor = sum(self.pen(l, 1.0) for l in ls) / self.pen(ls[0], 1.0)
            n_multi += len(ls) > 1
            self.assertAlmostEqual(r.Gamma_i_mean / (S_ALPHA * _D_eV(spec, r) * factor), 1.0, places=9)
        self.assertGreater(n_multi, 0)
        self.assertEqual(spec.metadata["n_entrance_multi_l"], n_multi)

    def test_zero_spin_target_factor_is_one(self):
        a = synthesize_sigma_from_hfb(_sf())
        b = synthesize_sigma_from_hfb(_sf(entrance_sum_l=True, entrance_penetrability=self.pen))
        self.assertEqual(_sig(a), _sig(b))
        self.assertEqual(b.metadata["n_entrance_multi_l"], 0)

    def test_cap_applies_per_l(self):
        meta = _parse_template_metadata("""23Na(a,p)26Mg
11    ! Ztarget
2     ! Zproj
0.0   ! Jproj
1.5   ! Jtarget
4     ! Aproj
23    ! Atarget
****************************************************************************************************************
Resonant Contribution
Ecm     DEcm    wg      Dwg     J     G1        DG1        L1    G2      DG2      L2   G3  DG3  L3  Exf   Int
****************************************************************************************************************
Upper Limits of Resonances
****************************************************************************************************************
1000 ! Number of random samples
""".splitlines())
        E = 3.0
        res = Resonance(E_r=E * 1e6, J=1.5, s1=0.0, s2=1.5, m1=1.0, m2=1.0, Gamma_i=0.0,
                        Gamma_o=1.0, L1=0, L2=0, parity=1)
        ls = [0, 2]
        self.assertEqual(_allowed_L_values(1.5, 0.0, 1.5, 1, 1), ls)
        P = {l: penetrability_P_l_mev(l, 2, 11, 4, 23, E) for l in ls}
        D = 1.0e4

        def conv(s, limit):
            mean = s * D * (P[0] + P[2]) / P[0]
            out = _convert_reduced_to_partial_widths(
                [replace(res, Gamma_i=mean, Gamma_i_mean=mean)], meta, 0, 0,
                convert_exit=False, unitarity_limit=limit, spacing_eV=lambda r: D,
                entrance_l_values=lambda r: ls)[0]
            return 2 * np.pi * out.Gamma_i / D       # realised transmission of the J^pi

        T0, T2 = 4 * np.pi * 0.09 * P[0], 4 * np.pi * 0.09 * P[2]
        self.assertAlmostEqual(conv(0.09, 100.0) / (T0 + T2), 1.0)          # no cap: sum of T_l
        lim = 0.5 * (T0 + T2) if T2 > 0.5 * (T0 + T2) else 0.5 * T0
        expected = min(T0, lim) + min(T2, lim)
        self.assertAlmostEqual(conv(0.09, lim) / expected, 1.0)
        # Both l saturated: the J^pi reaches 2 T_max, not T_max.
        tiny = 1e-3 * min(T0, T2)
        self.assertAlmostEqual(conv(0.09, tiny) / (2 * tiny), 1.0)


if __name__ == "__main__":
    unittest.main()
