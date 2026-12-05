"""Empirical entrance theta^2 distribution: Porter-Thomas times a per-level and a
per-(J^pi, energy block) mean-preserving log-normal factor."""
import hashlib
import unittest
import warnings
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_ratesmc_input import _entrance_settings, _parse_template_metadata
from nucres.generator import HFBSamplerConfig, _EmpiricalTheta2, synthesize_sigma_from_hfb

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


def _emp(**overrides):
    kw = dict(entrance_theta2_distribution="empirical")
    kw.update(overrides)
    return _sf(**kw)


def _quiet(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return synthesize_sigma_from_hfb(cfg)


def _fingerprint(spec):
    s = repr([(r.E_r, r.J, r.parity, r.L1, r.L2, r.Gamma_i, r.Gamma_o, r.Gamma_i_mean)
              for r in spec.resonances])
    return len(spec.resonances), hashlib.sha256(s.encode()).hexdigest()


class ValidationTest(unittest.TestCase):
    def test_defaults(self):
        cfg = HFBSamplerConfig(Z=14)
        self.assertEqual(cfg.entrance_theta2_distribution, "porter_thomas")
        self.assertEqual((cfg.empirical_sigma_w, cfg.empirical_tau, cfg.empirical_block_mev),
                         (0.8, 0.6, 2.5))

    def test_rejects_bad_settings(self):
        for kw in (dict(entrance_theta2_distribution="lognormal"),
                   dict(empirical_sigma_w=-0.1), dict(empirical_sigma_w=np.nan),
                   dict(empirical_tau=-1.0), dict(empirical_tau=np.inf),
                   dict(empirical_block_mev=0.0), dict(empirical_block_mev=-2.5),
                   dict(empirical_block_mev=np.inf)):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self.assertRaises(ValueError):
                    synthesize_sigma_from_hfb(_emp(**kw))

    def test_zero_widths_allowed(self):
        spec = synthesize_sigma_from_hfb(_emp(empirical_sigma_w=0.0, empirical_tau=0.0))
        self.assertEqual(spec.metadata["entrance_theta2_distribution"], "empirical")

    def test_warnings(self):
        with self.assertWarnsRegex(UserWarning, "clips"):
            synthesize_sigma_from_hfb(_emp(entrance_theta2_max=0.03, entrance_wigner_eV=W_EV))
        with self.assertWarnsRegex(UserWarning, "counted twice"):
            synthesize_sigma_from_hfb(_emp(cluster_density=1.0, cluster_wigner_eV=W_EV))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spec = synthesize_sigma_from_hfb(_emp(entrance_theta2_max=0.5, entrance_wigner_eV=W_EV))
            # The same ceiling with Porter-Thomas is structure (a): no warning.
            synthesize_sigma_from_hfb(_sf(entrance_theta2_max=0.03, entrance_wigner_eV=W_EV))
        self.assertEqual(spec.metadata["entrance_theta2_empirical"]["warnings"], [])
        clipped = _quiet(_emp(entrance_theta2_max=0.03, entrance_wigner_eV=W_EV))
        self.assertEqual(len(clipped.metadata["entrance_theta2_empirical"]["warnings"]), 1)

    def test_metadata(self):
        spec = synthesize_sigma_from_hfb(_emp(empirical_tau=0.85, empirical_block_mev=2.0))
        self.assertEqual(spec.metadata["entrance_theta2_empirical"],
                         {"sigma_w": 0.8, "tau": 0.85, "block_MeV": 2.0, "E_ref_MeV": 0.1,
                          "warnings": []})
        pt = synthesize_sigma_from_hfb(_sf())
        self.assertEqual(pt.metadata["entrance_theta2_distribution"], "porter_thomas")
        self.assertIsNone(pt.metadata["entrance_theta2_empirical"])

    def test_build_settings(self):
        meta = _parse_template_metadata(TEMPLATE_TEXT.splitlines())
        base = dict(E_min_mev=0.1, E_max_mev=2.0)
        s = _entrance_settings(Namespace(**base), meta, Path("x"), 0.0, 0.0, 1)
        self.assertEqual(s["entrance_theta2_distribution"], "porter_thomas")
        self.assertNotIn("empirical_tau", s)
        s = _entrance_settings(Namespace(entrance_theta2_distribution="empirical",
                                         empirical_tau=0.85, empirical_sigma_w=None, **base),
                               meta, Path("x"), 0.0, 0.0, 1)
        self.assertEqual(s["entrance_theta2_distribution"], "empirical")
        self.assertEqual(s["empirical_tau"], 0.85)
        self.assertNotIn("empirical_sigma_w", s)


class DefaultIdentityTest(unittest.TestCase):
    # Fingerprints of the resonances before the option existed (commit c897ce1).
    GOLDEN = {
        "theta2": (299, "c6adcf58a63a75c25b603ccba73de3a4c38a321ec8c1226efd6a3f64587bf599"),
        "sf": (299, "b587cae62e288ce2b7facf498943b40a76be431f58b365e128c2a4a3ec358ae3"),
        "sf_cap": (299, "7ff103eb58f29679c4587b278f00fbc066eccbde3d40c85360705851f5fc6b07"),
        "sf_wigner": (416, "fbdf1fb3a595a0d20db8e120f691a163182d33d98b5fa84f22bf0820bee012f1"),
    }

    def test_porter_thomas_is_bit_identical(self):
        configs = {
            "theta2": _cfg(),
            "sf": _sf(),
            "sf_cap": _sf(entrance_theta2_max=0.03, entrance_wigner_eV=W_EV),
            "sf_wigner": _sf(spacing_model="wigner", seed=5),
        }
        for name, cfg in configs.items():
            with self.subTest(name):
                self.assertEqual(_fingerprint(synthesize_sigma_from_hfb(cfg)), self.GOLDEN[name])
                explicit = synthesize_sigma_from_hfb(
                    HFBSamplerConfig(**{**cfg.__dict__, "entrance_theta2_distribution": "porter_thomas"}))
                self.assertEqual(_fingerprint(explicit), self.GOLDEN[name])

    def test_zero_width_empirical_equals_porter_thomas(self):
        pt = synthesize_sigma_from_hfb(_sf())
        emp = synthesize_sigma_from_hfb(_emp(empirical_sigma_w=0.0, empirical_tau=0.0))
        self.assertEqual([(r.E_r, r.J, r.Gamma_i, r.Gamma_o, r.Gamma_i_mean) for r in pt.resonances],
                         [(r.E_r, r.J, r.Gamma_i, r.Gamma_o, r.Gamma_i_mean) for r in emp.resonances])


class PairingTest(unittest.TestCase):
    def test_same_ladder_and_chi_square_draws(self):
        for model in ("theta2", "strength_function"):
            with self.subTest(model):
                make = _cfg if model == "theta2" else _sf
                pt = synthesize_sigma_from_hfb(make())
                emp = synthesize_sigma_from_hfb(make(entrance_theta2_distribution="empirical"))
                pt_inf = synthesize_sigma_from_hfb(make(Gamma_i_dof=np.inf))
                emp_inf = synthesize_sigma_from_hfb(make(Gamma_i_dof=np.inf,
                                                         entrance_theta2_distribution="empirical"))
                self.assertEqual(len(pt.resonances), len(emp.resonances))
                ratios = []
                for a, b, a0, b0 in zip(pt.resonances, emp.resonances,
                                        pt_inf.resonances, emp_inf.resonances):
                    # Levels, J^pi, l and exit widths are untouched.
                    self.assertEqual((a.E_r, a.J, a.parity, a.L1, a.L2, a.Gamma_o),
                                     (b.E_r, b.J, b.parity, b.L1, b.L2, b.Gamma_o))
                    # Same chi-square draw: the empirical/PT ratio is the factor M m
                    # whether or not the width fluctuates.
                    self.assertAlmostEqual((b.Gamma_i / a.Gamma_i) / (b0.Gamma_i / a0.Gamma_i),
                                           1.0, places=9)
                    ratios.append(b0.Gamma_i / a0.Gamma_i)
                self.assertGreater(np.std(np.log(ratios)), 0.5)

    def test_cluster_states_keep_their_own_theta2(self):
        kw = dict(cluster_density=3.0, cluster_window_mev=4.0, cluster_wigner_eV=W_EV)
        off = synthesize_sigma_from_hfb(_emp())
        on = _quiet(_emp(**kw))
        states = {s["E_MeV"]: s for s in on.metadata["cluster_states"]["states"]}
        self.assertGreater(len(states), 0)
        for a, b in zip(off.resonances, on.resonances):
            s = states.get(b.E_r * 1e-6)
            if s is None:
                self.assertEqual(a.Gamma_i, b.Gamma_i)
            else:
                # The cluster theta^2 is not multiplied by the empirical factors.
                self.assertAlmostEqual(s["theta2_before"] * W_EV, a.Gamma_i)
                self.assertAlmostEqual(b.Gamma_i, max(s["theta2"], s["theta2_before"]) * W_EV)


class MeanPreservationTest(unittest.TestCase):
    def test_factor_means_are_one(self):
        emp = _EmpiricalTheta2(3, 0.8, 0.6, 2.5, 0.0)
        m = np.array([emp.window() for _ in range(200000)])
        self.assertAlmostEqual(m.mean(), 1.0, delta=4 * m.std() / np.sqrt(m.size))
        self.assertAlmostEqual(np.std(np.log(m)), 0.8, delta=0.01)
        M = np.array([emp.envelope(0.5 * j2, 1, 2.5 * k) for j2 in range(40) for k in range(500)])
        self.assertEqual(emp.n_envelopes, M.size)
        self.assertAlmostEqual(M.mean(), 1.0, delta=4 * M.std() / np.sqrt(M.size))
        self.assertAlmostEqual(np.std(np.log(M)), 0.6, delta=0.02)
        mM = m[:M.size] * M
        self.assertAlmostEqual(mM.mean(), 1.0, delta=4 * mM.std() / np.sqrt(mM.size))

    def test_mean_theta2_matches_porter_thomas(self):
        # Per-seed means of gamma^2 / (s D); M is shared within blocks, so the
        # spread of the per-seed means sets the tolerance.
        pt, emp = [], []
        for seed in range(40):
            for out, dist in ((pt, "porter_thomas"), (emp, "empirical")):
                spec = synthesize_sigma_from_hfb(_sf(seed=seed, entrance_theta2_distribution=dist))
                out.append(np.mean([r.Gamma_i / (S_ALPHA * _D_eV(spec, r)) for r in spec.resonances]))
        pt, emp = np.array(pt), np.array(emp)
        se = np.sqrt(pt.var(ddof=1) / pt.size + emp.var(ddof=1) / emp.size)
        self.assertAlmostEqual(emp.mean() - pt.mean(), 0.0, delta=4 * se)
        self.assertAlmostEqual(pt.mean(), 1.0, delta=0.1)
        # Same mean, wider and skewed: the median of the per-level theta^2 falls.
        self.assertGreater(emp.std(), pt.std())


class BlockSharingTest(unittest.TestCase):
    def test_envelope_shared_within_jpi_block(self):
        # No per-level factor and no chi-square: gamma^2 / (s D) is M itself.
        spec = synthesize_sigma_from_hfb(_emp(empirical_sigma_w=0.0, Gamma_i_dof=np.inf))
        groups = defaultdict(set)
        for r in spec.resonances:
            M = r.Gamma_i / (S_ALPHA * _D_eV(spec, r))
            self.assertAlmostEqual(r.Gamma_i_mean / r.Gamma_i, 1.0, places=12)
            block = int(np.floor((r.E_r * 1e-6 - 0.1) / 2.5))
            groups[(r.J, r.parity, block)].add(round(M, 9))
        self.assertTrue(all(len(v) == 1 for v in groups.values()))
        self.assertGreater(len(groups), 10)
        self.assertGreater(len({next(iter(v)) for v in groups.values()}), 10)

    def test_envelope_independent_of_draw_order(self):
        a = _EmpiricalTheta2(7, 0.8, 0.6, 2.5, 0.1)
        b = _EmpiricalTheta2(7, 0.8, 0.6, 2.5, 0.1)
        keys = [(0.5 * j2, p, e) for j2 in range(10) for p in (1, -1) for e in (0.5, 3.0, 5.5)]
        first = {k: a.envelope(*k) for k in keys}
        second = {k: b.envelope(*k) for k in reversed(keys)}
        self.assertEqual(first, second)
        self.assertEqual(a.envelope(2.0, 1, 0.2), a.envelope(2.0, 1, 2.5))   # same block
        self.assertNotEqual(a.envelope(2.0, 1, 2.5), a.envelope(2.0, 1, 2.7))  # next block
        self.assertNotEqual(a.envelope(2.0, 1, 1.0), a.envelope(2.0, -1, 1.0))
        self.assertNotEqual(a.envelope(2.0, 1, 1.0), _EmpiricalTheta2(8, 0.8, 0.6, 2.5, 0.1)
                            .envelope(2.0, 1, 1.0))

    def test_ceiling_after_factors(self):
        cap = 0.5
        spec = synthesize_sigma_from_hfb(_emp(entrance_theta2_max=cap, entrance_wigner_eV=W_EV,
                                              Gamma_i_dof=np.inf, empirical_sigma_w=2.0))
        self.assertTrue(all(r.Gamma_i <= cap * W_EV * (1 + 1e-12) for r in spec.resonances))
        self.assertGreater(spec.metadata["n_entrance_theta2_ceiling"], 0)


if __name__ == "__main__":
    unittest.main()
