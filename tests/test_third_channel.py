"""Third decay channel (RatesMC G3): byte identity when off, the width model,
the export, the cross sections and the tesseract.py plumbing.

The golden .in files of tests/fixtures/truth_v2 were written by commit
b838ed8 (before the third channel existed) with the cheap penetrabilities of
fake_penetrability.py; the same stand-in is used here, so the comparison
covers the ladder, width and export pipeline end to end.
"""

import importlib.util
import json
import os
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import build_ratesmc_input as builder
import tesseract
from extract_resonance_data import extract_data, load_reaction_params
from nucres.final_states import Continuum, FinalStateModel, Level
from nucres.ratesmc_export import RatesMCExportOptions, render_rows, resonance_to_row
from nucres.resonance import Resonance, make_log_penetrability_interp
from nucres.resonance_sum import (
    ReactionParams, ResonanceRow, ResonanceSum, apply_channel3_sidecar,
)

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "truth_v2"
LEVELS = FIXTURES / "levels"
_spec = importlib.util.spec_from_file_location("fake_penetrability",
                                               FIXTURES / "fake_penetrability.py")
fake_pen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_pen)
CASES = json.loads((FIXTURES / "golden_cases.json").read_text())["cases"]


def _argv(name, *extra, template=None):
    argv = [a.replace("{levels}", str(LEVELS)) for a in CASES[name]]
    argv = [str(REPO / a) if a.endswith(".txt") else a for a in argv]
    if template is not None:
        argv[argv.index("--template") + 1] = str(template)
    return argv + list(extra)


def _build(name, output, *extra, template=None):
    """Run build_ratesmc_input.py for a golden case with the fake penetrabilities."""
    with mock.patch.object(builder, "make_penetrability_interp", fake_pen.make_penetrability_interp), \
         mock.patch.object(builder, "penetrability_P_l_mev", fake_pen.penetrability_P_l_mev), \
         mock.patch("sys.argv", ["build_ratesmc_input.py", *_argv(name, *extra, template=template),
                                 "--output", str(output)]), \
         mock.patch("builtins.print"):
        builder.build_ratesmc_input(builder.parse_args())
    return output


class GoldenByteIdentityTest(unittest.TestCase):
    """Item 1: with the third channel off the .in files are those of b838ed8."""

    def test_default_and_explicit_none_reproduce_b838ed8(self):
        with tempfile.TemporaryDirectory() as d:
            for name in CASES:
                golden = (FIXTURES / "golden_b838ed8" / f"{name}.in").read_bytes()
                with self.subTest(case=name):
                    out = _build(name, Path(d) / f"{name}.in")
                    self.assertEqual(out.read_bytes(), golden)
                    self.assertFalse(out.with_name(f"{name}.ch3.json").exists())
                    out = _build(name, Path(d) / f"{name}_none.in", "--third-channel", "none")
                    self.assertEqual(out.read_bytes(), golden)


class SameLadderTest(unittest.TestCase):
    """Item 2: with G3 on, E, J, G1, G2, L1, L2 and Exf are unchanged for the same seed."""

    COLUMNS = ["Ecm", "Jr", "G1", "DG1", "L1", "G2", "DG2", "L2", "Exf"]

    def _compare(self, name, extra, template=None):
        with tempfile.TemporaryDirectory() as d:
            off = extract_data(_build(name, Path(d) / "off.in", template=template))
            out = _build(name, Path(d) / "on.in", *extra, template=template)
            on = extract_data(out)
            sidecar = json.loads(out.with_name("on.ch3.json").read_text())
            header = out.read_text().splitlines()[:16]
            meta = json.loads(out.with_name("on_meta.json").read_text())
        self.assertEqual(len(off), len(on))
        for column in self.COLUMNS:
            np.testing.assert_array_equal(off[column].to_numpy(), on[column].to_numpy(), column)
        self.assertTrue((off["G3"] == 0).all())
        self.assertGreater(int((on["G3"] > 0).sum()), 0)
        return off, on, sidecar, header, meta

    def test_gamma_third_channel_of_an_alpha_p_reaction(self):
        off, on, sidecar, _, meta = self._compare("ap_summed", ["--third-channel", "auto"])
        self.assertEqual((sidecar["kind"], sidecar["mode"]), ("gamma", "native_gamma"))
        self.assertIsNone(sidecar["ratesmc_env"])
        self.assertTrue((on["G3"] > 0).all())                  # gamma decay is always open
        self.assertTrue(set(on["L3"]) <= {1, 2})               # E1, M1 or E2
        np.testing.assert_array_equal(off["DEcm"], on["DEcm"])
        self.assertEqual(meta["common"]["third_channel"]["rng_stream_salt"], 4177)
        self.assertEqual(meta["run"]["third_channel"]["n_ch3_open"], len(on))

    def test_neutron_spectator_of_alpha_gamma_uses_the_template_header(self):
        _, on, sidecar, header, _ = self._compare(
            "ag_summed", ["--third-channel", "auto", "--g3-theta2-mean", "0.0045"])
        self.assertEqual((sidecar["particle"], sidecar["mode"]), ("n", "native_spectator"))
        self.assertEqual(sidecar["header_source"], "template")
        template = (REPO / "input/22Ne(a,g)26Mg.txt").read_text().splitlines()[:16]
        self.assertEqual(header, template)                     # header kept as is

    def test_second_particle_of_alpha_p_needs_the_patched_ratesmc(self):
        template = FIXTURES / "templates" / "23Na(a,p)26Mg.txt"
        off, on, sidecar, _, _ = self._compare(
            "ap_na23_summed", ["--third-channel", "n", "--g3-theta2-mean", "0.0045"])
        self.assertEqual((sidecar["particle"], sidecar["mode"]), ("n", "ratesmc_ch3_particle"))
        self.assertTrue(sidecar["lump_gamma"])
        S3 = 13058.043   # S_n(27Al), AME2020
        self.assertAlmostEqual(sidecar["S3_keV"], S3, places=2)
        self.assertEqual(sidecar["ratesmc_env"].split()[0], "0")
        rx = load_reaction_params(template)
        q = rx.S_proj_mev * 1e3 - sidecar["S3_keV"]
        below = on["Ecm"] + q < 0.0
        # below the n threshold G3 is the gamma width alone (gamma multipolarity)
        self.assertTrue((on.loc[below, "G3"] > 0).all())
        self.assertTrue(set(on.loc[below, "L3"]) <= {1, 2})
        self.assertTrue((on.loc[~below, "G3"] > 0).any())
        # DEcm keeps the sampled energy above the third-channel threshold
        open_rows = (on["G3"] > 0) & ~below
        margin = on.loc[open_rows, "Ecm"] + q
        # (DEcm is written to 3 decimals, so allow its rounding)
        self.assertTrue((10.0 * (on.loc[open_rows, "DEcm"] - 5e-4) <= margin).all())
        self.assertTrue((on["DEcm"] <= off["DEcm"]).all())

    def test_auto_without_an_open_particle_is_no_third_channel_for_gamma_exits(self):
        rx = SimpleNamespace(S_proj_mev=10.0, gamma_channel=2, Z_exit=0, M_exit=0.0,
                             S_exit_mev=0.0, M_proj=4.0026, M_targ=12.0, R0_fm=1.25)
        args = SimpleNamespace(third_channel="auto", exit_width_model="summed", E_min_mev=0.1,
                               E_max_mev=0.5)
        metadata = SimpleNamespace(reaction="12C(a,g)16O")
        ch3 = builder._third_channel_settings(metadata, args, rx, {"exit_kind": "gamma"}, (8, 16))
        self.assertIsNone(ch3["kind"])                          # n, p closed at 0.5 MeV
        self.assertEqual(set(ch3["auto_candidates"]), {"n", "p"})


class SettingsValidationTest(unittest.TestCase):
    def _settings(self, choice, reaction="23Na(a,p)26Mg", exit_kind="particle", gc=3, **extra):
        template = FIXTURES / "templates" / f"{reaction}.txt"
        rx = replace(load_reaction_params(template), gamma_channel=gc)
        args = SimpleNamespace(**{"third_channel": choice, "exit_width_model": "summed",
                                  "E_min_mev": 0.5, "E_max_mev": 3.5, "levels_dir": str(LEVELS),
                                  **extra})
        metadata = SimpleNamespace(reaction=reaction)
        return builder._third_channel_settings(metadata, args, rx, {"exit_kind": exit_kind}, (13, 27))

    def test_invalid_combinations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exit channel"):
            self._settings("p")                                  # p is the exit of (a,p)
        with self.assertRaisesRegex(ValueError, "Gamma-ray channel number"):
            self._settings("n", gc=2)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            self._settings("d")
        args = SimpleNamespace(third_channel="gamma", exit_width_model="ground-state")
        with self.assertRaisesRegex(ValueError, "summed"):
            builder._third_channel_settings(SimpleNamespace(reaction="x"), args, None, {}, (0, 0))

    def test_auto_follows_the_open_anywhere_rule(self):
        # 23Na + a: n opens at 2.966 MeV: closed in 0.5-2.9 MeV, open in 0.5-3.5 MeV.
        self.assertEqual(self._settings("auto", E_max_mev=2.9)["kind"], "gamma")
        ch3 = self._settings("auto")
        self.assertEqual((ch3["kind"], ch3["particle"]), ("particle", "n"))
        self.assertAlmostEqual(ch3["auto_candidates"]["n"]["threshold_mev"], 2.966117, places=5)

    def test_auto_choice_for_the_study_reactions(self):
        """What auto picks with the studies' 0.1-10 MeV window (plan 1.1)."""
        expect = {"14O(a,p)17F": None, "18Ne(a,p)21Na": None, "22Mg(a,p)25Al": "n",
                  "30S(a,p)33Cl": None, "38Ca(a,p)41Sc": None, "22Ne(a,n)25Mg": "p",
                  "20Ne(a,g)24Mg": "p", "22Ne(a,g)26Mg": "n"}
        for reaction, particle in expect.items():
            with self.subTest(reaction=reaction):
                rx = load_reaction_params(REPO / "input" / f"{reaction}.txt")
                metadata = SimpleNamespace(reaction=reaction)
                exit_kind = "gamma" if ",g)" in reaction else "particle"
                Zc, Ac = rx.Z_proj + rx.Z_targ, 4 + int(re.match(r"\d+", reaction).group())
                args = SimpleNamespace(third_channel="auto", exit_width_model="summed",
                                       E_min_mev=0.1, E_max_mev=10.0)
                ch3 = builder._third_channel_settings(metadata, args, rx, {"exit_kind": exit_kind},
                                                      (Zc, Ac))
                if particle is None:
                    self.assertEqual(ch3["kind"], "gamma")
                else:
                    self.assertEqual((ch3["kind"], ch3["particle"]), ("particle", particle))

    def test_projectile_as_third_channel_is_inelastic_scattering(self):
        ch3 = self._settings("a")
        self.assertTrue(ch3["inelastic"])
        Ex1 = ch3["Ex1_mev"]
        self.assertAlmostEqual(Ex1, 0.4402, places=4)           # 23Na 5/2+ at 440 keV
        self.assertAlmostEqual(ch3["S3_keV"], 10091.926 + Ex1 * 1e3, places=3)
        self.assertAlmostEqual(ch3["S_width_mev"], 10.091926, places=9)
        self.assertEqual(ch3["mode"], "ratesmc_ch3_particle")


def _particle_model(g2=100.0, P=1e-2):
    """25Al-like residual with two discrete levels and four 3/2+ continuum states."""
    levels = [Level(0.0, 2.5, 1, True), Level(0.4517, 0.5, 1, True)]
    J = np.array([0.5, 1.5, 2.5])
    cont = Continuum(U=np.array([1.0]), J=J, N_pos=np.array([[0.0, 4.0, 0.0]]),
                     N_neg=np.zeros((1, 3)))
    pens = {l: (lambda E, l=l: np.full_like(np.asarray(E, dtype=float), P ** (l / 2 + 1)))
            for l in range(9)}
    return FinalStateModel("particle", 13, 25, levels, cont, S_proj=9.166, S_exit=5.514,
                           ejectile_spin=0.5, ejectile_parity=1, pen=lambda l: pens[l],
                           gamma2_mean_eV=g2)


def _resonance(E_r_keV, J=2.0, parity=1):
    return Resonance(E_r=E_r_keV * 1e3, J=J, s1=0.0, s2=0.0, m1=4.0, m2=22.0,
                     Gamma_i=1.0, Gamma_o=1.0, L1=2, L2=0, parity=parity)


class ParticleThirdChannelTest(unittest.TestCase):
    """Item 3: particle G3 is 0 below threshold, matches a hand sum, respects the cap."""

    CH3 = {"kind": "particle", "particle": "p", "ch3_q_keV": 3652.0, "lump_gamma": False}
    ARGS = SimpleNamespace(seed=5, unitarity_limit=None, g3_unitarity_limit=None)
    OPTS = RatesMCExportOptions()

    def test_closed_below_threshold_and_exact_draw_on_the_salted_stream(self):
        model = _particle_model()
        res = [_resonance(-4000.0), _resonance(1000.0), _resonance(-3652.0003)]
        out, stats = builder._add_third_channel(res, self.CH3, (model, None, {}), self.ARGS,
                                                None, self.OPTS)
        self.assertIsNone(out[0].Gamma_3)
        self.assertIsNone(out[2].Gamma_3)      # exactly at the threshold as written
        self.assertEqual((stats["n_ch3_closed"], stats["n_ch3_at_threshold"]), (1, 1))
        rng = np.random.default_rng([5, builder._CH3_STREAM_SALT])
        expect = model.exit_width(1.0, 2.0, 1, rng)
        self.assertEqual(out[1].Gamma_3, expect.Gamma_eV)
        self.assertEqual(out[1].L3, expect.L)
        self.assertEqual(out[1].channel3, "p")
        # everything else of the resonance is untouched
        self.assertEqual(replace(out[1], Gamma_3=None, L3=None, channel3=None), res[1])

    def test_mean_matches_the_hand_summed_final_states(self):
        model = _particle_model(g2=100.0, P=1e-2)
        res = [_resonance(1000.0)] * 20000
        out, _ = builder._add_third_channel(res, self.CH3, (model, None, {}), self.ARGS,
                                            None, self.OPTS)
        # 2+ -> 5/2+ (l=0), 1/2+ (l=2), four 3/2+ continuum states (l=0)
        P0, P2 = 1e-2, 1e-2 ** 2
        expect = 2 * 100.0 * (P0 + P2 + 4 * P0)
        self.assertAlmostEqual(np.mean([r.Gamma_3 for r in out]) / expect, 1.0, delta=0.03)

    def test_unitarity_cap_per_final_state(self):
        model = _particle_model(g2=100.0, P=1e-2)
        D_eV, T = 1.0, 0.5
        generated = SimpleNamespace(rho_energy_MeV=np.array([0.0, 5.0]),
                                    channel_rho={(2.0, 1): np.array([1e6 / D_eV] * 2)})
        args = SimpleNamespace(seed=5, unitarity_limit=None, g3_unitarity_limit=T)
        out, _ = builder._add_third_channel([_resonance(1000.0)] * 20000, self.CH3,
                                            (model, None, {}), args, generated, self.OPTS)
        cap = T * D_eV / (2 * np.pi)
        expect = min(2e2 * 1e-2, cap) + min(2e2 * 1e-4, cap) + 4 * min(2e2 * 1e-2, cap)
        self.assertAlmostEqual(np.mean([r.Gamma_3 for r in out]) / expect, 1.0, delta=0.03)

    def test_lumped_gamma_is_added_and_alone_below_the_particle_threshold(self):
        particle = _particle_model()
        gamma = SimpleNamespace(exit_width=lambda E, J, pi, rng: SimpleNamespace(
            Gamma_eV=0.25, L=1, n_open=1))
        ch3 = dict(self.CH3, lump_gamma=True)
        out, _ = builder._add_third_channel([_resonance(1000.0), _resonance(-4000.0)], ch3,
                                            (particle, gamma, {}), self.ARGS, None, self.OPTS)
        rng = np.random.default_rng([5, builder._CH3_STREAM_SALT])
        self.assertAlmostEqual(out[0].Gamma_3, particle.exit_width(1.0, 2.0, 1, rng).Gamma_eV + 0.25)
        self.assertEqual(out[0].channel3, "p")
        self.assertEqual((out[1].Gamma_3, out[1].L3, out[1].channel3), (0.25, 1, "g"))


class GammaThirdChannelTest(unittest.TestCase):
    """Item 4: gamma G3 is the FinalStateModel gamma width for a fixed case."""

    def test_equals_final_state_model_gamma(self):
        J = np.array([0.0, 1.0, 2.0])
        block = SimpleNamespace(U=np.array([0.0, 20.0]), rho_J=np.full((2, 3), 50.0))
        record = SimpleNamespace(positive=block, negative=block)
        levels = [Level(0.0, 0.0, 1, True), Level(1.8, 2.0, 1, True)]
        cont = Continuum(U=np.array([5.0, 6.0]), J=J, N_pos=np.full((2, 3), 3.0),
                         N_neg=np.full((2, 3), 3.0))
        with mock.patch("nucres.final_states.spin_grid", return_value=J):
            model = FinalStateModel("gamma", 12, 26, levels, cont, S_proj=10.615,
                                    compound_record=record, compound_A=26)
            res = [_resonance(800.0, J=1.0, parity=-1), _resonance(900.0, J=2.0, parity=1)]
            out, _ = builder._add_third_channel(
                res, {"kind": "gamma", "particle": None}, (None, model, {}),
                SimpleNamespace(seed=9, unitarity_limit=None, g3_unitarity_limit=None),
                None, RatesMCExportOptions())
            rng = np.random.default_rng([9, builder._CH3_STREAM_SALT])
            first = model.exit_width(0.8, 1.0, -1, rng)
            second = model.exit_width(0.9, 2.0, 1, rng)
        self.assertGreater(first.Gamma_eV, 0.0)
        self.assertEqual((out[0].Gamma_3, out[0].L3), (first.Gamma_eV, first.L))
        self.assertEqual((out[1].Gamma_3, out[1].L3), (second.Gamma_eV, second.L))
        self.assertEqual(out[0].channel3, "g")


class ExportTest(unittest.TestCase):
    """Item 5: G3, DG3 and L3 are written; Int responds to G3; DEcm is capped at the G3 threshold."""

    def _res(self, G3, E_keV=1000.0, L3=None):
        return Resonance(E_r=E_keV * 1e3, J=2.0, s1=0.0, s2=0.0, m1=4.0, m2=22.0,
                         Gamma_i=1.0, Gamma_o=1.0, L1=2, L2=0, Gamma_3=G3, L3=L3)

    def test_columns_and_strength(self):
        opts = RatesMCExportOptions(default_frac_unc=1e-3)
        row = resonance_to_row(self._res(4.0, L3=3), opts)
        self.assertEqual((row.G3, row.DG3, row.L3), (4.0, 4e-3, 3))
        none = resonance_to_row(self._res(None), opts)
        self.assertEqual((none.G3, none.DG3, none.L3), (0.0, 0.0, opts.l3))
        lines, _ = render_rows([self._res(4.0, L3=3)], opts)
        self.assertEqual(lines[0].split()[11:14], ["4.000e+00", "4.000e-03", "3"])
        from nucres.ratesmc_export import omega_gamma
        self.assertAlmostEqual(omega_gamma(self._res(2.0)), 5 * 1.0 * 1.0 / 4.0)

    def test_int_flag_responds_to_g3(self):
        opts = RatesMCExportOptions(int_width_cutoff=0.01, int_lowest_n=0,
                                    int_theta2_min=float("inf"))
        self.assertEqual(resonance_to_row(self._res(None), opts).Int, 0)
        self.assertEqual(resonance_to_row(self._res(2e4), opts).Int, 1)   # (2 + 2e4) eV / 1 MeV

    def test_decm_capped_at_the_third_channel_threshold(self):
        opts = RatesMCExportOptions(default_frac_unc=1e-3, ch3_q_keV=-999.5)
        row = resonance_to_row(self._res(1.0), opts)
        self.assertAlmostEqual(row.DEcm, 0.5 / 10.0)
        self.assertAlmostEqual(resonance_to_row(self._res(None), opts).DEcm, 1.0)  # no G3: no cap
        far = RatesMCExportOptions(default_frac_unc=1e-3, ch3_q_keV=5000.0)
        self.assertAlmostEqual(resonance_to_row(self._res(1.0), far).DEcm, 1.0)


def _rx(**ch3):
    """23Na + alpha -> 27Al*, proton exit; third channel optional."""
    return ReactionParams(Z_proj=2, Z_targ=11, Z_exit=1, M_proj=4.003, M_targ=22.990,
                          M_exit=1.008, J_proj=0.0, J_targ=1.5, S_proj_mev=10.091926,
                          S_exit_mev=8.271291, R0_fm=1.25, gamma_channel=3, **ch3)


class ResonanceSumThirdChannelTest(unittest.TestCase):
    """Item 6: three-channel Breit-Wigner against a direct evaluation; sum over channels."""

    def setUp(self):
        self.row = ResonanceRow(E_r=3.3, J=2.5, G0=50.0, L0=1, G1=2.0e3, L1=0,
                                G2=8.0e3, L2=1, Exf=0.0)
        self.rx = _rx(ch3_Z=0, ch3_M=1.008665, ch3_S_mev=13.058043)
        self.rs = ResonanceSum(self.rx, [self.row], 2.0, 4.0, npts=40)

    def _width(self, l, Z1, Z2, M1, M2, offset, G, E):
        lo, hi = 0.9 * (np.min(E) + offset), 1.1 * (np.max(E) + offset)
        logP = make_log_penetrability_interp(l, Z1, Z2, M1, M2, r0=1.25,
                                             Emin_mev=lo, Emax_mev=hi, npts=400)
        return G * np.exp(logP(E + offset) - logP(self.row.E_r + offset))

    def test_matches_direct_breit_wigner_with_the_third_channel_particle(self):
        rx, row = self.rx, self.row
        E = np.array([3.0, 3.25, 3.3, 3.36, 3.6])
        G0 = self._width(1, 2, 11, rx.M_proj, rx.M_targ, 0.0, row.G0, E)
        G1 = self._width(0, 1, 12, rx.M_exit, rx.M_proj + rx.M_targ - rx.M_exit,
                         rx.S_proj_mev - rx.S_exit_mev, row.G1, E)
        G2 = self._width(1, 0, 13, rx.ch3_M, rx.M_proj + rx.M_targ - rx.ch3_M,
                         rx.S_proj_mev - rx.ch3_S_mev, row.G2, E)
        mu = rx.mu_u
        pil2 = np.pi * 197.3269804 ** 2 / (2 * mu * 931.49410242) / 100.0 / E
        omega = (2 * row.J + 1) / ((2 * rx.J_proj + 1) * (2 * rx.J_targ + 1))
        den = (E - row.E_r) ** 2 + ((G0 + G1 + G2) * 1e-6) ** 2 / 4
        expect1 = pil2 * omega * G0 * G1 * 1e-12 / den
        expect2 = pil2 * omega * G0 * G2 * 1e-12 / den
        np.testing.assert_allclose(self.rs.sigma(E), expect1, rtol=2e-3)
        np.testing.assert_allclose(self.rs.sigma_channel(2, E), expect2, rtol=2e-3)
        # the summed channels are formation minus compound-elastic
        formation = pil2 * omega * G0 * (G0 + G1 + G2) * 1e-12 / den
        elastic = pil2 * omega * G0 * G0 * 1e-12 / den
        np.testing.assert_allclose(self.rs.sigma_channel(1, E) + self.rs.sigma_channel(2, E),
                                   formation - elastic, rtol=2e-3)

    def test_third_channel_closes_below_its_threshold(self):
        threshold = self.rx.ch3_S_mev - self.rx.S_proj_mev        # 2.966 MeV
        self.assertEqual(float(self.rs.sigma_channel(2, np.array([threshold - 0.01]))[0]), 0.0)
        self.assertGreater(float(self.rs.sigma_channel(2, np.array([threshold + 0.05]))[0]), 0.0)

    def test_resonance_below_the_threshold_has_a_gamma_third_channel(self):
        below = replace(self.row, E_r=2.9, G2=2.0, L2=1)
        rs = ResonanceSum(self.rx, [below], 2.0, 4.0, npts=40)
        E = np.array([2.85, 3.05])                               # one point above the n threshold
        ratio = rs.sigma_channel(2, E) / rs.sigma_channel(1, E)
        G2 = 2.0 * ((self.rx.S_proj_mev + E) / (self.rx.S_proj_mev + 2.9)) ** 3
        offset = 10.091926 - 8.271291
        logP = make_log_penetrability_interp(0, 1, 12, 1.008, 4.003 + 22.990 - 1.008, r0=1.25,
                                             Emin_mev=0.9 * (2.85 + offset),
                                             Emax_mev=1.1 * (3.05 + offset), npts=400)
        G1 = self.row.G1 * np.exp(logP(E + offset) - logP(2.9 + offset))
        np.testing.assert_allclose(ratio, G2 / G1, rtol=2e-3)

    def test_gamma_third_channel_is_unchanged_without_the_particle(self):
        plain = ResonanceSum(_rx(), [self.row], 2.0, 4.0, npts=40)
        E = np.array([3.2, 3.4])
        G2 = self.row.G2 * ((self.rx.S_proj_mev + E) / (self.rx.S_proj_mev + self.row.E_r)) ** 3
        ratio = plain.sigma_channel(2, E) / plain.sigma_channel(1, E)
        G1 = self._width(0, 1, 12, 1.008, 4.003 + 22.990 - 1.008, 10.091926 - 8.271291,
                         self.row.G1, E)
        np.testing.assert_allclose(ratio, G2 / G1, rtol=2e-3)

    def test_bin_integrals_of_both_channels(self):
        edges = np.array([3.0, 3.3, 3.6])
        both = self.rs.bin_integrals(edges) + self.rs.bin_integrals(edges, channel=2)
        self.assertTrue(np.all(both > self.rs.bin_integrals(edges)))

    def test_sidecar_sets_the_particle_only_for_the_patched_mode(self):
        with tempfile.TemporaryDirectory() as d:
            infile = Path(d) / "23Na(a,p)26Mg.in"
            infile.write_text("")
            self.assertIsNone(apply_channel3_sidecar(_rx(), infile).ch3_Z)
            sidecar = Path(d) / "23Na(a,p)26Mg.ch3.json"
            sidecar.write_text(json.dumps({"mode": "native_gamma", "ratesmc_env": None}))
            self.assertIsNone(apply_channel3_sidecar(_rx(), infile).ch3_Z)
            sidecar.write_text(json.dumps({"mode": "ratesmc_ch3_particle",
                                           "ratesmc_env": "0 1.008665 13058.043"}))
            rx = apply_channel3_sidecar(_rx(), infile)
        self.assertEqual((rx.ch3_Z, rx.ch3_M), (0, 1.008665))
        self.assertAlmostEqual(rx.ch3_S_mev, 13.058043)


class RebuildTest(unittest.TestCase):
    def test_stale_sidecar_is_removed_and_upper_limits_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.in"
            _build("ap_summed", out, "--third-channel", "auto")
            self.assertTrue(out.with_name("x.ch3.json").exists())
            _build("ap_summed", out)
            self.assertFalse(out.with_name("x.ch3.json").exists())
            with self.assertRaisesRegex(ValueError, "keep-upper-limits"):
                _build("ap_na23_summed", Path(d) / "y.in", "--third-channel", "n",
                       "--g3-theta2-mean", "0.0045", "--keep-upper-limits")


# G3-on golden .in files written by commit c256f95 (before gamma_width_scale):
# name -> (golden case, extra arguments).
G3_GOLDEN = {
    "ap_summed_g3_gamma": ("ap_summed", ["--third-channel", "auto"]),
    "ap_na23_summed_g3_n": ("ap_na23_summed", ["--third-channel", "n", "--g3-theta2-mean", "0.0045"]),
}


def _build_with_output(name, output, *extra):
    """_build, returning the printed lines too."""
    with mock.patch.object(builder, "make_penetrability_interp", fake_pen.make_penetrability_interp), \
         mock.patch.object(builder, "penetrability_P_l_mev", fake_pen.penetrability_P_l_mev), \
         mock.patch("sys.argv", ["build_ratesmc_input.py", *_argv(name, *extra),
                                 "--output", str(output)]), \
         mock.patch("builtins.print") as printed:
        builder.build_ratesmc_input(builder.parse_args())
    return [" ".join(str(a) for a in c.args) for c in printed.call_args_list]


def _assert_scaled(on, off, s):
    """on == s * off to the printed precision (widths are written as %.3e)."""
    on, off = np.asarray(on, dtype=float), np.asarray(off, dtype=float)

    def half_ulp(x):
        return 0.5 * 10.0 ** (np.floor(np.log10(np.abs(x))) - 3)

    np.testing.assert_array_less(np.abs(on - s * off), half_ulp(on) + s * half_ulp(off) + 1e-300)


class GammaWidthScaleTest(unittest.TestCase):
    """--gamma-width-scale: default byte identity, exact scaling of the gamma widths only."""

    SAME = ["Ecm", "Jr", "G1", "DG1", "L1", "L2", "Exf"]

    def test_default_reproduces_c256f95_with_a_third_channel(self):
        with tempfile.TemporaryDirectory() as d:
            for name, (case, extra) in G3_GOLDEN.items():
                golden = (FIXTURES / "golden_c256f95" / f"{name}.in").read_bytes()
                with self.subTest(case=name):
                    out = _build(case, Path(d) / f"{name}.in", *extra)
                    self.assertEqual(out.read_bytes(), golden)
                    meta = json.loads(out.with_name(f"{name}_meta.json").read_text())
                    self.assertNotIn("gamma_width_scale", meta["common"])
                    out = _build(case, Path(d) / f"{name}_1.in", *extra, "--gamma-width-scale", "1.0")
                    self.assertEqual(out.read_bytes(), golden)

    def test_default_reproduces_b838ed8_for_the_summed_gamma_exit(self):
        golden = (FIXTURES / "golden_b838ed8" / "ag_summed.in").read_bytes()
        with tempfile.TemporaryDirectory() as d:
            out = _build("ag_summed", Path(d) / "ag.in", "--gamma-width-scale", "1")
            self.assertEqual(out.read_bytes(), golden)

    def _pair(self, case, extra, s):
        with tempfile.TemporaryDirectory() as d:
            off = extract_data(_build(case, Path(d) / "off.in", *extra))
            out = _build(case, Path(d) / "on.in", *extra, "--gamma-width-scale", repr(s))
            on = extract_data(out)
            meta = json.loads(out.with_name("on_meta.json").read_text())
        self.assertEqual(meta["common"]["gamma_width_scale"], s)
        self.assertEqual(len(off), len(on))
        for column in self.SAME:
            np.testing.assert_array_equal(off[column].to_numpy(), on[column].to_numpy(), column)
        return off, on

    def test_summed_gamma_exit_g2_scales(self):
        for s in (0.5, 1.0 / 2.41):
            with self.subTest(scale=s):
                off, on = self._pair("ag_summed", [], s)
                self.assertTrue((off["G2"] > 0).all())
                _assert_scaled(on["G2"], off["G2"], s)

    def test_gamma_third_channel_scales_and_particle_exit_does_not(self):
        for s in (0.5, 1.0 / 2.41):
            with self.subTest(scale=s):
                off, on = self._pair(*G3_GOLDEN["ap_summed_g3_gamma"], s)
                np.testing.assert_array_equal(off["G2"].to_numpy(), on["G2"].to_numpy())
                np.testing.assert_array_equal(off["L3"].to_numpy(), on["L3"].to_numpy())
                self.assertTrue((off["G3"] > 0).all())
                _assert_scaled(on["G3"], off["G3"], s)

    def test_lumped_gamma_scales_below_the_particle_threshold(self):
        case, extra = G3_GOLDEN["ap_na23_summed_g3_n"]
        rx = load_reaction_params(REPO / "tests/fixtures/truth_v2/templates/23Na(a,p)26Mg.txt")
        q = rx.S_proj_mev * 1e3 - 13058.043   # S_n(27Al), AME2020
        for s in (0.5, 1.0 / 2.41):
            with self.subTest(scale=s):
                off, on = self._pair(case, extra, s)
                np.testing.assert_array_equal(off["G2"].to_numpy(), on["G2"].to_numpy())
                np.testing.assert_array_equal(off["L3"].to_numpy(), on["L3"].to_numpy())
                below = (off["Ecm"] + q < 0.0).to_numpy()
                self.assertTrue(below.any() and (~below).any())
                g_off, g_on = off["G3"].to_numpy(), on["G3"].to_numpy()
                self.assertTrue((g_off[below] > 0).all())
                _assert_scaled(g_on[below], g_off[below], s)
                # above it G3 = particle + scaled gamma
                self.assertTrue((g_on[~below] <= g_off[~below]).all())

    def test_run_without_a_summed_gamma_width_warns_and_is_unchanged(self):
        golden = (FIXTURES / "golden_b838ed8" / "ap_summed.in").read_bytes()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "ap.in"
            printed = _build_with_output("ap_summed", out, "--gamma-width-scale", "0.5")
            self.assertEqual(out.read_bytes(), golden)
        self.assertTrue(any("--gamma-width-scale 0.5 has no effect" in line for line in printed))

    def test_invalid_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("0", "-0.5", "nan", "inf"):
                with self.subTest(scale=bad), self.assertRaisesRegex(ValueError, "--gamma-width-scale"):
                    _build("ag_summed", Path(d) / "bad.in", "--gamma-width-scale", bad)

    def test_tesseract_passes_the_key_only_when_set(self):
        def command(resonance):
            calls = []

            class Done:
                returncode = 0

            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(tesseract.subprocess, "run",
                                      lambda cmd: calls.append(cmd) or Done()), \
                    mock.patch.object(tesseract, "_merge_stage_run_meta", lambda *a, **k: None):
                tesseract.step1_build_ratesmc(
                    {"reaction": "22Ne(a,g)26Mg"},
                    {"input_dir": str(REPO / "input"), "output_dir": d, "seed": "5", **resonance})
            return calls[0]

        self.assertNotIn("--gamma-width-scale", command({}))
        cmd = command({"gamma_width_scale": "0.414938"})
        self.assertEqual(cmd[cmd.index("--gamma-width-scale") + 1], "0.414938")
        raw = {"resonance": {"gamma_width_scale": "0.414938"}}
        with mock.patch.object(tesseract, "provenance_record", return_value={"commit": "x"}):
            record, _ = tesseract._code_provenance(raw, "config.in", "python")
        self.assertEqual(record["gamma_width_scale"], 0.414938)
        with mock.patch.object(tesseract, "provenance_record", return_value={"commit": "x"}):
            record, _ = tesseract._code_provenance({}, "config.in", "python")
        self.assertNotIn("gamma_width_scale", record)


class TesseractPlumbingTest(unittest.TestCase):
    def test_gamma_exit_needs_an_explicit_theta2(self):
        self.assertEqual(tesseract._third_channel_args({"third_channel": "auto"}, "0.0045",
                                                       "22Ne(a,g)26Mg"), ["--third-channel", "auto"])
        self.assertEqual(tesseract._third_channel_args(
            {"third_channel": "auto", "g3_theta2_mean": "0.01"}, "0.0045", "22Ne(a,g)26Mg"),
            ["--third-channel", "auto", "--g3-theta2-mean", "0.01"])
        self.assertEqual(tesseract._third_channel_args({"third_channel": "auto"}, "0.0045",
                                                       "22Ne(a,n)25Mg")[-1], "0.0045")

    def test_third_channel_arguments(self):
        self.assertEqual(tesseract._third_channel_args({}, "0.0045"), [])
        self.assertEqual(tesseract._third_channel_args({"third_channel": "none"}, "0.0045"), [])
        self.assertEqual(tesseract._third_channel_args({"third_channel": "auto"}, "0.0045"),
                         ["--third-channel", "auto", "--g3-theta2-mean", "0.0045"])
        args = tesseract._third_channel_args(
            {"third_channel": "n", "g3_theta2_mean": "0.01", "g3_unitarity_limit": "0.5",
             "g3_lump_gamma": "false"}, "0.0045")
        self.assertEqual(args, ["--third-channel", "n", "--g3-theta2-mean", "0.01",
                                "--g3-unitarity-limit", "0.5", "--no-g3-lump-gamma"])

    def test_environment_sets_or_removes_the_particle(self):
        with mock.patch.dict(os.environ, {"RATESMC_CH3_PARTICLE": "1 1.0 1.0"}):
            self.assertNotIn("RATESMC_CH3_PARTICLE", tesseract._ratesmc_environment(3))
            env = tesseract._ratesmc_environment(3, "0 1.008665 13058.043")
        self.assertEqual(env["RATESMC_CH3_PARTICLE"], "0 1.008665 13058.043")
        self.assertEqual(env["RATESMC_SEED"], "3")

    def test_provenance_records_the_truth_model_label(self):
        raw = {"resonance": {"truth_model_version": "2", "third_channel": "auto"}}
        with mock.patch.object(tesseract, "provenance_record", return_value={"commit": "x"}):
            record, _ = tesseract._code_provenance(raw, "config.in", "python")
        self.assertEqual((record["truth_model_version"], record["third_channel"]), ("2", "auto"))
        with mock.patch.object(tesseract, "provenance_record", return_value={"commit": "x"}):
            record, _ = tesseract._code_provenance({}, "config.in", "python")
        self.assertEqual((record["truth_model_version"], record["third_channel"]), (None, "none"))


if __name__ == "__main__":
    unittest.main()
