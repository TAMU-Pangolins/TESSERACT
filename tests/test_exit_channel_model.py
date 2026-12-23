"""exit_channel_model (theta2 / hf / hfsf) of the summed particle widths: channel
enumeration, mean widths against hand calculations, the per-channel cap, the
Porter-Thomas draw counts, partial_mean_widths, and the builder / tesseract.py
plumbing (default byte identity, G3, metadata)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import build_ratesmc_input as builder
import tesseract
from extract_resonance_data import extract_data
from nucres.final_states import (
    EXIT_L_WINDOW, NUCLEON_STRENGTH_FUNCTIONS, Continuum, FinalStateModel, Level, exit_channels,
)
from tests.test_third_channel import FIXTURES, G3_GOLDEN, _build, _build_with_output

REPO = Path(__file__).resolve().parent.parent
P = {l: (lambda E, l=l: np.full_like(np.asarray(E, dtype=float), 10.0 ** -(l + 2))) for l in range(12)}


def pen(l):
    return P[l]


class MeanRng:
    """chisquare(n) -> n: exit_width then returns its expectation."""

    def __init__(self):
        self.calls = []

    def chisquare(self, n):
        self.calls.append(np.size(n))
        return np.asarray(n, dtype=float) if np.ndim(n) else float(n)


def _model(ecm="theta2", **kw):
    # 25Al-like residual: 5/2+ ground state, a 1/2+ level, and one continuum bin of 4 3/2+ states
    levels = [Level(0.0, 2.5, 1, True), Level(0.4517, 0.5, 1, True)]
    J = np.array([0.5, 1.5, 2.5])
    cont = Continuum(U=np.array([1.0]), J=J, N_pos=np.array([[0.0, 4.0, 0.0]]), N_neg=np.zeros((1, 3)))
    return FinalStateModel("particle", 13, 25, levels, cont, S_proj=9.166, S_exit=5.514,
                           ejectile_spin=0.5, ejectile_parity=1, pen=pen, gamma2_mean_eV=100.0,
                           exit_channel_model=ecm, **kw)


class ChannelEnumerationTest(unittest.TestCase):
    def test_hand_lists(self):
        # 5/2+ -> 0+ + p: s = 1/2, l = 2
        self.assertEqual(exit_channels(2.5, 1, 0.5, 1, 0, 1), ((2, 0.5),))
        # 7/2- -> 2+ + p: s = 3/2 (l = 3, 5), s = 5/2 (l = 1, 3, 5)
        self.assertEqual(exit_channels(3.5, -1, 0.5, 1, 2, 1),
                         ((1, 2.5), (3, 1.5), (3, 2.5), (5, 1.5), (5, 2.5)))
        # inconsistent spins (2+ -> 0+ + p, J - s half-integer): no channel
        self.assertEqual(exit_channels(2, 1, 0.5, 1, 0, 1), ())
        self.assertEqual(exit_channels(3, -1, 0.5, 1, 2, 1), ())
        # 1/2+ -> 5+ + n: s = 9/2 (l = 4), s = 11/2 (l = 6)
        self.assertEqual(exit_channels(0.5, 1, 0.5, 1, 5, 1), ((4, 4.5), (6, 5.5)))
        # 2+ -> 5/2+ + p: s = 2 (l = 0, 2, 4), s = 3 (l = 2, 4)
        self.assertEqual(exit_channels(2, 1, 0.5, 1, 2.5, 1),
                         ((0, 2.0), (2, 2.0), (2, 3.0), (4, 2.0), (4, 3.0)))
        # 0+ -> 0+ + p: none (parity)
        self.assertEqual(exit_channels(0, 1, 0.5, 1, 0, 1), ())

    def test_l_window_and_l_max(self):
        # 11/2- -> 5+ + n: l = 1 ... 11 (odd); l_max 8 and l <= l_min + 4 = 5 keep l = 1, 3, 5
        ch = exit_channels(5.5, -1, 0.5, 1, 5, 1)
        self.assertEqual(ch, ((1, 4.5), (1, 5.5), (3, 4.5), (3, 5.5), (5, 4.5), (5, 5.5)))
        self.assertEqual(EXIT_L_WINDOW, 4)
        self.assertEqual(max(l for l, _ in exit_channels(5.5, -1, 0.5, 1, 5, 1, l_window=None)), 7)
        self.assertEqual(exit_channels(3.5, -1, 0.5, 1, 2, 1, l_window=1), ((1, 2.5),))

    def test_lowest_l_is_the_theta2_l(self):
        for J in np.arange(0, 7, 0.5):
            for J_f in np.arange(0, 7, 0.5):
                if (J + J_f) % 1 != 0.5:
                    continue
                for pi in (1, -1):
                    for pi_f in (1, -1):
                        ch = exit_channels(J, pi, 0.5, 1, J_f, pi_f)
                        l0 = FinalStateModel._l_particle(float(J), pi, 0.5, 1, float(J_f), pi_f, 8)
                        self.assertEqual(ch[0][0] if ch else None, l0, (J, pi, J_f, pi_f))


class MeanWidthTest(unittest.TestCase):
    """Hand calculations with P_l = 10^-(l+2), gamma2 = 100 eV, a 2+ resonance."""

    g2 = 100.0
    # 2+ -> 5/2+ + p: s = 2 (l = 0, 2, 4), s = 3 (l = 2, 4)
    # 2+ -> 1/2+ + p: s = 0 (l = 2), s = 1 (l = 2)
    # 2+ -> 3/2+ + p (bin of 4 states): s = 1 (l = 2), s = 2 (l = 0, 2, 4)

    def _hand(self, red, cap=np.inf):
        c = lambda l: min(2.0 * red * 10.0 ** -(l + 2), cap)   # noqa: E731
        return np.array([c(0) + 2 * c(2) + 2 * c(4), 2 * c(2), 4 * (c(0) + 2 * c(2) + c(4))])

    def test_theta2_partial_means(self):
        E_x, w = _model().partial_mean_widths(1.0, 2.0, 1)
        np.testing.assert_allclose(E_x, [0.0, 0.4517, 1.0])
        np.testing.assert_allclose(w, [2 * self.g2 * 1e-2, 2 * self.g2 * 1e-4, 4 * 2 * self.g2 * 1e-2],
                                   rtol=1e-14)
        # per-state cap
        cap = 0.5 / (2 * np.pi) * 3.0
        _, w = _model().partial_mean_widths(1.0, 2.0, 1, D_eV=3.0, unitarity_limit=0.5)
        np.testing.assert_allclose(w, [min(2.0, cap), min(0.02, cap), 4 * min(2.0, cap)], rtol=1e-14)

    def test_hf_hand_calculation(self):
        _, w = _model("hf").partial_mean_widths(1.0, 2.0, 1)
        np.testing.assert_allclose(w, self._hand(self.g2), rtol=1e-14)
        # cap not binding (D huge): same
        _, w2 = _model("hf").partial_mean_widths(1.0, 2.0, 1, D_eV=1e12, unitarity_limit=1.0)
        np.testing.assert_allclose(w2, w, rtol=1e-14)
        # cap binding for l = 0 only: per channel, not per state
        D = np.pi                       # cap = D / (2 pi) = 0.5 eV < 2 eV (l = 0), > 0.02 eV (l = 2)
        _, w3 = _model("hf").partial_mean_widths(1.0, 2.0, 1, D_eV=D, unitarity_limit=1.0)
        np.testing.assert_allclose(w3, self._hand(self.g2, cap=0.5), rtol=1e-14)
        # all channels capped: the state's width is n_channels * cap (theta2 would stop at one cap)
        D = 1e-6
        cap = D / (2 * np.pi)
        _, w4 = _model("hf").partial_mean_widths(1.0, 2.0, 1, D_eV=D, unitarity_limit=1.0)
        np.testing.assert_allclose(w4, [5 * cap, 2 * cap, 4 * 4 * cap], rtol=1e-12)
        _, w5 = _model().partial_mean_widths(1.0, 2.0, 1, D_eV=D, unitarity_limit=1.0)
        np.testing.assert_allclose(w5, [cap, cap, 4 * cap], rtol=1e-12)

    def test_hfsf_hand_calculation(self):
        S, W = 0.05, 2.0e6
        m = _model("hfsf", strength_function=S, wigner_eV=W)
        for D in (10.0, 1234.5):
            red = S * W * D * 1e-6
            _, w = m.partial_mean_widths(1.0, 2.0, 1, D_eV=D)
            np.testing.assert_allclose(w, self._hand(red), rtol=1e-14)
            # T_c = 2 pi <Gamma_c> / D = 4 pi P_l gamma_W^2 S (gamma_W^2 in MeV)
            self.assertAlmostEqual(2 * np.pi * 2 * red * 1e-2 / D, 4 * np.pi * 1e-2 * W * 1e-6 * S, places=14)
        # cap binding (S large) and not binding
        S2 = 100.0
        m2 = _model("hfsf", strength_function=S2, wigner_eV=W)
        D = 10.0
        red = S2 * W * D * 1e-6                     # 2000 eV: l = 0 channel 40 eV > D / 2 pi
        _, w = m2.partial_mean_widths(1.0, 2.0, 1, D_eV=D, unitarity_limit=1.0)
        np.testing.assert_allclose(w, self._hand(red, cap=D / (2 * np.pi)), rtol=1e-14)
        _, w = m2.partial_mean_widths(1.0, 2.0, 1, D_eV=D, unitarity_limit=1e6)
        np.testing.assert_allclose(w, self._hand(red), rtol=1e-14)

    def test_hfsf_scales_linearly_with_S_and_D(self):
        W = 1.5e6
        _, base = _model("hfsf", strength_function=0.03, wigner_eV=W).partial_mean_widths(1.0, 2.0, 1, D_eV=50.0)
        _, twoS = _model("hfsf", strength_function=0.06, wigner_eV=W).partial_mean_widths(1.0, 2.0, 1, D_eV=50.0)
        _, threeD = _model("hfsf", strength_function=0.03, wigner_eV=W).partial_mean_widths(1.0, 2.0, 1, D_eV=150.0)
        np.testing.assert_allclose(twoS, 2 * base, rtol=1e-13)
        np.testing.assert_allclose(threeD, 3 * base, rtol=1e-13)
        # draws scale too, for the same stream
        a = _model("hfsf", strength_function=0.03, wigner_eV=W).exit_width(1.0, 2.0, 1, np.random.default_rng(3), D_eV=50.0)
        b = _model("hfsf", strength_function=0.06, wigner_eV=W).exit_width(1.0, 2.0, 1, np.random.default_rng(3), D_eV=50.0)
        self.assertAlmostEqual(b.Gamma_eV / a.Gamma_eV, 2.0, places=12)
        self.assertEqual((a.L, a.Exf_MeV, a.n_open), (b.L, b.Exf_MeV, b.n_open))

    def test_hfsf_needs_D(self):
        m = _model("hfsf", strength_function=0.03, wigner_eV=1e6)
        for D in (None, float("inf"), 0.0, float("nan")):
            with self.subTest(D=D), self.assertRaisesRegex(ValueError, "spacing"):
                m.exit_width(1.0, 2.0, 1, np.random.default_rng(0), D_eV=D)
        self.assertTrue(m.needs_spacing)
        self.assertFalse(_model("hf").needs_spacing)
        self.assertFalse(_model().needs_spacing)


class ExpectationTest(unittest.TestCase):
    """sum(partial_mean_widths) == exit_width with chi^2_n -> n, for every model and cap."""

    def _check(self, m, **cap):
        for E_r, J, pi in ((1.0, 2.0, 1), (0.3, 3.0, -1), (2.0, 0.0, 1), (1.5, 4.0, 1)):
            rng = MeanRng()
            ew = m.exit_width(E_r, J, pi, rng, **cap)
            _, w = m.partial_mean_widths(E_r, J, pi, **cap)
            self.assertAlmostEqual(ew.Gamma_eV, float(w.sum()), delta=1e-12 * max(1.0, ew.Gamma_eV))

    def test_all_models(self):
        for cap in ({}, {"D_eV": 3.0, "unitarity_limit": 1.0}, {"D_eV": 3.0}):
            with self.subTest(cap=cap):
                self._check(_model(), **cap)
                self._check(_model("hf"), **cap)
                if cap.get("D_eV"):
                    self._check(_model("hfsf", strength_function=0.05, wigner_eV=2e6), **cap)

    def test_gamma_model(self):
        block = SimpleNamespace(U=np.array([0.0, 20.0]), rho_J=np.full((2, 3), 50.0))
        record = SimpleNamespace(positive=block, negative=block)
        J = np.array([0.0, 1.0, 2.0])
        cont = Continuum(U=np.array([5.0, 6.0]), J=J, N_pos=np.full((2, 3), 3.0), N_neg=np.full((2, 3), 3.0))
        with mock.patch("nucres.final_states.spin_grid", return_value=J):
            m = FinalStateModel("gamma", 12, 26, [Level(0.0, 0.0, 1, True), Level(1.8, 2.0, 1, True)],
                                cont, S_proj=10.615, compound_record=record, compound_A=26)
            for E_r, Jr, pi in ((0.8, 1.0, -1), (0.9, 2.0, 1)):
                ew = m.exit_width(E_r, Jr, pi, MeanRng())
                _, w = m.partial_mean_widths(E_r, Jr, pi)
                self.assertAlmostEqual(ew.Gamma_eV, float(w.sum()), delta=1e-12 * ew.Gamma_eV)

    def test_draw_counts(self):
        # theta2: one draw per level, one array draw per J^pi block; hf / hfsf: one per channel
        rng = MeanRng()
        _model().exit_width(1.0, 2.0, 1, rng)
        self.assertEqual(rng.calls, [1, 1, 1])
        rng = MeanRng()
        _model("hf").exit_width(1.0, 2.0, 1, rng)
        self.assertEqual(rng.calls, [1] * 5 + [1] * 2 + [1] * 4)   # 5 + 2 level channels, 4 bin channels

    def test_largest_contribution(self):
        ew = _model("hf").exit_width(1.0, 2.0, 1, MeanRng())
        # largest single channel: the l = 0 channel of the 3/2+ bin (4 states x 2 eV)
        self.assertEqual((ew.L, ew.Exf_MeV, ew.n_open), (0, 1.0, 3))

    def test_theta2_unchanged_draws(self):
        """The refactored theta2 path draws exactly as before (golden values of this stream)."""
        m = _model()
        a = [m.exit_width(1.0, 2.0, 1, np.random.default_rng(7), D_eV=3.0, unitarity_limit=0.5).Gamma_eV]
        rng = np.random.default_rng(7)
        cap = 0.5 * 3.0 / (2 * np.pi)
        m0, m1 = min(2.0 * 100.0 * 10.0 ** -2, cap), min(2.0 * 100.0 * 10.0 ** -4, cap)
        expect = (m0 * rng.chisquare(1) + m1 * rng.chisquare(1)
                  + float((m0 * rng.chisquare(np.array([4.0]))).sum()))
        self.assertEqual(a, [expect])


class ValidationTest(unittest.TestCase):
    def test_invalid_model_values(self):
        with self.assertRaisesRegex(ValueError, "exit_channel_model"):
            _model("bogus")
        for kw in ({}, {"strength_function": 0.03}, {"wigner_eV": 1e6},
                   {"strength_function": -1.0, "wigner_eV": 1e6},
                   {"strength_function": float("nan"), "wigner_eV": 1e6}):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "hfsf"):
                _model("hfsf", **kw)
        cont = Continuum(np.zeros(0), np.array([0.0]), np.zeros((0, 1)), np.zeros((0, 1)))
        with self.assertRaisesRegex(ValueError, "particle widths only"):
            FinalStateModel("gamma", 12, 26, [], cont, S_proj=10.0, exit_channel_model="hf")

    def test_builder_settings(self):
        ns = lambda **kw: SimpleNamespace(**{"level_density_source": "talys_ld1", **kw})  # noqa: E731
        s = builder._exit_channel_model_settings(ns())
        self.assertEqual(s["model"], "theta2")
        s = builder._exit_channel_model_settings(ns(exit_channel_model="hfsf"))
        self.assertEqual((s["S_p"], s["S_n"]), (0.0659, 0.0304))
        s = builder._exit_channel_model_settings(ns(exit_channel_model="hfsf", exit_S_p=0.1))
        self.assertEqual((s["S_p"], s["S_n"]), (0.1, 0.0304))
        for src in ("talys_ld2", "hfb"):
            s = builder._exit_channel_model_settings(ns(exit_channel_model="hfsf", level_density_source=src,
                                                        hfb_corrections=True))
            self.assertEqual((s["S_p"], s["S_n"]), (NUCLEON_STRENGTH_FUNCTIONS[src]["S_p"],
                                                    NUCLEON_STRENGTH_FUNCTIONS[src]["S_n"]))
        # HFB without the default treatment: no default S
        s = builder._exit_channel_model_settings(ns(exit_channel_model="hfsf", level_density_source="hfb",
                                                    hfb_corrections=False))
        self.assertEqual((s["S_p"], s["S_n"]), (None, None))
        s2 = builder._exit_channel_model_settings(ns(exit_channel_model="hfsf", level_density_source="hfb"))
        self.assertEqual(s2["S_p"], None)   # loaders default to uncorrected HFB
        s2 = builder._exit_channel_model_settings(ns(exit_channel_model="hfsf", level_density_source="hfb",
                                                     hfb_corrections=False, hfb_correction=[0.1, 0.2]))
        self.assertEqual(s2["S_p"], NUCLEON_STRENGTH_FUNCTIONS["hfb"]["S_p"])
        s2 = builder._exit_channel_model_settings(ns(exit_channel_model="hfsf", level_density_source="hfb",
                                                     hfb_corrections=True, level_density_jpi="equilibrated"))
        self.assertEqual(s2["S_n"], None)
        with self.assertRaisesRegex(ValueError, "no default S_p"):
            builder._exit_strength_function(s, 1, 1.007825, "x")
        self.assertEqual(builder._exit_strength_function(
            builder._exit_channel_model_settings(ns(exit_channel_model="hfsf")), 0, 1.008665, "x"), 0.0304)
        with self.assertRaisesRegex(ValueError, "not supported"):
            builder._exit_strength_function(s, 2, 4.002603, "x")
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(S=bad), self.assertRaisesRegex(ValueError, "--exit-S-p"):
                builder._exit_channel_model_settings(ns(exit_channel_model="hfsf", exit_S_p=bad))
        with self.assertRaisesRegex(ValueError, "hfsf only"):
            builder._exit_channel_model_settings(ns(exit_channel_model="hf", exit_S_n=0.03))
        with self.assertRaisesRegex(ValueError, "--exit-channel-model"):
            builder._exit_channel_model_settings(ns(exit_channel_model="bogus"))

    def test_strict_spacing(self):
        gen = SimpleNamespace(rho_energy_MeV=np.array([0.0, 1.0, 2.0]),
                              channel_rho={(2.0, 1): np.array([0.0, 0.0, 10.0])})
        res = SimpleNamespace(E_r=1.5e6, J=2.0, parity=1)
        self.assertAlmostEqual(builder._spacing_lookup(gen)(res), 1e6 / 5.0)
        self.assertEqual(builder._spacing_lookup(gen)(SimpleNamespace(E_r=0.5e6, J=2.0, parity=1)), float("inf"))
        with self.assertRaisesRegex(ValueError, "hfsf needs the level spacing"):
            builder._spacing_lookup(gen, strict=True)(SimpleNamespace(E_r=0.5e6, J=2.0, parity=1))
        with self.assertRaisesRegex(ValueError, "hfsf needs the level spacing"):
            builder._spacing_lookup(gen, strict=True)(SimpleNamespace(E_r=0.5e6, J=3.0, parity=1))


class BuilderTest(unittest.TestCase):
    SAME = ["Ecm", "Jr", "G1", "DG1", "L1"]

    def test_explicit_theta2_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("ap_summed", "an_summed", "ag_summed"):
                golden = (FIXTURES / "golden_b838ed8" / f"{name}.in").read_bytes()
                with self.subTest(case=name):
                    out = _build(name, Path(d) / f"{name}.in", "--exit-channel-model", "theta2")
                    self.assertEqual(out.read_bytes(), golden)
                    meta = json.loads(out.with_name(f"{name}_meta.json").read_text())
                    self.assertNotIn("exit_channel_model", meta["common"])
            for name, (case, extra) in G3_GOLDEN.items():
                golden = (FIXTURES / "golden_c256f95" / f"{name}.in").read_bytes()
                with self.subTest(case=name):
                    out = _build(case, Path(d) / f"{name}.in", *extra, "--exit-channel-model", "theta2")
                    self.assertEqual(out.read_bytes(), golden)

    def _run(self, case, extra):
        with tempfile.TemporaryDirectory() as d:
            out = _build(case, Path(d) / "off.in", *extra)
            off = extract_data(out)
            meta_off = json.loads(out.with_name("off_meta.json").read_text())
            res = {}
            for model in ("hf", "hfsf"):
                o = _build(case, Path(d) / f"{model}.in", *extra, "--exit-channel-model", model)
                res[model] = (extract_data(o), json.loads(o.with_name(f"{model}_meta.json").read_text()))
        return off, meta_off, res

    def test_particle_exit_with_gamma_g3(self):
        case, extra = G3_GOLDEN["ap_summed_g3_gamma"]
        off, meta_off, res = self._run(case, extra)
        self.assertNotIn("exit_channel_model", meta_off["common"])
        for model, (on, meta) in res.items():
            with self.subTest(model=model):
                self.assertEqual(len(on), len(off))
                for col in self.SAME:
                    np.testing.assert_array_equal(off[col].to_numpy(), on[col].to_numpy(), col)
                # gamma widths (G3 stream) untouched, particle exit changed
                np.testing.assert_array_equal(off["G3"].to_numpy(), on["G3"].to_numpy())
                np.testing.assert_array_equal(off["L3"].to_numpy(), on["L3"].to_numpy())
                self.assertFalse(np.array_equal(off["G2"].to_numpy(), on["G2"].to_numpy()))
                rec = meta["common"]["exit_channel_model"]
                self.assertEqual((rec["model"], rec["l_window"]), (model, 4))
        rec = res["hfsf"][1]["common"]["exit_channel_model"]
        self.assertEqual((rec["S_p_per_MeV"], rec["S_n_per_MeV"]), (0.0659, 0.0304))
        self.assertEqual(rec["S_source"]["S_p"], "table (talys_ld1)")
        self.assertNotIn("S_p_per_MeV", res["hf"][1]["common"]["exit_channel_model"])

    def test_particle_third_channel_uses_the_model(self):
        case, extra = G3_GOLDEN["ap_na23_summed_g3_n"]
        from extract_resonance_data import load_reaction_params
        rx = load_reaction_params(REPO / "tests/fixtures/truth_v2/templates/23Na(a,p)26Mg.txt")
        q = rx.S_proj_mev * 1e3 - 13058.043   # S_n(27Al), AME2020
        off, _, res = self._run(case, extra)
        above = (off["Ecm"] + q > 0.0).to_numpy()
        self.assertTrue(above.any())
        for model, (on, _meta) in res.items():
            with self.subTest(model=model):
                for col in self.SAME:
                    np.testing.assert_array_equal(off[col].to_numpy(), on[col].to_numpy(), col)
                g_off, g_on = off["G3"].to_numpy(), on["G3"].to_numpy()
                self.assertFalse(np.allclose(g_off[above], g_on[above]))
        # hfsf neutron G3 scales with S_n where the cap does not bind: the run with S_n x 2
        # differs from the default S_n
        with tempfile.TemporaryDirectory() as d:
            a = extract_data(_build(case, Path(d) / "a.in", *extra, "--exit-channel-model", "hfsf",
                                    "--exit-S-n", "0.0304"))
            b = extract_data(_build(case, Path(d) / "b.in", *extra, "--exit-channel-model", "hfsf",
                                    "--exit-S-n", "0.0608"))
        np.testing.assert_array_equal(a["G3"].to_numpy(), res["hfsf"][0]["G3"].to_numpy())
        np.testing.assert_array_equal(a["G2"].to_numpy(), b["G2"].to_numpy())   # proton exit: S_p
        self.assertTrue((b["G3"].to_numpy()[above] >= a["G3"].to_numpy()[above]).all())
        self.assertFalse(np.array_equal(a["G3"].to_numpy()[above], b["G3"].to_numpy()[above]))

    def test_gamma_exit_is_unchanged_and_warns(self):
        golden = (FIXTURES / "golden_b838ed8" / "ag_summed.in").read_bytes()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "ag.in"
            printed = _build_with_output("ag_summed", out, "--exit-channel-model", "hf")
            self.assertEqual(out.read_bytes(), golden)
        self.assertTrue(any("--exit-channel-model hf has no effect" in line for line in printed))

    def test_hfsf_without_unitarity_limit_still_uses_D(self):
        import tests.test_third_channel as t3
        argv = list(t3.CASES["ap_summed"])
        i = argv.index("--unitarity-limit")
        del argv[i:i + 2]
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(t3.CASES, {"ap_nocap": argv}):
            a = extract_data(_build("ap_nocap", Path(d) / "a.in", "--exit-channel-model", "hfsf"))
            b = extract_data(_build("ap_nocap", Path(d) / "b.in", "--exit-channel-model", "hfsf",
                                    "--exit-S-p", "0.1318"))
            meta = json.loads((Path(d) / "a_meta.json").read_text())
        self.assertIsNone(meta["common"]["unitarity_limit"])
        self.assertTrue((a["G2"] > 0).all())
        # no cap: G2 is linear in S_p (same draws), to the printed precision
        np.testing.assert_allclose(b["G2"].to_numpy(), 2 * a["G2"].to_numpy(), rtol=2e-3)

    def test_alpha_or_unknown_source_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "no default S_p"):
                _build("ap_summed", Path(d) / "x.in", "--exit-channel-model", "hfsf",
                       "--no-hfb-corrections", "--level-density-source", "hfb")
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                _build("ap_summed", Path(d) / "y.in", "--exit-channel-model", "bogus")


class SpacingPlumbingTest(unittest.TestCase):
    """hfsf gets the resonance's own J^pi spacing D = 1e6 / rho_Jpi(E_r) (eV), main exit and G3,
    with no unitarity limit set."""

    def test_D_of_every_particle_call(self):
        import tests.test_third_channel as t3
        case, extra = G3_GOLDEN["ap_na23_summed_g3_n"]
        argv = list(t3.CASES[case])
        i = argv.index("--unitarity-limit")
        del argv[i:i + 2]
        calls, gens = [], []
        orig_exit, orig_lookup = FinalStateModel.exit_width, builder._spacing_lookup

        def spy(self, E_r, J, pi, rng, D_eV=None, unitarity_limit=None):
            if self.kind == "particle":
                calls.append((E_r, J, pi, D_eV, unitarity_limit))
            return orig_exit(self, E_r, J, pi, rng, D_eV=D_eV, unitarity_limit=unitarity_limit)

        def lookup(generated, strict=False):
            gens.append(generated)
            return orig_lookup(generated, strict=strict)

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(t3.CASES, {"na_nocap": argv}), \
                mock.patch.object(FinalStateModel, "exit_width", spy), \
                mock.patch.object(builder, "_spacing_lookup", lookup):
            out = _build("na_nocap", Path(d) / "x.in", *extra, "--exit-channel-model", "HFSF")
            sidecar = json.loads(out.with_name("x.ch3.json").read_text())
        self.assertEqual(sidecar["exit_channel_model"], {"model": "hfsf", "strength_function_per_MeV": 0.0304})
        self.assertGreater(len(calls), 10)
        g = gens[0]
        for E_r, J, pi, D, T in calls:
            rho = np.interp(E_r, g.rho_energy_MeV, g.channel_rho[(float(J), int(pi))])
            self.assertIsNone(T)
            self.assertAlmostEqual(D, 1e6 / rho, delta=1e-9 * D)

    def test_default_sidecar_has_no_model(self):
        case, extra = G3_GOLDEN["ap_na23_summed_g3_n"]
        with tempfile.TemporaryDirectory() as d:
            out = _build(case, Path(d) / "x.in", *extra)
            self.assertNotIn("exit_channel_model", json.loads(out.with_name("x.ch3.json").read_text()))


class DerivationTest(unittest.TestCase):
    """scripts/derive_nucleon_strength.py on the checked-in tables reproduces the frozen table."""

    def test_table(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("derive_nucleon_strength",
                                                      REPO / "scripts" / "derive_nucleon_strength.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.derive(REPO / "data" / "densities", verbose=False)
        for src, ref in NUCLEON_STRENGTH_FUNCTIONS.items():
            for x in ("p", "n"):
                S, scatter, n = res[src][f"S_{x}"]
                with self.subTest(source=src, S=x):
                    self.assertEqual(float(f"{S:.3g}"), ref[f"S_{x}"])
                    self.assertEqual(n, ref[f"n_{x}"])
                    self.assertAlmostEqual(scatter, ref[f"scatter_{x}"], delta=0.005)
        with self.assertRaises(SystemExit):
            mod.derive(REPO / "tests", verbose=False)


class TesseractTest(unittest.TestCase):
    def _command(self, resonance):
        calls = []

        class Done:
            returncode = 0

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(tesseract.subprocess, "run", lambda cmd: calls.append(cmd) or Done()), \
                mock.patch.object(tesseract, "_merge_stage_run_meta", lambda *a, **k: None):
            tesseract.step1_build_ratesmc(
                {"reaction": "22Mg(a,p)25Al"},
                {"input_dir": str(REPO / "input"), "output_dir": d, "seed": "5", **resonance})
        return calls[0]

    def test_pass_through_only_when_set(self):
        cmd = self._command({})
        for flag in ("--exit-channel-model", "--exit-S-p", "--exit-S-n"):
            self.assertNotIn(flag, cmd)
        cmd = self._command({"exit_channel_model": "hfsf", "exit_S_p": "0.032", "exit_S_n": "0.081"})
        self.assertEqual(cmd[cmd.index("--exit-channel-model") + 1], "hfsf")
        self.assertEqual(cmd[cmd.index("--exit-S-p") + 1], "0.032")
        self.assertEqual(cmd[cmd.index("--exit-S-n") + 1], "0.081")

    def test_provenance_only_when_set(self):
        with mock.patch.object(tesseract, "provenance_record", return_value={"commit": "x"}):
            record, _ = tesseract._code_provenance({}, "config.in", "python")
        for key in ("exit_channel_model", "exit_S_p", "exit_S_n"):
            self.assertNotIn(key, record)
        raw = {"resonance": {"exit_channel_model": " HFSF ", "exit_S_p": "0.032"}}
        with mock.patch.object(tesseract, "provenance_record", return_value={"commit": "x"}):
            record, _ = tesseract._code_provenance(raw, "config.in", "python")
        self.assertEqual((record["exit_channel_model"], record["exit_S_p"]), ("hfsf", 0.032))
        self.assertNotIn("exit_S_n", record)


if __name__ == "__main__":
    unittest.main()
