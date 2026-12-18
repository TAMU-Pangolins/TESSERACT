"""Verify the TALYS ldmodel 1/2 level-density source against TALYS's own formulas."""

import json
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from common.densities_retrieval import (
    hfb_sigma2,
    read_talys_nld,
    spin_distribution,
    spin_grid,
    talys_nld_ldmodel,
)
from nucres.hfb_adapter import (
    DEFAULT_TALYS_LD_DIR,
    load_level_density_record,
    resolve_talys_ld_path,
    talys_ldmodel,
)

REPO = Path(__file__).resolve().parent.parent
HFB_ROOT = REPO / "data" / "densities" / "level-densities-hfb"
LD1_22MG = DEFAULT_TALYS_LD_DIR / "talys-ld1" / "nld012022.tab"
LD2_22MG = DEFAULT_TALYS_LD_DIR / "talys-ld2" / "nld012022.tab"


def _total(record, U):
    """Level density summed over J and both parities at excitation energy U."""
    return sum(np.interp(U, b.U, b.rho_J.sum(axis=1)) for b in (record.positive, record.negative))


class ReadTalysTableTest(unittest.TestCase):
    def test_layout_spin_grid_and_equal_parities(self):
        rec = read_talys_nld(str(LD1_22MG))
        self.assertEqual((rec.header.Z, rec.header.A), (12, 22))
        self.assertEqual(rec.positive.rho_J.shape[1], spin_grid(22).size)
        self.assertEqual((rec.positive.U[0], rec.positive.U[-1]), (0.25, 200.0))
        # TALYS writes 30 spins; the rest of the code's 50-spin grid is zero.
        self.assertTrue(np.all(rec.positive.rho_J[:, 30:] == 0.0))
        # ldmodel 1 and 2 are parity-equilibrated in TALYS 1.95.
        np.testing.assert_array_equal(rec.positive.rho_J, rec.negative.rho_J)
        # RHOOBS is the J sum of the same parity (to the table's 3 digits).
        np.testing.assert_allclose(rec.positive.rho_J.sum(axis=1), rec.positive.Rho_level, rtol=0.02)
        self.assertEqual(talys_nld_ldmodel(str(LD1_22MG)), 1)
        self.assertEqual(talys_nld_ldmodel(str(LD2_22MG)), 2)

    def test_odd_A_columns_are_half_integer_spins(self):
        rec = read_talys_nld(str(DEFAULT_TALYS_LD_DIR / "talys-ld1" / "nld013025.tab"))
        self.assertEqual((rec.header.Z, rec.header.A), (13, 25))
        # 25Al, ldmodel 1 (ld013025.tot): at Ex = 5.5 MeV the spin cutoff lies
        # between the discrete (2.20794) and S_n (2.31352) values, and the
        # spin-cutoff split on J = 1/2, 3/2, ... reproduces the columns.
        k = int(np.where(rec.positive.U == 5.5)[0][0])
        s2 = hfb_sigma2(rec)[k]
        self.assertTrue(2.20794 ** 2 < s2 < 2.31352 ** 2)
        P = rec.positive.rho_J[k] / rec.positive.rho_J[k].sum()
        np.testing.assert_allclose(P[:4], spin_distribution(spin_grid(25), s2)[:4], rtol=0.03)

    def test_ldmodel1_matches_constant_temperature_formula_in_Ex(self):
        # 22Mg, ldmodel 1 (ld012022.tot): T = 2.40126 MeV, E0 = -1.13304 MeV,
        # matching energy 19.53 MeV, spin cutoff sigma = 2.52982 below it.
        rec = read_talys_nld(str(LD1_22MG))
        T, E0, sigma = 2.40126, -1.13304, 2.52982
        for Ex in (3.0, 8.0, 10.0, 15.0):
            with self.subTest(Ex=Ex):
                expected = math.exp((Ex - E0) / T) / T
                self.assertAlmostEqual(_total(rec, Ex) / expected, 1.0, delta=0.01)
        k = int(np.where(rec.positive.U == 10.0)[0][0])
        P = rec.positive.rho_J[k] / rec.positive.rho_J[k].sum()
        np.testing.assert_allclose(P[:8], spin_distribution(spin_grid(22), sigma ** 2)[:8], rtol=0.01)

    def test_ldmodel2_matches_back_shifted_fermi_gas_in_Ex(self):
        # 22Mg, ldmodel 2 (ld012022.tot): asymptotic a 3.12240, shell
        # correction 1.06945, damping 0.14643, Delta = 2.55841 - 1.30674,
        # sigma = 2.52982; U = Ex - Delta.
        rec = read_talys_nld(str(LD2_22MG))
        a_tilde, dW, gam, Delta, sigma = 3.12240, 1.06945, 0.14643, 2.55841 - 1.30674, 2.52982
        for Ex in (8.0, 10.0, 15.0):
            U = Ex - Delta
            a = a_tilde * (1.0 + dW * (1.0 - math.exp(-gam * U)) / U)
            expected = math.exp(2.0 * math.sqrt(a * U)) / (
                12.0 * math.sqrt(2.0) * sigma * a ** 0.25 * U ** 1.25)
            with self.subTest(Ex=Ex):
                self.assertAlmostEqual(_total(rec, Ex) / expected, 1.0, delta=0.01)


class ResolveTalysPathTest(unittest.TestCase):
    def test_source_names(self):
        self.assertIsNone(talys_ldmodel("hfb"))
        self.assertEqual(talys_ldmodel("TALYS_LD2"), 2)
        with self.assertRaisesRegex(ValueError, "level_density_source"):
            talys_ldmodel("talys_ld5")

    def test_root_and_model_directory_layouts_and_ldmodel_check(self):
        self.assertEqual(resolve_talys_ld_path(12, 22, 1), LD1_22MG)
        self.assertEqual(resolve_talys_ld_path(12, 22, 2, LD2_22MG.parent), LD2_22MG)
        with self.assertRaisesRegex(ValueError, "ldmodel 2 table"):
            resolve_talys_ld_path(12, 22, 1, LD2_22MG.parent)
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            resolve_talys_ld_path(12, 22, 1, d)


class LevelDensitySourceTest(unittest.TestCase):
    def test_talys_source_ignores_corrections_and_rejects_hfb_options(self):
        rec, info = load_level_density_record(12, 22, source="talys_ld1",
                                              use_hfb_corrections=True)
        self.assertEqual(info["source"], "talys_ld1")
        self.assertEqual(info["tab_path"], str(LD1_22MG))
        self.assertFalse(info["corrections_applied"])
        np.testing.assert_array_equal(rec.positive.rho_J, read_talys_nld(str(LD1_22MG)).positive.rho_J)
        with self.assertRaisesRegex(ValueError, "hfb_correction"):
            load_level_density_record(12, 22, source="talys_ld1", hfb_correction=(0.1, 0.2))
        with self.assertRaisesRegex(ValueError, "equilibrated"):
            load_level_density_record(12, 22, source="talys_ld2", level_density_jpi="equilibrated")

    @unittest.skipUnless((HFB_ROOT / "z012.tab").is_file(), "HFB tables not present")
    def test_hfb_source_is_the_default_path(self):
        rec, info = load_level_density_record(12, 22, data_root=HFB_ROOT, use_hfb_corrections=True)
        self.assertEqual(info["source"], "hfb")
        self.assertTrue(info["corrections_applied"])
        self.assertTrue(info["tab_path"].endswith("z012.tab"))

    def test_generator_samples_the_talys_ladder_and_records_it(self):
        from nucres.generator import HFBSamplerConfig, synthesize_sigma_from_hfb

        common = dict(Z=12, A=22, s1=0.0, s2=0.0, E_min_mev=0.1, E_max_mev=2.0,
                      U_offset_mev=8.142, n_density_points=401, seed=3,
                      widths_are_reduced=True)
        out = {}
        for source in ("talys_ld1", "talys_ld2"):
            spec = synthesize_sigma_from_hfb(HFBSamplerConfig(level_density_source=source, **common))
            md = spec.metadata
            self.assertEqual(md["level_density_source"], source)
            self.assertTrue(md["level_density_table"].endswith("nld012022.tab"))
            self.assertIsNone(md["hfb_tab_path"])
            # alpha + 0+ forms natural parity only: expected count from the
            # table's natural-parity rho_J over S_a .. S_a + 2 MeV.
            rec = read_talys_nld(md["level_density_table"])
            E = np.linspace(0.1, 2.0, 401)
            nat = sum(np.interp(E + 8.142, b.U, b.rho_J[:, J])
                      for b, Js in ((rec.positive, range(0, 30, 2)), (rec.negative, range(1, 30, 2)))
                      for J in Js)
            self.assertAlmostEqual(md["expected_levels"] / np.trapezoid(nat, E), 1.0, places=6)
            out[source] = md["expected_levels"]
        self.assertGreater(out["talys_ld2"], out["talys_ld1"])

    def test_summed_final_state_model_uses_the_talys_residual(self):
        import build_ratesmc_input as builder
        from nucres.final_states import read_levels

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "Al.lev").write_text(
                "  13  25    2    0                                                          25Al\n"
                "   0   0.000000   2.5    1  0                   7.183E+00                 5/2+\n"
                "   1   0.451700   0.5    1  1                   2.290E-09                 1/2+\n")
            read_levels.cache_clear()
            args = Namespace(levels_dir=d, level_density_source="talys_ld2", talys_ld_dir=None,
                             data_root=None, hfb_corrections=True, level_density_jpi="hfb",
                             spin_cutoff_sigma2=None, E_max_mev=3.0, continuum_dU=0.1,
                             Gamma_o_mean_eV=1.0)
            model = builder._final_state_model(
                SimpleNamespace(reaction="22Mg(a,p)25Al"), args,
                {"exit_kind": "particle", "ejectile_spin": 0.5, "ejectile_parity": 1},
                (12, 26), REPO / "input" / "22Mg(a,p)25Al.txt")
            read_levels.cache_clear()
        info = model.level_density_info
        self.assertEqual((info["Z"], info["A"], info["source"]), (13, 25, "talys_ld2"))
        self.assertTrue(info["table"].endswith("talys-ld2/nld013025.tab"))
        rec = read_talys_nld(info["table"])
        c = model.cont
        k = int(np.argmin(np.abs(spin_grid(25) - 2.5)))
        expected = np.interp(c.U[:-1], rec.positive.U, rec.positive.rho_J[:, k], left=0.0) * 0.1
        np.testing.assert_allclose(c.N_pos[:-1, k], expected, rtol=1e-9)
        json.dumps(info)  # provenance is JSON-serialisable

    def test_summed_final_state_model_fails_loudly_without_the_hfb_dataset(self):
        # A git-archive deploy has no data/densities/level-densities-hfb; the
        # TALYS continuum never touches it, so the .cor (n_high) lookup must
        # raise rather than silently use the measured-levels cut.
        import build_ratesmc_input as builder
        from nucres.final_states import read_levels

        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as empty:
            (Path(d) / "Al.lev").write_text(
                "  13  25    2    0                                                          25Al\n"
                "   0   0.000000   2.5    1  0                   7.183E+00                 5/2+\n"
                "   1   0.451700   0.5    1  1                   2.290E-09                 1/2+\n")
            read_levels.cache_clear()
            args = Namespace(levels_dir=d, level_density_source="talys_ld2", talys_ld_dir=None,
                             data_root=Path(empty), hfb_corrections=True, level_density_jpi="hfb",
                             spin_cutoff_sigma2=None, E_max_mev=3.0, continuum_dU=0.1,
                             Gamma_o_mean_eV=1.0)
            try:
                with self.assertRaisesRegex(FileNotFoundError, "HFB level-density dataset"):
                    builder._final_state_model(
                        SimpleNamespace(reaction="22Mg(a,p)25Al"), args,
                        {"exit_kind": "particle", "ejectile_spin": 0.5, "ejectile_parity": 1},
                        (12, 26), REPO / "input" / "22Mg(a,p)25Al.txt")
            finally:
                read_levels.cache_clear()
            self.assertEqual(list(Path(empty).iterdir()), [])


class MakeTablesScriptTest(unittest.TestCase):
    def test_runs_talys_per_nucleus_and_model_into_the_loader_layout(self):
        import importlib.util
        import os
        import stat

        spec = importlib.util.spec_from_file_location(
            "make_talys_ld_tables", REPO / "scripts" / "make_talys_ld_tables.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.parse_nucleus("22Mg"), (12, 22, "mg"))
        self.assertIn("ldmodel 2\n", mod.talys_input("mg", 22, 2, 1.0))
        self.assertIn("filedensity y\n", mod.talys_input("mg", 22, 2, 1.0))
        self.assertEqual(len(set(mod.DEFAULT_NUCLEI)), 43)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            # Stand-in for TALYS: writes the checked-in table of the model asked for.
            fake = d / "talys"
            fake.write_text(
                "#!/bin/sh\nm=$(sed -n 's/^ldmodel //p')\n"
                f"cp {DEFAULT_TALYS_LD_DIR}/talys-ld$m/nld012022.tab .\n")
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            work = d / "work"
            rc = mod.main(["--talys", str(fake), "--nuclei", "22Mg", "--out", str(d / "out"),
                           "--workdir", str(work)])
            self.assertEqual(rc, 0)
            for n in (1, 2):
                self.assertEqual(resolve_talys_ld_path(12, 22, n, d / "out"),
                                 d / "out" / f"talys-ld{n}" / "nld012022.tab")
            self.assertEqual(os.listdir(work), [])   # scratch cleaned up
            self.assertEqual(mod.main(["--talys", str(fake), "--nuclei", "25Al", "--out",
                                       str(d / "out"), "--workdir", str(work)]), 1)


if __name__ == "__main__":
    unittest.main()
