"""RatesMC with a particle third channel (patches/ratesmc_ch3.patch).

The plumbing tests use fake executables that behave like RatesMC with and
without the patch: tesseract.py must pass RATESMC_CH3_PARTICLE from the
run's <reaction>.ch3.json sidecar and reject a rate table whose header lacks
the patched "Channel 3 particle" line. The real-binary tests run a RatesMC
built with the patch and are skipped when none is found:

* $RATESMC_CH3_BIN, else $RATESMC_BIN / RatesMC on PATH if it carries the
  patch, for the rate test against ResonanceSum;
* also $RATESMC_SEED_BIN (a build with patches/ratesmc_seed.patch only) for
  the bit-identity test with RATESMC_CH3_PARTICLE unset.
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import tesseract
from extract_resonance_data import extract_data, load_reaction_params
from nucres.ratesmc_output import read_ratesmc_out
from nucres.resonance_sum import ResonanceSum, apply_channel3_sidecar, rows_from_dataframe

REPO = Path(__file__).resolve().parent.parent
REACTION = "23Na(a,p)26Mg"
TEMPLATE = REPO / "tests" / "fixtures" / "truth_v2" / "templates" / f"{REACTION}.txt"
SEED_FIXTURE = REPO / "tests" / "fixtures" / "ratesmc_seed" / "tiny.in"
CH3_ENV = "0 1.008665 13058.043"     # neutron, S_n(27Al) = 13058.043 keV (AME2020)

# Mimics a patched RatesMC: with RATESMC_CH3_PARTICLE it writes the banner line.
PATCHED = """#!/bin/sh
[ -f RatesMC.in ] || exit 2
head -1 RatesMC.in > RatesMC.out
echo "Calculated with RatesMC 2.3.0 (git hash:test) with seed ${RATESMC_SEED:-0}" >> RatesMC.out
if [ -n "${RATESMC_CH3_PARTICLE:-}" ]; then
  set -- $RATESMC_CH3_PARTICLE
  printf 'Channel 3 particle: Z=%s M=%.6f u S=%.3f keV (RATESMC_CH3_PARTICLE)\\n' $1 $2 $3 >> RatesMC.out
fi
echo "Samples = 1" >> RatesMC.out
echo " T9      RRate_low       Median Rate     RRate_high     f.u." >> RatesMC.out
echo " 0.010   1.0e-90   1.0e-90   1.0e-90   1.0e+00" >> RatesMC.out
echo "CH3=${RATESMC_CH3_PARTICLE:-unset}"
exit 1
"""
UNPATCHED = PATCHED.replace('[ -n "${RATESMC_CH3_PARTICLE:-}" ]', "false")


def _sidecar(run_dir, mode="ratesmc_ch3_particle", env=CH3_ENV):
    (run_dir / f"{REACTION}.ch3.json").write_text(json.dumps({"mode": mode, "ratesmc_env": env}))


class Ch3PlumbingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def run_step(self, program, sidecar=True, mode="ratesmc_ch3_particle"):
        binary = self.root / "RatesMC"
        binary.write_text(program)
        binary.chmod(0o755)
        output_dir = self.root / "out"
        run_dir = output_dir / REACTION / "RUN_0"
        run_dir.mkdir(parents=True)
        (run_dir / f"{REACTION}.in").write_text(f"{REACTION}\n")
        if sidecar:
            _sidecar(run_dir, mode=mode, env=CH3_ENV if mode == "ratesmc_ch3_particle" else None)
        tesseract.step_run_ratesmc({"reaction": REACTION},
                                   {"output_dir": str(output_dir), "runs": "1", "seed": "4"},
                                   {"ratesmc_bin": str(binary)})
        meta = json.loads(tesseract._consolidated_meta_path(REACTION, str(output_dir)).read_text())
        return run_dir, meta["ratesmc"]["runs"]["0"]

    def test_patched_binary_gets_the_particle_and_is_accepted(self):
        run_dir, meta = self.run_step(PATCHED)
        self.assertIn(f"CH3={CH3_ENV}", (run_dir / "RatesMC.stdout").read_text())
        self.assertTrue((run_dir / f"{REACTION}.out").exists())
        self.assertEqual(meta["ch3_particle"], CH3_ENV)
        self.assertTrue(meta["ch3_applied"])
        self.assertEqual(meta["status"], "ok")

    def test_unpatched_binary_is_rejected_without_a_table(self):
        with self.assertRaisesRegex(RuntimeError, "RATESMC_CH3_PARTICLE"):
            self.run_step(UNPATCHED)
        run_dir = self.root / "out" / REACTION / "RUN_0"
        self.assertFalse((run_dir / f"{REACTION}.out").exists())
        self.assertFalse((run_dir / "RatesMC.out").exists())       # moved aside, never read
        self.assertTrue((run_dir / "RatesMC.out.rejected").exists())

    def test_no_particle_mode_never_passes_the_variable(self):
        with mock.patch.dict(os.environ, {"RATESMC_CH3_PARTICLE": "1 1.0 5.0"}):
            for sidecar, mode in ((False, None), (True, "native_gamma")):
                with self.subTest(mode=mode):
                    shutil.rmtree(self.root / "out", ignore_errors=True)
                    run_dir, meta = self.run_step(UNPATCHED, sidecar=sidecar, mode=mode)
                    self.assertIn("CH3=unset", (run_dir / "RatesMC.stdout").read_text())
                    self.assertNotIn("ch3_particle", meta)

    def test_banner_must_match_the_requested_particle(self):
        self.assertTrue(tesseract._ch3_applied(CH3_ENV, (0, 1.008665, 13058.043)))
        self.assertFalse(tesseract._ch3_applied(CH3_ENV, (1, 1.008665, 13058.043)))
        self.assertFalse(tesseract._ch3_applied(CH3_ENV, (0, 1.008665, 13050.0)))
        self.assertFalse(tesseract._ch3_applied(CH3_ENV, None))


def _ch3_binary():
    """A RatesMC executable built with patches/ratesmc_ch3.patch, or None."""
    configured = os.environ.get("RATESMC_CH3_BIN")
    found = (Path(configured) if configured and Path(configured).is_file()
             else tesseract._resolve_ratesmc_bin({}))
    if found is None:
        return None
    found = found.resolve()
    if tesseract._find_ratesmc_mass_tables(found, {}) is None:
        return None
    try:
        return found if b"RATESMC_CH3_PARTICLE" in found.read_bytes() else None
    except OSError:
        return None


def _run_binary(binary, infile, workdir, env_extra):
    workdir.mkdir(parents=True)
    shutil.copyfile(infile, workdir / "RatesMC.in")
    for table in tesseract._find_ratesmc_mass_tables(binary, {}):
        (workdir / table.name).symlink_to(table)
    env = {k: v for k, v in os.environ.items() if k not in ("RATESMC_CH3_PARTICLE", "RATESMC_SEED")}
    env.update(env_extra)
    with open(workdir / "stdout.txt", "w") as log:
        subprocess.run([str(binary)], cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=1200)
    return workdir


class RealRatesMCCh3Test(unittest.TestCase):
    def setUp(self):
        self.binary = _ch3_binary()
        if self.binary is None:
            self.skipTest("no RatesMC built with patches/ratesmc_ch3.patch "
                          "($RATESMC_CH3_BIN, $RATESMC_BIN or PATH)")
        directory = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_unset_variable_is_bit_identical_to_the_seeded_build(self):
        seeded = os.environ.get("RATESMC_SEED_BIN")
        if not seeded or not Path(seeded).is_file():
            self.skipTest("set RATESMC_SEED_BIN to a RatesMC built with ratesmc_seed.patch only")
        golden = REPO / "tests" / "fixtures" / "truth_v2" / "golden_b838ed8"
        # tiny (Coulomb exit), a gamma third channel and a neutron spectator
        for infile in (SEED_FIXTURE, golden / "ap_summed.in", golden / "ag_summed.in"):
            with self.subTest(input=infile.name):
                a = _run_binary(Path(seeded).resolve(), infile, self.root / f"seed_{infile.stem}",
                                {"RATESMC_SEED": "21"})
                b = _run_binary(self.binary, infile, self.root / f"ch3_{infile.stem}",
                                {"RATESMC_SEED": "21"})
                for name in ("RatesMC.out", "RatesMC.full", "RatesMC.samp", "RatesMC.latex"):
                    self.assertEqual((a / name).read_bytes(), (b / name).read_bytes(), name)

    def test_broad_resonance_rate_matches_resonance_sum(self):
        """Item 8: one broad resonance with a neutron third channel, T9 0.3-3, within 1 %."""
        import build_ratesmc_input as builder

        # Just above the neutron threshold (2966 keV) with the neutron width dominant,
        # so the neutron energy dependence matters (about 4 % at T9 = 1.5),
        # plus one resonance below it, whose channel 3 is then gamma rays (L3 = 1).
        row = ("3000.000 0.001 0 0 2.5 5.000e+01 5.000e-05 1 5.000e+02 5.000e-04 0 "
               "5.000e+04 5.000e-02 1 0.0 1 0")
        # Its gamma width dominates (G3 = 2 keV against Gamma_p = 30 eV), so reading its
        # channel 3 as the closed neutron channel would change the rate by about x2.
        below = ("2900.000 0.001 0 0 1.5 5.000e-01 5.000e-04 1 3.000e+01 3.000e-05 0 "
                 "2.000e+03 2.000e-03 1 0.0 1 0")
        run_dir = self.root / "out" / REACTION / "RUN_0"
        run_dir.mkdir(parents=True)
        infile = run_dir / f"{REACTION}.in"
        with mock.patch("builtins.print"):
            builder.inject_rows(TEMPLATE, infile, [below, row], n_random_samples=40)
        _sidecar(run_dir)
        tesseract.step_run_ratesmc({"reaction": REACTION},
                                   {"output_dir": str(self.root / "out"), "runs": "1", "seed": "8"},
                                   {"ratesmc_bin": str(self.binary), "concurrent": "false"})
        table = read_ratesmc_out(run_dir / f"{REACTION}.out")
        self.assertIn("Channel 3 particle: Z=0 M=1.008665 u S=13058.043 keV",
                      (run_dir / f"{REACTION}.out").read_text())
        keep = (table["T9"] >= 0.3) & (table["T9"] <= 3.0)
        T9, rmc = table["T9"][keep], table["median"][keep]
        rows = rows_from_dataframe(extract_data(infile))
        particle = ResonanceSum(apply_channel3_sidecar(load_reaction_params(infile), infile),
                                rows, 0.5, 6.0)
        np.testing.assert_allclose(rmc, particle.rate(T9), rtol=0.01)
        # Read as gamma rays (an unpatched RatesMC), G3 would change the rate at low T9.
        gamma = ResonanceSum(load_reaction_params(infile), rows, 0.5, 6.0).rate(T9)
        self.assertGreater(np.max(np.abs(gamma / rmc - 1.0)), 0.03)


if __name__ == "__main__":
    unittest.main()
