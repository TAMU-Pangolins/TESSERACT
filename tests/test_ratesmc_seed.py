"""RatesMC seeding: ratesmc_seed plumbing, meta records and reproducible output.

The plumbing tests use fake executables that behave like RatesMC with and
without patches/ratesmc_seed.patch. RealRatesMCSeedTest runs a patched
RatesMC on a tiny input and is skipped when no patched executable is found
($RATESMC_BIN or RatesMC on PATH).
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tesseract

REACTION = "35Ar(p,g)36K"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ratesmc_seed" / "tiny.in"

# Mimics a patched RatesMC: RATESMC_SEED fixes the rates and replaces the date
# on line 2; unset, the rates come from the process id and the date is written.
PATCHED = """#!/bin/sh
[ -f RatesMC.in ] || exit 2
head -1 RatesMC.in > RatesMC.out
if [ -n "${RATESMC_SEED:-}" ]; then
  echo "Calculated with RatesMC 2.3.0 (git hash:test) with seed $RATESMC_SEED" >> RatesMC.out
  v=$RATESMC_SEED
else
  echo "Calculated with RatesMC 2.3.0 (git hash:test) on $(date)" >> RatesMC.out
  v=$$
fi
echo "Samples = 1" >> RatesMC.out
echo " T9      RRate_low       Median Rate     RRate_high     f.u." >> RatesMC.out
echo " 0.010   ${v}e-90   ${v}e-90   ${v}e-90   1.0e+00" >> RatesMC.out
echo " 0.020   ${v}e-60   ${v}e-60   ${v}e-60   1.0e+00" >> RatesMC.out
echo "GSL_RNG_TYPE=${GSL_RNG_TYPE:-unset}"
exit 1
"""

# Mimics an unpatched RatesMC, which ignores RATESMC_SEED.
UNPATCHED = PATCHED.replace('[ -n "${RATESMC_SEED:-}" ]', "false")


class SeedParsingTest(unittest.TestCase):
    def test_modes(self):
        parse = tesseract._parse_ratesmc_seed
        self.assertEqual(parse({}, {"seed": "100"}), ("auto", 100))
        self.assertEqual(parse({"ratesmc_seed": "AUTO"}, {}), ("auto", None))
        self.assertEqual(parse({"ratesmc_seed": "none"}, {"seed": "100"}), ("none", None))
        self.assertEqual(parse({"ratesmc_seed": " 42 "}, {"seed": "100"}), ("fixed", 42))
        with self.assertRaises(SystemExit):
            parse({"ratesmc_seed": "yes"}, {})
        with self.assertRaises(SystemExit):
            parse({}, {"seed": "x"})

    def test_run_seed_is_base_plus_run_modulo_2_32(self):
        run_seed = tesseract._ratesmc_run_seed
        self.assertEqual(run_seed("auto", 100, 3)[0], 103)
        self.assertIn("[resonance] seed 100 + run 3", run_seed("auto", 100, 3)[1])
        self.assertEqual(run_seed("fixed", 2 ** 32 - 1, 2)[0], 1)
        self.assertEqual(run_seed("fixed", -1, 0)[0], 2 ** 32 - 1)
        self.assertEqual(run_seed("none", None, 5)[0], None)
        self.assertEqual(run_seed("auto", None, 5)[0], None)

    def test_environment(self):
        with mock.patch.dict(os.environ, {"RATESMC_SEED": "9", "GSL_RNG_TYPE": "ranlux"}):
            seeded = tesseract._ratesmc_environment(17)
            unseeded = tesseract._ratesmc_environment(None)
        self.assertEqual(seeded["RATESMC_SEED"], "17")
        self.assertNotIn("GSL_RNG_TYPE", seeded)
        self.assertNotIn("RATESMC_SEED", unseeded)          # never inherited
        self.assertEqual(unseeded["GSL_RNG_TYPE"], "ranlux")  # old behaviour kept


class SeedPlumbingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def binary(self, program, name="RatesMC"):
        path = self.root / name
        path.write_text(program)
        path.chmod(0o755)
        return path

    def run_step(self, label, binary, resonance=None, ratesmc=None, runs=2):
        output_dir = self.root / label
        for j in range(runs):
            run_dir = output_dir / REACTION / f"RUN_{j}"
            run_dir.mkdir(parents=True)
            (run_dir / f"{REACTION}.in").write_text(f"{REACTION}\nrun {j}\n")
        tesseract.step_run_ratesmc(
            {"reaction": REACTION},
            {"output_dir": str(output_dir), "runs": str(runs), **(resonance or {})},
            {"ratesmc_bin": str(binary), **(ratesmc or {})})
        outs = [(output_dir / REACTION / f"RUN_{j}" / f"{REACTION}.out") for j in range(runs)]
        meta = json.loads(tesseract._consolidated_meta_path(REACTION, str(output_dir)).read_text())
        return outs, meta["ratesmc"]

    def test_same_seed_gives_identical_output_and_is_recorded(self):
        binary = self.binary(PATCHED)
        with mock.patch.dict(os.environ, {"GSL_RNG_TYPE": "ranlux", "RATESMC_SEED": "5"}):
            first, meta = self.run_step("a", binary, {"seed": "1000"})
            second, _ = self.run_step("b", binary, {"seed": "1000"})
        for x, y in zip(first, second):
            self.assertEqual(x.read_bytes(), y.read_bytes())
        self.assertIn("with seed 1000", first[0].read_text())
        self.assertIn("with seed 1001", first[1].read_text())
        self.assertEqual(meta["common"]["seed_mode"], "auto")
        run0, run1 = meta["runs"]["0"], meta["runs"]["1"]
        self.assertEqual((run0["seed"], run1["seed"]), (1000, 1001))
        self.assertTrue(run0["seed_applied"] and run1["seed_applied"])
        self.assertEqual(run1["seed_source"], "auto: [resonance] seed 1000 + run 1 (mod 2**32)")
        stdout = first[0].parent / "RatesMC.stdout"
        self.assertIn("GSL_RNG_TYPE=unset", stdout.read_text())

    def test_different_seeds_differ(self):
        binary = self.binary(PATCHED)
        first, _ = self.run_step("a", binary, {"seed": "1000"}, runs=1)
        second, meta = self.run_step("b", binary, {"seed": "1000"}, {"ratesmc_seed": "77"}, runs=1)
        self.assertNotEqual(first[0].read_bytes(), second[0].read_bytes())
        self.assertEqual(meta["runs"]["0"]["seed"], 77)
        self.assertEqual(meta["common"]["seed_mode"], "77")

    def test_none_runs_unseeded_even_with_inherited_variable(self):
        binary = self.binary(PATCHED)
        with mock.patch.dict(os.environ, {"RATESMC_SEED": "5"}):
            outs, meta = self.run_step("a", binary, {"seed": "1000"},
                                       {"ratesmc_seed": "none"}, runs=1)
        self.assertNotIn("with seed", outs[0].read_text())
        self.assertIsNone(meta["runs"]["0"]["seed"])
        self.assertFalse(meta["runs"]["0"]["seed_applied"])

    def test_auto_without_resonance_seed_is_unseeded(self):
        outs, meta = self.run_step("a", self.binary(PATCHED), runs=1)
        self.assertNotIn("with seed", outs[0].read_text())
        self.assertIsNone(meta["runs"]["0"]["seed"])
        self.assertIn("no [resonance] seed", meta["runs"]["0"]["seed_source"])

    def test_unpatched_binary_auto_keeps_unseeded_rates_and_says_so(self):
        outs, meta = self.run_step("a", self.binary(UNPATCHED), {"seed": "3"}, runs=1)
        self.assertTrue(outs[0].exists())
        self.assertEqual(meta["runs"]["0"]["seed"], 3)
        self.assertFalse(meta["runs"]["0"]["seed_applied"])

    def test_unpatched_binary_explicit_seed_fails_without_a_table(self):
        with self.assertRaisesRegex(RuntimeError, "ignored ratesmc_seed"):
            self.run_step("a", self.binary(UNPATCHED), {}, {"ratesmc_seed": "3"}, runs=1)
        self.assertFalse((self.root / "a" / REACTION / "RUN_0" / f"{REACTION}.out").exists())


def _patched_ratesmc():
    """A RatesMC executable that honours RATESMC_SEED, or None."""
    found = tesseract._resolve_ratesmc_bin({})
    if found is None:
        return None
    found = found.resolve()
    if tesseract._find_ratesmc_mass_tables(found, {}) is None:
        return None
    try:
        return found if b"RATESMC_SEED" in found.read_bytes() else None
    except OSError:
        return None


class RealRatesMCSeedTest(unittest.TestCase):
    def setUp(self):
        self.binary = _patched_ratesmc()
        if self.binary is None:
            self.skipTest("no RatesMC built with patches/ratesmc_seed.patch "
                          "($RATESMC_BIN or PATH)")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def run_real(self, label, ratesmc_seed):
        output_dir = self.root / label
        run_dir = output_dir / REACTION / "RUN_0"
        run_dir.mkdir(parents=True)
        shutil.copyfile(FIXTURE, run_dir / f"{REACTION}.in")
        tesseract.step_run_ratesmc(
            {"reaction": REACTION}, {"output_dir": str(output_dir), "runs": "1"},
            {"ratesmc_bin": str(self.binary), "ratesmc_seed": ratesmc_seed})
        return run_dir

    def test_same_seed_is_byte_identical_and_different_seed_differs(self):
        first = self.run_real("a", "11")
        second = self.run_real("b", "11")
        other = self.run_real("c", "12")
        for name in (f"{REACTION}.out", "RatesMC.full", "RatesMC.samp"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        self.assertNotEqual((first / f"{REACTION}.out").read_bytes(),
                            (other / f"{REACTION}.out").read_bytes())
        self.assertGreater(tesseract.count_valid_rate_rows(first / f"{REACTION}.out"), 0)

    def test_invalid_seed_stops_ratesmc(self):
        environment = dict(os.environ, RATESMC_SEED="-3")
        with tempfile.TemporaryDirectory() as scratch:
            shutil.copyfile(FIXTURE, Path(scratch) / "RatesMC.in")
            for table in tesseract._find_ratesmc_mass_tables(self.binary, {}):
                (Path(scratch) / table.name).symlink_to(table)
            result = subprocess.run([str(self.binary)], cwd=scratch, env=environment,
                                    capture_output=True, text=True)
            self.assertIn("RATESMC_SEED must be a nonnegative integer", result.stderr)
            self.assertEqual(tesseract.count_valid_rate_rows(Path(scratch) / "RatesMC.out"), 0)


if __name__ == "__main__":
    unittest.main()
