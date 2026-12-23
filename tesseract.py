#!/usr/bin/env python
"""
tesseract.py — TESSERACT pipeline driver.

Reads tesseract.in and runs any combination of:
  Step 1  [resonance]   — build_ratesmc_input.py
  Step 1b [ratesmc]     — executes the compiled RatesMC binary (optional)
  Step 2  [integration] — generate_cross_sections_vectorized.py
  Step 3  [talys]       — talys_opt_with_unc.py

Rules:
  • [basics]  is mandatory.
  • Every other section is optional.
  • If a section IS present  → its step is executed for all runs.
  • If a section is ABSENT   → its outputs are assumed to already exist.
      The pipeline checks for those output files before proceeding and
      exits with a clear error if any are missing.
  • All skip/resume decisions are file checks — no interactive prompts,
      safe for nohup / background execution. Outputs are written atomically
      (temporary file + rename); [integration] tables and [talys] npz files
      must also read back complete, otherwise they are redone; a fit npz
      without a rate table gets only its rate step rerun. A failed fit
      (a fit without a rate table included) makes the pipeline exit with
      status 3 (EXIT_FIT_FAILED) after the remaining fits have run, or 75
      (EXIT_TALYS_KILLED, retry the job) when every failed fit stopped
      because TALYS was killed by a signal or the host failed; a host or
      file-system error (EIO, ESTALE, ...) in tesseract.py or in one of the
      Python steps it runs also exits 75 (RatesMC is not covered); any
      other error exits with status 1.
  • [ratesmc] is the one exception: nothing downstream ([integration]/
      [talys]) reads RatesMC's own output, so if the RatesMC executable
      can't be resolved this step is skipped with a warning instead of
      aborting the pipeline. For the same reason it runs in the background
      alongside [integration]/[talys] (set  concurrent = false  in
      [ratesmc] to run it before them instead); the driver waits for it
      before finishing.

Output naming with multiple runs (runs = N):
  [resonance]   outputs/{reaction}/RUN_{j}/{reaction}.in          j = 0..N-1
  [ratesmc]     outputs/{reaction}/RUN_{j}/{reaction}.out         j = 0..N-1
  [integration] {target}_{proj}{ejec}_{residual}_integrated_xs_dE_{dE}  one per (j, dE)
                  _{tag}_run{j}.csv
  [talys]       talys_results_{exp_file_stem}.npz                 one per file

Usage:
    python tesseract.py [--input tesseract.in]
    nohup python tesseract.py --input tesseract.in &
"""

import argparse
import fcntl
import json
import os
import re
import shutil
import sys
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

# Absolute directory containing this script — used to locate sibling scripts
# so subprocess calls work regardless of the working directory (e.g. condor).
_SCRIPT_DIR = Path(__file__).resolve().parent
_PYTHON     = None   # set in main() after reading python_exec from [basics]

from extract_resonance_data import load_reaction_params
from nucres.physics import wigner_limit_eV
from nucres.reaction_names import file_stem
from nucres.ratesmc_output import count_valid_rate_rows
from common.provenance import provenance_record
from common.atomic_io import (atomic_copyfile, is_environment_error, npz_is_complete,
                              run_exiting_on_host_failure, table_is_complete)


# ─────────────────────────────────────────────────────────────────────────────
# Parser
# ─────────────────────────────────────────────────────────────────────────────
def parse_input_file(path: str) -> dict:
    """
    Parse a sectioned INI-style input file into a nested {section → {key: value}} dict.
    Lines between \\opt markers in [talys] are stored under talys['_opt_lines'].
    Pairs before any section header go into '_global'.
    """
    sections: dict = {'_global': {}}
    current: str = '_global'
    in_opt: bool = False
    opt_lines: list = []

    with open(path) as fh:
        for raw_line in fh:
            raw      = raw_line.rstrip('\n')
            stripped = raw.strip()

            if stripped.startswith(r'\opt'):
                if not in_opt:
                    in_opt    = True
                    opt_lines = []
                else:
                    in_opt = False
                    sections.setdefault('talys', {})['_opt_lines'] = list(opt_lines)
                continue

            if in_opt:
                content = raw.split('#')[0].rstrip()
                if content.strip():
                    opt_lines.append(content.strip())
                continue

            line = raw.split('#')[0].strip()
            if line.startswith('[') and line.endswith(']'):
                current = line[1:-1].strip().lower()
                sections.setdefault(current, {})
                continue
            if not line or '=' not in line:
                continue
            key, _, val = line.partition('=')
            sections[current][key.strip()] = val.strip()

    return sections


def _bool(val, default: bool) -> bool:
    if val is None:
        return default
    return str(val).lower() in ('true', '1', 'yes')


def _banner(label: str, kind: str = "start") -> None:
    """Print a section-boundary banner to stdout (flush=True for nohup logs)."""
    width = 60
    if kind == "start":
        print(f"\n{'─' * width}", flush=True)
        print(f"  >> Starting [{label}]", flush=True)
        print(f"{'─' * width}", flush=True)
    else:
        print(f"{'─' * width}", flush=True)
        print(f"  << [{label}] finished", flush=True)
        print(f"{'─' * width}\n", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Output-path helpers
# ─────────────────────────────────────────────────────────────────────────────
def _resonance_output_paths(reaction: str, output_dir: str, runs: int):
    return [
        Path(output_dir) / reaction / f"RUN_{j}" / f"{reaction}.in"
        for j in range(runs)
    ]


def _integrated_output_paths(reaction: str, dE_list: list, tag: str, runs: int,
                              output_dir: str = "."):
    """
    Return all integrated XS file paths that [integration] will produce.
    One file per (run index, bin width).
    """
    stem  = file_stem(reaction)
    paths = []
    for j in range(runs):
        tag_j      = f"{tag}_run{j}"
        tag_suffix = f"_{tag_j.lstrip('_')}" if tag_j.lstrip('_') else ""
        for dE in dE_list:
            paths.append(
                Path(output_dir) / f"{stem}_integrated_xs_dE_{dE}{tag_suffix}.csv"
            )
    return paths


# Exit status when every step ran but one or more [talys] fits failed (the
# fitter exited non-zero or left no complete npz, or one without a rate
# table); other errors exit 1.
EXIT_FIT_FAILED = 3
# Exit status when every failed fit stopped because TALYS kept being killed
# by a signal or the host failed under it (talys_opt_with_unc.EXIT_TALYS_KILLED,
# EX_TEMPFAIL), and on a host or file-system error (EIO, ESTALE, ...) in
# tesseract.py or its Python steps: a host problem, not a fit result. Those fits keep their checkpoint and evaluation
# log, so a retried job resumes them; a condor submit file can requeue on it
# a bounded number of times (max_retries = 3, retry_until = ExitCode =!= 75;
# see docs/configuration.md), never with a bare on_exit_remove.
EXIT_TALYS_KILLED = 75

# Keys every fit npz has (save_results in talys_opt_with_unc.py); a file
# without them is not a completed fit. y_xs_binned (added 2026-10-29) is not
# required, so fits saved before then still count as done.
TALYS_NPZ_KEYS = ("x_exp", "y_exp", "y_err", "x_xs", "y_xs", "x_rate", "y_best_rate",
                  "params_best", "param_names")


def npz_has_rate(path) -> bool:
    """True if the fit npz at *path* (complete per TALYS_NPZ_KEYS) holds a
    non-empty rate table (x_rate and y_best_rate). A fit whose rate run
    failed is saved without one (talys_opt_with_unc.py keeps the fit)."""
    with open(path, "rb") as fh, np.load(fh, allow_pickle=True) as data:
        return (len(np.atleast_1d(data["x_rate"])) > 0
                and len(np.atleast_1d(data["y_best_rate"])) > 0)


def _move_aside(path: Path) -> Path:
    """Rename an incomplete output to <name>.incomplete[.N] so it is kept but never reused."""
    aside = path.with_name(path.name + ".incomplete")
    n = 1
    while aside.exists():
        aside = path.with_name(f"{path.name}.incomplete.{n}")
        n += 1
    os.replace(path, aside)
    return aside


def _talys_npz_path(exp_file: Path, out_root: str = "talys_opt") -> Path:
    import re as _re
    run_m   = _re.search(r'_run(\d+)', exp_file.stem)
    run_idx = run_m.group(1) if run_m else "0"
    return Path(out_root) / f"RUN_{run_idx}" / f"talys_results_{exp_file.stem}.npz"


# ─────────────────────────────────────────────────────────────────────────────
# Implicit-value metadata — one consolidated <reaction>_meta.json per reaction
# ─────────────────────────────────────────────────────────────────────────────
# Every stage script writes its own small {"common": ..., "run": ...} JSON
# (common = identical across every RUN_j of this reaction; run = this
# invocation's seed-dependent outcome). tesseract.py merges each one here,
# under meta[section], then deletes the small file so exactly one
# <reaction>_meta.json survives per reaction. [ratesmc] has no script of its
# own to read from (the binary is invoked directly), so its common/run data
# is built in-process and merged the same way. Locked with flock because
# condor can run several RUN_j for the same reaction concurrently, each
# merging into this one shared file.
def _consolidated_meta_path(reaction: str, output_dir: str) -> Path:
    return Path(output_dir) / reaction / f"{reaction}_meta.json"


def _load_consolidated_meta(path: Path, reaction: str) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {
        "reaction": reaction,
        "resonance": {"common": {}, "runs": {}},
        "ratesmc": {"common": {}, "runs": {}},
        "integration": {"common": {}, "runs": {}},
    }


def _update_consolidated_meta(reaction: str, output_dir: str, update) -> None:
    """Apply update(meta) to <reaction>_meta.json under its flock (atomic replace)."""
    consolidated_path = _consolidated_meta_path(reaction, output_dir)
    consolidated_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = consolidated_path.with_suffix(".json.lock")
    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            meta = _load_consolidated_meta(consolidated_path, reaction)
            update(meta)
            # Write a temporary file and rename it over the old one, so a
            # reader that does not take the lock never sees a half-written file.
            tmp = consolidated_path.with_name(f".{consolidated_path.name}.{os.getpid()}.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2, sort_keys=True, default=str)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, consolidated_path)
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)


def _merge_stage_data(reaction: str, output_dir: str, section: str,
                       run_key, common: dict, run: dict) -> None:
    def update(meta):
        meta.setdefault(section, {"common": {}, "runs": {}})
        meta[section]["common"] = common
        meta[section]["runs"][str(run_key)] = run
    _update_consolidated_meta(reaction, output_dir, update)


# Provenance: meta["provenance"]["runs"][j][step] records the commit (with a
# dirty flag), package versions, host, time and the sha256 of the resolved
# configuration for every step that ran for run j; the configurations
# themselves are stored once each under meta["provenance"]["configs"][sha256].
# Keyed by step so a later [talys]-only rerun does not hide which code
# produced the ladders.
def _resolved_config(raw: dict, input_path: str, python_exec: str) -> dict:
    return {"input_file": str(Path(input_path).resolve()),
            "python_exec": python_exec,
            "sections": {k: v for k, v in raw.items() if not (k == "_global" and not v)}}


def _record_provenance(reaction: str, output_dir: str, run_keys, steps,
                       record: dict, config: dict) -> None:
    def update(meta):
        prov = meta.setdefault("provenance", {"configs": {}, "runs": {}})
        prov["configs"][record["config_sha256"]] = config
        for j in run_keys:
            run = prov["runs"].setdefault(str(j), {})
            for step in steps:
                run[step] = record
    _update_consolidated_meta(reaction, output_dir, update)


def _code_provenance(raw: dict, input_path: str, python_exec: str):
    """(record, resolved config) for this invocation; exits if [basics] require_clean_code is set and unmet."""
    config = _resolved_config(raw, input_path, python_exec)
    record = provenance_record(_SCRIPT_DIR, config)
    # truth_model_version in [resonance] is a recorded label of the truth
    # preset, never a switch: every key it stands for is explicit in the config.
    resonance_cfg = raw.get("resonance", {}) or {}
    record["truth_model_version"] = resonance_cfg.get("truth_model_version")
    record["third_channel"] = str(resonance_cfg.get("third_channel", "none")).strip().lower()
    if "gamma_width_scale" in resonance_cfg:   # only when set: default records unchanged
        try:
            record["gamma_width_scale"] = float(resonance_cfg["gamma_width_scale"])
        except (TypeError, ValueError):   # the builder rejects it; record it as given
            record["gamma_width_scale"] = resonance_cfg["gamma_width_scale"]
    if "exit_channel_model" in resonance_cfg:   # only when set: default records unchanged
        record["exit_channel_model"] = str(resonance_cfg["exit_channel_model"]).strip().lower()
    for key in ("exit_S_p", "exit_S_n"):
        if key in resonance_cfg:
            try:
                record[key] = float(resonance_cfg[key])
            except (TypeError, ValueError):   # the builder rejects it; record it as given
                record[key] = resonance_cfg[key]
    if _bool(raw.get("basics", {}).get("require_clean_code"), False) and (
            record["commit"] == "unknown" or record["dirty"] is not False):
        sys.exit(f"[basics] require_clean_code = true, but the code in {_SCRIPT_DIR} is "
                 f"commit {record['commit']} (dirty = {record['dirty']}). Commit your changes, "
                 "or deploy with scripts/deploy_commit.sh.")
    return record, config


def _merge_stage_run_meta(reaction: str, output_dir: str, section: str,
                           run_key, per_run_path: Path) -> None:
    """
    Merge a stage script's small per-run JSON (written next to its real
    output, shape {"common": ..., "run": ...}) into the consolidated
    <reaction>_meta.json, then delete it. No-op if per_run_path doesn't
    exist — either this run hasn't produced it yet, or it was already
    merged (and deleted) by an earlier tesseract.py invocation.
    """
    if not per_run_path.exists():
        return
    with open(per_run_path, encoding="utf-8") as fh:
        data = json.load(fh)
    _merge_stage_data(reaction, output_dir, section, run_key,
                       data.get("common", {}), data.get("run", {}))
    per_run_path.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Pre-flight checks (called when a section is absent)
# ─────────────────────────────────────────────────────────────────────────────
def _check_resonance_outputs(reaction: str, output_dir: str, runs: int,
                              next_step: str,
                              run_idx: int = None) -> None:
    all_paths = (_resonance_output_paths(reaction, output_dir, runs)
                 if run_idx is None
                 else [Path(output_dir) / reaction / f"RUN_{run_idx}" / f"{reaction}.in"])
    missing = [p for p in all_paths if not p.exists()]
    if missing:
        sys.exit(
            f"\n[{next_step}] requires [resonance] outputs that are missing "
            f"(and [resonance] section is absent):\n"
            + "\n".join(f"  {p}" for p in missing)
            + "\nEither add a [resonance] section or ensure these files exist."
        )


def _check_integration_outputs(exp_file_str: str) -> None:
    """Check that the exp_file needed by [talys] exists."""
    if not exp_file_str:
        sys.exit(
            "\n[talys] requires an exp_file but none is set in [talys].\n"
            "Either add an [integration] section or set  exp_file = <path>  in [talys]."
        )
    # Template paths (containing {run}) are resolved later — skip existence check here.
    if '{run}' in exp_file_str:
        return
    if not Path(exp_file_str).exists():
        sys.exit(
            f"\n[talys] requires [integration] output that is missing "
            f"(and [integration] section is absent):\n  {exp_file_str}\n"
            "Either add an [integration] section or ensure this file exists."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Physics helper
# ─────────────────────────────────────────────────────────────────────────────
def _wigner_limit_ev(m1_u: float, m2_u: float, r0_fm: float) -> float:
    """Wigner limit hbar^2 / (mu R^2) in eV (`nucres.physics.wigner_limit_eV`)."""
    return wigner_limit_eV(m1_u, m2_u, r0_fm)


def compute_gamma(rxn, mean_i: float, mean_o: float):
    """
    Mean entrance and exit reduced widths (eV) passed to build_ratesmc_input.py.

    rxn is the template's ReactionParams (masses in u, R0), so the channel
    radius and reduced mass are the ones RatesMC uses.
      gamma_i = mean_i * (Wigner limit of projectile + target)
      gamma_o = mean_o * (Wigner limit of ejectile + residual) for particle exits;
                for gamma exits mean_o is taken as the mean gamma width in eV.
    """
    gamma_i = mean_i * _wigner_limit_ev(rxn.M_proj, rxn.M_targ, rxn.R0_fm)
    if rxn.Z_exit == 0 and rxn.M_exit == 0.0:
        gamma_o = mean_o
    else:
        M_res = rxn.M_proj + rxn.M_targ - rxn.M_exit
        gamma_o = mean_o * _wigner_limit_ev(rxn.M_exit, M_res, rxn.R0_fm)
    return gamma_i, gamma_o


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — [resonance]
# ─────────────────────────────────────────────────────────────────────────────
def _third_channel_args(resonance: dict, mean_o, reaction: str = "") -> list:
    """
    build_ratesmc_input.py arguments of the third decay channel (RatesMC G3).

    third_channel = none (default) adds nothing. Otherwise the particle
    third channel's mean theta^2 is g3_theta2_mean, by default mean_o (the
    exit channel's theta^2 convention) for a particle exit; for a gamma exit
    mean_o is not a particle theta^2, so g3_theta2_mean must be given (the
    builder refuses a spectator particle without it). g3_unitarity_limit
    defaults to unitarity_limit and g3_lump_gamma to true.
    """
    choice = str(resonance.get('third_channel', 'none')).strip().lower()
    if choice == 'none':
        return []
    args = ["--third-channel", choice]
    match = re.search(r",\s*([^)]+?)\s*\)", reaction)
    gamma_exit = bool(match) and match.group(1).lower() in ("g", "gamma")
    if 'g3_theta2_mean' in resonance:
        args.extend(["--g3-theta2-mean", str(resonance['g3_theta2_mean'])])
    elif not gamma_exit:
        args.extend(["--g3-theta2-mean", str(mean_o)])
    if 'g3_unitarity_limit' in resonance:
        args.extend(["--g3-unitarity-limit", resonance['g3_unitarity_limit']])
    if not _bool(resonance.get('g3_lump_gamma'), True):
        args.append("--no-g3-lump-gamma")
    return args


def step1_build_ratesmc(basics: dict, resonance: dict,
                        run_idx: int = None) -> None:
    """
    Run build_ratesmc_input.py for each RUN_j.
    Skips a run silently if its .in file already exists.
    If run_idx is given, only process that single run.
    """
    reaction   = basics['reaction']
    E_min      = basics.get('E_min_mev',  '0.1')
    E_max      = basics.get('E_max_mev',  '10.0')
    input_dir  = resonance.get('input_dir',  'input/')
    output_dir = resonance.get('output_dir', 'outputs/')
    n_samples  = resonance.get('samples',    '5000')
    runs       = int(resonance.get('runs',   '1'))
    seed       = resonance.get('seed',       None)
    mean_i     = resonance.get('mean_i',     '0.018')
    mean_o     = resonance.get('mean_o',     '0.0045')

    seed_base = None
    if seed is not None:
        try:
            seed_base = int(seed)
        except ValueError:
            sys.exit(f"[resonance] Invalid seed {seed!r} in [resonance]: must be an integer.")

    template = Path(input_dir) / f"{reaction}.txt"
    if not template.exists():
        sys.exit(f"[resonance] Template not found: {template}")

    try:
        rxn = load_reaction_params(template)
    except ValueError as exc:
        sys.exit(f"[resonance] {exc}")
    gamma_i, gamma_o = compute_gamma(rxn, float(mean_i), float(mean_o))
    # Entrance Wigner limit for the alpha-cluster theta^2 and the theta^2
    # integration criterion (same convention as mean_i).
    cluster_wigner = _wigner_limit_ev(rxn.M_proj, rxn.M_targ, rxn.R0_fm)
    exit_note = "mean gamma width" if (rxn.Z_exit == 0 and rxn.M_exit == 0.0) else "reduced width"
    print(f"[resonance] gamma_i = {gamma_i:.4e} eV  |  gamma_o = {gamma_o:.4e} eV ({exit_note})")
    run_range = [run_idx] if run_idx is not None else range(runs)
    print(f"[resonance] processing run(s): {list(run_range)}")

    n_skipped = 0
    for j in run_range:
        run_dir   = Path(output_dir) / reaction / f"RUN_{j}"
        output_in = run_dir / f"{reaction}.in"

        if not output_in.exists():
            run_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                _PYTHON, str(_SCRIPT_DIR / "build_ratesmc_input.py"),
                "--template",         str(template),
                "--output",           str(output_in),
                "--E-min-mev",        E_min,
                "--E-max-mev",        E_max,
                "--n-density-points", n_samples,
                "--Gamma-i-mean-eV",  str(gamma_i),
                "--Gamma-o-mean-eV",  str(gamma_o),
                "--l1",               resonance.get('l1',               '0'),
                "--l2",               resonance.get('l2',               '1'),
                "--l3",               resonance.get('l3',               '0'),
                "--pi",               resonance.get('pi',               '0'),
                "--delta-E-mev",      resonance.get('delta_E_mev',      '0.05'),
                "--spacing-model",    resonance.get('spacing_model',    'poisson'),
                "--n-sigma-points",   resonance.get('n_sigma_points',   '4000'),
                "--default-frac-unc", resonance.get('default_frac_unc', '0.001'),
                "--int-flag",         resonance.get('int_flag',         '1'),
                "--precision",        resonance.get('precision',        '3'),
                "--n-random-samples", resonance.get('n_random_samples', '1'),
            ]
            if 'U_offset_mev' in resonance:
                cmd.extend(["--U-offset-mev", resonance['U_offset_mev']])
            if 'int_width_cutoff' in resonance:
                cmd.extend(['--int-width-cutoff', resonance['int_width_cutoff']])
            # Entrance Wigner limit for the theta^2 criterion of the hybrid
            # integration rule (--int-theta2-min).
            cmd.extend(['--entrance-wigner-eV', str(cluster_wigner)])
            if seed_base is not None:
                # One base seed for the whole ensemble; each run gets its own
                # stream (base + j), so runs are reproducible but independent.
                # numpy's SeedSequence hashes the seed, so adjacent integers
                # give uncorrelated streams.
                cmd.extend(["--seed", str(seed_base + j)])
            cmd.append("--hfb-corrections" if _bool(resonance.get('hfb_corrections'), True)
                       else "--no-hfb-corrections")
            if resonance.get('hfb_correction'):
                cmd.extend(["--hfb-correction",
                            *[v.strip() for v in resonance['hfb_correction'].replace(',', ' ').split()]])
            for key, flag in (('Gamma_i_dof', '--Gamma-i-dof'),
                              ('Gamma_o_dof', '--Gamma-o-dof'),
                              ('unitarity_limit', '--unitarity-limit'),
                              ('level_density_jpi', '--level-density-jpi'),
                              ('spin_cutoff_sigma2', '--spin-cutoff-sigma2'),
                              ('level_density_source', '--level-density-source'),
                              ('talys_ld_dir', '--talys-ld-dir'),
                              ('int_theta2_min', '--int-theta2-min'),
                              ('int_lowest_n', '--int-lowest-n'),
                              ('int_min_width_ratio', '--int-min-width-ratio'),
                              ('exit_width_model', '--exit-width-model'),
                              ('gamma_width_scale', '--gamma-width-scale'),
                              ('exit_channel_model', '--exit-channel-model'),
                              ('exit_S_p', '--exit-S-p'),
                              ('exit_S_n', '--exit-S-n'),
                              ('levels_dir', '--levels-dir'),
                              ('continuum_dU', '--continuum-dU'),
                              ('target_parity', '--target-parity'),
                              ('projectile_parity', '--projectile-parity'),
                              ('final_spin', '--final-spin'),
                              ('final_parity', '--final-parity'),
                              ('entrance_width_model', '--entrance-width-model'),
                              ('s_alpha', '--s-alpha'),
                              ('entrance_theta2_max', '--entrance-theta2-max'),
                              ('entrance_theta2_distribution', '--entrance-theta2-distribution'),
                              ('empirical_sigma_w', '--empirical-sigma-w'),
                              ('empirical_tau', '--empirical-tau'),
                              ('empirical_block_mev', '--empirical-block-mev')):
                if key in resonance:
                    cmd.extend([flag, resonance[key]])
            if str(resonance.get('entrance_sum_l', 'auto')).strip().lower() != 'auto':
                cmd.append("--entrance-sum-l" if _bool(resonance['entrance_sum_l'], False)
                           else "--no-entrance-sum-l")
            if float(resonance.get('cluster_density', 0) or 0) > 0:
                cmd.extend(["--cluster-density", resonance['cluster_density'],
                            "--cluster-wigner-eV", str(cluster_wigner)])
                for key, flag in (('cluster_window_mev', '--cluster-window-mev'),
                                  ('cluster_theta2_median', '--cluster-theta2-median'),
                                  ('cluster_sigma_ln', '--cluster-sigma-ln'),
                                  ('cluster_theta2_max', '--cluster-theta2-max')):
                    if key in resonance:
                        cmd.extend([flag, resonance[key]])
                if resonance.get('cluster_l_weights'):
                    cmd.extend(["--cluster-l-weights",
                                *resonance['cluster_l_weights'].replace(',', ' ').split()])
            if not _bool(resonance.get('drop_forbidden'), True):
                cmd.append("--keep-forbidden")
            if not _bool(resonance.get('auto_l2'), True):
                cmd.append("--no-auto-l2")
            if _bool(resonance.get('use_strength'), False):
                cmd.append("--use-strength")
            if not _bool(resonance.get('sample_J'), True):
                cmd.append("--no-sample-J")
            if not _bool(resonance.get('auto_l1'), True):
                cmd.append("--no-auto-l1")
            cmd.extend(_third_channel_args(resonance, mean_o, reaction))

            print(f"[resonance] RUN_{j} ...", flush=True)
            result = subprocess.run(cmd)
            if result.returncode == EXIT_TALYS_KILLED:
                print(f"[resonance] build_ratesmc_input.py: host failure for RUN_{j}; exit "
                      f"{EXIT_TALYS_KILLED}, retry the job.", file=sys.stderr, flush=True)
                sys.exit(EXIT_TALYS_KILLED)
            if result.returncode != 0:
                sys.exit(f"[resonance] build_ratesmc_input.py failed for RUN_{j}.")
        else:
            n_skipped += 1            # already done — no prompt, just skip

        # Merge this run's implicit-value JSON into the one consolidated
        # <reaction>_meta.json, whether it was just generated above or was
        # already there from an earlier invocation.
        _merge_stage_run_meta(reaction, output_dir, "resonance", j,
                               run_dir / f"{reaction}_meta.json")

    if n_skipped:
        print(f"[resonance] {n_skipped}/{runs} run(s) already existed — skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1b — [ratesmc]  (optional; skipped with a warning if RatesMC isn't found)
# ─────────────────────────────────────────────────────────────────────────────
def _resolve_ratesmc_bin(ratesmc: dict):
    """
    Resolve the RatesMC executable, or return None if it can't be found/run.
    Checks, in order: ratesmc_bin in [ratesmc], $RATESMC_BIN, then $PATH.
    Each candidate may be a full path or a bare command name -- shutil.which
    handles both (a path is checked directly; a bare name is searched on
    $PATH), so ratesmc_bin = RatesMC resolves the same way an unset
    ratesmc_bin does.
    """
    configured = ratesmc.get('ratesmc_bin') or os.environ.get('RATESMC_BIN')
    candidates = [configured] if configured else ['RatesMC', 'ratesmc']
    for candidate in candidates:
        found = shutil.which(os.path.expanduser(candidate))
        if found:
            return Path(found)
    return None


_RATESMC_MASS_TABLES = ("mass_1.mas20", "nubase_3.mas20")


def _find_ratesmc_mass_tables(ratesmc_bin: Path, ratesmc: dict):
    """
    Locate AME/NUBASE tables for RatesMC, which reads them from its working
    directory. Checks mass_dir in [ratesmc], then the executable's directory
    and its parent (an upstream checkout keeps them beside the source, one
    level above build/). Returns the list of paths, or None.
    """
    dirs = []
    if ratesmc.get('mass_dir'):
        dirs.append(Path(os.path.expanduser(ratesmc['mass_dir'])))
    real_bin = ratesmc_bin.resolve()
    dirs += [real_bin.parent, real_bin.parent.parent]
    for d in dirs:
        paths = [d / name for name in _RATESMC_MASS_TABLES]
        if all(p.exists() for p in paths):
            return paths
    return None



def _configure_ratesmc_diagnostic(path: Path, keep: bool):
    """Configure a native diagnostic output, returning any archived file path.

    Suppression uses /dev/null. Existing regular files are renamed in the same
    directory before suppression, so changing this option never deletes data.
    """
    backup = None
    if path.is_symlink():
        path.unlink()
    elif path.exists() and not keep:
        backup = path.with_name(path.name + '.previous')
        suffix = 1
        while backup.exists() or backup.is_symlink():
            backup = path.with_name(f'{path.name}.previous.{suffix}')
            suffix += 1
        path.rename(backup)
    if not keep:
        path.symlink_to(os.devnull)
    return backup


def _copy_tail(src: Path, dst: Path, max_bytes: int = 200_000) -> None:
    """Copy src to dst, keeping only its last max_bytes (console logs can reach 15 MB)."""
    if not src.exists():
        dst.write_text("")
        return
    size = src.stat().st_size
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        if size > max_bytes:
            fin.seek(size - max_bytes)
            fout.write(f"[... first {size - max_bytes} bytes of RatesMC output omitted ...]\n".encode())
        shutil.copyfileobj(fin, fout)


def _condense_contributions(src: Path, dst: Path, threshold: float = 1e-4) -> None:
    """Write the RatesMC.cont entries whose median fractional contribution is at least threshold.

    RatesMC.cont (~17 MB) has one row per temperature and a (low, median, high)
    triplet per rate component (A-Rate-n, Resn). The condensed file keeps one
    line per (temperature, component) above threshold: T9, component, median.
    """
    if not src.is_file():
        return
    with open(src) as fin, open(dst, "w") as fout:
        names = fin.readline().split()[1:][1::3]
        fout.write(f"# from RatesMC.cont: median fractional contribution >= {threshold:g}\n"
                   "# T9 component fraction\n")
        for line in fin:
            cols = line.split()
            if len(cols) < 2:
                continue
            medians = cols[1:][1::3]
            for name, value in zip(names, medians):
                if float(value) >= threshold:
                    fout.write(f"{cols[0]} {name} {value}\n")


# RatesMC seeds its GSL generator from RATESMC_SEED when the executable carries
# patches/ratesmc_seed.patch; unpatched builds ignore the variable and seed from
# /dev/random or the clock. The default mt19937 generator uses 32 bits of the
# seed, so seeds are reduced modulo 2**32.
_RATESMC_SEED_MODULUS = 2 ** 32
_RATESMC_SEED_LINE = re.compile(r"\bwith seed (\d+)\s*$")


def _parse_ratesmc_seed(ratesmc: dict, resonance: dict):
    """Return (mode, base) for ratesmc_seed in [ratesmc].

    mode is 'auto' (base: the [resonance] seed, or None when it is unset),
    'none' (base None) or 'fixed' (base: the configured integer). Run j is
    seeded with (base + j) mod 2**32. Exits on an invalid value.
    """
    value = str(ratesmc.get('ratesmc_seed', 'auto')).strip()
    if value.lower() == 'none':
        return 'none', None
    if value.lower() == 'auto':
        seed = resonance.get('seed')
        if seed is None or not str(seed).strip():
            return 'auto', None
        try:
            return 'auto', int(seed)
        except ValueError:
            sys.exit(f"[ratesmc] Invalid seed {seed!r} in [resonance]: must be an integer.")
    try:
        return 'fixed', int(value)
    except ValueError:
        sys.exit(f"[ratesmc] Invalid ratesmc_seed {value!r} in [ratesmc]: "
                 "use auto, none or an integer.")


def _ratesmc_run_seed(mode: str, base, j: int):
    """Return (seed, source) for run j; seed is None for an unseeded run."""
    if base is None:
        source = ("none: RatesMC seeds itself from /dev/random or the clock" if mode == 'none'
                  else "auto: no [resonance] seed, so RatesMC seeds itself")
        return None, source
    seed = (base + j) % _RATESMC_SEED_MODULUS
    origin = "[resonance] seed" if mode == 'auto' else "ratesmc_seed"
    return seed, f"{mode}: {origin} {base} + run {j} (mod 2**32)"


def _ratesmc_environment(seed, ch3_particle=None):
    """Environment for one RatesMC run: RATESMC_SEED set for a seeded run, removed otherwise.

    A seeded run also drops GSL_RNG_TYPE and GSL_RNG_SEED so that the
    caller's environment cannot change the generator. RATESMC_CH3_PARTICLE
    ("Z3 M3 S3_keV", patches/ratesmc_ch3.patch) is set to `ch3_particle`
    for a particle third channel and removed otherwise, never inherited.
    """
    env = dict(os.environ)
    env.pop('RATESMC_SEED', None)
    env.pop('RATESMC_CH3_PARTICLE', None)
    if seed is not None:
        env.pop('GSL_RNG_TYPE', None)
        env.pop('GSL_RNG_SEED', None)
        env['RATESMC_SEED'] = str(seed)
    if ch3_particle:
        env['RATESMC_CH3_PARTICLE'] = str(ch3_particle)
    return env


# A RatesMC built with patches/ratesmc_ch3.patch writes this line into the
# header of RatesMC.out when RATESMC_CH3_PARTICLE makes channel 3 a particle;
# an unpatched build ignores the variable and would treat G3 as gamma rays.
_RATESMC_CH3_LINE = re.compile(
    r"^Channel 3 particle: Z=(\d+) M=(\S+) u S=(\S+) keV \(RATESMC_CH3_PARTICLE\)\s*$")


def _ratesmc_ch3_particle(run_dir: Path, reaction: str):
    """RATESMC_CH3_PARTICLE value from the run's <reaction>.ch3.json, or None."""
    path = run_dir / f"{reaction}.ch3.json"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("ratesmc_env") if data.get("mode") == "ratesmc_ch3_particle" else None


def _ratesmc_header_ch3(path: Path):
    """(Z, M, S_keV) that a patched RatesMC wrote into the RatesMC.out header, or None."""
    try:
        with open(path, errors="replace") as fh:
            for _, line in zip(range(8), fh):
                match = _RATESMC_CH3_LINE.match(line)
                if match:
                    return int(match.group(1)), float(match.group(2)), float(match.group(3))
    except OSError:
        return None
    return None


def _reject_rates_table(path: Path) -> None:
    """Move a rejected RatesMC.out aside (to RatesMC.out.rejected), so no reader takes it as a truth rate."""
    if path.exists():
        path.replace(path.with_name(path.name + ".rejected"))


def _ch3_applied(expected: str, header) -> bool:
    """Whether the RatesMC.out header's channel-3 particle is the one requested."""
    if header is None:
        return False
    Z, M, S = expected.split()
    return (header[0] == int(Z) and abs(header[1] - float(M)) <= 1e-6
            and abs(header[2] - float(S)) <= 1e-3)


def _ratesmc_header_seed(path: Path):
    """Seed that a patched RatesMC wrote into line 2 of its output, or None."""
    try:
        with open(path, errors="replace") as fh:
            fh.readline()
            match = _RATESMC_SEED_LINE.search(fh.readline())
    except OSError:
        return None
    return int(match.group(1)) if match else None


def step_run_ratesmc(basics: dict, resonance: dict, ratesmc: dict,
                     run_idx: int = None) -> None:
    """Run RatesMC in each run directory and validate its rate table.

    RatesMC reads RatesMC.in and writes RatesMC.out in its working directory.
    Console output is kept in RatesMC.stdout because RatesMC writes its own log.
    Upstream 2.3.0 exits with status 1 on success; finite nonnegative ordered
    rate rows determine success. Invalid cached tables are recomputed, and any
    requested calculation that produces no valid rates fails the pipeline.
    An unresolved executable retains the existing optional-stage warning.
    Runs are seeded through RATESMC_SEED as ratesmc_seed in [ratesmc] says
    (patches/ratesmc_seed.patch); the seed is recorded in the run's meta.
    """
    reaction   = basics['reaction']
    output_dir = resonance.get('output_dir', 'outputs/')
    runs       = int(resonance.get('runs',   '1'))

    ratesmc_bin = _resolve_ratesmc_bin(ratesmc)
    if ratesmc_bin is None:
        configured = ratesmc.get('ratesmc_bin') or os.environ.get('RATESMC_BIN')
        where = f" at {configured}" if configured else " (checked ratesmc_bin, $RATESMC_BIN, and $PATH)"
        print(f"[ratesmc] WARNING: RatesMC executable could not be found{where}. "
              "Skipping the [ratesmc] step.", flush=True)
        _merge_stage_data(reaction, output_dir, "ratesmc", "_unresolved",
                          {"binary": None, "status": f"not found{where}"}, {})
        return
    ratesmc_bin = ratesmc_bin.resolve()
    seed_mode, seed_base = _parse_ratesmc_seed(ratesmc, resonance)
    if seed_mode == 'auto' and seed_base is None:
        print("[ratesmc] WARNING: ratesmc_seed = auto but [resonance] has no seed; "
              "RatesMC runs unseeded and cannot be reproduced.", flush=True)

    mass_tables = _find_ratesmc_mass_tables(ratesmc_bin, ratesmc)
    if mass_tables is None:
        print("[ratesmc] WARNING: mass_1.mas20 / nubase_3.mas20 not found beside the "
              "executable (set mass_dir in [ratesmc]); RatesMC 2.2+ needs them.",
              flush=True)

    binary_source = (
        "explicit ratesmc_bin" if ratesmc.get("ratesmc_bin")
        else "environment variable RATESMC_BIN" if os.environ.get("RATESMC_BIN")
        else "auto-resolved from PATH"
    )
    ratesmc_common = {"binary": str(ratesmc_bin), "binary_source": binary_source,
                      "mass_tables": [str(p) for p in mass_tables or []],
                      "keep_integrand": _bool(ratesmc.get('keep_integrand'), False),
                      "keep_sfactor": _bool(ratesmc.get('keep_sfactor'), False),
                      "seed_mode": str(ratesmc.get('ratesmc_seed', 'auto')).strip()}
    run_range = [run_idx] if run_idx is not None else range(runs)
    print(f"[ratesmc] using executable: {ratesmc_bin}")
    print(f"[ratesmc] processing run(s): {list(run_range)}")

    failed_runs = []
    unseeded_runs = []
    ch3_rejected_runs = []
    n_skipped = 0
    for j in run_range:
        run_dir = Path(output_dir) / reaction / f"RUN_{j}"
        infile  = run_dir / f"{reaction}.in"
        outfile = run_dir / f"{reaction}.out"

        if not infile.exists():
            sys.exit(f"[ratesmc] Missing [resonance] output for RUN_{j}: {infile}")

        if count_valid_rate_rows(outfile) > 0:
            n_skipped += 1
            _merge_stage_data(reaction, output_dir, "ratesmc", j, ratesmc_common,
                              {"status": "already had a valid .out file (not re-run)"})
            continue

        seed, seed_source = _ratesmc_run_seed(seed_mode, seed_base, j)
        seed_info = {"seed": seed, "seed_source": seed_source}
        ch3_particle = _ratesmc_ch3_particle(run_dir, reaction)
        if ch3_particle:
            seed_info["ch3_particle"] = ch3_particle
        print(f"[ratesmc] RUN_{j} (seed {seed if seed is not None else 'none'}) ...", flush=True)
        rates_out = run_dir / "RatesMC.out"
        if rates_out.exists():
            rates_out.unlink()      # never mistake a stale file for this run's output
        stdout_path = run_dir / "RatesMC.stdout"

        # RatesMC writes its log, contour and sample files line by line into its
        # working directory (tens of MB per run); hundreds of concurrent runs
        # doing that on a shared file system overload it. Run it in a scratch
        # directory ($TMPDIR, node-local on a cluster) and copy back only the
        # rate tables, the kept diagnostics and the tail of the console output.
        scratch = Path(tempfile.mkdtemp(prefix="ratesmc_", dir=os.environ.get("TMPDIR") or None))
        try:
            shutil.copyfile(infile, scratch / "RatesMC.in")
            for table in mass_tables or []:
                (scratch / table.name).symlink_to(table)
            # RatesMC writes these optional diagnostic streams even when no later
            # stage reads them. Suppression avoids their storage and write traffic;
            # the retention options preserve the ordinary native output behavior.
            for filename, option in [('RatesMC.integ', 'keep_integrand'),
                                     ('RatesMC.sfact', 'keep_sfactor')]:
                backup = _configure_ratesmc_diagnostic(
                    run_dir / filename, ratesmc_common[option])
                if backup is not None:
                    print(f'[ratesmc] Preserved previous diagnostic: {backup}', flush=True)
                if not ratesmc_common[option]:
                    (scratch / filename).symlink_to(os.devnull)
            # RatesMC writes its own RatesMC.log, so keep console output separate.
            with open(scratch / "RatesMC.stdout", "w") as log:
                result = subprocess.run(
                    [str(ratesmc_bin)],
                    cwd=scratch, stdout=log, stderr=subprocess.STDOUT,
                    env=_ratesmc_environment(seed, ch3_particle),
                )
            keep = ["RatesMC.out", "RatesMC.full", "RatesMC.latex", "RatesMC.samp"]
            keep += [f for f, o in [('RatesMC.integ', 'keep_integrand'),
                                    ('RatesMC.sfact', 'keep_sfactor')] if ratesmc_common[o]]
            for name in keep:
                if (scratch / name).is_file() and not (scratch / name).is_symlink():
                    atomic_copyfile(scratch / name, run_dir / name)
            _copy_tail(scratch / "RatesMC.stdout", stdout_path)
            _condense_contributions(scratch / "RatesMC.cont", run_dir / "RatesMC.cont.top")
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        n_rows = count_valid_rate_rows(rates_out)
        if n_rows == 0:
            failed_runs.append(j)
            print(f"[ratesmc] WARNING: RatesMC produced no rates for RUN_{j} "
                  f"(exit code {result.returncode}); see {stdout_path}.", flush=True)
            _merge_stage_data(reaction, output_dir, "ratesmc", j, ratesmc_common,
                              {"status": "no valid rates produced", "returncode": result.returncode,
                               "log": str(stdout_path), **seed_info})
            continue
        # A particle third channel needs patches/ratesmc_ch3.patch: an
        # unpatched RatesMC ignores RATESMC_CH3_PARTICLE and treats G3 as
        # gamma rays, so a table without the patched banner is rejected.
        if ch3_particle:
            seed_info["ch3_applied"] = _ch3_applied(ch3_particle, _ratesmc_header_ch3(rates_out))
            if not seed_info["ch3_applied"]:
                print(f"[ratesmc] ERROR: {ratesmc_bin} did not apply RATESMC_CH3_PARTICLE="
                      f"{ch3_particle!r} for RUN_{j} (no matching 'Channel 3 particle' line in "
                      "RatesMC.out); build RatesMC with patches/ratesmc_ch3.patch.", flush=True)
                ch3_rejected_runs.append(j)
                _reject_rates_table(rates_out)
                _merge_stage_data(reaction, output_dir, "ratesmc", j, ratesmc_common,
                                  {"status": "RatesMC ignored RATESMC_CH3_PARTICLE",
                                   "returncode": result.returncode,
                                   "log": str(stdout_path), **seed_info})
                continue
        # A patched RatesMC writes the seed it used into the output header;
        # an unpatched one ignores RATESMC_SEED and writes the date instead.
        seed_info["seed_applied"] = seed is not None and _ratesmc_header_seed(rates_out) == seed
        if seed is not None and not seed_info["seed_applied"]:
            print(f"[ratesmc] WARNING: {ratesmc_bin} ignored RATESMC_SEED for RUN_{j}, so the "
                  "run is unseeded; build RatesMC with patches/ratesmc_seed.patch.", flush=True)
            if seed_mode == 'fixed':
                # An explicit seed was asked for: keep no unseeded table that a
                # later invocation would accept.
                unseeded_runs.append(j)
                _reject_rates_table(rates_out)
                _merge_stage_data(reaction, output_dir, "ratesmc", j, ratesmc_common,
                                  {"status": "RatesMC ignored the requested seed",
                                   "returncode": result.returncode,
                                   "log": str(stdout_path), **seed_info})
                continue
        atomic_copyfile(rates_out, outfile)
        _merge_stage_data(reaction, output_dir, "ratesmc", j, ratesmc_common,
                          {"status": "ok", "returncode": result.returncode, "rate_rows": n_rows,
                           "log": str(stdout_path), **seed_info})

        log_text = stdout_path.read_text(errors="replace")
        if re.search(r"ERROR|WARNING|FATAL", log_text):
            print(f"[ratesmc] WARNING: RatesMC reported issues for RUN_{j}; "
                  f"see {stdout_path}.", flush=True)

    if n_skipped:
        print(f"[ratesmc] {n_skipped}/{runs} run(s) already had a .out file — skipped.")

    if failed_runs:
        raise RuntimeError(f"RatesMC produced no valid rates for run(s): {failed_runs}")
    if unseeded_runs:
        raise RuntimeError(f"RatesMC ignored ratesmc_seed for run(s) {unseeded_runs}: "
                           f"{ratesmc_bin} lacks patches/ratesmc_seed.patch")
    if ch3_rejected_runs:
        raise RuntimeError(f"RatesMC ignored RATESMC_CH3_PARTICLE for run(s) {ch3_rejected_runs}: "
                           f"{ratesmc_bin} lacks patches/ratesmc_ch3.patch")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — [integration]
# ─────────────────────────────────────────────────────────────────────────────
def step2_generate_xs(basics: dict, resonance: dict, integration: dict, runs: int,
                      run_idx: int = None) -> None:
    """
    Run generate_cross_sections_vectorized.py once per run index j = 0..runs-1.
    If run_idx is given, only process that single run.

    Output filenames encode the run index via --tag:
      unintegrated : {reaction}_xs_unintegrated_parallel_{base_tag}_run{j}.txt
      integrated   : {target}_{proj}{ejec}_{residual}_integrated_xs_dE_{dE}_{base_tag}_run{j}.csv

    Skips a (run, file) if the outputs already exist and read back as non-empty tables.
    """
    reaction      = basics['reaction']
    E_min         = basics.get('E_min_mev', '0.1')
    E_max         = basics.get('E_max_mev', '10.0')
    dE            = integration['dE']
    base_tag       = integration.get('tag', '')
    res_output_dir = resonance.get('output_dir', 'outputs')
    int_output_dir = integration.get('output_dir', '.')
    unint_dir      = integration.get('unint_output_dir',
                                     str(Path(int_output_dir).parent))
    dE_lst        = [x.strip() for x in dE.split(',')]
    also_channel3 = _bool(integration.get('also_channel3'), False)

    stem = file_stem(reaction)

    run_range = [run_idx] if run_idx is not None else range(runs)
    n_skipped = 0
    for j in run_range:
        tag_j       = f"{base_tag}_run{j}"
        tag_clean_j = tag_j.lstrip('_')
        tag_suffix  = f"_{tag_clean_j}" if tag_clean_j else ""

        # All expected outputs for this run
        unint = Path(unint_dir) / f"{reaction}_xs_unintegrated_parallel{tag_suffix}.txt"
        int_files = [
            Path(int_output_dir) / f"{stem}_integrated_xs_dE_{dE}{tag_suffix}.csv"
            for dE in dE_lst
        ]
        if also_channel3:
            int_files += [
                Path(int_output_dir) / f"{stem}_integrated_xs_ch3_dE_{dE}{tag_suffix}.csv"
                for dE in dE_lst
            ]
        # A file that exists but is empty or unreadable (a run killed while
        # writing it) counts as missing and is regenerated.
        unint_ok  = table_is_complete(unint)
        int_ok    = [table_is_complete(f) for f in int_files]
        all_exist = unint_ok and all(int_ok)
        if not all_exist:
            cmd = [
                _PYTHON, str(_SCRIPT_DIR / "generate_cross_sections_vectorized.py"),
                "--reaction",               reaction,
                "--E-min-mev",              E_min,
                "--E-max-mev",              E_max,
                "--dE",                     dE,
                "--n-grid-points",          integration.get('n_grid_points', '10000'),
                "--tag",                    tag_j,
                "--run-idx",                str(j),
                "--resonance-output-dir",   res_output_dir,
                "--output-dir",             int_output_dir,
                "--unint-dir",              unint_dir,
            ]
            # Skip sub-steps whose files are already complete
            if unint_ok:
                cmd.append("--skip-unintegrated")
            if all(int_ok):
                cmd.append("--skip-integrated")
            if also_channel3:
                cmd.append("--also-channel3")

            print(f"[integration] run {j}/{runs-1} ...", flush=True)
            result = subprocess.run(cmd)
            if result.returncode == EXIT_TALYS_KILLED:
                print(f"[integration] generate_cross_sections_vectorized.py: host failure for run "
                      f"{j}; exit {EXIT_TALYS_KILLED}, retry the job.", file=sys.stderr, flush=True)
                sys.exit(EXIT_TALYS_KILLED)
            if result.returncode != 0:
                sys.exit(f"[integration] generate_cross_sections_vectorized.py failed for run {j}.")
        else:
            n_skipped += 1

        # generate_cross_sections_vectorized.py always writes its implicit-value
        # JSON next to the unintegrated file (even when both sub-steps above
        # were skipped); merge it into the consolidated meta file.
        metadata_file = Path(str(unint).replace(".txt", "_metadata.json"))
        _merge_stage_run_meta(reaction, res_output_dir, "integration", j, metadata_file)

    if n_skipped:
        print(f"[integration] {n_skipped}/{runs} run(s) already existed — skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — [talys]
# ─────────────────────────────────────────────────────────────────────────────
def step3_talys_opt(talys: dict, exp_files: list, input_path: str,
                    run_idx: int = None) -> list:
    """
    Invoke talys_opt_with_unc.py once for every file in *exp_files*.
    Skips a file if its results .npz is already complete (readable, with the
    result keys); an empty or truncated npz, e.g. from a job evicted while
    saving, is moved aside and the fit is redone.
    If run_idx is given, only process files whose name contains _run{run_idx}.

    exp_files : list of Path — the integrated XS files to fit
    A complete npz without a rate table (npz_has_rate: the best-fit rate
    run failed and the fit was kept) is not done: the fitter's
    --fix-missing-rates reruns only the rate step from the saved best-fit
    parameters, once per invocation, and the npz is patched in place. A fit
    still without a rate afterwards (fresh or recovered) counts as failed,
    so the job exits EXIT_FIT_FAILED (never requeued); the next invocation
    tries the rate step again, never the fit.

    Returns (failed, killed): the names of the files whose fit failed
    (non-zero exit, or no complete npz with a rate table afterwards), and
    those of them whose fitter exited EXIT_TALYS_KILLED, or could not be
    started because of the host (is_environment_error); the other fits
    still run.
    """
    if run_idx is not None:
        exp_files = [f for f in exp_files if re.search(rf'_run{run_idx}(\D|$)', f.stem)]
        if not exp_files:
            sys.exit(f"[talys] No exp_files found matching run index {run_idx}.")
    script_path   = _SCRIPT_DIR / "talys_opt_with_unc.py"
    talys_out_dir = talys.get('talys_output_dir', 'talys_opt')

    if not script_path.exists():
        sys.exit(
            f"\n[talys] Optimisation script not found: {script_path}\n"
            "Ensure talys_opt_with_unc.py is in the same directory as tesseract.py."
        )

    n_skipped = 0
    failed = []
    killed = []
    for exp_file in exp_files:
        npz = _talys_npz_path(exp_file, out_root=talys_out_dir)
        cmd = [
            _PYTHON, str(script_path),
            "--input",      input_path,
            "--exp-file",   str(exp_file),
            "--output-dir", talys_out_dir,
        ]
        rate_only = False
        if npz_is_complete(npz, TALYS_NPZ_KEYS):
            if npz_has_rate(npz):
                n_skipped += 1
                continue
            rate_only = True
            cmd.append("--fix-missing-rates")
            print(f"[talys] {npz.name} has the fit but no rate table; recomputing the rate "
                  "from its best-fit parameters ...", flush=True)
        else:
            if npz.exists():
                aside = _move_aside(npz)
                print(f"[talys] WARNING: {npz} is empty or incomplete; moved to {aside.name} "
                      "and refitting.", flush=True)
            print(f"[talys] Fitting {exp_file.name} ...", flush=True)

        try:
            returncode = subprocess.run(cmd).returncode
        except OSError as exc:
            if not is_environment_error(exc):
                raise
            print(f"[talys] ERROR: could not start the fitter for {exp_file.name}: {exc}",
                  flush=True)
            returncode = EXIT_TALYS_KILLED
        # Continue with the other files, but report the failure in the exit status.
        if returncode != 0:
            failed.append(exp_file.name)
            if returncode == EXIT_TALYS_KILLED:
                killed.append(exp_file.name)
            print(f"[talys] ERROR: {'rate recovery' if rate_only else 'optimisation'} failed "
                  f"for {exp_file.name} (exit code {returncode}"
                  f"{': host failure or TALYS killed, retry the job' if returncode == EXIT_TALYS_KILLED else ''}"
                  f"{'; see the [fix-rates] message above' if rate_only and returncode != EXIT_TALYS_KILLED else ''}).",
                  flush=True)
        elif not npz_is_complete(npz, TALYS_NPZ_KEYS):
            failed.append(exp_file.name)
            print(f"[talys] ERROR: {exp_file.name}: fitter exited 0 but {npz} is missing "
                  "or incomplete.", flush=True)
        elif not npz_has_rate(npz):
            # The fit is kept; a later invocation reruns only the rate step.
            failed.append(exp_file.name)
            print(f"[talys] ERROR: {exp_file.name}: {npz.name} has no rate table (the best-fit "
                  "rate run failed); the fit is kept and a rerun recomputes only the rate.",
                  flush=True)

    if n_skipped:
        print(f"[talys] {n_skipped}/{len(exp_files)} file(s) already had results — skipped.")
    return failed, killed


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TESSERACT pipeline driver")
    parser.add_argument("--input", default="tesseract.in",
                        help="Path to the input file (default: tesseract.in)")
    parser.add_argument("--run-idx", dest="run_idx", type=int, default=None,
                        help="Process only this run index (0-based). "
                             "If omitted, all runs are processed (nohup mode). "
                             "Use $(Process) in condor submit files.")
    args = parser.parse_args()

    raw = parse_input_file(args.input)

    # ── [basics] is mandatory ─────────────────────────────────────────────────
    basics = raw.get('basics', {})
    if not basics:
        sys.exit(f"[basics] section is mandatory but not found in {args.input}")
    reaction = basics.get('reaction')
    if not reaction:
        sys.exit(f"Missing 'reaction' in [basics] section of {args.input}")

    # ── Python executable for subprocess calls ────────────────────────────────
    # sys.executable can be empty in some condor execution environments.
    # Set python_exec in [basics] to provide an explicit path.
    global _PYTHON
    _PYTHON = (basics.get('python_exec') or
               (sys.executable if sys.executable else None) or
               shutil.which('python3') or
               shutil.which('python'))
    if not _PYTHON:
        sys.exit("Cannot determine Python executable. Set python_exec in [basics].")

    # ── Detect which sections are present ─────────────────────────────────────
    has_resonance   = 'resonance'   in raw
    has_ratesmc     = 'ratesmc'     in raw
    has_integration = 'integration' in raw
    has_talys       = 'talys'       in raw

    resonance   = raw.get('resonance',   {})
    ratesmc     = raw.get('ratesmc',     {})
    integration = raw.get('integration', {})
    talys       = raw.get('talys',       {})

    # output_dir and runs are needed for path checks even when [resonance] absent
    output_dir = resonance.get('output_dir', 'outputs/')
    runs       = int(resonance.get('runs',   '1'))

    STEPS   = ('resonance', 'integration', 'talys')
    active  = [s for s in STEPS if s in raw]
    skipped = [s for s in STEPS if s not in raw]
    if has_ratesmc:
        # [ratesmc] has no downstream dependents, so it's tracked for display
        # only, not folded into the outputs-assumed-to-exist STEPS gating.
        insert_at = active.index('resonance') + 1 if 'resonance' in active else 0
        active.insert(insert_at, 'ratesmc')

    run_idx = args.run_idx

    print(f"TESSERACT  —  reaction: {reaction}")
    print(f"  E_min = {basics.get('E_min_mev','0.1')} MeV  |  "
          f"E_max = {basics.get('E_max_mev','10.0')} MeV  |  runs = {runs}")
    if run_idx is not None:
        print(f"  Run index : {run_idx}  (condor mode — single run)")
    else:
        print(f"  Run index : all 0..{runs-1}  (nohup mode)")
    print(f"  Active  sections : {active or '(none)'}")
    if skipped:
        print(f"  Skipped sections : {skipped}  (outputs assumed to exist)")
    print("=" * 60)

    if not active:
        print("No pipeline sections found — nothing to run.")
        return

    provenance, resolved_config = _code_provenance(raw, args.input, _PYTHON)
    print(f"  Code      : commit {provenance['commit']} ({provenance['commit_source']}, "
          f"dirty = {provenance['dirty']})")

    # ── Step 1: [resonance] ───────────────────────────────────────────────────
    if has_resonance:
        _banner("resonance", "start")
        step1_build_ratesmc(basics, resonance, run_idx=run_idx)
        _banner("resonance", "end")
    elif has_ratesmc or has_integration or has_talys:
        _check_resonance_outputs(reaction, output_dir, runs,
                                 next_step='integration', run_idx=run_idx)

    # The reaction directory exists now (made or checked above).
    _record_provenance(reaction, output_dir,
                       range(runs) if run_idx is None else [run_idx],
                       active, provenance, resolved_config)

    # ── Step 1b: [ratesmc] (optional) ─────────────────────────────────────────
    # Nothing downstream reads RatesMC's output, so by default it runs in a
    # background thread while [integration]/[talys] proceed; the thread
    # spends its time waiting on the RatesMC subprocess, which releases the
    # GIL. Its failure is re-raised once the other steps have finished.
    ratesmc_thread = None
    ratesmc_error = []
    if has_ratesmc:
        concurrent = _bool(ratesmc.get('concurrent'), True) and (has_integration or has_talys)

        def _ratesmc():
            try:
                step_run_ratesmc(basics, resonance, ratesmc, run_idx=run_idx)
                _banner("ratesmc", "end")
            except BaseException as exc:   # sys.exit() raises SystemExit
                ratesmc_error.append(exc)

        _banner("ratesmc", "start")
        if concurrent:
            print("[ratesmc] running in the background alongside the remaining steps",
                  flush=True)
            ratesmc_thread = threading.Thread(target=_ratesmc, name="ratesmc")
            ratesmc_thread.start()
        else:
            _ratesmc()
            if ratesmc_error:
                raise ratesmc_error[0]

    # ── Step 2: [integration] ─────────────────────────────────────────────────
    if has_integration:
        if 'dE' not in integration:
            sys.exit("Missing 'dE' in [integration] section.")
        _banner("integration", "start")
        step2_generate_xs(basics, resonance, integration, runs, run_idx=run_idx)
        _banner("integration", "end")
    elif has_talys:
        _check_integration_outputs(talys.get('exp_file', ''))

    # ── Build the list of integrated XS files for step 3 ─────────────────────
    # When [integration] was active, enumerate every (run, dE) output.
    # When [integration] was absent, use the single exp_file from [talys].
    if has_talys:
        if has_integration:
            dE_lst        = [x.strip() for x in integration['dE'].split(',')]
            base_tag      = integration.get('tag', '')
            int_output_dir = integration.get('output_dir', '.')
            exp_files = _integrated_output_paths(reaction, dE_lst, base_tag, runs,
                                                  output_dir=int_output_dir)
            # Sanity-check: files for this run must exist before feeding to TALYS
            check_files = (
                [f for f in exp_files if re.search(rf'_run{run_idx}(\D|$)', f.stem)]
                if run_idx is not None else exp_files
            )
            missing = [p for p in check_files if not table_is_complete(p)]
            if missing:
                sys.exit(
                    "[talys] Some integrated XS files are unexpectedly missing or empty:\n"
                    + "\n".join(f"  {p}" for p in missing)
                )
        else:
            exp_tmpl = talys.get('exp_file', '')
            if '{run}' in exp_tmpl:
                if run_idx is not None:
                    # condor job: resolve this run's file directly
                    exp_files = [Path(exp_tmpl.replace('{run}', str(run_idx)))]
                else:
                    # nohup / local: glob for all matching files
                    import glob as _glob
                    matched = sorted(_glob.glob(exp_tmpl.replace('{run}', '*')))
                    if not matched:
                        sys.exit(f"[talys] No files matched exp_file pattern: {exp_tmpl}")
                    exp_files = [Path(p) for p in matched]
            else:
                exp_files = [Path(exp_tmpl)]

        _banner("talys", "start")
        talys_failed, talys_killed = step3_talys_opt(talys, exp_files, args.input, run_idx=run_idx)
        _banner("talys", "end")
    else:
        talys_failed, talys_killed = [], []

    if ratesmc_thread is not None:
        if ratesmc_thread.is_alive():
            print("[ratesmc] waiting for RatesMC to finish ...", flush=True)
        ratesmc_thread.join()
        if ratesmc_error:
            raise ratesmc_error[0]

    if talys_failed:
        print(f"[talys] {len(talys_failed)} fit(s) failed: {', '.join(talys_failed)}. "
              "Pipeline incomplete.", file=sys.stderr, flush=True)
        if len(talys_killed) == len(talys_failed):
            print("[talys] every failure was TALYS killed by a signal: exit "
                  f"{EXIT_TALYS_KILLED}, retry the job.", file=sys.stderr, flush=True)
            sys.exit(EXIT_TALYS_KILLED)
        sys.exit(EXIT_FIT_FAILED)
    print("Pipeline complete.")


def _main_exit_on_host_failure():
    """main(), but a host or file-system failure (is_environment_error: EIO,
    ESTALE, ...) in tesseract.py itself exits EXIT_TALYS_KILLED, so the job
    is retried; every step keeps or skips its completed outputs. The child
    scripts (build_ratesmc_input.py, generate_cross_sections_vectorized.py,
    talys_opt_with_unc.py) exit 75 on such a failure too, and it is passed on."""
    run_exiting_on_host_failure(main)


if __name__ == "__main__":
    _main_exit_on_host_failure()
