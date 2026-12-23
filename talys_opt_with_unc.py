#!/usr/bin/env python3
"""
TALYS parameter optimiser — driven by tesseract.in.

Optimises any set of TALYS parameters listed in the \\opt block of
tesseract.in by minimising a fit objective for the configured reaction: chi2 in
ln(sigma) (fit_objective = log, the default), a quasi-likelihood chi2 with a
fixed per-bin scale (quasi_likelihood) or a Gamma-GLM deviance
(gamma_deviance), plus a Gaussian prior.

The fitted observable (fit_observable) is TALYS's exclusive channel file
(exclusive, the default: e.g. ap.tot, one ejectile followed only by gammas)
or the binary first-emission cross section from binary.tot (binary). Compare
with a RatesMC truth using binary: the truth counts every first-emitted
ejectile, including those that feed residual states which decay by a second
particle, and those are missing from ap.tot (ap.tot + (a,2p) = binary).
The best-fit rate (fit_rate_source) is TALYS's astrorate.<ejectile>
(astrorate; TALYS computes it from residual production, so it is the
exclusive rate), that rate times <sigma v>_binary / <sigma v>_exclusive from
binary.tot and ap.tot of one run (astrorate_binary_corrected, the default
with fit_observable = binary), or the Maxwellian integral of the fitted
observable (integrate).
Three optimisers are available via method = ... in [talys]:

    Powell         scipy.optimize.minimize, derivative-free (default)
    Nelder-Mead    scipy.optimize.minimize, derivative-free
    least_squares  scipy.optimize.least_squares (trust-region reflective).
                   Exploits the sum-of-squares form of the loss and usually
                   needs far fewer TALYS runs.  Its Jacobian can be evaluated
                   with several TALYS runs in parallel (lsq_workers).

Usage:
    python talys_opt_with_unc.py --input /path/to/tesseract.in
    python talys_opt_with_unc.py --input /path/to/tesseract.in \\
                                  --exp-file my_xs_data.csv
"""

import argparse
import errno
import fcntl
import glob
import os
import re
import shutil
import signal
import socket
import tempfile
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from nucres.ratesmc_output import read_ratesmc_out
from nucres.read_qvals import atomic_mass_u
from common.atomic_io import atomic_savez, exit_on_sigterm, is_environment_error

# ─────────────────────────────────────────────────────────────────────────────
# Keys in [talys] that are consumed by this script but NOT written to talys.inp.
# Everything else in [talys] is treated as a TALYS keyword → written verbatim.
# ─────────────────────────────────────────────────────────────────────────────
_SCRIPT_KEYS = frozenset({
    'method', 'maxiter', 'xtol', 'ftol', 'xatol', 'fatol',
    'exp_rel_err', 'e_fit_min', 'e_fit_max', 'exp_sigma_floor', 'prior_rel_std', 'prior_abs_floor',
    'debug_every', 'exp_file', 'output_file', 'rates_mc_file',
    'rate_xmin', 'rate_xmax', 'plot_log_y_xs', 'plot_log_y_rate',
    'talys_output_dir', 'exp_energy_frame', 'talys_xs_file', 'talys_points_per_bin', 'exp_bin_width',
    'talys_grid_step', 'fit_objective', 'fit_constraints', 'final_jacobian',
    'fit_observable', 'fit_rate_source', 'rate_integrate_emin', 'rate_integrate_emax',
    'rate_integrate_step',
    # least_squares-only settings
    'gtol', 'lsq_diff_step', 'lsq_workers',
})

# Accepted spellings of the least-squares method in tesseract.in
_LSQ_METHODS = frozenset({'least_squares', 'least-squares', 'lsq', 'trf'})

FLOOR = 1e-12
BIG   = 1e99


class TalysOutputError(RuntimeError):
    """A TALYS output the configuration requires is absent or lacks the needed
    column. Raised instead of scoring the point as a failed run: the fit must
    stop, because no parameter value can produce the output."""


class TalysKilledError(RuntimeError):
    """TALYS was killed by an external signal (EXTERNAL_KILL_SIGNALS) on every attempt.

    A signal comes from outside the run (the host's memory or process
    policy, an operator, an eviction), not from the parameter values, so the
    point is not scored as a failed run: scoring it BIG would steer the
    optimiser away from a valid region, and when every run is killed Powell
    'converges' at loss 1e99 and the best-fit run fails. The fit stops
    instead, keeps its checkpoint and evaluation log, and exits with
    EXIT_TALYS_KILLED so the job can be retried."""


class TalysEnvironmentError(TalysKilledError):
    """The host or its file systems failed under TALYS, not the parameters.

    Raised when TALYS cannot be started on every attempt (ENVIRONMENT_ERRNOS,
    or the executable that was there at the start can no longer be run), on
    an EIO/ESTALE-type OSError anywhere in a TALYS run, and when TALYS fails
    at a point where it succeeded before (see make_objective's canary). Like
    a kill it stops the fit with EXIT_TALYS_KILLED, keeping the checkpoint
    and the evaluation log."""


# A TALYS run killed by a signal is retried after each of these delays (s)
# before TalysKilledError is raised.
TALYS_KILL_RETRY_DELAYS = (10.0, 60.0, 300.0)

# Signals sent from outside the run (an eviction, an operator, a host policy,
# the OOM killer). A crash signal (SIGSEGV, SIGFPE, SIGABRT, SIGBUS, SIGILL)
# is TALYS failing at these parameters: a failed point, scored like any
# other, or a requeued job would stop at the same point for ever.
EXTERNAL_KILL_SIGNALS = frozenset({signal.SIGTERM, signal.SIGKILL, signal.SIGHUP, signal.SIGINT})

# Starting TALYS fails with one of these when its executable, found earlier,
# is on a file system that has gone away or is being replaced; before the
# executable was ever found they mean it is not installed (a failed point).
TALYS_EXEC_ERRNOS = frozenset({errno.ENOENT, errno.EACCES, errno.ENOEXEC, errno.ETXTBSY})

# 'available': TALYS has run successfully in this process, or the fit has a
# replayed evaluation log: only then is an executable that cannot be started
# (ENOENT, EACCES, ENOEXEC, ETXTBSY) the host and not a broken installation.
_TALYS_STATE = {'available': False}
# Per thread: (signal, seconds) of the last run_talys call if it ended with a
# crash signal, else None.
_LAST_CRASH = threading.local()

# After this many consecutive failed TALYS runs in a fit, the fit checks the
# host (make_objective): with a best point so far it reruns TALYS there,
# where TALYS succeeded before, and a failure there too means the host is
# broken (TalysEnvironmentError), not the parameters; with no best point
# yet, CANARY_AFTER_FAILURES consecutive instant crashes (the same crash
# signal, each under INSTANT_CRASH_SECONDS; a real evaluation takes tens of
# seconds) mean the same. A crash region with successes elsewhere stays a
# set of failed points (D4, review 5). On the cluster (C1 34Ar, 2026-12-18
# and -20) the bursts were 25, 28 and 54 crashes, each within about 1 s.
CANARY_AFTER_FAILURES = 10
INSTANT_CRASH_SECONDS = 1.0
# The end-of-fit rule (every run of a fit crashed instantly, fewer than
# CANARY_AFTER_FAILURES times) needs at least this many crashes.
CRASH_BURST_MIN = 3


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Exit status of a fit stopped by TalysKilledError (EX_TEMPFAIL: retry the
# job). tesseract.py passes it on when every failed fit exited with it.
EXIT_TALYS_KILLED = 75


# ─────────────────────────────────────────────────────────────────────────────
# Fitted observable and rate source
# ─────────────────────────────────────────────────────────────────────────────
FIT_OBSERVABLES = ('exclusive', 'binary')
RATE_SOURCES    = ('astrorate', 'integrate', 'astrorate_binary_corrected')

# binary.tot column names (TALYS parname) for each ejectile symbol.
_BINARY_COLUMNS = {'g': 'gamma', 'n': 'neutron', 'p': 'proton', 'd': 'deuteron',
                   't': 'triton', 'h': 'helium-3', 'a': 'alpha'}

# TALYS 1.95 astrorate.* temperatures (GK). The integrated rate uses the
# astrorate grid when that file exists and this list otherwise.
TALYS_ASTRO_T9 = np.array([
    0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

# N_A<sigma v> = RATE_CONSTANT / sqrt(mu T9^3) * int E sigma exp(-E/kT) dE with
# E in MeV (c.m.), sigma in barn, mu in u: the convention of the round-1A
# closure check, which reproduced astrorate.p to < 1 % at T9 >= 0.5.
RATE_CONSTANT = 3.7318e10
GK_PER_MEV    = 11.6045          # 1/k in GK/MeV
RATE_INTEGRATE_EMIN = 0.1        # MeV (exp_file frame), lowest TALYS energy for the integral
RATE_INTEGRATE_STEP = 0.05       # MeV, default grid step when talys_grid_step is unset
RATE_INTEGRATE_POINTS = 20000    # log-linear interpolation points for the trapezoid
RATE_INTEGRATE_MAX_ENERGIES = 500  # TALYS 1.95 accepts at most 600 incident energies


def fit_observable(script: dict) -> str:
    """'exclusive' (default) or 'binary', from fit_observable in [talys]."""
    value = str(script.get('fit_observable') or 'exclusive').strip().lower()
    if value not in FIT_OBSERVABLES:
        raise ValueError(f"fit_observable must be one of {FIT_OBSERVABLES}, got {value!r}")
    return value


def fit_rate_source(script: dict) -> str:
    """
    fit_rate_source in [talys]: 'astrorate', 'integrate' or
    'astrorate_binary_corrected'. Unset, it is astrorate_binary_corrected
    with fit_observable = binary and astrorate otherwise.
    """
    default = 'astrorate_binary_corrected' if fit_observable(script) == 'binary' else 'astrorate'
    value = str(script.get('fit_rate_source') or default).strip().lower()
    if value not in RATE_SOURCES:
        raise ValueError(f"fit_rate_source must be one of {RATE_SOURCES}, got {value!r}")
    return value


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class OptParam:
    """
    One parameter to optimise, parsed from the \\opt block.

    lo/hi are the bounds the optimiser uses: the line's lo hi, narrowed by a
    box= / box_abs= option or a fit_constraints preset. prior_rel/prior_abs
    are this parameter's own prior width (None: use prior_rel_std).
    """
    name:   str    # human-readable key, e.g. "rvadjust_a" or "T_13_25"
    prefix: str    # TALYS line prefix (everything before the value), e.g. "rvadjust a"
    x0:     float  # initial value
    lo:     float  # lower bound
    hi:     float  # upper bound
    prior_rel: Optional[float] = None  # width relative to max(|x0|, prior_abs_floor); 0 = no prior
    prior_abs: Optional[float] = None  # absolute width (parameter units); 0 = no prior


# ─────────────────────────────────────────────────────────────────────────────
# tesseract.in parser  (standalone — no imports from the TESSERACT package)
# ─────────────────────────────────────────────────────────────────────────────
def parse_tesseract_in(path: str) -> dict:
    """
    Parse tesseract.in into a nested {section → {key: value}} dict.
    Lines in the \\opt...\\opt block inside [talys] are stored as a list
    under sections['talys']['_opt_lines'] (inline # comments stripped).
    """
    sections: dict = {'_global': {}}
    current:  str  = '_global'
    in_opt:   bool = False
    opt_lines: list = []

    with open(path) as fh:
        for raw_line in fh:
            raw      = raw_line.rstrip('\n')
            stripped = raw.strip()

            # ── \opt block markers ────────────────────────────────────────────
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

            # ── Regular key = value lines ─────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────────────────
# Nuclear identity helpers
# ─────────────────────────────────────────────────────────────────────────────
_Z_TO_SYMBOL = {
    1:'H',  2:'He', 3:'Li', 4:'Be', 5:'B',  6:'C',  7:'N',  8:'O',
    9:'F',  10:'Ne',11:'Na',12:'Mg',13:'Al',14:'Si',15:'P', 16:'S',
    17:'Cl',18:'Ar',19:'K', 20:'Ca',21:'Sc',22:'Ti',23:'V', 24:'Cr',
    25:'Mn',26:'Fe',27:'Co',28:'Ni',29:'Cu',30:'Zn',
}
_LIGHT_PARTICLE = {(0,0):'g', (0,1):'n', (1,1):'p', (1,2):'d', (1,3):'t', (2,3):'h', (2,4):'a'}

# TALYS channelsout numbers emitted particles in this order. Radiative capture
# emits none of these particles, so its exclusive file is xs000000.tot.
_EXCLUSIVE_PARTICLES = ('n', 'p', 'd', 't', 'h', 'a')


def talys_cross_section_candidates(cfg: dict) -> List[str]:
    """Return output names in override, reaction, then exclusive-channel order.

    Exclusive files describe one emitted ejectile, or radiative capture for g;
    their creation requires the TALYS channels/filechannels output settings.
    """
    names = []
    configured_file = cfg['script'].get('talys_xs_file')
    if configured_file:
        names.append(configured_file)
    projectile, ejectile = cfg['proj'], cfg['ejec']
    if ejectile not in (*_EXCLUSIVE_PARTICLES, 'g'):
        raise ValueError(f'Unsupported TALYS ejectile: {ejectile!r}')
    names.append(f'{projectile}{ejectile}.tot')
    counts = ''.join('1' if ejectile == particle else '0' for particle in _EXCLUSIVE_PARTICLES)
    names.append(f'xs{counts}.tot')
    return names

def _particle_symbol(Z: int, A: int) -> str:
    return _LIGHT_PARTICLE.get((Z, A), _Z_TO_SYMBOL.get(Z, '?'))


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────
_OPT_OPTIONS = ('prior', 'prior_abs', 'box', 'box_abs')


def _narrow_bounds(x0: float, lo: float, hi: float, box_rel: Optional[float] = None,
                   box_abs: Optional[float] = None) -> Tuple[float, float]:
    """
    [lo, hi] intersected with x0 -/+ a half-width: box_rel * |x0| or box_abs.
    The line's lo hi stay hard limits; the box can only narrow them.
    """
    if box_rel is not None and box_abs is not None:
        raise ValueError("give box= or box_abs=, not both")
    half = box_abs if box_abs is not None else (box_rel * abs(x0) if box_rel is not None else None)
    if half is None:
        return lo, hi
    if half < 0:
        raise ValueError(f"box half-width must be >= 0, got {half}")
    if not lo <= x0 <= hi:
        raise ValueError(f"x0 = {x0} lies outside [{lo}, {hi}]; a box around it would be empty or exclude it")
    return max(lo, x0 - half), min(hi, x0 + half)


def _parse_opt_line(line: str) -> OptParam:
    """
    Parse one non-comment \\opt line.
    Format:  keyword [qualifiers...]  x0  lo  hi  [option=value ...]
    The last three tokens before any option are the numeric x0, lo, hi.

    Options (all optional; each overrides prior_rel_std / fit_constraints
    for this parameter only):
        prior=<r>      prior width r * max(|x0|, prior_abs_floor); 0 or none = no prior
        prior_abs=<w>  prior width w in the parameter's own units (e.g. MeV for E0)
        box=<r>        narrow [lo, hi] to x0 -/+ r*|x0|
        box_abs=<w>    narrow [lo, hi] to x0 -/+ w
    """
    tokens = line.split()
    options = {}
    while tokens and '=' in tokens[-1]:
        key, _, value = tokens.pop().partition('=')
        key = key.strip().lower()
        if key not in _OPT_OPTIONS:
            raise ValueError(f"Unknown \\opt option {key!r} in {line!r}; known: {', '.join(_OPT_OPTIONS)}")
        if key in options:
            raise ValueError(f"\\opt option {key!r} given twice in {line!r}")
        try:
            options[key] = 0.0 if value.strip().lower() == 'none' else float(value)
        except ValueError as exc:
            raise ValueError(f"\\opt option {key}= needs a number, got {value!r} in {line!r}") from exc
    if any('=' in t for t in tokens):
        raise ValueError(f"\\opt options (key=value) must come after x0 lo hi: {line!r}")
    if len(tokens) < 4:
        raise ValueError(
            f"\\opt line needs ≥4 tokens (keyword... x0 lo hi), got: {line!r}"
        )
    try:
        hi  = float(tokens[-1])
        lo  = float(tokens[-2])
        x0  = float(tokens[-3])
    except ValueError as exc:
        raise ValueError(
            f"Last 3 tokens of \\opt line must be numeric (x0 lo hi): {line!r}"
        ) from exc
    if 'prior' in options and 'prior_abs' in options:
        raise ValueError(f"give prior= or prior_abs=, not both: {line!r}")
    if any(options.get(k, 0.0) < 0 for k in _OPT_OPTIONS):
        raise ValueError(f"\\opt option values must be >= 0: {line!r}")
    try:
        lo, hi = _narrow_bounds(x0, lo, hi, options.get('box'), options.get('box_abs'))
    except ValueError as exc:
        raise ValueError(f"{exc}: {line!r}") from exc
    prefix_toks = tokens[:-3]
    return OptParam(
        name   = "_".join(prefix_toks),
        prefix = " ".join(prefix_toks),
        x0     = x0,
        lo     = lo,
        hi     = hi,
        prior_rel = options.get('prior'),
        prior_abs = options.get('prior_abs'),
    )


# fit_constraints = evaluator: bounds and priors an evaluator would accept,
# keyed by the TALYS keyword (first token of the \opt line, lower case).
# OMP geometry within +-15 % with a 10 % prior; level-density a and T
# within +-20 % of x0 (the TALYS/RIPL defaults) with the 1-sigma prior at
# half the box; E0 within +-1 MeV with a 0.5 MeV prior (absolute: E0 is often
# near zero, where a relative width would freeze it).
_OMP_GEOMETRY = tuple(f'{p}{w}adjust' for w in ('v', 'w', 'vd', 'wd', 'vso', 'wso') for p in ('r', 'a')) + ('rcadjust',)
FIT_CONSTRAINT_PRESETS = {
    'evaluator': {
        **{k: {'box': 0.15, 'prior': 0.10} for k in _OMP_GEOMETRY},
        'a':  {'box': 0.20, 'prior': 0.10},
        't':  {'box': 0.20, 'prior': 0.10},
        'e0': {'box_abs': 1.0, 'prior_abs': 0.5},
    },
}


def apply_fit_constraints(opt_params: List[OptParam], preset: Optional[str],
                          explicit: Optional[List[set]] = None) -> List[OptParam]:
    """
    Narrow the bounds and set the prior of each parameter from a preset.

    A parameter whose keyword the preset does not list is left as it is.
    explicit[i] names the options line i set itself (prior/prior_abs,
    box/box_abs); those win over the preset.
    """
    name = (preset or 'none').strip().lower()
    if name in ('', 'none'):
        return list(opt_params)
    if name not in FIT_CONSTRAINT_PRESETS:
        raise ValueError(f"fit_constraints must be one of none, {', '.join(FIT_CONSTRAINT_PRESETS)}; got {preset!r}")
    rules = FIT_CONSTRAINT_PRESETS[name]
    out = []
    for i, op in enumerate(opt_params):
        rule = rules.get(op.prefix.split()[0].lower())
        given = explicit[i] if explicit is not None else set()
        if rule is None:
            print(f"[fit_constraints] {op.name}: not in the {name} preset; keeping its line's bounds and prior.",
                  flush=True)
            out.append(op)
            continue
        lo, hi = op.lo, op.hi
        if not given & {'box', 'box_abs'}:
            lo, hi = _narrow_bounds(op.x0, lo, hi, rule.get('box'), rule.get('box_abs'))
        prior_rel, prior_abs = op.prior_rel, op.prior_abs
        if not given & {'prior', 'prior_abs'}:
            prior_rel, prior_abs = rule.get('prior'), rule.get('prior_abs')
        out.append(OptParam(op.name, op.prefix, op.x0, lo, hi, prior_rel, prior_abs))
    return out


def _explicit_options(line: str) -> set:
    """Names of the key=value options written on one \\opt line."""
    return {t.partition('=')[0].strip().lower() for t in line.split() if '=' in t}


def prior_widths(opt_params, prior_rel_std: float, prior_abs_floor: float) -> np.ndarray:
    """
    Prior width of each parameter; inf = no prior on it.

    prior_abs (absolute) or prior_rel * max(|x0|, prior_abs_floor) from the
    parameter's own options, else prior_rel_std * max(|x0|, prior_abs_floor);
    a width of 0 means no prior.
    """
    widths = []
    for op in opt_params:
        prior_abs = getattr(op, 'prior_abs', None)
        prior_rel = getattr(op, 'prior_rel', None)
        scale = max(abs(op.x0), prior_abs_floor)
        if prior_abs is not None:
            w = prior_abs
        elif prior_rel is not None:
            w = prior_rel * scale
        else:
            w = prior_rel_std * scale
        widths.append(w if w > 0 else np.inf)
    return np.array(widths, dtype=float)


def load_config(tesseract_path: str) -> dict:
    """
    Parse tesseract.in and return a config dict with keys:
        basics      — nuclear identity (dict from [basics])
        talys_fixed — TALYS keywords written to talys.inp (dict)
        opt_params  — list of OptParam parsed from \\opt block
        script      — optimizer / script settings (dict)
        proj, tar, A_tar, ejec, residual, A_res  — derived convenience fields
    """
    raw       = parse_tesseract_in(tesseract_path)
    basics    = raw.get('basics',  {})
    talys_sec = raw.get('talys',   {})

    talys_fixed: dict = {}
    script_cfg:  dict = {}
    for k, v in talys_sec.items():
        if k == '_opt_lines':
            continue
        if k in _SCRIPT_KEYS:
            script_cfg[k] = v
        else:
            talys_fixed[k] = v

    opt_lines = talys_sec.get('_opt_lines', [])
    opt_params: List[OptParam] = apply_fit_constraints(
        [_parse_opt_line(line) for line in opt_lines],
        script_cfg.get('fit_constraints'),
        [_explicit_options(line) for line in opt_lines],
    )

    proj     = _particle_symbol(int(basics['projectile_Z']), int(basics['projectile_A']))
    tar      = _Z_TO_SYMBOL.get(int(basics['target_Z']),   '?')
    ejec     = _particle_symbol(int(basics['ejectile_Z']), int(basics['ejectile_A']))
    residual = _Z_TO_SYMBOL.get(int(basics['residual_Z']), '?')

    # TALYS takes, and tabulates cross sections against, the projectile LAB energy.
    # TESSERACT's integrated cross sections are in the centre-of-mass frame,
    # so energies are converted on the way into TALYS and back out of it.
    m_proj = atomic_mass_u(int(basics['projectile_Z']), int(basics['projectile_A']))
    m_targ = atomic_mass_u(int(basics['target_Z']), int(basics['target_A']))
    frame  = script_cfg.get('exp_energy_frame', 'cm').strip().lower()
    if frame not in ('cm', 'lab'):
        raise ValueError(f"exp_energy_frame must be 'cm' or 'lab', got {frame!r}")
    # Multiply an exp_file energy by this to get the TALYS (lab) energy.
    exp_to_lab = (m_targ + m_proj) / m_targ if frame == 'cm' else 1.0

    # Fail at start-up, not after the first TALYS run, on an invalid choice.
    observable = fit_observable(script_cfg)
    rate_source = fit_rate_source(script_cfg)
    if os.path.basename(str(script_cfg.get('talys_xs_file', ''))) == 'binary.tot':
        # The exclusive reader takes column 2, which in binary.tot is gamma:
        # it would silently fit (a,g). binary.tot is read by column name.
        raise ValueError("talys_xs_file = binary.tot would read its gamma column; "
                         "set fit_observable = binary instead")
    if observable == 'binary' and script_cfg.get('talys_xs_file'):
        raise ValueError("talys_xs_file selects an exclusive-channel file; it cannot be "
                         "combined with fit_observable = binary (which reads binary.tot)")
    if observable == 'binary' or rate_source == 'astrorate_binary_corrected':
        if str(talys_fixed.get('filetotal', 'y')).strip().lower().startswith('n'):
            raise ValueError(f"fit_observable = {observable} with fit_rate_source = {rate_source} "
                             "reads binary.tot, which TALYS only writes with filetotal y; "
                             "remove 'filetotal n' from [talys]")

    return {
        'basics':      basics,
        'talys_fixed': talys_fixed,
        'opt_params':  opt_params,
        'script':      script_cfg,
        'proj':        proj,
        'tar':         tar,
        'A_tar':       int(basics['target_A']),
        'ejec':        ejec,
        'residual':    residual,
        'A_res':       int(basics['residual_A']),
        '_exp_to_lab': exp_to_lab,
        # Multiply an exp_file energy by this to get the c.m. energy.
        '_exp_to_cm':  exp_to_lab * m_targ / (m_targ + m_proj),
        # Reduced mass (u) for the Maxwellian rate integral.
        '_mu_u':       m_proj * m_targ / (m_proj + m_targ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# TALYS I/O helpers
# ─────────────────────────────────────────────────────────────────────────────
def write_talys_files(
    workdir:    str,
    opt_values: np.ndarray,
    cfg:        dict,
    astro:      str = "n",
    astrogs:    str = "n",
) -> str:
    """
    Write energies.txt and talys.inp to workdir.

    talys.inp contains in order:
      1. Nuclear identity (projectile / element / mass) from [basics]
      2. Energy file reference
      3. Fixed TALYS keywords from [talys] key=value pairs
      4. Optimisation parameters with their current values
      5. astro / astrogs runtime flags

    Returns the path to the written input file.
    """
    energies_path = os.path.join(workdir, "energies.txt")
    with open(energies_path, "w") as fh:
        energies = cfg.get('_talys_E_cm', cfg['_x_exp'])
        for e in np.asarray(energies, dtype=float) * cfg['_exp_to_lab']:
            fh.write(f"{e:.10g}\n")

    inp_path = os.path.join(workdir, "talys.inp")
    lines = []

    # A job environment can select a local structure database without editing
    # a shared configuration. Emit one path so TALYS cannot override it later
    # with a second strucpath line from the fixed configuration keywords.
    structure_path = os.environ.get('TALYS_STRUCPATH')
    if structure_path:
        lines.append(f'strucpath {structure_path}\n')

    # Nuclear identity
    lines.append(f"projectile {cfg['proj']}\n")
    lines.append(f"element    {cfg['tar']}\n")
    lines.append(f"mass       {cfg['A_tar']}\n")
    # TALYS runs in workdir and limits input-line length. A relative filename
    # avoids truncating an otherwise valid energy file in a long scratch path.
    lines.append("energy     energies.txt\n")

    # Fixed TALYS keywords
    for key, val in cfg['talys_fixed'].items():
        if key == 'strucpath' and structure_path:
            continue
        lines.append(f"{key} {val}\n")
    # binary.tot is written only with filetotal y. TALYS sets it by default for
    # more than one incident energy, but not for a single energy.
    wants_binary = fit_observable(cfg.get('script', {})) == 'binary' or cfg.get('_request_binary')
    if wants_binary and 'filetotal' not in cfg['talys_fixed']:
        lines.append("filetotal y\n")

    # Optimisation parameters (prefix carries keyword + qualifiers)
    for op, val in zip(cfg['opt_params'], opt_values):
        lines.append(f"{op.prefix} {val}\n")

    # Astro flags (runtime, not from config)
    lines.append(f"astro   {astro}\n")
    lines.append(f"astrogs {astrogs}\n")

    with open(inp_path, "w") as fh:
        fh.writelines(lines)

    return inp_path


def _talys_start_failed(exc: OSError) -> bool:
    """True if TALYS could not be started because of the host, not the installation."""
    return is_environment_error(exc) or (exc.errno in TALYS_EXEC_ERRNOS
                                         and _TALYS_STATE['available'])


def run_talys(workdir: str, inp_path: str, verbose: bool = False) -> bool:
    """Run TALYS in workdir, reading from inp_path. Returns True on success.

    A run killed by an external signal (EXTERNAL_KILL_SIGNALS), or that
    could not be started because of the host (_talys_start_failed: EIO,
    ESTALE, ..., or ENOENT/EACCES/ENOEXEC/ETXTBSY for an executable found
    earlier), is retried after each TALYS_KILL_RETRY_DELAYS delay; if every
    attempt fails so, TalysKilledError or TalysEnvironmentError is raised
    (see there), as for any other ENVIRONMENT_ERRNOS OSError here. Any other
    failure, a crash signal included, returns False: a failed point.
    """
    _LAST_CRASH.value = None
    try:
        inputs = set(os.listdir(workdir))     # what a retry starts from
        for attempt, delay in enumerate((*TALYS_KILL_RETRY_DELAYS, None), start=1):
            with open(inp_path, "rb") as fin:
                started = time.monotonic()
                try:
                    p = subprocess.run(
                        ["talys"],
                        cwd=workdir,
                        stdin=fin,
                        capture_output=True,
                        text=True,
                    )
                except OSError as exc:
                    if not _talys_start_failed(exc):
                        raise
                    p, start_error = None, exc
            if p is None:
                print(f"[TALYS] {_now()} could not start TALYS: {start_error} (attempt {attempt})",
                      flush=True)
                if delay is None:
                    raise TalysEnvironmentError(
                        f"TALYS could not be started on all {attempt} attempts in {workdir} "
                        f"({start_error})") from start_error
            else:
                if p.returncode == 0:
                    _TALYS_STATE['available'] = True
                if p.returncode >= 0 or -p.returncode not in EXTERNAL_KILL_SIGNALS:
                    break
                tail = p.stdout.strip().splitlines()[-1:] if p.stdout else []
                print(f"[TALYS] {_now()} killed by signal {-p.returncode} (attempt {attempt}); "
                      f"last output line: {tail[0].strip() if tail else '(none)'}", flush=True)
                if delay is None:
                    raise TalysKilledError(
                        f"TALYS was killed by signal {-p.returncode} on all {attempt} attempts in {workdir}")
            for name in os.listdir(workdir):     # start the retry from the input files only
                if name not in inputs:
                    path = os.path.join(workdir, name)
                    if os.path.isdir(path):
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        try:
                            os.remove(path)
                        except OSError:
                            pass
            time.sleep(delay)
        if p.returncode != 0:
            if p.returncode < 0:
                _LAST_CRASH.value = (-p.returncode, time.monotonic() - started)
            print(f"[TALYS] {_now()} FAILED (returncode={p.returncode})", flush=True)
            if p.stdout.strip():
                print(f"[TALYS] stdout:\n{p.stdout.strip()}", flush=True)
            if p.stderr.strip():
                print(f"[TALYS] stderr:\n{p.stderr.strip()}", flush=True)
            return False
        if verbose:
            print(f"[TALYS] returncode=0", flush=True)
            if p.stdout.strip():
                print(f"[TALYS] stdout:\n{p.stdout.strip()}", flush=True)
            files = os.listdir(workdir)
            print(f"[TALYS] files in workdir: {sorted(files)}", flush=True)
        return True
    except TalysKilledError:
        raise
    except OSError as exc:
        if is_environment_error(exc):
            raise TalysEnvironmentError(f"TALYS run in {workdir} failed: {exc}") from exc
        if isinstance(exc, FileNotFoundError):
            print("[TALYS] ERROR: 'talys' executable not found on PATH.", flush=True)
        else:
            print(f"[TALYS] ERROR: {exc}", flush=True)
        return False
    except Exception as exc:
        print(f"[TALYS] ERROR: {exc}", flush=True)
        return False


def read_ap_tot(workdir: str, cfg: Optional[dict] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Read the configured cross section as (lab energy in MeV, sigma in mb).

    The legacy function name and ap.tot default are retained for callers without
    a configuration. Missing or invalid outputs return None with a diagnostic.
    An invalid preferred file does not fall back to a different calculation.
    """
    names = talys_cross_section_candidates(cfg) if cfg is not None else ['ap.tot']
    path = None
    for name in names:
        candidate = os.path.join(workdir, name)
        if os.path.isfile(candidate):
            path = candidate
            break
    if path is None:
        print(f"[TALYS] Missing cross-section output in {workdir}; expected one of {names}.", flush=True)
        return None
    if cfg is not None and cfg['script'].get('talys_xs_file') and path != os.path.join(workdir, names[0]):
        print(f"[TALYS] Configured cross-section file {names[0]} is absent; reading {path}.", flush=True)
    try:
        df = pd.read_csv(path, sep=r"\s+", comment="#", header=None)
        x  = df.iloc[:, 0].to_numpy(dtype=float)
        y  = df.iloc[:, 1].to_numpy(dtype=float)
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            raise ValueError('nonfinite energy or cross section')
        return x, y
    except Exception as exc:
        if is_environment_error(exc):
            raise TalysEnvironmentError(f"reading {path}: {exc}") from exc
        print(f"[TALYS] Invalid cross-section output {path}: {exc}", flush=True)
        return None


def _binary_header(path: str) -> List[str]:
    """Column names from binary.tot's last '#' line before the data ('E', 'gamma', ...)."""
    header = None
    with open(path) as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith('#'):
                break
            words = stripped.lstrip('#').split()
            if words and words[0] == 'E':
                header = words
    if header is None:
        raise TalysOutputError(f"{path} has no '#    E  gamma  neutron ...' column header")
    return header


def read_binary_tot(workdir: str, cfg: dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Read the binary (first-emission) cross section of cfg's ejectile from binary.tot.

    Returns (lab energy in MeV, sigma in mb). The column is found by its
    header name (TALYS parname: proton for p, alpha for a, ...), not by
    position. A missing binary.tot, header or column raises TalysOutputError,
    since every parameter value would fail the same way; unreadable or
    nonfinite values return None, scored as a failed TALYS run like ap.tot.
    """
    path = os.path.join(workdir, 'binary.tot')
    if not os.path.isfile(path):
        raise TalysOutputError(
            f"fit_observable = binary, but TALYS wrote no binary.tot in {workdir}. TALYS writes it "
            "with filetotal y (set automatically unless [talys] sets filetotal).")
    column = _BINARY_COLUMNS.get(cfg['ejec'])
    if column is None:
        raise ValueError(f"Unsupported TALYS ejectile for binary.tot: {cfg['ejec']!r}")
    header = _binary_header(path)
    if column not in header:
        raise TalysOutputError(f"{path} has no {column!r} column; its header is {header}")
    index = header.index(column)
    try:
        df = pd.read_csv(path, sep=r"\s+", comment="#", header=None)
        if df.shape[1] != len(header):
            raise ValueError(f'{df.shape[1]} columns for a {len(header)}-column header')
        x = df.iloc[:, 0].to_numpy(dtype=float)
        y = df.iloc[:, index].to_numpy(dtype=float)
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            raise ValueError('nonfinite energy or cross section')
        return x, y
    except Exception as exc:
        if is_environment_error(exc):
            raise TalysEnvironmentError(f"reading {path}: {exc}") from exc
        print(f"[TALYS] Invalid cross-section output {path}: {exc}", flush=True)
        return None


def read_channel_xs(workdir: str, cfg: dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The fitted observable in the TALYS lab frame: read_ap_tot (exclusive) or read_binary_tot."""
    if fit_observable(cfg.get('script', {})) == 'binary':
        return read_binary_tot(workdir, cfg)
    return read_ap_tot(workdir, cfg)


def read_astrorate(workdir: str, cfg: Optional[dict] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Read astrorate.<ejectile> as (temperature in GK, rate in cm^3 mol^-1 s^-1).

    Calls without a configuration retain the astrorate.p default. Missing or
    invalid output returns None; another ejectile's rate is never substituted.
    """
    ejectile = cfg['ejec'] if cfg is not None else 'p'
    path = os.path.join(workdir, f'astrorate.{ejectile}')
    if not os.path.exists(path):
        print(f"[TALYS] Missing reaction-rate output {path}.", flush=True)
        return None
    try:
        df = pd.read_csv(path, sep=r"\s+", comment="#", header=None)
        x  = df.iloc[:, 0].to_numpy(dtype=float)
        y  = df.iloc[:, 1].to_numpy(dtype=float)
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            raise ValueError('nonfinite temperature or reaction rate')
        return x, y
    except Exception as exc:
        if is_environment_error(exc):
            raise TalysEnvironmentError(f"reading {path}: {exc}") from exc
        print(f"[TALYS] Invalid reaction-rate output {path}: {exc}", flush=True)
        return None


def read_ratesmc_file(path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Read a RatesMC .out file; returns (T9, median rate) or None."""
    if not os.path.exists(path):
        return None
    try:
        table = read_ratesmc_out(path)
    except (OSError, ValueError):
        return None
    return table["T9"], table["median"]


def _cleanup_workdir(path: str, retries: int = 5, delay: float = 0.2) -> None:
    """
    Remove a TALYS scratch workdir, tolerating condor/NFS scratch races where
    a file TALYS just closed briefly isn't visible to rmtree's directory
    listing and then reappears before the final rmdir (OSError: Directory
    not empty). Retries a few times before giving up and leaving it behind,
    rather than crashing a long-running optimisation.
    """
    for attempt in range(retries):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == retries - 1:
                print(f"[TALYS] WARNING: could not remove scratch dir {path} "
                      f"after {retries} attempts; leaving it behind.", flush=True)
                return
            time.sleep(delay)


def _ap_tot_in_exp_frame(xy, cfg: dict):
    """Convert channel cross-section energies from lab to the exp_file frame."""
    if xy is None:
        return None
    x, y = xy
    return x / cfg['_exp_to_lab'], y


def run_talys_get_xs(
    opt_values: np.ndarray, cfg: dict
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Run TALYS and return the channel cross section in the exp_file energy frame."""
    wd = tempfile.mkdtemp(prefix="talys_xs_")
    try:
        inp = write_talys_files(wd, opt_values, cfg, astro="n", astrogs="n")
        return _ap_tot_in_exp_frame(read_channel_xs(wd, cfg), cfg) if run_talys(wd, inp) else None
    finally:
        _cleanup_workdir(wd)


def run_talys_get_rate(
    opt_values: np.ndarray, cfg: dict
) -> Tuple[Optional[Tuple], Optional[Tuple]]:
    """Run TALYS (astro=y) and return (rate, channel cross section), either optional."""
    wd = tempfile.mkdtemp(prefix="talys_rate_")
    try:
        inp = write_talys_files(wd, opt_values, cfg, astro="y", astrogs="y")
        if not run_talys(wd, inp):
            return None, None
        try:
            xs = read_channel_xs(wd, cfg)
        except TalysOutputError:
            # TALYS writes no cross-section files with astro y, so binary.tot
            # is expected to be absent here; this σ is not used for the fit.
            xs = None
        return read_astrorate(wd, cfg), _ap_tot_in_exp_frame(xs, cfg)
    finally:
        _cleanup_workdir(wd)


# ─────────────────────────────────────────────────────────────────────────────
# Rate from the Maxwellian integral of the fitted cross section
# ─────────────────────────────────────────────────────────────────────────────
def maxwellian_rate(e_cm, sigma_mb, t9, mu: float, n_points: int = RATE_INTEGRATE_POINTS,
                    e_ref: float = 0.0):
    """
    N_A<sigma v> (cm^3 mol^-1 s^-1) at each T9 from sigma (mb) at c.m.
    energies e_cm (MeV), and the fraction of the integral an energy above the
    grid would add if sigma stayed at its last value.

    The round-1A closure convention: ln(sigma) is interpolated linearly in E
    onto n_points energies from the first grid energy (at least 1 keV) to the
    last; sigma is zero below the first positive value, and zeros between
    positive values are bridged; the trapezoid rule integrates
    E sigma exp(-E/kT). Nothing below the grid is added, so the rate is low
    wherever the Gamow window reaches below the first positive sigma.
    Fewer than two positive values give NaN. With e_ref > 0 every rate is
    multiplied by exp(e_ref/kT): use it, with the same e_ref, only for a
    ratio of two rates, which then cannot underflow at low T9.
    """
    from scipy.integrate import trapezoid

    e = np.asarray(e_cm, dtype=float)
    y = np.asarray(sigma_mb, dtype=float)
    t9 = np.atleast_1d(np.asarray(t9, dtype=float))
    ok = np.isfinite(e) & np.isfinite(y)
    e, y = e[ok], y[ok]
    order = np.argsort(e)
    e, y = e[order], y[order]
    positive = y > 0.0
    if positive.sum() < 2:
        return np.full(len(t9), np.nan), np.full(len(t9), np.nan)
    fine = np.linspace(max(e[0], 1e-3), e[-1], int(n_points))
    log_sigma = np.interp(fine, e[positive], np.log(y[positive]), left=-np.inf,
                          right=np.log(y[positive][-1]))
    sigma_b = np.exp(log_sigma) * 1e-3
    rate = np.empty(len(t9))
    tail = np.empty(len(t9))
    with np.errstate(over='ignore', under='ignore'):
        for i, t in enumerate(t9):
            kt = t / GK_PER_MEV
            body = trapezoid(fine * sigma_b * np.exp(-(fine - e_ref) / kt), fine)
            # int_Emax^inf E exp(-E/kT) dE = kT (Emax + kT) exp(-Emax/kT)
            above = sigma_b[-1] * kt * (fine[-1] + kt) * np.exp(-(fine[-1] - e_ref) / kt)
            rate[i] = RATE_CONSTANT / np.sqrt(mu * t ** 3) * body
            tail[i] = above / (body + above) if body + above > 0.0 else 0.0
    return rate, tail


def integration_energies(cfg: dict) -> np.ndarray:
    """
    Energies (exp_file frame, like the data and talys_grid_step) for the
    integration run: the fitted TALYS grid extended down to
    rate_integrate_emin (default 0.1 MeV), spaced rate_integrate_step
    (default talys_grid_step, else 0.05 MeV), up to rate_integrate_emax
    (default the top of the fitted grid).
    """
    script = cfg['script']
    fitted = np.asarray(cfg['_talys_E_cm'] if '_talys_E_cm' in cfg else cfg['_x_exp'], dtype=float)
    lo = float(script.get('rate_integrate_emin') or RATE_INTEGRATE_EMIN)
    hi = float(script.get('rate_integrate_emax') or np.max(fitted))
    step = float(script.get('rate_integrate_step') or script.get('talys_grid_step')
                 or RATE_INTEGRATE_STEP)
    if not (0.0 < lo < hi) or step <= 0.0:
        raise ValueError(f"invalid integration grid: {lo:g}-{hi:g} MeV, step {step:g} MeV")
    n = max(int(np.ceil((hi - lo) / step - 1e-9)), 1)
    # A finer step than TALYS can take is widened to fit its energy limit.
    n = min(n, RATE_INTEGRATE_MAX_ENERGIES - 1)
    return np.linspace(lo, hi, n + 1)


def run_talys_integration_xs(opt_values: np.ndarray, cfg: dict):
    """
    TALYS (astro n) at opt_values on integration_energies, asking for
    binary.tot as well. Returns None if TALYS failed, else
    {'energy': exp-frame energies, 'exclusive': ap.tot sigma or None,
    'binary': binary.tot sigma or None}, both observables from this one run.
    A missing or unreadable file gives None for that observable (with the
    reason under 'binary_error' for binary.tot).
    """
    run_cfg = dict(cfg)
    run_cfg['_talys_E_cm'] = integration_energies(cfg)
    run_cfg['_request_binary'] = True
    wd = tempfile.mkdtemp(prefix="talys_int_")
    try:
        inp = write_talys_files(wd, opt_values, run_cfg, astro="n", astrogs="n")
        if not run_talys(wd, inp):
            return None
        out = {'energy': None, 'exclusive': None, 'binary': None, 'binary_error': None}
        for name, reader in (('exclusive', read_ap_tot), ('binary', read_binary_tot)):
            try:
                xy = _ap_tot_in_exp_frame(reader(wd, cfg), cfg)
            except TalysOutputError as exc:
                out['binary_error'] = str(exc)
                xy = None
            if xy is None:
                continue
            if out['energy'] is None:
                out['energy'] = np.asarray(xy[0], dtype=float)
            elif len(xy[0]) != len(out['energy']) or not np.allclose(xy[0], out['energy']):
                out['binary_error'] = f"ap.tot and binary.tot energies differ in {wd}"
                out['binary'] = None
                continue
            out[name] = np.asarray(xy[1], dtype=float)
        return out
    finally:
        _cleanup_workdir(wd)


def binary_correction_factor(rate_binary, rate_exclusive):
    """
    <sigma v>_binary / <sigma v>_exclusive per temperature. Where both
    integrals vanish (far below the Gamow window of the grid) the factor is
    1, since the exclusive and binary cross sections coincide at low energy;
    a zero exclusive integral with a nonzero binary one gives NaN.
    """
    b = np.asarray(rate_binary, dtype=float)
    e = np.asarray(rate_exclusive, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        factor = np.where(e > 0.0, b / e, np.nan)
    return np.where((e == 0.0) & (b == 0.0), 1.0, factor)


def integrated_rate_record(opt_values: np.ndarray, cfg: dict, astro=None):
    """
    Rates from one integration run at opt_values (see run_talys_integration_xs),
    on the astrorate temperatures (TALYS_ASTRO_T9 without them).

    Returns (T9, info). info holds the npz fields (any may be absent when an
    input is missing):
      fit_rate_integrated        Maxwellian integral of the fitted observable;
      fit_rate_integrated_tail   the part missing above the grid if sigma
                                 stayed at its last value;
      fit_rate_binary_factor     <sigma v>_binary / <sigma v>_exclusive, both
                                 integrated the same way from binary.tot and
                                 ap.tot of this run, from the first energy
                                 where both are positive and scaled by
                                 exp(E_lo/kT), so the low-T integration error
                                 cancels and the ratio cannot underflow;
      fit_rate_binary_factor_tail  the larger of the two integrals' parts
                                 missing above the grid (the factor is
                                 truncated there);
      fit_rate_binary_factor_ok  False if the factor is not finite at some
                                 T9; then no corrected rate is given;
      fit_rate_binary_corrected  astrorate x fit_rate_binary_factor: TALYS's
                                 residual-production (exclusive) rate turned
                                 into the binary (first-emission) rate;
      rate_integrate_emin/emax   integration limits (c.m. MeV);
      x_xs_integrate, y_xs_integrate, y_xs_integrate_exclusive,
      y_xs_integrate_binary      the integrated cross sections (exp frame).
    """
    t9 = np.asarray(astro[0], dtype=float) if astro is not None else TALYS_ASTRO_T9.copy()
    out = run_talys_integration_xs(opt_values, cfg)
    if out is None or out['energy'] is None:
        print("\nWARNING: TALYS failed on the integration grid; no integrated rate.", flush=True)
        return t9, {}
    energies = out['energy']
    e_cm = energies * cfg['_exp_to_cm']
    info = {'rate_integrate_emin': float(e_cm[0]), 'rate_integrate_emax': float(e_cm[-1]),
            'x_xs_integrate': energies}
    rates = {}
    for name in ('exclusive', 'binary'):
        if out[name] is not None:
            info[f'y_xs_integrate_{name}'] = out[name]
            rates[name] = maxwellian_rate(e_cm, out[name], t9, cfg['_mu_u'])
    observable = fit_observable(cfg['script'])
    if observable in rates:
        info['y_xs_integrate'] = out[observable]
        info['fit_rate_integrated'], info['fit_rate_integrated_tail'] = rates[observable]
    elif out['binary_error']:
        print(f"\nWARNING: {out['binary_error']}", flush=True)
    if 'exclusive' in rates and 'binary' in rates:
        # Integrate both from the first energy where both are positive (xseps
        # can zero one and not the other at the bottom, which would blow the
        # low-T9 ratio up by exp(dE/kT)), each scaled by exp(E_lo/kT) so the
        # ratio cannot underflow.
        both = (out['exclusive'] > 0.0) & (out['binary'] > 0.0)
        start = int(np.argmax(both)) if np.any(both) else 0
        e_ref = float(e_cm[start])
        scaled = {name: maxwellian_rate(e_cm[start:], out[name][start:], t9, cfg['_mu_u'], e_ref=e_ref)
                  for name in ('exclusive', 'binary')}
        factor = binary_correction_factor(scaled['binary'][0], scaled['exclusive'][0])
        info['fit_rate_binary_factor'] = factor
        # Above the integration grid the factor is truncated (excl/binary keeps falling).
        info['fit_rate_binary_factor_tail'] = np.maximum(scaled['binary'][1], scaled['exclusive'][1])
        info['fit_rate_binary_factor_ok'] = bool(np.all(np.isfinite(factor)))
        if not info['fit_rate_binary_factor_ok']:
            print(f"\nWARNING: binary/exclusive factor is not finite at T9 "
                  f"{np.asarray(t9)[~np.isfinite(factor)]}; no corrected rate.", flush=True)
        elif astro is not None:
            info['fit_rate_binary_corrected'] = np.asarray(astro[1], dtype=float) * factor
    elif out['binary_error']:
        print(f"\nWARNING: no binary correction factor: {out['binary_error']}", flush=True)
    return t9, info


# npz key of the primary rate (copied into x_rate / y_best_rate) per fit_rate_source.
RATE_PRIMARY = {'astrorate': 'fit_rate_astro', 'integrate': 'fit_rate_integrated',
                'astrorate_binary_corrected': 'fit_rate_binary_corrected'}
RATE_LABELS  = {'astrorate': 'TALYS best-fit rate (exclusive)',
                'integrate': 'Integrated best-fit cross section',
                'astrorate_binary_corrected': 'TALYS rate x binary/exclusive'}


def observable_description(cfg: dict) -> str:
    """The TALYS output the fit reads, e.g. 'binary.tot column proton' or 'ap.tot'."""
    ejectile = cfg.get('ejec', '?')
    if fit_observable(cfg.get('script', {})) == 'binary':
        return f"binary.tot column {_BINARY_COLUMNS.get(ejectile, ejectile)}"
    try:
        return talys_cross_section_candidates(cfg)[0]
    except (KeyError, ValueError):
        return 'exclusive channel file'


def best_fit_rates(opt_values: np.ndarray, cfg: dict):
    """
    The best-fit rate per fit_rate_source: (T9, rate, info), empty arrays
    when it could not be computed.

    TALYS's astrorate.<ejectile> (residual production, i.e. the exclusive
    rate) is computed in every mode and saved as x_rate_astro /
    fit_rate_astro. The integrate and astrorate_binary_corrected modes also
    run TALYS once on the integration grid and save every rate
    integrated_rate_record gives, whichever is primary.
    astrorate_binary_corrected needs astrorate, binary.tot and a finite
    factor; without them it warns and returns no primary rate, so the fit
    is saved with an empty rate that --fix-missing-rates can recover.
    """
    source = fit_rate_source(cfg['script'])
    astro, _ = run_talys_get_rate(opt_values, cfg)
    if astro is None:
        print(f"\nWARNING: TALYS failed to produce astrorate.{cfg['ejec']} at best fit.")
    empty = (np.array([]), np.array([]))
    x_astro, y_astro = astro if astro is not None else empty
    info = {'x_rate_astro': x_astro, 'fit_rate_astro': y_astro}
    if source == 'astrorate':
        return x_astro, y_astro, info
    t9, extra = integrated_rate_record(opt_values, cfg, astro)
    info.update(extra)
    if (source == 'astrorate_binary_corrected' and astro is not None
            and 'fit_rate_binary_corrected' not in extra):
        print("\nWARNING: fit_rate_source = astrorate_binary_corrected needs a finite factor from "
              "binary.tot and ap.tot of the integration run; saving the fit without a primary "
              "rate (recover it with --fix-rates).", flush=True)
        return np.array([]), np.array([]), info
    primary = info.get(RATE_PRIMARY[source])
    if primary is None or not len(primary):
        return np.array([]), np.array([]), info
    return t9, np.asarray(primary, dtype=float), info


def _low_precision_warning(cfg: dict) -> Optional[str]:
    """A warning when xseps would zero the low-energy cross section the integral needs."""
    try:
        xseps = float(cfg['talys_fixed'].get('xseps', '1e-7'))
    except ValueError:
        return None
    if xseps > 1e-15:
        return (f"fit_rate_source = {fit_rate_source(cfg['script'])} with xseps = {xseps:g} mb: TALYS "
                "sets smaller cross sections to zero, so integrated rates are low at low T9. "
                "astro y uses 1e-17; set xseps 1.e-20 in [talys].")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Comparing TALYS to bin-averaged data on the same footing
# ─────────────────────────────────────────────────────────────────────────────
def read_exp_table(path: str) -> np.ndarray:
    """
    Numeric rows (E, sigma[, d_sigma]) of a data file.

    '#' lines are comments. A leading non-numeric line (a column header
    without '#') is skipped. Step 2's integrated-cross-section files have
    only a '#'-prefixed header, so pd.read_csv(path, comment='#') -- with
    no explicit header=None -- took the FIRST DATA ROW as the column names
    instead, silently dropping the lowest-energy bin from every fit.
    """
    df = pd.read_csv(path, comment="#", header=None)
    first = pd.to_numeric(df.iloc[0], errors="coerce")
    if first.isna().any():
        df = df.iloc[1:]
    return df.apply(pd.to_numeric).to_numpy(dtype=float)


def exp_bin_width(exp_file: str, x_exp: np.ndarray, script: dict) -> float:
    """
    Width (MeV) of the data bins: exp_bin_width in [talys], else the 'dE='
    in the integrated file's header, else '_dE_<w>' in its name, else the
    median spacing of the bin centres.
    """
    if script.get('exp_bin_width'):
        return float(script['exp_bin_width'])
    try:
        with open(exp_file) as fh:
            m = re.search(r'dE\s*=\s*([0-9.eE+-]+)', fh.readline())
        if m:
            return float(m.group(1))
    except OSError:
        pass
    m = re.search(r'_dE_([0-9.]+?)(?:_|\.csv|$)', os.path.basename(exp_file))
    if m:
        return float(m.group(1))
    return float(np.median(np.diff(np.sort(x_exp))))


def talys_bin_grid(x_centres: np.ndarray, width: float, n_per_bin: int):
    """
    Gauss-Legendre energies inside each bin [c - w/2, c + w/2] and weights
    that average over the bin (they sum to 1 per bin). Interior nodes mean
    adjacent bins never share an energy. n_per_bin = 1 is the bin centre.
    """
    nodes, weights = np.polynomial.legendre.leggauss(int(n_per_bin))
    E = (np.asarray(x_centres, dtype=float)[:, None] + 0.5 * width * nodes[None, :]).ravel()
    return E, weights / 2.0


def talys_bin_average(y_sub: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Bin averages from TALYS values at talys_bin_grid energies."""
    return np.asarray(y_sub, dtype=float).reshape(-1, len(weights)) @ weights


def talys_fixed_grid(nodes: np.ndarray, step: float) -> np.ndarray:
    """
    Uniform energies from the lowest to the highest bin quadrature node,
    spaced at most `step` MeV apart (talys_grid_step). TALYS runs here once
    per evaluation, whatever the data bin width.
    """
    lo, hi = float(np.min(nodes)), float(np.max(nodes))
    n = max(int(np.ceil((hi - lo) / float(step) - 1e-9)), 1)
    return np.linspace(lo, hi, n + 1)


def interp_cross_section(E_grid: np.ndarray, y_grid: np.ndarray, E: np.ndarray) -> np.ndarray:
    """
    TALYS cross section interpolated from E_grid to E (MeV, E > 0).

    ln(sigma) is interpolated linearly in E^-1/2: below the Coulomb barrier
    sigma ~ exp(-2 pi eta)/E with eta proportional to E^-1/2, so this removes
    the dominant curvature that linear interpolation in E would miss on a
    coarse grid. Where a neighbouring value is zero (below a threshold),
    sigma itself is interpolated linearly instead.
    """
    Eg = np.asarray(E_grid, dtype=float)
    yg = np.asarray(y_grid, dtype=float)
    E = np.asarray(E, dtype=float)
    i = np.clip(np.searchsorted(Eg, E, side="right") - 1, 0, len(Eg) - 2)
    u0, u1 = Eg[i] ** -0.5, Eg[i + 1] ** -0.5
    t = (E ** -0.5 - u0) / (u1 - u0)
    y0, y1 = yg[i], yg[i + 1]
    positive = (y0 > 0.0) & (y1 > 0.0)
    l0 = np.log(np.where(positive, y0, 1.0))
    l1 = np.log(np.where(positive, y1, 1.0))
    return np.where(positive, np.exp(l0 + t * (l1 - l0)), np.maximum(y0 + t * (y1 - y0), 0.0))


# Gauss-Legendre nodes per bin when talys_points_per_bin is unset. With
# talys_grid_step TALYS runs once on the fixed grid and is only interpolated
# to the nodes, so 20 nodes cost no extra TALYS energies and average a 2 MeV
# sub-barrier bin to < 0.1 % (3 nodes: low by x0.4-0.9 for a first bin of
# 0.1-2.1 MeV). Without a grid every node is a TALYS energy, so the old 3
# stays there: 20 would multiply the TALYS energies by 7 and can exceed the
# number of incident energies TALYS accepts.
POINTS_PER_BIN_GRID = 20
POINTS_PER_BIN_NO_GRID = 3


def default_points_per_bin(grid_step: Optional[float]) -> int:
    """talys_points_per_bin default: 20 on a fixed TALYS grid, 3 without one."""
    return POINTS_PER_BIN_GRID if grid_step else POINTS_PER_BIN_NO_GRID


def configure_talys_energies(cfg: dict, x_centres: np.ndarray, width: float,
                             n_per_bin: int, grid_step: Optional[float] = None) -> str:
    """
    Choose where TALYS runs and how it is averaged over the data bins.

    Without grid_step, TALYS runs at n_per_bin Gauss-Legendre energies in
    every bin (bin centres for n_per_bin = 1). With grid_step (MeV), it runs
    once on a fixed grid of that spacing and is interpolated to the same
    per-bin nodes, so the cost of an evaluation no longer grows as the bins
    get narrower. Sets the cfg entries read by write_talys_files and
    talys_to_bins; returns a description for the log.
    """
    if grid_step:
        nodes, weights = talys_bin_grid(x_centres, width, n_per_bin)
        cfg['_talys_grid'] = talys_fixed_grid(nodes, grid_step)
        cfg['_talys_E_cm'] = cfg['_talys_grid']
        cfg['_bin_nodes'] = nodes
        cfg['_bin_weights'] = weights
        return (f"on a fixed {grid_step:g} MeV grid ({len(cfg['_talys_grid'])} energies), "
                f"averaged over {n_per_bin} point(s) per bin")
    if n_per_bin > 1:
        nodes, weights = talys_bin_grid(x_centres, width, n_per_bin)
        cfg['_talys_E_cm'] = nodes
        cfg['_bin_weights'] = weights
    return f"at {n_per_bin} point(s) per bin"


def talys_to_bins(y_t: np.ndarray, cfg: dict, n_bins: int) -> Optional[np.ndarray]:
    """
    Bin averages of raw TALYS cross sections, or None if TALYS returned a
    different number of energies than it was given.

    Three layouts, set up in main():
      fixed grid  (cfg['_talys_grid']): interpolate to each bin's quadrature
                  nodes (cfg['_bin_nodes']), then average with cfg['_bin_weights'];
      per bin     (cfg['_bin_weights'] only): TALYS ran at the nodes; average;
      bin centres (neither): compare TALYS to the data directly.
    """
    y_t = np.asarray(y_t, dtype=float)
    weights = cfg.get('_bin_weights')
    grid = cfg.get('_talys_grid')
    if grid is not None:
        if len(y_t) != len(grid):
            return None
        return talys_bin_average(interp_cross_section(grid, y_t, cfg['_bin_nodes']), weights)
    n_sub = 1 if weights is None else len(weights)
    if len(y_t) != n_bins * n_sub:
        return None
    return y_t if weights is None else talys_bin_average(y_t, weights)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoints: one checkpoint.json per run directory, one entry per fit
# ─────────────────────────────────────────────────────────────────────────────
def _checkpoint_rmw(path: str, update) -> dict:
    """
    Locked read-modify-write of a checkpoint file holding {fit key: entry}.

    `update(data)` mutates the dict; the file is rewritten in place under an
    exclusive flock (so fits sharing a run directory cannot clobber each
    other) and removed when no entries remain. A file in the old single-fit
    format ({"params": ...}) cannot be attributed to a fit and is dropped.
    """
    import json as _json
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            text = fh.read()
            try:
                data = _json.loads(text) if text.strip() else {}
            except ValueError:
                data = {}
            if not isinstance(data, dict) or "params" in data:
                if data:
                    print(f"[checkpoint] ignoring old-format checkpoint in {path}", flush=True)
                data = {}
            update(data)
            if data:
                fh.seek(0)
                fh.truncate()
                _json.dump(data, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            else:
                os.remove(path)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return data


def checkpoint_load(path: str, key: str, param_names: List[str]) -> Optional[dict]:
    """This fit's checkpoint entry, or None (none saved, or the \\opt block changed)."""
    if not os.path.exists(path):
        return None
    found = {}
    _checkpoint_rmw(path, lambda data: found.update(data.get(key) or {}))
    if not found:
        return None
    if found.get("param_names") != list(param_names):
        print(f"[checkpoint] {key}: saved parameters {found.get('param_names')} "
              f"!= current {list(param_names)}; starting from x0.", flush=True)
        return None
    return found


def checkpoint_save(path: str, key: str, entry: dict) -> None:
    _checkpoint_rmw(path, lambda data: data.__setitem__(key, entry))


def checkpoint_clear(path: str, key: str) -> None:
    if os.path.exists(path):
        _checkpoint_rmw(path, lambda data: data.pop(key, None))


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation log: every TALYS evaluation of a fit, so a resumed fit replays
# ─────────────────────────────────────────────────────────────────────────────
# Restarting Powell from the checkpoint's best point resets its direction
# set, so a resumed fit followed a different path from an uninterrupted one
# (up to 3 % in rate in the round-2 control gate). Instead, each evaluation
# that succeeds is appended to evals_<fit key>.jsonl in the run directory, and a resumed
# fit restarts the optimiser from x0 and answers every point already in the
# log from it (no TALYS run). The optimisers are deterministic, so the
# replay retraces the interrupted path exactly and then continues with
# TALYS: the resumed fit is the uninterrupted fit. Values round-trip
# exactly through JSON (Python writes floats with repr).
def evaluation_log_path(checkpoint_path: str, key: str) -> str:
    return os.path.join(os.path.dirname(checkpoint_path) or ".", f"evals_{key}.jsonl")


def host_bursts_path(checkpoint_path: str, key: str) -> str:
    """Hosts on which fit *key* stopped on a crash burst (_first_burst_on_this_host)."""
    return os.path.join(os.path.dirname(checkpoint_path) or ".", f"host_bursts_{key}.json")


def _first_burst_on_this_host(path: Optional[str]) -> bool:
    """Record a crash burst of this fit on this host in *path* and return True,
    unless an earlier attempt already stopped on a burst on another host: then
    the crashes follow the parameters, not the host, and they are failed
    points (False). Without a path (no checkpoint) always True."""
    import json as _json
    if not path:
        return True
    host = socket.gethostname()
    hosts = []
    if os.path.exists(path):
        try:
            with open(path) as fh:
                hosts = list(_json.load(fh))
        except ValueError:
            hosts = []
    if any(h != host for h in hosts):
        return False
    tmp = f"{path}.{host}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        _json.dump(hosts + [host], fh)
    os.replace(tmp, path)
    return True


# [talys] keys that only decide when a fit stops or how fast it runs: a log
# written under a smaller maxiter is the start of the same path, so raising
# maxiter continues a stopped fit from its log.
_FINGERPRINT_IGNORED_KEYS = frozenset({'debug_every', 'maxiter', 'lsq_workers'})


def _file_sha256(path: str) -> Optional[str]:
    import hashlib
    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as fh:
            for block in iter(lambda: fh.read(1 << 20), b''):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _code_identity() -> list:
    """This module's hash and the deployed COMMIT file, if any: a log written
    by other code is not replayed."""
    here = os.path.dirname(os.path.abspath(__file__))
    commit = None
    try:
        with open(os.path.join(here, 'COMMIT')) as fh:
            commit = fh.read().strip()
    except OSError:
        pass
    return [_file_sha256(os.path.abspath(__file__)), commit]


def _talys_identity() -> Optional[list]:
    """Size and hash of the TALYS executable on PATH (not its path, which
    may differ between hosts or job directories)."""
    exe = shutil.which('talys')
    if not exe:
        return None
    exe = os.path.realpath(exe)
    try:
        return [os.path.getsize(exe), _file_sha256(exe)]
    except OSError:
        return None


def objective_fingerprint(cfg: dict, y_exp, y_err, mask, scale) -> str:
    """Hash of everything that sets the objective's value at a given point.

    A log written under a different configuration, data file, energy grid,
    fitter code or TALYS executable has a different fingerprint and is not
    replayed. TALYS_STRUCPATH is left out: it names a per-job directory."""
    import hashlib
    import json as _json

    def plain(value):
        return np.asarray(value).tolist() if value is not None else None

    content = {
        'log_version': 1, 'code': _code_identity(), 'talys': _talys_identity(),
        'opt_params': [[getattr(op, f, None) for f in ('name', 'prefix', 'x0', 'lo', 'hi',
                                                         'prior_rel', 'prior_abs')]
                       for op in cfg['opt_params']],
        'script': {k: v for k, v in sorted(cfg.get('script', {}).items())
                   if k not in _FINGERPRINT_IGNORED_KEYS},
        'talys_fixed': dict(sorted(cfg.get('talys_fixed', {}).items())),
        'identity': [cfg.get(k) for k in ('proj', 'tar', 'A_tar', 'ejec')],
        'x_exp': plain(cfg.get('_x_exp')), 'bin_nodes': plain(cfg.get('_bin_nodes')),
        'talys_E_cm': plain(cfg.get('_talys_E_cm')),
        'bin_weights': plain(cfg.get('_bin_weights')),
        'exp_to_lab': cfg.get('_exp_to_lab'),
        'y_exp': plain(y_exp), 'y_err': plain(y_err),
        'mask': plain(np.asarray(mask, dtype=bool)), 'scale': plain(scale),
    }
    text = _json.dumps(content, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode()).hexdigest()


def evaluation_log_load(path: str, fingerprint: str) -> Optional[dict]:
    """{params tuple: record} from a log written with this fingerprint, else None.

    A last line cut short by an eviction is ignored."""
    import json as _json
    if not os.path.isfile(path):
        return None
    records = {}
    with open(path) as fh:
        header = fh.readline()
        try:
            if _json.loads(header).get('fingerprint') != fingerprint:
                return None
        except (ValueError, AttributeError):
            return None
        for line in fh:
            try:
                record = _json.loads(line)
                key = tuple(float(v) for v in record['x'])
                float(record['f'])
                dict(record['parts'])
            except (ValueError, KeyError, TypeError):
                continue
            records[key] = record
    return records


def evaluation_log_clear(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Objective (closure — no global mutable state)
# ─────────────────────────────────────────────────────────────────────────────
def make_objective(cfg: dict, x_exp: np.ndarray, y_exp: np.ndarray,
                   y_err: np.ndarray, mask: np.ndarray,
                   checkpoint_path: str = None, checkpoint_key: str = None,
                   scale: Optional[np.ndarray] = None,
                   eval_log_path: Optional[str] = None, record_residuals: bool = False):
    """
    Build the objective for the optimiser.

    fit_objective in [talys] selects the data term: 'log' (default) compares
    ln(y) with ln(TALYS bin average); 'quasi_likelihood' compares y with the
    bin average linearly, each bin divided by rel_err * s with s fixed (the
    TALYS bin average at x0, or ``scale`` when given; see
    quasi_likelihood_scale), so its weighting depends on TALYS(x0);
    'gamma_deviance' uses the Gamma-GLM deviance, the quasi-likelihood with
    s = m at convergence (no x0 dependence).

    Returns a callable ``objective(params) -> float`` giving chi2 + prior,
    the log-posterior up to a constant (chi2 is NOT divided by the degrees
    of freedom here -- dividing only chi2 and not the prior would make the
    prior dof times stronger than its configured width implies; chi2_red
    = chi2/dof is still computed and reported for diagnostics). TALYS is
    averaged over each data bin the same way the data itself was binned,
    using cfg['_bin_weights'] if set (falls back to comparing bin centres
    when absent, the previous behaviour).  Powell and Nelder-Mead use this.

    Attached to it:
        objective.residuals(params) -> np.ndarray
            The same loss written as a residual vector r, such that
            sum(r**2) == objective(params).  method = least_squares uses this.
        objective.state['count']  — number of evaluations so far
        objective.state['best']   — (best_total, best_params) seen so far
        objective.statistics(params, model_cross_sections) -> dict
            Diagnostics for supplied raw TALYS predictions, without a new run.
        objective.scale          — quasi-likelihood s per bin (NaN for log)
        objective.fit_objective  — 'log', 'quasi_likelihood' or 'gamma_deviance'
        objective.evaluate(params) -> (residual vector or None on failure, loss)

    Both callables share a single evaluation routine, so the loss, prior,
    checkpointing and debug printout are identical for every optimiser.
    The routine is thread-safe, so the least-squares Jacobian can run
    several TALYS evaluations at the same time (see lsq_workers).

    If checkpoint_path is given, this fit's entry (checkpoint_key) in that
    run directory's checkpoint file is updated every time a new best is
    found, so the run can resume after eviction.

    If eval_log_path is given, every successful TALYS evaluation is appended to that
    evaluation log, and the points already in it (from an interrupted run
    with the same objective_fingerprint) are answered from the log without
    running TALYS, so a resumed optimiser retraces the interrupted path
    exactly. record_residuals stores the residual vector as well (needed by
    least_squares; Powell and Nelder-Mead need only the loss).
    objective.replay holds {'loaded': records read, 'used': points answered
    from the log, 'path': the log}.
    """
    import json as _json
    import threading

    opt_params  = cfg['opt_params']
    script      = cfg['script']
    X0          = np.array([op.x0 for op in opt_params], dtype=float)
    EXP_REL_ERR = float(script.get('exp_rel_err',     '0.10'))
    PRIOR_STD   = float(script.get('prior_rel_std',   '0.15'))
    PRIOR_FLOOR = float(script.get('prior_abs_floor', '0.01'))
    DEBUG_EVERY = int(script.get(  'debug_every',     '10'))
    OBJECTIVE   = fit_objective_name(script)

    n_fit = int(np.count_nonzero(mask))
    dof   = max(n_fit - len(opt_params), 1)

    # Per-point relative uncertainty: sigma_y / y from the data file's third
    # column where it is positive, else exp_rel_err. For the log objective it
    # is the uncertainty of ln(y).
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.asarray(y_err, dtype=float) / np.asarray(y_exp, dtype=float)
    sigma_ln = np.where(np.isfinite(rel) & (rel > 0.0), rel, EXP_REL_ERR)[mask]

    # TALYS is run at cfg['_talys_E_cm'] (several points per bin, or a fixed
    # grid) and averaged over each bin by talys_to_bins; without bin weights,
    # TALYS is compared at the bin centres directly (the previous behaviour).

    # quasi_likelihood: residual (y - m) / (rel * s) with s fixed per bin at
    # the TALYS bin average at the \opt x0, computed once here. Because s does
    # not move with the parameters, the estimating equation
    # sum (y - m) / s^2 dm/dtheta = 0 has zero mean when E[y] = m: the fit
    # follows the arithmetic mean of fluctuating data, which is what the rate
    # integrates. (The log objective follows the geometric mean instead, and
    # a weight proportional to y or to m is biased low or high.)
    if OBJECTIVE == 'quasi_likelihood':
        if scale is None:
            lo = np.array([op.lo for op in opt_params], dtype=float)
            hi = np.array([op.hi for op in opt_params], dtype=float)
            scale = quasi_likelihood_scale(cfg, y_exp, np.clip(X0, lo, hi))
        scale = np.asarray(scale, dtype=float)
        sigma_lin = sigma_ln * scale[mask]
    else:
        scale = np.full(len(y_exp), np.nan)

    # Prior width per parameter (None → no prior term; inf → none on that one)
    widths = prior_widths(opt_params, PRIOR_STD, PRIOR_FLOOR)
    prior_sigma = widths if np.any(np.isfinite(widths)) else None

    # Length of the residual vector: data points (+ one entry per parameter
    # for the prior).  FAIL_RESID fills it when TALYS fails, so the least-
    # squares solver sees a large-but-finite loss instead of BIG (1e99),
    # which would wreck its trust-region steps.
    n_resid    = n_fit + (len(opt_params) if prior_sigma is not None else 0)
    FAIL_RESID = 1e3

    state = {'count': 0, 'best': (np.inf, None), 'best_parts': None, 'worst': 0.0,
             'failed_runs': 0, 'failure_streak': 0, 'crash_burst': [],
             'burst_is_physics': False}
    bursts_path = (host_bursts_path(checkpoint_path, checkpoint_key or "fit")
                   if checkpoint_path else None)
    lock  = threading.Lock()

    # Evaluation log (see evaluation_log_path): replay what is there, append
    # every new TALYS evaluation.
    replay = {'loaded': 0, 'used': 0, 'path': eval_log_path}
    cache = {}
    if eval_log_path:
        fingerprint = objective_fingerprint(cfg, y_exp, y_err, mask, scale)
        cache = evaluation_log_load(eval_log_path, fingerprint)
        if cache is None:                      # absent or another configuration: start a new log
            cache = {}
            with open(eval_log_path, "w") as fh:
                fh.write(_json.dumps({'fingerprint': fingerprint,
                                      'param_names': [op.name for op in opt_params]}) + "\n")
        replay['loaded'] = len(cache)
        if cache:       # this TALYS executable has run successfully for this fit
            _TALYS_STATE['available'] = True

    def _log_evaluation(params, total, parts, residual_vector):
        if not eval_log_path:
            return
        record = {'x': params.tolist(), 'f': total, 'parts': parts}
        if record_residuals:
            record['r'] = residual_vector.tolist()
        line = _json.dumps(record) + "\n"
        with lock:
            with open(eval_log_path, "a") as fh:
                fh.write(line)

    def _data_residuals(y_t):
        if OBJECTIVE == 'quasi_likelihood':
            return (y_exp[mask] - y_t[mask]) / sigma_lin
        if OBJECTIVE == 'gamma_deviance':
            # Signed deviance residual of a Gamma GLM: its square is
            # 2 [u - 1 - ln u] / rel^2 with u = y/m, ~ ((y - m)/(rel m))^2 near
            # u = 1. The score sum (y - m)/(rel m)^2 dm/dtheta = 0 has zero
            # mean when E[y] = m (arithmetic mean, like the quasi-likelihood),
            # and it is the fixed point of quasi-likelihood with s refreshed
            # to m: no x0 run, no dependence on TALYS(x0), relative weighting.
            u = np.maximum(y_exp[mask], FLOOR) / np.maximum(y_t[mask], FLOOR)
            dev = 2.0 * (u - 1.0 - np.log(u))
            return np.sign(u - 1.0) * np.sqrt(np.maximum(dev, 0.0)) / sigma_ln
        # Log space. Clamp before taking logarithms; adding FLOOR would bias
        # positive cross sections above the guard and change their relative
        # residuals.
        return (np.log(np.maximum(y_exp[mask], FLOOR))
                - np.log(np.maximum(y_t[mask], FLOOR))) / sigma_ln

    def _prior_residuals(params):
        if prior_sigma is None:
            return np.zeros(0)
        return (params - X0) / prior_sigma

    def _residual_statistics(params, y_t):
        # ── Chi-square, as residuals ─────────────────────────────────────────
        # sum(r_data**2) = chi2; NOT divided by dof, so chi2 + prior is the
        # log-posterior up to a constant and the prior keeps its configured
        # weight (dividing only chi2 by dof, as before, left the prior dof
        # times stronger than intended). chi2_red = chi2/dof is reported
        # separately below for diagnostics. Both objectives give chi2 in the
        # same units (squared standard deviations), so the Gaussian prior
        # below keeps its meaning with either.
        r_data   = _data_residuals(y_t)
        chi2     = float(np.sum(r_data ** 2))
        chi2_red = chi2 / dof

        # ── Gaussian prior, as residuals ─────────────────────────────────────
        r_prior = _prior_residuals(params)
        prior = float(np.sum(r_prior ** 2))

        total = chi2 + prior

        parts = {'objective': total, 'chi2': chi2, 'chi2_red': chi2_red,
                 'prior': prior, 'dof': dof}
        return np.concatenate([r_data, r_prior]), total, parts

    def _after_failure(crash):
        """Count a failed TALYS run (crash: (signal, seconds) for a crash
        signal, else None) and check the host after CANARY_AFTER_FAILURES in
        a row. With a best point so far, rerun TALYS there (it succeeded
        there before, in this run or in the replayed log); if it fails there
        too, raise TalysEnvironmentError. The canary run is not an
        evaluation: it is not counted, logged or scored, so the optimiser's
        path is unchanged. With no best point yet, a burst of
        CANARY_AFTER_FAILURES instant crashes with the same signal raises
        TalysEnvironmentError."""
        with lock:
            state['failed_runs'] += 1
            state['failure_streak'] += 1
            instant = crash is not None and crash[1] < INSTANT_CRASH_SECONDS
            if instant and all(c[0] == crash[0] for c in state['crash_burst']):
                state['crash_burst'].append(crash)
            else:
                state['crash_burst'] = [crash] if instant else []
            if state['best'][1] is None:
                burst = len(state['crash_burst'])
                if burst >= CANARY_AFTER_FAILURES and not state['burst_is_physics']:
                    if not _first_burst_on_this_host(bursts_path):
                        # An earlier attempt stopped on such a burst on another
                        # host: the crashes follow the parameters (D1, review 7).
                        state['burst_is_physics'] = True
                        print(f"[TALYS] {_now()} {burst} instant crashes in a row again, after a "
                              "burst on another host: scored as failed points", flush=True)
                        return
                    raise TalysEnvironmentError(
                        f"{burst} TALYS runs in a row crashed with signal {crash[0]}, each within "
                        f"{max(c[1] for c in state['crash_burst']):.2f} s, before any run succeeded: "
                        "the host, not the parameters")
                return
            if state['failure_streak'] < CANARY_AFTER_FAILURES:
                return
            streak, best = state['failure_streak'], state['best'][1].copy()
            state['failure_streak'] = 0
        print(f"[TALYS] {_now()} {streak} TALYS runs failed in a row; rerunning TALYS at the "
              f"best point so far {best.tolist()} to check the host", flush=True)
        out = run_talys_get_xs(best, cfg)
        if out is None or talys_to_bins(out[1], cfg, len(y_exp)) is None:
            raise TalysEnvironmentError(
                f"{streak} TALYS runs failed in a row, and TALYS now fails at {best.tolist()}, "
                "where it succeeded before: the host, not the parameters")
        print(f"[TALYS] {_now()} TALYS still succeeds at the best point: the failures are "
              "failed points", flush=True)

    def _evaluate(params: np.ndarray, need_residuals: bool = True):
        """
        One TALYS evaluation.  Returns (residual_vector, total_loss);
        residual_vector is None when params are out of bounds or TALYS failed
        (total_loss is then BIG). need_residuals=False (the scalar loss only)
        lets a logged point without its residual vector be replayed.
        """
        params = np.asarray(params, dtype=float)
        with lock:
            state['count'] += 1
            count = state['count']

        # ── Bounds penalty ───────────────────────────────────────────────────
        for i, op in enumerate(opt_params):
            if not (op.lo <= params[i] <= op.hi):
                return None, BIG

        # ── Replay from the evaluation log, else run TALYS ──────────────────
        # Only successful runs are logged: a failed point runs TALYS again on
        # resume, so a failure caused by the host (a missing file, a full
        # disk) is not replayed for ever.
        record = cache.get(tuple(params.tolist()))
        if record is not None and (not need_residuals or 'r' in record):
            with lock:
                replay['used'] += 1
                state['failure_streak'] = 0      # a success, as when TALYS ran
                state['crash_burst'] = []
            total, parts = float(record['f']), dict(record['parts'])
            residual_vector = np.asarray(record['r'], dtype=float) if 'r' in record else None
        else:
            out = run_talys_get_xs(params, cfg)
            y_t = talys_to_bins(out[1], cfg, len(y_exp)) if out is not None else None
            if y_t is None:
                _after_failure(getattr(_LAST_CRASH, 'value', None))
                return None, BIG
            with lock:
                state['failure_streak'] = 0
                state['crash_burst'] = []
            residual_vector, total, parts = _residual_statistics(params, y_t)
            _log_evaluation(params, total, parts, residual_vector)
        chi2, chi2_red, prior = parts['chi2'], parts['chi2_red'], parts['prior']

        with lock:
            state['worst'] = max(state['worst'], total)
            if total < state['best'][0]:
                state['best'] = (total, params.copy())
                state['best_parts'] = parts.copy()
                if checkpoint_path:
                    checkpoint_save(checkpoint_path, checkpoint_key or "fit", {
                        'params': params.tolist(),
                        'param_names': [op.name for op in opt_params],
                        'loss':   total,
                        'nfev':   state['count'],
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })
            best_val = state['best'][0]

        if DEBUG_EVERY and (count % DEBUG_EVERY == 0):
            pstr = "  ".join(
                f"{op.name}={params[i]:.5g}" for i, op in enumerate(opt_params)
            )
            print(
                f"[eval {count:4d}] {_now()}  {pstr}  "
                f"chi2={chi2:.4e} (red {chi2_red:.4e})  prior={prior:.4e}  total={total:.4e}  "
                f"| best={best_val:.4e}",
                flush=True,
            )

        return residual_vector, total

    def objective(params: np.ndarray) -> float:
        """Scalar loss chi2 + prior (Powell / Nelder-Mead)."""
        return _evaluate(params, need_residuals=False)[1]

    def residuals(params: np.ndarray) -> np.ndarray:
        """Residual vector r with sum(r**2) = chi2 + prior (least_squares)."""
        r, _ = _evaluate(params)
        if r is not None:
            return r
        # A failed run must cost more than every valid point seen so far:
        # quasi-likelihood residuals are unbounded, so a fixed 1e3 per entry
        # can undercut a valid region and a trust-region step would accept
        # the failure.
        return np.full(n_resid, max(FAIL_RESID, np.sqrt(10.0 * state['worst'] / n_resid)))

    def statistics(params, model_cross_sections, diagnostics=False):
        """Return objective, chi-square, prior, and degrees of freedom.

        Predictions are raw TALYS cross sections in mb on the configured bin
        grid. A mismatched sample count raises ValueError. No native run or
        best-trial state update is performed.

        diagnostics=True adds arrays for the saved fit: fit_objective,
        fit_scale (s per bin; NaN for the log objective), fit_mask,
        chi2_residuals (per bin, NaN outside the fit; their squares sum to
        chi2), prior_residuals and prior_sigma (inf = no prior) per parameter.
        """
        values = talys_to_bins(model_cross_sections, cfg, len(y_exp))
        if values is None:
            raise ValueError('TALYS output does not match the experimental bin grid')
        params = np.asarray(params, dtype=float)
        parts = _residual_statistics(params, values)[2]
        if diagnostics:
            per_bin = np.full(len(y_exp), np.nan)
            per_bin[mask] = _data_residuals(values)
            parts.update(fit_objective=OBJECTIVE, fit_scale=scale.copy(),
                         fit_mask=np.asarray(mask, dtype=bool).copy(), chi2_residuals=per_bin,
                         prior_residuals=(_prior_residuals(params) if prior_sigma is not None
                                          else np.zeros(len(params))),
                         prior_sigma=widths.copy())
        return parts

    objective.statistics = statistics
    objective.residuals = residuals
    objective.evaluate  = _evaluate
    objective.state     = state
    objective.replay    = replay
    objective.bursts_path = bursts_path
    objective.scale     = scale
    objective.fit_objective = OBJECTIVE
    return objective


_OBJECTIVE_ALIASES = {
    'log': 'log', 'ln': 'log', 'log_chi2': 'log',
    'quasi_likelihood': 'quasi_likelihood', 'quasi-likelihood': 'quasi_likelihood',
    'ql': 'quasi_likelihood',
    'gamma_deviance': 'gamma_deviance', 'gamma': 'gamma_deviance', 'deviance': 'gamma_deviance',
}


def fit_objective_name(script: dict) -> str:
    """'log' (default), 'quasi_likelihood' or 'gamma_deviance', from fit_objective in [talys]."""
    text = str(script.get('fit_objective', 'log')).strip().lower()
    if text not in _OBJECTIVE_ALIASES:
        raise ValueError(f"fit_objective must be 'log', 'quasi_likelihood' or 'gamma_deviance', got {text!r}")
    return _OBJECTIVE_ALIASES[text]


def quasi_likelihood_scale(cfg: dict, y_exp: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """
    Fixed per-bin scale s of the quasi-likelihood residual: the TALYS bin
    average at x0 (one TALYS run). Bins where TALYS fails or gives s <= 0
    fall back to the data value y_exp.
    """
    y_exp = np.asarray(y_exp, dtype=float)
    out = run_talys_get_xs(np.asarray(x0, dtype=float), cfg)
    s = talys_to_bins(out[1], cfg, len(y_exp)) if out is not None else None
    if s is None:
        print("[quasi_likelihood] TALYS failed at x0; the scale s falls back to the data.", flush=True)
        return y_exp.copy()
    s = np.asarray(s, dtype=float)
    bad = ~(np.isfinite(s) & (s > 0.0))
    if bad.any():
        print(f"[quasi_likelihood] {int(bad.sum())} bin(s) with TALYS(x0) <= 0; "
              "their scale s falls back to the data.", flush=True)
    return np.where(bad, y_exp, s)


# ─────────────────────────────────────────────────────────────────────────────
# Least-squares optimiser  (method = least_squares)
# ─────────────────────────────────────────────────────────────────────────────
def run_least_squares(obj, x0: np.ndarray, cfg: dict):
    """
    Minimise chi2 + prior with scipy.optimize.least_squares.

    Why this is faster than Powell: the loss is a sum of squared residuals,
    so the solver can build a local linear model of TALYS from one Jacobian
    (N_opt extra TALYS runs) and jump straight towards the minimum, instead
    of doing one line search per parameter direction.

    Settings read from [talys] in tesseract.in:
        maxiter        cap on solver iterations (passed as max_nfev)
        xtol, ftol     relative step / loss-change tolerances
        gtol           gradient tolerance                      (default 1e-8)
        lsq_diff_step  relative finite-difference step for the Jacobian:
                       h_i = lsq_diff_step * max(|x_i|, 1)     (default 1e-2)
        lsq_workers    TALYS runs evaluated in parallel for each Jacobian
                       (default 1 = serial; useful up to N_opt)

    The Jacobian is computed here (forward differences) rather than by scipy
    so that its N_opt TALYS runs can go to a thread pool.  Threads are enough
    because each TALYS run is a separate process in its own scratch dir.

    Returns a scipy OptimizeResult with the fields main() expects:
        x, fun (scalar loss), success, message, nfev (total TALYS runs),
        and jac: the Jacobian of the residual vector (data rows in fit-mask
        order, then one prior row per parameter if there is a prior) at x,
        from which a covariance (J^T J)^-1 can be built later.
    """
    from concurrent.futures import ThreadPoolExecutor
    from scipy.optimize import least_squares, OptimizeResult

    opt_params = cfg['opt_params']
    script     = cfg['script']
    lo = np.array([op.lo for op in opt_params], dtype=float)
    hi = np.array([op.hi for op in opt_params], dtype=float)

    maxiter   = int(script.get('maxiter', '250'))
    xtol      = float(script.get('xtol', '1e-3'))
    ftol      = float(script.get('ftol', '1e-3'))
    gtol      = float(script.get('gtol', '1e-8'))
    diff_step = float(script.get('lsq_diff_step', '1e-2'))
    workers   = max(1, min(int(script.get('lsq_workers', '1')), len(opt_params)))

    x0 = np.clip(np.asarray(x0, dtype=float), lo, hi)   # solver needs a feasible start

    # Remember the last residual so jac() can reuse it (saves one TALYS run
    # per iteration: scipy always calls fun(x) before jac(x) at the same x).
    last = {'x': None, 'r': None}

    def fun(x):
        r = obj.residuals(x)
        last['x'], last['r'] = np.array(x, dtype=float), r
        return r

    def jac(x):
        x = np.asarray(x, dtype=float)
        r0 = last['r'] if (last['x'] is not None and np.array_equal(last['x'], x)) else fun(x)

        steps = diff_step * np.maximum(np.abs(x), 1.0)
        steps = np.where(x + steps > hi, -steps, steps)    # step backwards at the upper bound
        shifted = []
        for i in range(len(x)):
            xp = x.copy()
            xp[i] += steps[i]
            shifted.append(xp)

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                r_shift = list(pool.map(obj.residuals, shifted))
        else:
            r_shift = [obj.residuals(xp) for xp in shifted]

        J = np.empty((len(r0), len(x)))
        for i in range(len(x)):
            J[:, i] = (r_shift[i] - r0) / steps[i]

        best_loss, _ = obj.state['best']
        vals = "  ".join(f"{op.name}={x[i]:.4g}" for i, op in enumerate(opt_params))
        print(f"[lsq] loss={float(np.sum(r0 ** 2)):.4e}  best={best_loss:.4e}  {vals}",
              flush=True)
        return J

    print(f"[lsq] trust-region reflective | diff_step={diff_step} | "
          f"workers={workers} | max iterations={maxiter}", flush=True)

    ls = least_squares(
        fun, x0, jac=jac, bounds=(lo, hi), method='trf',
        x_scale='jac', xtol=xtol, ftol=ftol, gtol=gtol,
        max_nfev=maxiter, verbose=1,
    )

    return OptimizeResult(
        x       = ls.x,
        fun     = float(np.sum(ls.fun ** 2)),   # = chi2 + prior, same scale as Powell
        success = ls.success,
        status  = ls.status,
        message = ls.message,
        nfev    = obj.state['count'],           # total TALYS runs, incl. Jacobians
        nit     = ls.nfev,
        njev    = ls.njev,
        jac     = ls.jac,
    )


def final_jacobian(obj, x, opt_params, script):
    """
    Forward-difference Jacobian of obj.residuals at x (one TALYS run per
    parameter, stepping backwards at an upper bound), the same steps as
    run_least_squares uses. For Powell / Nelder-Mead fits with
    final_jacobian = y, so every fit can record (J^T J)^-1.
    """
    lo = np.array([op.lo for op in opt_params], dtype=float)
    hi = np.array([op.hi for op in opt_params], dtype=float)
    x = np.asarray(x, dtype=float)
    steps = float(script.get('lsq_diff_step', '1e-2')) * np.maximum(np.abs(x), 1.0)
    steps = np.where(x + steps > hi, -steps, steps)
    # obj.evaluate returns None for a failed or out-of-bounds run; that
    # column is NaN rather than a difference against the failure penalty.
    r0, _ = obj.evaluate(x)
    if r0 is None:
        print("[final_jacobian] TALYS failed at the best fit; no Jacobian saved.", flush=True)
        return None
    J = np.full((len(r0), len(x)), np.nan)
    for i in range(len(x)):
        xp = x.copy()
        xp[i] += steps[i]
        r, _ = obj.evaluate(xp)
        if r is None:
            print(f"[final_jacobian] TALYS failed for {opt_params[i].name}; its column is NaN.", flush=True)
            continue
        J[:, i] = (r - r0) / steps[i]
    return J


BOUND_TOLERANCE = 1e-2    # within this fraction of its range of a bound is "at" it (round-1A definition)


def parameter_diagnostics(opt_params, params_best, jacobian=None) -> dict:
    """
    Per-parameter records for the saved fit: param_x0, param_lo, param_hi
    (the bounds used), at_lower_bound / at_upper_bound (within
    BOUND_TOLERANCE of the range), and the final least-squares Jacobian of
    the residual vector (an empty (0, n) array for Powell / Nelder-Mead).
    """
    p = np.asarray(params_best, dtype=float)
    lo = np.array([op.lo for op in opt_params], dtype=float)
    hi = np.array([op.hi for op in opt_params], dtype=float)
    tol = BOUND_TOLERANCE * (hi - lo)
    jac = (np.asarray(jacobian, dtype=float) if jacobian is not None
           else np.zeros((0, len(opt_params))))
    return {'param_x0': np.array([op.x0 for op in opt_params], dtype=float),
            'param_lo': lo, 'param_hi': hi,
            'at_lower_bound': p <= lo + tol, 'at_upper_bound': p >= hi - tol,
            'bound_distance': np.minimum(p - lo, hi - p) / np.where(hi > lo, hi - lo, np.inf),
            'jacobian': jac}


def fit_mask(x_exp, y_exp, e_min: float, e_max: float = np.inf, sigma_floor: float = 1e-10):
    """
    Bins that enter chi^2: inside [e_min, e_max] (MeV) with a data cross
    section above sigma_floor (mb). The floor stands in for an experiment's
    sensitivity: bins below it would not have been measured, so the fit has
    to extrapolate through them. The default 1e-10 mb only drops empty bins.
    """
    x_exp = np.asarray(x_exp, dtype=float)
    y_exp = np.asarray(y_exp, dtype=float)
    return (y_exp > sigma_floor) & (x_exp >= e_min) & (x_exp <= e_max)


def _fit_window_text(e_min: float, e_max: float = np.inf) -> str:
    """'E >= a MeV' or 'a <= E <= b MeV' for logs and summaries."""
    if e_max is None or not np.isfinite(e_max):
        return f"E >= {e_min} MeV"
    return f"{e_min} <= E <= {e_max} MeV"


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
def plot_best_fit_xs(cfg, x_exp, y_exp, x_t, y_t, params_best, y_err=None, out_dir=".",
                     y_bin=None, e_fit_min=None, e_fit_max=None):
    script      = cfg['script']
    EXP_REL_ERR = float(script.get('exp_rel_err', '0.10'))
    log_y       = script.get('plot_log_y_xs', 'true').lower() == 'true'
    label       = "  ".join(
        f"{op.name}={params_best[i]:.4g}"
        for i, op in enumerate(cfg['opt_params'])
    )

    plt.figure()
    plt.errorbar(
        x_exp, y_exp,
        yerr=y_err if y_err is not None else EXP_REL_ERR * y_exp,
        fmt="o", capsize=3, label="Experimental",
    )
    plt.plot(x_t, y_t, linestyle="-", label=f"TALYS best-fit\n{label}")
    if y_bin is not None:
        plt.plot(x_exp, y_bin, 's', mfc='none', label='TALYS bin average')
    if e_fit_min is not None:
        plt.axvline(e_fit_min, color='grey', linestyle=':', linewidth=1,
                    label=f'Fit window E >= {e_fit_min:g} MeV')
    if e_fit_max is not None and np.isfinite(e_fit_max):
        plt.axvline(e_fit_max, color='grey', linestyle=':', linewidth=1,
                    label=f'Fit window E <= {e_fit_max:g} MeV')
    plt.xlabel("Energy [MeV]")
    plt.ylabel("Cross section [mb]")
    if log_y:
        plt.yscale("log")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    #plt.legend(fontsize=8)
    plt.tight_layout()
    fname = os.path.join(out_dir, f"talys_opt_{cfg['tar']}_{cfg['proj']}{cfg['ejec']}_{cfg['residual']}_xs.png")
    plt.savefig(fname, dpi=300)
    plt.close()


def plot_reaction_rate(cfg, x_rate, y_rate, ratesmc_xy=None, out_dir=".",
                       label="TALYS best-fit rate"):
    script = cfg['script']
    xmin   = float(script.get('rate_xmin',       '0.0'))
    xmax   = float(script.get('rate_xmax',        '2.0'))
    log_y  = script.get('plot_log_y_rate', 'true').lower() == 'true'

    sel = (x_rate >= xmin) & (x_rate <= xmax)
    plt.figure()
    plt.plot(x_rate[sel], y_rate[sel], label=label)

    if ratesmc_xy is not None:
        x2, y2 = ratesmc_xy
        sel2 = (x2 >= xmin) & (x2 <= xmax)
        plt.plot(x2[sel2], y2[sel2], linestyle="--", label="RatesMC.out")

    plt.xlabel("T (GK)")
    plt.ylabel("Rate [cm³/s/mol]")
    if log_y:
        plt.yscale("log")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.ylim(bottom=1e-3)
    fname = os.path.join(out_dir, f"reaction_rates_{cfg['tar']}_{cfg['proj']}{cfg['ejec']}_{cfg['residual']}.png")
    plt.savefig(fname, dpi=300)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Save / output helpers
# ─────────────────────────────────────────────────────────────────────────────
def save_results(cfg, x_exp, y_exp, y_err, x_xs, y_xs, x_rate, y_rate, params_best, out_dir=".",
                 y_bin=None, fit_info=None):
    exp_file = cfg['script'].get('exp_file', 'exp')
    stem     = os.path.splitext(os.path.basename(exp_file))[0]
    path     = os.path.join(out_dir, f"talys_results_{stem}.npz")
    # Atomic and read back (raises on failure): tesseract.py skips a fit whose
    # npz exists, so a half-written file must never reach this path.
    atomic_savez(
        path,
        x_exp       = x_exp,
        y_exp       = y_exp,
        y_err       = y_err,
        x_xs        = x_xs,
        y_xs        = y_xs,
        x_rate      = x_rate,
        y_best_rate = y_rate,
        params_best = params_best,
        param_names = np.array([op.name for op in cfg['opt_params']]),
        y_xs_binned = (np.asarray(y_bin, dtype=float) if y_bin is not None
                       else np.full(len(x_exp), np.nan)),
        **{key: np.asarray(value) for key, value in (fit_info or {}).items()},
    )
    print(f"\nResults saved to {path}")


_CHANNEL_MAP = {
    "ap":"(α,p)", "ag":"(α,γ)", "an":"(α,n)",
    "pg":"(p,γ)", "ng":"(n,γ)", "np":"(n,p)",
    "pa":"(p,α)", "na":"(n,α)", "aa":"(α,α)",
}
_FNAME_RE = re.compile(
    r"(?P<target>\d+[A-Za-z]+)_(?P<channel>[a-z]+)_(?P<product>\d+[A-Za-z]+)"
    r"_integrated_xs_dE_(?P<dE>[\d.]+)",
    re.IGNORECASE,
)

def _parse_exp_filename(fname: str) -> Tuple[str, str]:
    m = _FNAME_RE.search(os.path.basename(fname))
    if not m:
        return "unknown", "unknown"
    ch = _CHANNEL_MAP.get(m.group("channel").lower(), f"({m.group('channel')})")
    return f"{m.group('target')}{ch}{m.group('product')}", m.group("dE")


def write_optimization_output(
    cfg: dict,
    res,
    params_best: np.ndarray,
    x_xs:   np.ndarray,
    y_xs:   np.ndarray,
    x_rate: Optional[np.ndarray] = None,
    y_rate: Optional[np.ndarray] = None,
    out_file: str = "talys_optimization.out",
    fit_info: Optional[dict] = None,
) -> None:
    """
    Append a best-fit summary block to the shared output file.

    The write is protected by an exclusive flock so parallel workers do not
    interleave their output.  Block format:

        === header (reaction, run, optimizer stats) ===
        --- optimized parameters ---
        --- cross sections  E[MeV]  sigma[mb] ---
        --- reaction rates  T9[GK]  rate[cm3/s/mol]  (if available) ---
        ========================================
    """
    exp_file  = cfg['script'].get('exp_file', '')
    reaction, dE = _parse_exp_filename(exp_file)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    w = max((len(op.name) for op in cfg['opt_params']), default=12)

    # Extract run index from filename suffix _run{j}
    run_m   = re.search(r'_run(\d+)', os.path.splitext(os.path.basename(exp_file))[0])
    run_idx = run_m.group(1) if run_m else "?"

    lines = []
    lines.append("=" * 72 + "\n")
    lines.append(f"Date/Time   : {timestamp}\n")
    lines.append(f"Input file  : {exp_file}\n")
    lines.append(f"Reaction    : {reaction}\n")
    lines.append(f"Bin width   : dE = {dE} MeV\n")
    lines.append(f"Run index   : {run_idx}\n")
    lines.append("-" * 72 + "\n")
    lines.append(
        f"Optimizer   : {cfg['script'].get('method','Powell')}  "
        f"(converged={res.success}, nfev={res.nfev})\n"
    )
    info = fit_info or {}
    chi2_red = info.get('chi2_red', res.fun)
    lines.append(f"Min reduced chi-square: {chi2_red:.6g}\n")
    if info:
        objective_value = info.get('objective', res.fun)
        if 'fit_objective' in info:
            lines.append(f"Data term   : {info['fit_objective']}\n")
        if 'fit_observable' in info:
            lines.append(f"Observable  : {info['fit_observable']} ({observable_description(cfg)})\n")
        if 'fit_rate_source' in info:
            lines.append(f"Rate source : {info['fit_rate_source']} "
                         f"(rate table below = {info.get('fit_rate_primary', '')})\n")
        lines.append(f"Objective   : chi2 + prior = {objective_value:.6g} "
                     f"(chi2 = {info['chi2']:.6g}, prior = {info['prior']:.6g}, dof = {info['dof']})\n")
        if all(key in info for key in ['e_fit_min', 'talys_points_per_bin', 'bin_width']):
            window = _fit_window_text(info['e_fit_min'], info.get('e_fit_max', np.inf))
            grid = (f"; TALYS on a fixed {info['talys_grid_step']:g} MeV grid"
                    if info.get('talys_grid_step') else "")
            lines.append(f"Fit window  : {window}{grid}; TALYS averaged over "
                         f"{info['talys_points_per_bin']} point(s) per {info['bin_width']:g} MeV bin\n")
    lines.append("-" * 72 + "\n")
    lines.append("Optimized parameters:\n")
    for i, op in enumerate(cfg['opt_params']):
        lines.append(f"  {op.name:<{w}} = {params_best[i]:+.6g}\n")
    lines.append("-" * 72 + "\n")
    lines.append("Cross sections  E[MeV]  sigma[mb]:\n")
    for e, s in zip(x_xs, y_xs):
        lines.append(f"  {e:.6e}  {s:.6e}\n")
    if x_rate is not None and len(x_rate):
        lines.append("-" * 72 + "\n")
        lines.append("Reaction rates  T9[GK]  rate[cm3/s/mol]:\n")
        for t, r in zip(x_rate, y_rate):
            lines.append(f"  {t:.6e}  {r:.6e}\n")
    lines.append("=" * 72 + "\n\n")

    with open(out_file, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.writelines(lines)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)

    print(f"Results appended to {out_file}")


# ─────────────────────────────────────────────────────────────────────────────
# Replot from saved .npz  (no re-running TALYS)
# ─────────────────────────────────────────────────────────────────────────────
def replot(npz_path: str, tesseract_path: str = "tesseract.in",
           ratesmc_path: str = None, out_dir: str = "."):
    """
    Reload saved results from a .npz and regenerate both plots without
    re-running TALYS.

    Usage:
        from talys_opt_with_unc import replot
        replot("talys_results_22Mg_ap_25Al.npz", "/path/to/tesseract.in")
    """
    cfg = load_config(tesseract_path)
    d   = np.load(npz_path, allow_pickle=True)

    params_best = d["params_best"]
    x_xs        = d["x_xs"]
    y_xs        = d["y_xs"]
    x_exp_      = d["x_exp"]
    y_exp_      = d["y_exp"]
    y_err_      = (d["y_err"] if "y_err" in d
                   else float(cfg['script'].get('exp_rel_err', '0.10')) * d["y_exp"])
    x_rate      = d["x_rate"]
    y_rate      = d["y_best_rate"]

    print(f"Loaded results from {npz_path}")
    print(f"  params: {dict(zip(d['param_names'], params_best))}")

    plot_best_fit_xs(cfg, x_exp_, y_exp_, x_xs, y_xs, params_best, y_err=y_err_,
                     out_dir=out_dir,
                     y_bin=d['y_xs_binned'] if 'y_xs_binned' in d else None,
                     e_fit_min=float(d['e_fit_min']) if 'e_fit_min' in d else None,
                     e_fit_max=float(d['e_fit_max']) if 'e_fit_max' in d else None)

    rmc = ratesmc_path or cfg['script'].get('rates_mc_file', 'RatesMC.out')
    plot_reaction_rate(cfg, x_rate, y_rate, ratesmc_xy=read_ratesmc_file(rmc),
                       out_dir=out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Recover missing reaction rates from already-optimised runs
#
# Some runs finish optimisation fine but TALYS fails to produce the channel rate
# on that attempt (see the try/except around run_talys_get_rate() in main()).
# save_results() still writes the .npz unconditionally, just with empty
# x_rate / y_best_rate arrays, so tesseract.py's skip check (complete npz
# present) treats that run as "done" forever.  These
# helpers find such npz files, reuse their already-saved params_best to run
# TALYS once more (astro-only, no re-optimisation), and patch just the rate
# fields in place.
# ─────────────────────────────────────────────────────────────────────────────
_BLOCK_RE = re.compile(r"={72}\n.*?\n={72}\n", re.DOTALL)


def _rate_is_missing(data: dict) -> bool:
    x = data.get('x_rate')
    y = data.get('y_best_rate')
    return x is None or y is None or len(np.asarray(x)) == 0 or len(np.asarray(y)) == 0


def _append_rate_recovered_note(shared_out: str, npz_path: str, n_points: int) -> bool:
    """
    Insert a short note immediately after this run's existing block in the
    shared talys_optimization.out, flagging that its rate was recomputed
    later. Uses the same exclusive flock as write_optimization_output() so
    it can never interleave with a concurrent worker appending a new block.
    Only the one matching block is touched — every other block in the file
    (i.e. every other run's rate data) is left byte-for-byte unchanged.

    Returns True if a matching block was found and annotated.
    """
    if not os.path.exists(shared_out):
        return False

    stem = re.sub(r'\.npz$', '', re.sub(r'^talys_results_', '', os.path.basename(npz_path)))

    with open(shared_out, "r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            content = fh.read()
            target = None
            for m in _BLOCK_RE.finditer(content):
                block = m.group(0)
                if "Run index" not in block:
                    continue
                mf = re.search(r"Input file\s*:\s*(.+)", block)
                if not mf:
                    continue
                block_stem = os.path.splitext(os.path.basename(mf.group(1).strip()))[0]
                if block_stem == stem:
                    target = m   # keep the LAST match — the most recent attempt

            if target is None:
                return False

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            note = (
                f"[UPDATE {timestamp}] Reaction rate for this run was recomputed "
                f"post-hoc from the saved best-fit parameters ({n_points} T9 points), "
                f"after the original run failed to produce the channel rate. See "
                f"{os.path.basename(npz_path)} for the updated rate.\n\n"
            )
            insert_at   = target.end()
            new_content = content[:insert_at] + note + content[insert_at:]
            fh.seek(0)
            fh.write(new_content)
            fh.truncate()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return True


def fix_missing_rate(npz_path: str, cfg: dict, shared_out: str) -> str:
    """
    Recompute the reaction rate for one saved run, in place, if it's missing.

    Only the rate fields are touched (x_rate / y_best_rate and the
    best_fit_rates fields: x_rate_astro, fit_rate_astro and, with
    fit_rate_source = integrate, the integrated-rate fields); x_exp, y_exp,
    y_err, x_xs, y_xs, params_best and param_names are re-saved exactly as
    loaded. No other run's .npz or .out block is read or written. A file
    saved with a different fit_observable or fit_rate_source than cfg is
    skipped as a mismatch (files without them are exclusive / astrorate).

    Returns "skipped_has_rate", "fixed", "still_failed", or "param_mismatch".
    """
    data = dict(np.load(npz_path, allow_pickle=True))

    if not _rate_is_missing(data):
        return "skipped_has_rate"

    saved_names   = [str(n) for n in data['param_names']]
    current_names = [op.name for op in cfg['opt_params']]
    if saved_names != current_names:
        print(
            f"[fix-rates] {npz_path}: saved param_names {saved_names} != "
            f"current \\opt block {current_names} — skipping (tesseract.in "
            "\\opt block may have changed since this run)."
        )
        return "param_mismatch"

    saved_settings = (str(data['fit_observable']) if 'fit_observable' in data else 'exclusive',
                      str(data['fit_rate_source']) if 'fit_rate_source' in data else 'astrorate')
    current_settings = (fit_observable(cfg['script']), fit_rate_source(cfg['script']))
    if saved_settings != current_settings:
        print(f"[fix-rates] {npz_path}: saved (fit_observable, fit_rate_source) {saved_settings} "
              f"!= current {current_settings} — skipping.")
        return "param_mismatch"

    params_best   = np.asarray(data['params_best'], dtype=float)
    run_cfg       = dict(cfg)                       # don't mutate caller's cfg
    run_cfg['_x_exp'] = np.asarray(data['x_exp'], dtype=float)
    if current_settings[1] != 'astrorate' and len(np.asarray(data.get('x_xs', []))):
        # The integration grid extends the fitted grid; take its top from the saved curve.
        run_cfg['_talys_E_cm'] = np.asarray(data['x_xs'], dtype=float)

    print(f"[fix-rates] {npz_path}: re-running TALYS at saved best-fit params "
          f"{dict(zip(saved_names, params_best))} ...", flush=True)
    x_rate, y_rate, rate_info = best_fit_rates(params_best, run_cfg)
    if not len(x_rate):
        print(f"[fix-rates] {npz_path}: TALYS still failed to produce the "
              f"{current_settings[1]} rate.")
        return "still_failed"

    data.update(rate_info)
    data['x_rate']      = x_rate
    data['y_best_rate'] = y_rate
    atomic_savez(npz_path, **data)
    print(f"[fix-rates] {npz_path}: rate recovered ({len(x_rate)} T9 points) — npz updated.")

    _append_rate_recovered_note(shared_out, npz_path, len(x_rate))
    return "fixed"


def fix_missing_rates_batch(out_root: str, cfg: dict, only_npz: str = None) -> None:
    """Run fix_missing_rate() over one npz (only_npz) or every npz under out_root."""
    shared_out = os.path.join(out_root, "talys_optimization.out")
    if only_npz:
        npz_paths = [only_npz]
    else:
        npz_paths = sorted(glob.glob(os.path.join(out_root, "RUN_*", "talys_results_*.npz")))

    if not npz_paths:
        print(f"[fix-rates] No talys_results_*.npz files found under {out_root}.")
        return

    tally = {"fixed": 0, "still_failed": 0, "skipped_has_rate": 0, "param_mismatch": 0}
    for npz_path in npz_paths:
        if not os.path.exists(npz_path):
            print(f"[fix-rates] {npz_path}: not found — skipping.")
            continue
        outcome = fix_missing_rate(npz_path, cfg, shared_out)
        tally[outcome] = tally.get(outcome, 0) + 1
        if only_npz and outcome == "param_mismatch":
            # tesseract.py reruns this for a fit without a rate: say why it cannot.
            raise SystemExit(
                f"[fix-rates] {npz_path}: saved with another \\opt block or fit_observable / "
                "fit_rate_source than tesseract.in, so its rate cannot be recomputed. Restore "
                "the configuration, or move the npz aside to refit.")

    print(
        f"\n[fix-rates] Done. {tally['fixed']} fixed, "
        f"{tally['still_failed']} still failing, "
        f"{tally['skipped_has_rate']} already had rate data, "
        f"{tally['param_mismatch']} skipped (param mismatch)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def resume_start(x0: np.ndarray, opt_params, ckpt: Optional[dict], n_logged: int):
    """
    The optimiser's start point for this fit, and a note for the log (or None).

    With an evaluation log the fit restarts from x0 and replays it. A
    checkpoint without a log (written by code before the log existed) falls
    back to starting from the checkpoint's best point, but only when that
    point lies inside the current bounds (the \\opt lines narrowed by any
    box or fit_constraints preset); otherwise the fit starts from x0.
    """
    x0 = np.asarray(x0, dtype=float)
    if n_logged:
        return x0, f"resuming: replaying {n_logged} logged evaluations from x0"
    if not ckpt:
        return x0, None
    params = np.asarray(ckpt['params'], dtype=float)
    lo = np.array([op.lo for op in opt_params], dtype=float)
    hi = np.array([op.hi for op in opt_params], dtype=float)
    if params.shape != x0.shape or not np.all(np.isfinite(params)) or \
            np.any(params < lo) or np.any(params > hi):
        return x0, (f"checkpoint parameters {params.tolist()} lie outside the bounds; "
                    "starting from x0")
    return params, (f"resuming from the checkpoint's best point (loss={ckpt['loss']:.6g}, "
                    f"nfev={ckpt['nfev']}, saved {ckpt['timestamp']}); no evaluation log, so "
                    "the path differs from an uninterrupted fit")


def _stop_killed(exc: Exception, key: str):
    """Exit EXIT_TALYS_KILLED, keeping this fit's checkpoint and evaluation log."""
    print(f"ERROR: {exc}. The fit stops; its checkpoint and evaluation log are kept, "
          f"so a retry resumes {key} where it stopped.", file=sys.stderr, flush=True)
    raise SystemExit(EXIT_TALYS_KILLED)


def main():
    """Run the fitter; a TALYS run killed on every attempt anywhere (the fit,
    the best-fit and rate runs, final_jacobian, the quasi-likelihood scale,
    --fix-missing-rates), a host failure under TALYS (TalysEnvironmentError)
    and an ENVIRONMENT_ERRNOS OSError anywhere exit EXIT_TALYS_KILLED,
    keeping the checkpoint and the evaluation log."""
    try:
        _main()
    except TalysKilledError as exc:
        print(f"ERROR: {exc}. Stopping with exit {EXIT_TALYS_KILLED}; the checkpoint and "
              "evaluation log are kept.", file=sys.stderr, flush=True)
        raise SystemExit(EXIT_TALYS_KILLED)
    except OSError as exc:
        if not is_environment_error(exc):
            raise
        print(f"ERROR: host or file-system failure: {exc!r}. Stopping with exit "
              f"{EXIT_TALYS_KILLED}; the checkpoint and evaluation log are kept.",
              file=sys.stderr, flush=True)
        raise SystemExit(EXIT_TALYS_KILLED)


def _main():
    ap = argparse.ArgumentParser(
        description="TALYS parameter optimiser driven by tesseract.in"
    )
    ap.add_argument(
        "--input", default="tesseract.in",
        help="Path to tesseract.in (default: tesseract.in in cwd)",
    )
    ap.add_argument(
        "--exp-file", default=None,
        help="Override exp_file from [talys] section of tesseract.in",
    )
    ap.add_argument(
        "--output-dir", default=None,
        help="Root directory for talys_opt/ output (overrides talys_output_dir in tesseract.in)",
    )
    ap.add_argument(
        "--debug-talys", action="store_true",
        help="Run one TALYS call at x0 with verbose output, print workdir files, then exit",
    )
    ap.add_argument(
        "--fix-missing-rates", action="store_true",
        help="For runs whose talys_results_*.npz already exists but has empty "
             "x_rate/y_best_rate (TALYS failed to produce the channel rate on the "
             "original run), reuse the saved best-fit params to rerun TALYS "
             "for the rate only (no re-optimisation), patch the npz in place, "
             "and note the update in talys_optimization.out. With --run-idx or "
             "--exp-file, fixes only that one run; otherwise scans every "
             "RUN_*/talys_results_*.npz under the output root. Then exits.",
    )
    ap.add_argument(
        "--run-idx", type=int, default=None,
        help="With --fix-missing-rates, fix only RUN_{run-idx}'s npz (found as "
             "RUN_{run-idx}/talys_results_*.npz under the output root) — lets a "
             "condor job file reuse $(Process) directly without reconstructing "
             "the exp_file name. Ignored outside --fix-missing-rates mode.",
    )
    args = ap.parse_args()
    # A talys executable that ran and later cannot be started is a host failure.
    _TALYS_STATE['available'] = False

    # ── Load config ───────────────────────────────────────────────────────────
    cfg = load_config(args.input)
    if args.exp_file:
        cfg['script']['exp_file'] = args.exp_file

    # ── Output directory setup ────────────────────────────────────────────────
    script       = cfg['script']
    out_root     = args.output_dir or script.get('talys_output_dir', 'talys_opt')
    exp_file_cfg = script.get('exp_file', '')
    stem_cfg     = os.path.splitext(os.path.basename(exp_file_cfg))[0]
    run_m        = re.search(r'_run(\d+)', stem_cfg)
    run_idx      = run_m.group(1) if run_m else "0"
    run_dir      = os.path.join(out_root, f"RUN_{run_idx}")
    os.makedirs(run_dir, exist_ok=True)
    shared_out   = os.path.join(out_root, "talys_optimization.out")
    print(f"[talys_opt] output root : {out_root}")
    print(f"[talys_opt] run dir     : {run_dir}")
    print(f"[talys_opt] shared log  : {shared_out}")

    opt_params = cfg['opt_params']
    if not opt_params:
        raise SystemExit(
            "No optimisation parameters found in \\opt block of tesseract.in.\n"
            "Add lines of the form  'keyword [qualifiers] x0 lo hi'  inside \\opt."
        )

    # ── Rate-recovery mode: patch missing rates in existing npz, then exit ────
    # Doesn't need the original exp_file CSV — x_exp is read back from each
    # npz itself, so a single run's fix cannot disturb any other run's data.
    if args.fix_missing_rates:
        only_npz = None
        if args.run_idx is not None:
            run_glob = os.path.join(out_root, f"RUN_{args.run_idx}", "talys_results_*.npz")
            matches  = sorted(glob.glob(run_glob))
            if not matches:
                raise SystemExit(f"[fix-rates] No npz found matching {run_glob}.")
            if len(matches) > 1:
                raise SystemExit(
                    f"[fix-rates] Expected exactly one npz for RUN_{args.run_idx}, "
                    f"found {len(matches)}: {matches}"
                )
            only_npz = matches[0]
        elif args.exp_file:
            only_npz = os.path.join(run_dir, f"talys_results_{stem_cfg}.npz")
        fix_missing_rates_batch(out_root, cfg, only_npz=only_npz)
        raise SystemExit(0)

    # ── Load experimental data ────────────────────────────────────────────────
    exp_file = script.get('exp_file')
    if not exp_file or not os.path.exists(exp_file):
        raise FileNotFoundError(
            f"Experimental data file not found: {exp_file!r}\n"
            "Set exp_file in the [talys] section of tesseract.in."
        )

    exp_table   = read_exp_table(exp_file)
    x_exp       = exp_table[:, 0]
    y_exp       = exp_table[:, 1]
    EXP_REL_ERR = float(script.get('exp_rel_err', '0.10'))
    y_err       = (exp_table[:, 2] if exp_table.shape[1] >= 3 else EXP_REL_ERR * y_exp)
    E_FIT_MIN   = float(script.get('e_fit_min', '2.0'))
    # Optional upper edge, e.g. to leave out energies where the sampled
    # resonance cross section is not physical (overlapping resonances).
    E_FIT_MAX   = float(script['e_fit_max']) if script.get('e_fit_max') else np.inf
    SIGMA_FLOOR = float(script['exp_sigma_floor']) if script.get('exp_sigma_floor') else 1e-10
    mask        = fit_mask(x_exp, y_exp, E_FIT_MIN, E_FIT_MAX, SIGMA_FLOOR)

    if np.any(~np.isfinite(y_exp)):
        raise ValueError("Experimental y contains non-finite values.")
    if np.any(y_exp < 0):
        raise ValueError("Experimental y contains negative values.")

    # Attach energy grid to cfg so write_talys_files can use it
    cfg['_x_exp'] = x_exp

    # TALYS is averaged over the same bins as the data: N_PER_BIN
    # Gauss-Legendre energies per bin (1 = bin centres only, the previous
    # behaviour). Comparing TALYS's value at a bin centre to the bin-averaged
    # data is biased for a steep cross section, growing with the bin width --
    # exactly the effect a bin-width study is trying to measure.
    BIN_WIDTH = exp_bin_width(exp_file, x_exp, script)
    GRID_STEP = float(script['talys_grid_step']) if script.get('talys_grid_step') else None
    N_PER_BIN = int(script.get('talys_points_per_bin', default_points_per_bin(GRID_STEP)))
    talys_where = configure_talys_energies(cfg, x_exp, BIN_WIDTH, N_PER_BIN, GRID_STEP)
    OBSERVABLE  = fit_observable(script)
    RATE_SOURCE = fit_rate_source(script)
    print(f"[talys_opt] observable: {OBSERVABLE} ({observable_description(cfg)}); "
          f"best-fit rate: {RATE_SOURCE}")
    if RATE_SOURCE != 'astrorate' and _low_precision_warning(cfg):
        print(f"[talys_opt] WARNING: {_low_precision_warning(cfg)}")
    print(f"[talys_opt] data bins: width {BIN_WIDTH:g} MeV; TALYS {talys_where}; "
          f"fit window {_fit_window_text(E_FIT_MIN, E_FIT_MAX)}, data above {SIGMA_FLOOR:g} mb "
          f"({int(mask.sum())} of {len(mask)} bins)")

    # ── Debug mode: one verbose TALYS call at x0, then exit ──────────────────
    if args.debug_talys:
        X0_dbg = np.array([op.x0 for op in cfg['opt_params']], dtype=float)
        with tempfile.TemporaryDirectory(prefix="talys_debug_") as wd:
            inp = write_talys_files(wd, X0_dbg, cfg, astro="n", astrogs="n")
            run_talys(wd, inp, verbose=True)
            names = (['binary.tot'] if OBSERVABLE == 'binary'
                     else talys_cross_section_candidates(cfg))
            for name in names:
                output_path = os.path.join(wd, name)
                if os.path.isfile(output_path):
                    print(f"\n[debug] {name} contents:\n")
                    with open(output_path) as fh:
                        print(fh.read())
                    break
            else:
                print(f"\n[debug] No channel cross-section output was created; expected {names}.")
        raise SystemExit(0)

    # ── Checkpoint: resume this fit if it was evicted ─────────────────────────
    # One checkpoint.json per run directory, one entry per fit (keyed by the
    # data file), so fits for different bin widths never resume from each
    # other. Next to it, evals_<key>.jsonl logs every successful TALYS run; a
    # resumed fit restarts from x0 and replays the log (see
    # evaluation_log_path), so it ends where the uninterrupted fit would.
    checkpoint_path = os.path.join(run_dir, "checkpoint.json")
    checkpoint_key  = stem_cfg
    eval_log        = evaluation_log_path(checkpoint_path, checkpoint_key)
    X0 = np.array([op.x0 for op in opt_params], dtype=float)
    try:
        ckpt = checkpoint_load(checkpoint_path, checkpoint_key, [op.name for op in opt_params])
    except Exception as exc:
        if is_environment_error(exc):
            raise
        ckpt = None
        print(f"[checkpoint] WARNING: could not load checkpoint ({exc}), starting from x0.", flush=True)

    # ── Optimisation setup ────────────────────────────────────────────────────
    method  = script.get('method',  'Powell')
    maxiter = int(script.get('maxiter', '250'))
    xtol    = float(script.get('xtol',  '1e-3'))
    ftol    = float(script.get('ftol',  '1e-3'))

    options = {"disp": True, "maxiter": maxiter}
    if method.lower() == "powell":
        options.update({"xtol": xtol, "ftol": ftol})
    else:
        options.update({
            "xatol": float(script.get('xatol', str(xtol))),
            "fatol": float(script.get('fatol', str(ftol))),
        })

    obj = make_objective(cfg, x_exp, y_exp, y_err, mask,
                         checkpoint_path=checkpoint_path, checkpoint_key=checkpoint_key,
                         eval_log_path=eval_log, record_residuals=method.lower() in _LSQ_METHODS)
    X0, resume_note = resume_start(X0, opt_params, ckpt, obj.replay['loaded'])
    if resume_note:
        # The first line's format is what the study scripts search for.
        print(f"[checkpoint] Resuming {checkpoint_key} from {checkpoint_path}\n  {resume_note}",
              flush=True)
    resume_info = {'resumed_from_checkpoint': bool(ckpt) or obj.replay['loaded'] > 0,
                   'checkpoint_nfev': int(ckpt['nfev']) if ckpt else 0}

    widths = prior_widths(opt_params, float(script.get('prior_rel_std', '0.15')),
                          float(script.get('prior_abs_floor', '0.01')))
    print(f"\nOptimising {len(opt_params)} parameter(s):")
    for op, width in zip(opt_params, widths):
        prior_text = f"prior sigma={width:.4g}" if np.isfinite(width) else "no prior"
        print(f"  {op.name:20s}  x0={op.x0}  bounds=[{op.lo:.6g}, {op.hi:.6g}]  {prior_text}")
    print(f"\nMethod: {method}  |  maxiter: {maxiter}  |  E_fit_min: {E_FIT_MIN} MeV  |  "
          f"objective: {obj.fit_objective}")
    print("=" * 60)

    def callback(xk):
        best_loss, _ = obj.state['best']
        vals = "  ".join(
            f"{opt_params[i].name}={xk[i]:.4g}" for i in range(len(opt_params))
        )
        print(f"loss={best_loss:.4e}  {vals}", flush=True)

    try:
        if method.lower() in _LSQ_METHODS:
            res = run_least_squares(obj, X0, cfg)
        else:
            res = minimize(obj, X0, method=method, options=options, callback=callback)
    except TalysKilledError as exc:
        _stop_killed(exc, checkpoint_key)
    resume_info['replayed_evaluations'] = int(obj.replay['used'])
    if obj.replay['used']:
        print(f"[checkpoint] {checkpoint_key}: {obj.replay['used']} of {obj.state['count']} "
              f"evaluations replayed from {eval_log}", flush=True)

    print("\n=== Optimisation complete ===")
    print(res)
    params_best = np.asarray(res.x, dtype=float)
    burst = obj.state['crash_burst']
    if obj.state['best'][1] is None and len(burst) >= CRASH_BURST_MIN \
            and len(burst) == obj.state['failed_runs'] and not obj.state['burst_is_physics'] \
            and _first_burst_on_this_host(obj.bursts_path):
        # Every TALYS run of the fit crashed at once with the same signal,
        # fewer than CANARY_AFTER_FAILURES times: the host, as for a burst,
        # unless an earlier attempt stopped so on another host.
        raise TalysEnvironmentError(
            f"all {len(burst)} TALYS runs crashed with signal {burst[-1][0]}, each within "
            f"{max(c[1] for c in burst):.2f} s, and none succeeded: the host, not the parameters")
    if obj.state['best'][1] is None:
        # Every evaluation failed: res.x is just the start point (least_squares
        # reports its fill residuals, not 1e99, hence the state check). The
        # checkpoint and evaluation log are kept for the record.
        raise SystemExit(f"ERROR: no TALYS evaluation succeeded in {obj.state['count']} tries "
                         "(objective 1e99); no results saved.")
    ended_on_failed_point = not np.isfinite(res.fun) or res.fun >= BIG
    if ended_on_failed_point:
        # Powell can step onto a failed point after a line search whose
        # points all failed and report it (clw4 34Ar run 5, 2026-12-20). The
        # best point seen is a valid fit: keep it.
        params_best = np.asarray(obj.state['best'][1], dtype=float)
        print(f"WARNING: the optimiser ended on a failed point (objective 1e99); using the best "
              f"point seen (loss {obj.state['best'][0]:.6g}).", flush=True)
    n_failed_evals = int(obj.state['failed_runs'])
    if n_failed_evals:
        print(f"WARNING: {n_failed_evals} TALYS evaluation(s) of this fit failed and were scored "
              f"as 1e99 (n_failed_evals in the npz).", flush=True)
    print("\nBest-fit parameters:")
    for i, op in enumerate(opt_params):
        print(f"  {op.name} = {params_best[i]:.6g}")
    # ── Best-fit XS curve ─────────────────────────────────────────────────────
    try:
        out_xs = run_talys_get_xs(params_best, cfg)
    except TalysKilledError as exc:
        _stop_killed(exc, checkpoint_key)
    if out_xs is None and np.array_equal(params_best, obj.state['best'][1]):
        # The fit evaluated this point successfully (here or in the replayed
        # log), so TALYS failing there now is the host (D2, review 7).
        _stop_killed(TalysEnvironmentError(
            f"TALYS now fails at the best-fit parameters {params_best.tolist()}, where it "
            "succeeded during the fit: the host, not the parameters"), checkpoint_key)
    if out_xs is None:
        # No npz can be written; exit non-zero so the failure is not silent.
        # The point was evaluated during the fit, so a rerun can replay the
        # log up to here: keep the checkpoint and the evaluation log.
        raise SystemExit("ERROR: TALYS failed at best-fit parameters; no results saved.")
    x_t, y_t = out_xs
    # At a finite evaluation limit, a trial probe can differ from the returned
    # parameters. Associate diagnostics with the parameters and curve we save.
    fit_info = obj.statistics(params_best, y_t, diagnostics=True)
    fit_info.update(optimizer_objective=float(res.fun), e_fit_min=E_FIT_MIN, e_fit_max=E_FIT_MAX,
                    exp_sigma_floor=SIGMA_FLOOR, talys_points_per_bin=N_PER_BIN, bin_width=BIN_WIDTH,
                    n_failed_evals=n_failed_evals, ended_on_failed_point=ended_on_failed_point,
                    **resume_info)
    jac = getattr(res, 'jac', None)
    if jac is None and str(script.get('final_jacobian', 'n')).strip().lower() in ('y', 'yes', 'true', '1'):
        jac = final_jacobian(obj, params_best, opt_params, script)
    fit_info.update(parameter_diagnostics(opt_params, params_best, jac))
    if GRID_STEP:
        fit_info.update(talys_grid_step=GRID_STEP)
    y_bin = talys_to_bins(y_t, cfg, len(y_exp))
    print(f"Objective chi2 + prior = {fit_info['objective']:.6g} "
          f"(chi2 = {fit_info['chi2']:.6g}, prior = {fit_info['prior']:.6g})")
    print(f"Min reduced chi-square = {fit_info['chi2_red']:.6g} (dof = {fit_info['dof']})")
    plot_best_fit_xs(cfg, x_exp, y_exp, x_t, y_t, params_best, y_err=y_err,
                     out_dir=run_dir, y_bin=y_bin, e_fit_min=E_FIT_MIN, e_fit_max=E_FIT_MAX)

    # ── Reaction rate at best fit ─────────────────────────────────────────────
    x_rate: np.ndarray = np.array([])
    y_rate: np.ndarray = np.array([])
    rate_info: dict = {}
    try:
        x_rate, y_rate, rate_info = best_fit_rates(params_best, cfg)
        if len(x_rate):
            rmc_path   = script.get('rates_mc_file', 'RatesMC.out')
            ratesmc_xy = read_ratesmc_file(rmc_path)
            if ratesmc_xy is None:
                print(f"\nNOTE: {rmc_path} not found — it will not be plotted.")
            plot_reaction_rate(cfg, x_rate, y_rate, ratesmc_xy=ratesmc_xy,
                               out_dir=run_dir, label=RATE_LABELS[RATE_SOURCE])
    except TalysKilledError as exc:
        _stop_killed(exc, checkpoint_key)
    except Exception as exc:
        if is_environment_error(exc):     # not a rate failure: the host
            _stop_killed(exc, checkpoint_key)
        print(f"\nWARNING: Could not compute/plot reaction rate: {exc!r}")
    fit_info.update(fit_observable=OBSERVABLE, fit_rate_source=RATE_SOURCE,
                    fit_rate_primary=RATE_PRIMARY[RATE_SOURCE], **rate_info)

    # ── Write shared output file (flock-protected) and save .npz ─────────────
    write_optimization_output(cfg, res, params_best, x_t, y_t,
                               x_rate if len(x_rate) else None,
                               y_rate if len(y_rate) else None,
                               out_file=shared_out, fit_info=fit_info)
    save_results(cfg, x_exp, y_exp, y_err, x_t, y_t, x_rate, y_rate, params_best,
                 out_dir=run_dir, y_bin=y_bin, fit_info=fit_info)

    # This fit is done: drop its checkpoint entry (the file goes when empty)
    # and its evaluation log
    checkpoint_clear(checkpoint_path, checkpoint_key)
    evaluation_log_clear(eval_log)
    if obj.bursts_path:
        evaluation_log_clear(obj.bursts_path)


if __name__ == "__main__":
    exit_on_sigterm()   # condor eviction: remove the temporary npz on the way out
    main()
