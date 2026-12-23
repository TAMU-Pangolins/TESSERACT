"""
Exit widths summed over final states: discrete levels plus the HFB continuum.

For a resonance (E_r, J^pi) decaying by a particle or a gamma ray, the exit
width given to RatesMC is the sum over every reachable final state f of a
Porter-Thomas (chi^2, nu = 1) draw about that state's mean partial width:

* particle exits:  <Gamma_f> = 2 <gamma^2> P_l(E_f),
  E_f = E_r + S_proj - S_exit - E_x,f, l = lowest allowed by J^pi, the
  ejectile's and the state's J^pi; one <gamma^2> (reduced width) for all f.
  This is exit_channel_model "theta2" (default). "hf" sums every (l, s)
  channel with l <= l_min + 4 at the same <gamma^2>, "hfsf" the same channels
  with a constant nucleon strength function, <gamma_c^2> = S gamma_W^2 D
  (NUCLEON_STRENGTH_FUNCTIONS); both cap and draw per channel.
* gamma exits (Hauser-Feshbach strength-function form):
  <Gamma_f> = f_XL(E_gamma) E_gamma^(2L+1) D_Jpi(E_x,i),
  E_gamma = E_r + S_proj - E_x,f, L = lowest multipole (E or M by the
  parity change, L <= 2), D = 1 / rho_Jpi of the resonance from HFB.
  f_E1, f_E2: standard Lorentzians with RIPL giant-resonance systematics;
  f_M1: constant, from the Kopecky-Uhl ratio to f_E1 at 7 MeV.
  gamma_width_scale (default 1.0) multiplies every gamma <Gamma_f>; truth v2
  uses 1/2.41, a data-based rescaling to RIPL-3 <Gamma_gamma> (see
  docs/configuration.md). Particle widths are never scaled.

Final states: the discrete levels of the TALYS/RIPL level file up to the
level to which the scheme is complete (n_high in the RIPL .cor file, or the
last level from the ground state up with measured J and pi), then the HFB
level density of the final nucleus in bins of width dU above that energy.
A continuum bin with N states of one J^pi contributes the sum of N draws,
i.e. <Gamma> chi^2_N.

RatesMC takes one exit width per resonance; it is given the sum, with the L
and E_xf of the largest single contribution so that its energy dependence
follows the dominant channel.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from common.densities_retrieval import spin_grid
from .read_qvals import ELEMENT_SYMBOLS

HBARC_MEV_FM = 197.3269804
# 1 / (pi hbar c)^2 in mb^-1 MeV^-2: (pi * 197.327 MeV fm)^2 = 3.8434e5 MeV^2 fm^2, 1 fm^2 = 10 mb
_KAPPA = 1.0 / (np.pi * HBARC_MEV_FM) ** 2 / 10.0

_Z_TO_SYMBOL = {z: s for s, z in ELEMENT_SYMBOLS.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Discrete levels
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Level:
    E: float      # excitation energy, MeV
    J: float
    parity: int   # +1 / -1
    measured: bool  # J and pi from experiment (not assigned by TALYS)


def default_levels_dir() -> Optional[Path]:
    """TALYS's structure/levels/final directory: $TALYS_LEVELS, else next to `talys` on PATH."""
    env = os.environ.get("TALYS_LEVELS")
    if env and Path(env).is_dir():
        return Path(env)
    exe = shutil.which("talys")
    if exe:
        cand = Path(exe).resolve().parent.parent / "structure" / "levels" / "final"
        if cand.is_dir():
            return cand
    return None


@lru_cache(maxsize=64)
def read_levels(levels_dir: str, Z: int, A: int) -> Tuple[Level, ...]:
    """All levels of (Z, A) from a TALYS/RIPL <Symbol>.lev file (fixed-format)."""
    sym = _Z_TO_SYMBOL.get(int(Z))
    if sym is None:
        raise ValueError(f"No element symbol for Z={Z}")
    path = Path(levels_dir) / f"{sym}.lev"
    lines = path.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        try:
            z, a = int(line[0:4]), int(line[4:8])
            n_lines, n_lev = int(line[8:13]), int(line[13:18])
        except ValueError:
            continue
        if (z, a) != (int(Z), int(A)):
            continue
        levels: List[Level] = []
        k = i + 1
        while len(levels) <= n_lev and k < len(lines):
            row = lines[k]
            E, J = float(row[4:15]), float(row[15:21])
            par, nb = int(row[24:26]), int(row[26:29])
            flags = row[58:60] if len(row) >= 60 else ""
            levels.append(Level(E, J, par, flags.strip() == ""))
            k += 1 + nb
        return tuple(levels)
    raise KeyError(f"No levels for Z={Z}, A={A} in {path}")


def discrete_final_states(levels_dir: str, Z: int, A: int,
                          cor_path: Optional[str] = None) -> Tuple[Tuple[Level, ...], float]:
    """
    Levels of the complete part of the scheme, and the energy above which
    the HFB continuum takes over (the last such level's energy).
    """
    levels = read_levels(str(levels_dir), Z, A)
    n_high = None
    if cor_path:
        entry = _cor_n_high(str(cor_path)).get((int(Z), int(A)))
        if entry is not None:
            n_high = entry
    if n_high is None:
        n_high = 0
        while n_high + 1 < len(levels) and levels[n_high + 1].measured:
            n_high += 1
    keep = tuple(lv for lv in levels[: n_high + 1] if lv.J >= 0 and lv.parity in (1, -1))
    return keep, (keep[-1].E if keep else 0.0)


@lru_cache(maxsize=32)
def _cor_n_high(cor_path: str) -> dict:
    out = {}
    try:
        for line in Path(cor_path).read_text(errors="replace").splitlines():
            p = line.split()
            if len(p) >= 6:
                try:
                    out[(int(p[0]), int(p[1]))] = int(p[3])
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Continuum (HFB)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Continuum:
    """HFB states above E_cut: bin centres U (MeV), and N[bin, J, parity] states."""
    U: np.ndarray            # (nU,)
    J: np.ndarray            # (nJ,)
    N_pos: np.ndarray        # (nU, nJ) expected number of + parity states per bin
    N_neg: np.ndarray        # (nU, nJ)


def hfb_continuum(record, A: int, E_cut: float, U_max: float, dU: float) -> Continuum:
    """Expected numbers of states of each J^pi in bins of width dU over (E_cut, U_max]."""
    if not np.isfinite(dU) or dU <= 0.0:
        raise ValueError("Continuum bin width must be finite and positive")
    J = spin_grid(A)
    if U_max <= E_cut:
        empty = np.zeros((0, len(J)))
        return Continuum(np.zeros(0), J, empty, empty)
    edges = np.arange(E_cut, U_max, dU)
    edges = np.append(edges, U_max)
    U = 0.5 * (edges[:-1] + edges[1:])
    width = np.diff(edges)

    def counts(block):
        return np.column_stack([
            np.clip(np.interp(U, block.U, block.rho_J[:, k], left=0.0), 0.0, None) * width
            for k in range(block.rho_J.shape[1])
        ])
    return Continuum(U, J, counts(record.positive), counts(record.negative))


def level_density_Jpi(record, A: int, U: float, J: float, parity: int) -> float:
    """rho_Jpi(U) in MeV^-1 from an HFB record (0 below the table)."""
    block = record.positive if parity > 0 else record.negative
    k = int(np.argmin(np.abs(spin_grid(A) - J)))
    return float(max(np.interp(U, block.U, block.rho_J[:, k], left=0.0), 0.0))


# ─────────────────────────────────────────────────────────────────────────────
# Gamma strength functions (MeV^-(2L+1))
# ─────────────────────────────────────────────────────────────────────────────
def _gdr(A: int, Z: int):
    """RIPL E1 giant-dipole systematics: (E0 MeV, Gamma0 MeV, sigma0 mb)."""
    N = A - Z
    E0 = 31.2 * A ** (-1 / 3) + 20.6 * A ** (-1 / 6)
    G0 = 0.026 * E0 ** 1.91
    s0 = 1.2 * 120.0 * N * Z / (A * np.pi * G0)
    return E0, G0, s0


def _gqr(A: int, Z: int):
    """RIPL E2 giant-quadrupole systematics: (E0 MeV, Gamma0 MeV, sigma0 mb)."""
    E0 = 63.0 * A ** (-1 / 3)
    G0 = 6.11 - 0.012 * A
    s0 = 0.00015 * Z ** 2 * E0 ** 2 / (A ** (1 / 3) * G0)
    return E0, G0, s0


def _lorentzian(Eg, L, E0, G0, s0):
    """Standard Lorentzian strength function of multipolarity L."""
    Eg = np.asarray(Eg, dtype=float)
    return (_KAPPA / (2 * L + 1)) * s0 * G0 ** 2 * Eg ** (3 - 2 * L) / (
        (Eg ** 2 - E0 ** 2) ** 2 + Eg ** 2 * G0 ** 2)


def strength(XL: str, Eg, A: int, Z: int) -> np.ndarray:
    """f_XL(E_gamma) for XL in {"E1", "M1", "E2"}; 0 for higher multipoles."""
    if XL == "E1":
        return _lorentzian(Eg, 1, *_gdr(A, Z))
    if XL == "M1":
        f_e1_7 = float(_lorentzian(7.0, 1, *_gdr(A, Z)))
        return np.full_like(np.asarray(Eg, dtype=float), f_e1_7 / (0.0588 * A ** 0.878))
    if XL == "E2":
        return _lorentzian(Eg, 2, *_gqr(A, Z))
    return np.zeros_like(np.asarray(Eg, dtype=float))


def gamma_multipole(J_i: float, pi_i: int, J_f: float, pi_f: int) -> Optional[str]:
    """Lowest multipole (E1, M1 or E2) connecting J_i^pi_i -> J_f^pi_f, or None."""
    L = max(1, int(round(abs(J_i - J_f))))
    if L > int(round(J_i + J_f)):
        return None  # 0 -> 0
    change = pi_i * pi_f
    for L_try in (L, L + 1):
        if L_try > 2 or L_try > int(round(J_i + J_f)):
            break
        kind = "E" if change == (-1) ** L_try else "M"
        XL = f"{kind}{L_try}"
        if XL in ("E1", "M1", "E2"):
            return XL
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Summed exit width
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ExitWidth:
    Gamma_eV: float     # summed exit width (eV)
    L: Optional[int]    # l or L of the largest contribution (None if Gamma = 0)
    Exf_MeV: float      # excitation energy of the largest contribution's final state
    n_open: int         # number of discrete states + continuum bins contributing


# Exit-channel models of particle widths (exit_channel_model).
EXIT_CHANNEL_MODELS = ("theta2", "hf", "hfsf")

# l window of the channel sum: channels with l <= l_min + EXIT_L_WINDOW.
EXIT_L_WINDOW = 4

# Nucleon strength functions S = <theta^2> rho_Jpi(CN) (MeV^-1) of the hfsf
# model per level-density source, from scripts/derive_nucleon_strength.py
# (frozen rule of the exit-channel preregistration prereg_exit_v1, section 3;
# data only, nothing fitted to a model output):
#   S_p: geometric mean of <theta_p^2> rho_Jpi(src; CN, E_x) over the 12 proton
#        sequences of 36Ar, 40Ca, 43Sc and 45Sc of Pogrebnyak et al., PRC 88,
#        015808 (2013), Table II (R0 = 1.25 fm), E_x the middle of each range;
#   S_n: geometric mean of theta^2_eq rho_bar_Jpi(src; CN, S_n) over the RIPL-3
#        s-wave strength functions S0 of 25Mg, 27Al, 28Si, 31P, 32S, 35Cl, 39K
#        and 40Ca, theta^2_eq = S0 D0 / (2 k(1 eV) R <g> gamma_W^2).
# "scatter" is the geometric standard deviation (a factor) over the n
# sequences / targets, a systematic of S. Values are the script's output to
# 3 significant figures (2026-12-23, from the checked-in data/densities TALYS
# tables and the RIPL-3 HFB tables with the .cor corrections): talys_ld1
# 0.06587 / 0.03038, quoted as 0.066 / 0.030 in the preregistration (whose
# prototype also used k(1 eV) with mu in neutron masses, giving S_n 0.03025;
# the script uses mu in u).
NUCLEON_STRENGTH_FUNCTIONS = {
    "talys_ld1": {"S_p": 0.0659, "S_n": 0.0304, "n_p": 12, "n_n": 8,
                  "scatter_p": 1.99, "scatter_n": 2.63},
    "talys_ld2": {"S_p": 0.0734, "S_n": 0.0276, "n_p": 12, "n_n": 8,
                  "scatter_p": 2.18, "scatter_n": 2.70},
    "hfb":       {"S_p": 0.0677, "S_n": 0.0475, "n_p": 12, "n_n": 8,
                  "scatter_p": 3.23, "scatter_n": 2.71},
}


def exit_channels(J: float, pi: int, s_e: float, pi_e: int, J_f: float, pi_f: int,
                  l_max: int = 8, l_window: Optional[int] = EXIT_L_WINDOW) -> Tuple[Tuple[int, float], ...]:
    """
    (l, s) exit channels of a J^pi resonance decaying to a J_f^pi_f state by an
    ejectile of spin s_e and parity pi_e.

    Channel spin s = |J_f - s_e| ... J_f + s_e; l = |J - s| ... J + s (the
    rounding of nucres.generator._allowed_L_values, so the lowest l is the one
    of the theta2 model) with parity pi = pi_f pi_e (-1)^l and l <= l_max; then
    only l <= l_min + l_window (l_min the lowest allowed l; no window for
    None). Ordered by l, then s. Inconsistent spins (J - s half-integer)
    give no channel.
    """
    return _exit_channels(float(J), int(pi), float(s_e), int(pi_e), float(J_f), int(pi_f),
                          int(l_max), None if l_window is None else int(l_window))


@lru_cache(maxsize=100000)
def _exit_channels(J, pi, s_e, pi_e, J_f, pi_f, l_max, l_window):
    out = []
    for two_s in range(int(round(2 * abs(J_f - s_e))), int(round(2 * (J_f + s_e))) + 1, 2):
        if (int(round(2 * J)) - two_s) % 2:
            continue   # J - s half-integer: inconsistent spins, no channel
        s = two_s / 2.0
        for l in range(int(np.ceil(abs(J - s))), int(np.floor(J + s)) + 1):
            if l <= l_max and pi == pi_f * pi_e * (-1) ** l:
                out.append((l, s))
    if not out:
        return ()
    out.sort()
    if l_window is not None:
        l_min = out[0][0]
        out = [c for c in out if c[0] <= l_min + l_window]
    return tuple(out)


class FinalStateModel:
    """
    Summed exit widths for one reaction.

    kind: "particle" or "gamma".
    final_Z, final_A: nucleus the exit leaves behind (residual, or compound
      for gamma).
    levels: discrete final states; continuum: HFB states above them.
    S_proj, S_exit: separation energies (MeV) from the template.
    particle exits: ejectile spin/parity, penetrability factory pen(l) ->
      callable P(E), and the mean reduced width (eV) per final state.
    gamma exits: compound HFB record (for D) and its A; gamma_width_scale
      multiplies every mean gamma width (ignored for particle exits).

    exit_channel_model (particle exits only; gamma widths never change):
      "theta2" (default) one channel per final state, the lowest allowed l,
        <Gamma_f> = 2 P_l gamma2_mean_eV, capped at T = 2 pi <Gamma_f> / D <=
        unitarity_limit per final state;
      "hf" every (l, s) channel with l <= l_min + 4 (exit_channels), each
        <Gamma_c> = 2 P_l gamma2_mean_eV, capped per channel;
      "hfsf" the same channel sum with <gamma_c^2> = strength_function *
        wigner_eV * D_Jpi(CN, E) (strength_function in MeV^-1, D in MeV, i.e.
        T_c = 4 pi P_l gamma_W^2 S), capped per channel. Needs the
        resonance's own J^pi spacing D_eV.
    """

    def __init__(self, kind, final_Z, final_A, levels: Sequence[Level], continuum: Continuum,
                 S_proj, S_exit=0.0, ejectile_spin=0.5, ejectile_parity=1,
                 pen=None, gamma2_mean_eV=None, compound_record=None, compound_A=None,
                 l_max=8, gamma_width_scale: float = 1.0, exit_channel_model: str = "theta2",
                 strength_function: Optional[float] = None, wigner_eV: Optional[float] = None):
        scale = float(gamma_width_scale)
        if not (np.isfinite(scale) and scale > 0.0):
            raise ValueError(f"gamma_width_scale must be finite and positive; got {gamma_width_scale!r}.")
        ecm = str(exit_channel_model).strip().lower()
        if ecm not in EXIT_CHANNEL_MODELS:
            raise ValueError(f"exit_channel_model must be one of {', '.join(EXIT_CHANNEL_MODELS)}; "
                             f"got {exit_channel_model!r}.")
        if kind != "particle" and ecm != "theta2":
            raise ValueError(f"exit_channel_model = {ecm} applies to particle widths only, "
                             f"not to a {kind} model.")
        if ecm == "hfsf":
            for name, v in (("strength_function", strength_function), ("wigner_eV", wigner_eV)):
                if v is None or not (np.isfinite(float(v)) and float(v) > 0.0):
                    raise ValueError(f"exit_channel_model = hfsf needs a finite positive {name}; "
                                     f"got {v!r}.")
        self.kind = kind
        self.gamma_width_scale = scale
        self.exit_channel_model = ecm
        self.strength_function = None if strength_function is None else float(strength_function)
        self.wigner_eV = None if wigner_eV is None else float(wigner_eV)
        self.Z, self.A = int(final_Z), int(final_A)
        self.levels = list(levels)
        self.cont = continuum
        self.S_proj, self.S_exit = float(S_proj), float(S_exit)
        self.s_e, self.pi_e = float(ejectile_spin), int(ejectile_parity)
        self.pen = pen
        self.g2 = gamma2_mean_eV
        self.cn = compound_record
        self.cn_A = compound_A
        self.l_max = int(l_max)

    @property
    def needs_spacing(self) -> bool:
        """True if the widths need the resonance's J^pi spacing D even without a unitarity cap."""
        return self.exit_channel_model == "hfsf"

    # -- selection rules (cached per J^pi pair) --------------------------------
    @staticmethod
    @lru_cache(maxsize=100000)
    def _l_particle(J, pi, s_e, pi_e, J_f, pi_f, l_max):
        from .generator import _allowed_L_values
        ls = [l for l in _allowed_L_values(J, s_e, J_f, pi, pi_e * pi_f) if l <= l_max]
        return ls[0] if ls else None

    @staticmethod
    @lru_cache(maxsize=100000)
    def _xl_gamma(J, pi, J_f, pi_f):
        return gamma_multipole(J, pi, J_f, pi_f)

    def _means(self, J, pi, J_f, pi_f, E_x, E_r, D_mev):
        """Mean partial widths (eV) to states J_f^pi_f at excitations E_x (array); and L."""
        E_x = np.asarray(E_x, dtype=float)
        if self.kind == "gamma":
            XL = self._xl_gamma(J, pi, J_f, pi_f)
            if XL is None or not D_mev:
                return None, None
            L = int(XL[1])
            Eg = E_r + self.S_proj - E_x
            m = np.where(Eg > 0.0,
                         strength(XL, np.clip(Eg, 1e-6, None), self.A, self.Z)
                         * np.clip(Eg, 0.0, None) ** (2 * L + 1) * D_mev * 1e6, 0.0)
            if self.gamma_width_scale != 1.0:   # default: untouched, byte-identical
                m = m * self.gamma_width_scale
            return m, L
        l = self._l_particle(J, pi, self.s_e, self.pi_e, J_f, pi_f, self.l_max)
        if l is None:
            return None, None
        E = E_r + self.S_proj - self.S_exit - E_x
        m = np.where(E > 0.0, 2.0 * self.g2 * self.pen(l)(np.clip(E, 1e-9, None)), 0.0)
        return m, l

    def _channel_means(self, J, pi, J_f, pi_f, E_x, E_r, red, cap):
        """hf / hfsf: [(l, mean width per channel (eV), capped)] to states J_f^pi_f at E_x."""
        chans = exit_channels(J, pi, self.s_e, self.pi_e, J_f, pi_f, self.l_max)
        if not chans:
            return []
        E = E_r + self.S_proj - self.S_exit - np.asarray(E_x, dtype=float)
        Ec = np.clip(E, 1e-9, None)
        by_l = {}
        out = []
        for l, _s in chans:
            if l not in by_l:
                m = np.where(E > 0.0, 2.0 * red * self.pen(l)(Ec), 0.0)
                if cap is not None:
                    m = np.minimum(m, cap)
                by_l[l] = m
            out.append((l, by_l[l]))
        return out

    def _reduced_width_per_channel(self, D_eV):
        """Mean reduced width (eV) of one (l, s) channel: hf gamma2_mean; hfsf S gamma_W^2 D."""
        if self.exit_channel_model == "hf":
            return float(self.g2)
        if D_eV is None or not (np.isfinite(D_eV) and D_eV > 0.0):
            raise ValueError(
                f"exit_channel_model = hfsf needs the resonance's J^pi level spacing D, got "
                f"D_eV = {D_eV!r} (no compound level density of that J^pi at E_r).")
        return self.strength_function * self.wigner_eV * float(D_eV) * 1e-6

    def _final_states(self, E_r, J, pi, D_eV, unitarity_limit):
        """
        Mean widths after the caps, before the Porter-Thomas draws, per final
        state: yields (index, E_x, n, [(L, mean)]) for each discrete level
        (index into self.levels, n None, means scalars) and for each continuum
        J^pi block (index None, E_x the bin centres, n the expected numbers of
        states, means arrays per bin). Closed states are skipped (levels) or
        have mean 0 (bins).
        """
        cap = (unitarity_limit * D_eV / (2.0 * np.pi)
               if (self.kind != "gamma" and unitarity_limit and D_eV and np.isfinite(D_eV)) else None)
        D = None
        if self.kind == "gamma":
            rho = level_density_Jpi(self.cn, self.cn_A, E_r + self.S_proj, J, pi)
            D = 1.0 / rho if rho > 0.0 else 0.0
        multi = self.kind == "particle" and self.exit_channel_model != "theta2"
        red = self._reduced_width_per_channel(D_eV) if multi else None

        for i, lv in enumerate(self.levels):
            if multi:
                chans = [(l, m) for l, m in
                         self._channel_means(J, pi, lv.J, lv.parity, lv.E, E_r, red, cap)
                         if float(m) > 0.0]
                if not chans:
                    continue
            else:
                m, L = self._means(J, pi, lv.J, lv.parity, lv.E, E_r, D)
                if m is None or float(m) <= 0.0:
                    continue
                if cap is not None:
                    m = np.minimum(m, cap)
                chans = [(L, m)]
            yield i, lv.E, None, chans
        c = self.cont
        if c.U.size:
            for parity, N in ((1, c.N_pos), (-1, c.N_neg)):
                for k, J_f in enumerate(c.J):
                    n = N[:, k]
                    if not np.any(n > 1e-6):
                        continue
                    if multi:
                        chans = self._channel_means(J, pi, float(J_f), parity, c.U, E_r, red, cap)
                        if not chans:
                            continue
                    else:
                        m, L = self._means(J, pi, float(J_f), parity, c.U, E_r, D)
                        if m is None:
                            continue
                        if cap is not None:
                            m = np.minimum(m, cap)
                        chans = [(L, m)]
                    yield None, c.U, n, chans

    def partial_mean_widths(self, E_r: float, J: float, pi: int, D_eV: Optional[float] = None,
                            unitarity_limit: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mean partial widths (eV) per final state of a resonance at E_r (MeV,
        CM) with J^pi: after the unitarity caps, before the Porter-Thomas
        draws, summed over the (l, s) channels.

        Returns (E_x, widths): the discrete levels (self.levels order, 0 when
        closed), then the continuum bins (self.cont.U), each bin summed over
        J_f^pi_f of <Gamma> times its expected number of states N. The sum of
        `widths` is the expectation of exit_width(...).Gamma_eV, which uses the
        same code path (same arguments).
        """
        nlev = len(self.levels)
        E_x = np.concatenate([np.array([lv.E for lv in self.levels], dtype=float),
                              np.asarray(self.cont.U, dtype=float)])
        out = np.zeros(E_x.size)
        for i, _E, n, chans in self._final_states(E_r, J, pi, D_eV, unitarity_limit):
            if i is not None:
                out[i] += sum(float(m) for _L, m in chans)
                continue
            for _L, m in chans:
                ok = (m > 0.0) & (n > 1e-6)
                out[nlev:] += np.where(ok, m * n, 0.0)
        return E_x, out

    def exit_width(self, E_r: float, J: float, pi: int, rng, D_eV: Optional[float] = None,
                   unitarity_limit: Optional[float] = None) -> ExitWidth:
        """Summed exit width of a resonance at E_r (MeV, CM) with J^pi.

        With `unitarity_limit` T and the resonance's level spacing `D_eV` (its
        own J^pi sequence), each particle final state's mean width (theta2) or
        each (l, s) channel's (hf, hfsf) is capped at T D / (2 pi), so its
        transmission 2 pi <Gamma> / D stays <= T. hfsf needs `D_eV` always.

        Porter-Thomas: one chi^2_1 draw per open channel of a discrete level,
        one chi^2_N draw per channel of a continuum bin of N states. L and
        Exf_MeV are those of the largest single draw.
        """
        total, best, best_L, best_E, n_open = 0.0, 0.0, None, 0.0, 0
        for i, E_x, n, chans in self._final_states(E_r, J, pi, D_eV, unitarity_limit):
            if i is not None:
                for L, m in chans:
                    g = float(m) * rng.chisquare(1)
                    total += g
                    if g > best:
                        best, best_L, best_E = g, L, E_x
                n_open += 1
                continue
            any_ok = None
            for L, m in chans:
                ok = (m > 0.0) & (n > 1e-6)
                if not np.any(ok):
                    continue
                any_ok = ok if any_ok is None else (any_ok | ok)
                g = m[ok] * rng.chisquare(n[ok])  # sum of n Porter-Thomas draws per bin
                total += float(g.sum())
                j = int(np.argmax(g))
                if g[j] > best:
                    best, best_L, best_E = float(g[j]), L, float(E_x[ok][j])
            if any_ok is not None:
                n_open += int(any_ok.sum())
        return ExitWidth(total, best_L, best_E, n_open)


def residual_cor_path(data_root, Z: int) -> Optional[str]:
    """
    Path of the RIPL-3 zZZZ.cor file (n_high of the discrete scheme) for Z.

    `data_root` None (or empty) resolves like the HFB level-density source
    ($NUCRES_DATA_ROOT, ~/.nucres/config.json, the checkout's
    data/densities/level-densities-hfb, then the user cache). Raises
    FileNotFoundError unless that directory holds the complete HFB dataset
    (102 .tab + 92 .cor); it never downloads, since concurrent condor jobs
    would race on the same directory. A missing dataset (e.g. a git-archive
    deploy, 2026-12-18) used to return None silently, which drops
    `discrete_final_states` to the "consecutive measured levels" cut and
    changes E_cut and every summed exit width.

    Returns None only when the dataset is complete and RIPL-3 has no .cor
    file for this Z (Z < 9 or Z > 100, e.g. an oxygen residual): the
    measured-levels cut is then the intended behaviour, as before.
    """
    from .config import resolve_data_root
    from .data import COR_Z_RANGE, _dataset_complete

    root = Path(data_root).expanduser() if data_root else resolve_data_root()
    if not _dataset_complete(root):
        raise FileNotFoundError(
            f"HFB level-density dataset missing or incomplete at {root} (need z008-z109.tab "
            f"and z009-z100.cor); the RIPL-3 .cor files give n_high, the discrete-level cut "
            f"of the summed exit widths. Run python download_data.py, deploy with "
            f"scripts/deploy_commit.sh (which copies the dataset), or set NUCRES_DATA_ROOT "
            f"or --data-root to a complete copy."
        )
    if int(Z) not in COR_Z_RANGE:
        return None
    return str(root / f"z{int(Z):03d}.cor")
