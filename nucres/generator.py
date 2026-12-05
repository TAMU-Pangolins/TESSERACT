from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.densities_retrieval import (
    J_index,
    spin_cutoff_sigma2,
    spin_grid,
)

from .hfb_adapter import load_level_density_record
from .physics import MASS_PROTON
from .rates import ReactionRateResult, na_sigma_v_from_sigma
from .resonance import Resonance, sigma_bw_constant
from .sampling import unfolded_wigner_placements


@dataclass(frozen=True)
class HFBSamplerConfig:
    r"""
    Configuration for synthesizing resonance spectra from HFB level densities.

    Attributes
    ----------
    Z : int
        Proton number used to resolve the HFB density tables.
    data_root : str or Path or None
        Optional override for the directory containing `zXXX.tab/.cor` files.
    A : int
        Mass number used when mapping HFB spin-grid columns.
    J : float
        Fixed resonance spin used when `sample_J` is disabled or as a fallback.
    pi : int
        Compound-nucleus (resonance) parity to sample: `+1` or `-1` for a
        single parity, or `0` (default) for both parities.
    s1, s2 : float
        Projectile and target spins.
    projectile_parity, target_parity : int
        Intrinsic ground-state parities of projectile and target (`+1`/`-1`).
        A resonance J^pi can be formed only by an orbital angular momentum l
        with pi = projectile_parity * target_parity * (-1)^l and
        |J - S| <= l <= J + S for some channel spin S.
    m1, m2 : float
        Projectile and target masses in kg.
    Gamma_i_mean_eV, Gamma_o_mean_eV : float
        Porter-Thomas scale parameters in eV: mean partial widths, or mean
        reduced widths when `widths_are_reduced` is true.
    delta_E_mev : float
        Bin width in MeV for Poisson sampling of level counts.
    E_min_mev, E_max_mev : float
        Energy window in MeV over which the synthetic spectrum is generated.
    n_density_points : int
        Number of points in the cached level-density grid.
    n_sigma_points : int
        Number of points in the output cross-section grid.
    U_offset_mev : float
        Offset applied in the default mapping from resonance energy to
        excitation energy \(U(E)\).
    seed : int or None
        Random seed passed to NumPy's default generator.
    sample_J : bool
        If true, sample resonance spins from the HFB record.
    auto_l1 : bool
        If true, set `L1` to the smallest allowed entrance l for each J^pi.
    drop_forbidden : bool
        If true (default), J^pi sequences that the entrance channel cannot
        form are removed before sampling, so they contribute no resonances.
    exit_kind : {"particle", "gamma"} or None
        Exit channel type, used to choose L2 per resonance. None leaves L2
        unset (the caller's fixed default is used).
    ejectile_spin, ejectile_parity : float, int
        Spin and parity of the emitted particle (ignored for gamma exits).
    final_spin, final_parity : float or None, int or None
        J^pi of the final state populated in the residual nucleus (assumed
        to be its ground state). If unknown (None), L2 is left unset.
    drop_exit_forbidden : bool
        If true (default), resonances that cannot decay to the final state
        (no allowed l, or a gamma transition 0 -> 0) are dropped: they would
        contribute nothing to this reaction.
    spacing_model : {"poisson", "wigner"}
        Model used to place resonance energies. `"poisson"` preserves the
        independent placement used historically. `"wigner"` generates a
        Wigner-surmise renewal ladder independently for every fixed
        :math:`J^\pi` sequence in unfolded HFB-density space.
    widths_are_reduced : bool
        If true, the sampled `Gamma_i`/`Gamma_o` are reduced widths that the
        caller converts to partial widths (as `build_ratesmc_input.py` does).
        No cross section is then computed, since summing Breit-Wigner terms
        over reduced widths would be meaningless; `sigma_barns` is None.
    Gamma_i_dof, Gamma_o_dof : float
        Degrees of freedom of the mean-preserving chi-square width draws.
        Positive infinity disables fluctuations.
    use_hfb_corrections : bool
        If true, renormalise the HFB level density with the RIPL-3 `.cor`
        (ctable, ptable) entry for this isotope, when the `.cor` file has
        one; isotopes without an entry keep the raw table.
    hfb_correction : (float, float) or None
        Explicit (ctable, ptable) for the compound nucleus, used instead of
        the `.cor` entry (e.g. interpolated from neighbours for an isotope
        RIPL-3 does not list). Applied whenever it is set.
    level_density_jpi : {"hfb", "equilibrated"}
        J^pi split of the compound density. `"hfb"` (default) keeps the
        table's own rho(U, J, pi). `"equilibrated"` uses
        rho(U, J, pi) = 1/2 rho_tot(U) P(J; sigma^2(U)) with rho_tot the
        (corrected) table total and P the spin-cutoff distribution
        (`common.densities_retrieval.equilibrate_jpi`), applied after any
        correction, so it changes only the J^pi split, not the level count.
    spin_cutoff_sigma2 : float or None
        Constant sigma^2 for the equilibrated split; None uses the RIPL-3
        back-shifted Fermi-gas systematic (`spin_cutoff_sigma2`).
    level_density_source : {"hfb", "talys_ld1", "talys_ld2"}
        Compound level density: the RIPL-3 HFB table (default) or a TALYS
        ldmodel 1 (constant temperature + Fermi gas) / 2 (back-shifted Fermi
        gas) table with TALYS's own J^pi split. The TALYS sources ignore
        `use_hfb_corrections` and reject `hfb_correction` and an
        `"equilibrated"` `level_density_jpi`
        (`hfb_adapter.load_level_density_record`).
    talys_ld_dir : str or Path or None
        Directory of the TALYS tables (`hfb_adapter.resolve_talys_ld_path`);
        None uses the checked-in data/densities.
    cluster_density : float
        Strong-alpha ("cluster") states per MeV added on top of the
        Porter-Thomas widths; 0 (default) disables them. See
        `_apply_cluster_states`.
    cluster_window_mev : float
        Cluster states lie within this many MeV above the entrance threshold
        (intersected with [E_min_mev, E_max_mev]).
    cluster_theta2_median, cluster_sigma_ln, cluster_theta2_max : float
        Log-normal distribution of the cluster theta^2 (median and log
        width), truncated above at `cluster_theta2_max`.
    cluster_l_weights : tuple of float or None
        Relative weights of entrance l = 0, 1, 2, ... for cluster states
        (l beyond the tuple get weight 0); None weights every allowed l
        equally.
    cluster_wigner_eV : float or None
        Entrance Wigner limit hbar^2 / (mu R^2) in eV, converting theta^2 to
        the reduced widths sampled here. Required when clusters are on.
    entrance_width_model : {"theta2", "strength_function"}
        Mean of the Porter-Thomas entrance reduced width. `"theta2"` (default)
        uses the constant `Gamma_i_mean_eV` (theta^2 gamma_W^2) for every level.
        `"strength_function"` uses <gamma^2>_Jpi(E_r) = s D_Jpi(E_r) with the
        constant strength function s = `entrance_strength` and D_Jpi = 1/rho_Jpi
        the spacing of the level's own J^pi sequence (from the active level
        density), so the average transmission 2 pi <Gamma>/D = 4 pi s P_l does
        not grow with the level density. Needs `widths_are_reduced`.
    entrance_strength : float or None
        Dimensionless entrance strength function s = <gamma^2>/D (gamma^2 with
        the channel radius R = r0 (A1^1/3 + A2^1/3) of the penetrabilities).
    entrance_theta2_max : float or None
        Optional ceiling on the per-level mean theta^2 = <gamma^2>/gamma_W^2 of
        the strength-function model (needs `entrance_wigner_eV`); None (default)
        applies none. With the empirical distribution it applies to the mean of
        the chi-square draw after both log-normal factors.
    entrance_wigner_eV : float or None
        Entrance Wigner limit hbar^2 / (mu R^2) in eV, for `entrance_theta2_max`.
    entrance_sum_l : bool
        If true, a J^pi that several entrance l can form (target spin != 0)
        gets its statistical mean reduced width multiplied by
        sum_l P_l(E_r) / P_L1(E_r) over the allowed l, so the width written
        with the lowest l (L1, the only one RatesMC takes) carries the summed
        transmission of all l at the resonance energy. Needs `auto_l1` and
        `entrance_penetrability`. For a 0+ target (l = J unique) the factor is 1.
    entrance_penetrability : callable or None
        `(l, E_MeV) -> P_l` of the entrance channel, for `entrance_sum_l`.
    entrance_theta2_distribution : {"porter_thomas", "empirical"}
        Distribution of the entrance reduced width about its mean.
        `"porter_thomas"` (default) is the chi-square draw alone.
        `"empirical"` multiplies its mean by M * m, two mean-preserving
        log-normal factors fitted to measured alpha widths: an envelope
        ln M ~ N(-tau^2/2, tau^2) shared by every level of a J^pi sequence in
        an energy block, and a per-level ln m ~ N(-sigma_w^2/2, sigma_w^2).
        See `_EmpiricalTheta2`.
    empirical_sigma_w : float
        Log width sigma_w of the per-level factor m.
    empirical_tau : float
        Log width tau of the envelope factor M (0.6 sd-shell, 0.85 light).
    empirical_block_mev : float
        Length of the envelope blocks, counted from `E_min_mev`.
    """

    Z: int
    data_root: Optional[str | Path] = None
    A: int = 24
    J: float = 1.0
    pi: int = 0
    s1: float = 0.5
    s2: float = 0.5
    projectile_parity: int = 1
    target_parity: int = 1
    m1: float = MASS_PROTON
    m2: float = MASS_PROTON
    Gamma_i_mean_eV: float = 1.0
    Gamma_o_mean_eV: float = 1.0
    delta_E_mev: float = 0.05
    E_min_mev: float = 0.1
    E_max_mev: float = 2.0
    n_density_points: int = 2001
    n_sigma_points: int = 4000
    U_offset_mev: float = 8.0
    seed: Optional[int] = None
    sample_J: bool = True
    auto_l1: bool = True
    drop_forbidden: bool = True
    exit_kind: Optional[str] = None
    ejectile_spin: float = 0.5
    ejectile_parity: int = 1
    final_spin: Optional[float] = None
    final_parity: Optional[int] = None
    drop_exit_forbidden: bool = True
    spacing_model: str = "poisson"
    widths_are_reduced: bool = False
    Gamma_i_dof: float = 1.0
    Gamma_o_dof: float = 1.0
    use_hfb_corrections: bool = False
    hfb_correction: Optional[Tuple[float, float]] = None
    level_density_jpi: str = "hfb"
    spin_cutoff_sigma2: Optional[float] = None
    level_density_source: str = "hfb"
    talys_ld_dir: Optional[str | Path] = None
    cluster_density: float = 0.0
    cluster_window_mev: float = 4.0
    cluster_theta2_median: float = 0.45
    cluster_sigma_ln: float = 0.9
    cluster_theta2_max: float = 2.0
    cluster_l_weights: Optional[Tuple[float, ...]] = None
    cluster_wigner_eV: Optional[float] = None
    entrance_width_model: str = "theta2"
    entrance_strength: Optional[float] = None
    entrance_theta2_max: Optional[float] = None
    entrance_wigner_eV: Optional[float] = None
    entrance_sum_l: bool = False
    entrance_penetrability: Optional[Callable[[int, float], float]] = None
    entrance_theta2_distribution: str = "porter_thomas"
    empirical_sigma_w: float = 0.8
    empirical_tau: float = 0.6
    empirical_block_mev: float = 2.5


ENTRANCE_WIDTH_MODELS = ("theta2", "strength_function")
ENTRANCE_THETA2_DISTRIBUTIONS = ("porter_thomas", "empirical")

# Below this entrance_theta2_max the ceiling clips the empirical tail.
EMPIRICAL_THETA2_MAX_WARN = 0.1


def _check_entrance_model(config: "HFBSamplerConfig") -> str:
    """Validate the entrance-width options; return the normalised model name."""
    model = str(config.entrance_width_model).strip().lower()
    if model not in ENTRANCE_WIDTH_MODELS:
        raise ValueError(f"entrance_width_model must be one of {ENTRANCE_WIDTH_MODELS}; "
                         f"got {config.entrance_width_model!r}.")
    if model == "strength_function":
        s = config.entrance_strength
        if s is None or not (np.isfinite(s) and s > 0.0):
            raise ValueError("entrance_width_model 'strength_function' needs a positive "
                             "entrance_strength (s = <gamma^2>/D).")
        if not config.widths_are_reduced:
            raise ValueError("The strength-function entrance model needs reduced widths "
                             "(widths_are_reduced=True).")
        if config.entrance_theta2_max is not None:
            if not config.entrance_theta2_max > 0.0:
                raise ValueError("entrance_theta2_max must be positive.")
            if not (config.entrance_wigner_eV and config.entrance_wigner_eV > 0.0):
                raise ValueError("entrance_theta2_max needs entrance_wigner_eV > 0.")
    if config.entrance_sum_l:
        if not config.widths_are_reduced:
            raise ValueError("entrance_sum_l needs reduced widths (widths_are_reduced=True).")
        if config.entrance_penetrability is None:
            raise ValueError("entrance_sum_l needs entrance_penetrability (l, E_MeV) -> P_l.")
    return model


def _check_theta2_distribution(config: "HFBSamplerConfig") -> str:
    """Validate the entrance theta^2 distribution; return its normalised name."""
    dist = str(config.entrance_theta2_distribution).strip().lower()
    if dist not in ENTRANCE_THETA2_DISTRIBUTIONS:
        raise ValueError(f"entrance_theta2_distribution must be one of "
                         f"{ENTRANCE_THETA2_DISTRIBUTIONS}; got "
                         f"{config.entrance_theta2_distribution!r}.")
    for name in ("empirical_sigma_w", "empirical_tau"):
        v = float(getattr(config, name))
        if not (np.isfinite(v) and v >= 0.0):
            raise ValueError(f"{name} must be finite and non-negative; got {v!r}.")
    block = float(config.empirical_block_mev)
    if not (np.isfinite(block) and block > 0.0):
        raise ValueError(f"empirical_block_mev must be finite and positive; got {block!r}.")
    return dist


def empirical_warnings(config: "HFBSamplerConfig") -> List[str]:
    """
    Warnings for mixing the empirical theta^2 distribution with structure (a):
    a theta^2 ceiling that clips its tail, or an explicit cluster component on
    top of a tail that already contains the cluster states.
    """
    if str(config.entrance_theta2_distribution).strip().lower() != "empirical":
        return []
    out = []
    cap = config.entrance_theta2_max
    if (str(config.entrance_width_model).strip().lower() == "strength_function"
            and cap is not None and cap < EMPIRICAL_THETA2_MAX_WARN):
        out.append(f"entrance_theta2_max = {cap:g} with the empirical theta^2 distribution: "
                   f"the ceiling clips its log-normal tail, so the mean theta^2 (and the rate) "
                   f"is biased low (x0.70-0.88 for alpha systems at a 0.03 cap). Use a "
                   f"Wigner-type limit (>= 0.5) or none.")
    if config.cluster_density > 0.0:
        out.append(f"cluster_density = {config.cluster_density:g} with the empirical theta^2 "
                   f"distribution: its fitted tail already contains the cluster states, so the "
                   f"cluster strength is partly counted twice. Use cluster_density = 0.")
    return out


# Salt of the empirical theta^2 RNG streams ([seed, salt, 0] for the per-level
# factors, [seed, salt, 1, 2J, parity, block] per envelope), independent of the
# ladder and width stream (seed), so an empirical run keeps the levels, J^pi and
# chi-square draws of the Porter-Thomas run with the same seed.
_EMPIRICAL_STREAM_SALT = 5923


class _EmpiricalTheta2:
    """
    Mean-preserving log-normal factors of the empirical entrance theta^2.

    theta^2 = mu(J, E) * M * m * y, y the chi-square draw. Fitted to 539
    measured alpha-width levels (cluster states included): the per-level
    distribution about the strength-function mean is PT x log-normal with
    total sigma_ln ~ 1.0-1.15, split into a within-window part sigma_w ~ 0.8
    and an envelope tau ~ 0.6 (A = 28-40) to 0.85 (light/mirror) whose
    correlation length the data do not fix (2.5 MeV blocks).

    `envelope(J, parity, E_mev)` returns M of the level's (J^pi, block), block
    = floor((E - E_ref) / block_mev); each is drawn on first use from its own
    stream keyed by (2J, parity, block), so it depends only on the seed, J^pi
    and block, not on the ladder or the order of the levels. `window()` returns
    the next per-level m.
    """

    def __init__(self, seed: Optional[int], sigma_w: float, tau: float,
                 block_mev: float, E_ref_mev: float):
        self.base = int(seed) if seed is not None else int(np.random.SeedSequence().entropy)
        self.sigma_w = float(sigma_w)
        self.tau = float(tau)
        self.block_mev = float(block_mev)
        self.E_ref_mev = float(E_ref_mev)
        self._rng_window = np.random.default_rng([self.base, _EMPIRICAL_STREAM_SALT, 0])
        self._envelope: Dict[Tuple[int, int, int], float] = {}

    @staticmethod
    def _lognormal(z: float, s: float) -> float:
        return float(np.exp(-0.5 * s * s + s * z))

    def block(self, E_mev: float) -> int:
        return int(np.floor((float(E_mev) - self.E_ref_mev) / self.block_mev))

    def envelope(self, J: float, parity: int, E_mev: float) -> float:
        key = (int(round(2 * J)), 0 if int(parity) > 0 else 1, self.block(E_mev))
        if key not in self._envelope:
            # A negative block (only below E_ref) is folded into its own entropy word.
            k = key[2]
            words = [self.base, _EMPIRICAL_STREAM_SALT, 1, key[0], key[1], 2 * abs(k) + (k < 0)]
            z = float(np.random.default_rng(words).standard_normal())
            self._envelope[key] = self._lognormal(z, self.tau)
        return self._envelope[key]

    def window(self) -> float:
        return self._lognormal(float(self._rng_window.standard_normal()), self.sigma_w)

    @property
    def n_envelopes(self) -> int:
        return len(self._envelope)


# Salt of the cluster-state RNG stream: drawn from [seed, salt], independent of
# the ladder and width stream (seed), so runs with and without clusters share
# their levels and Porter-Thomas widths.
_CLUSTER_STREAM_SALT = 7341


@dataclass
class GeneratedSpectrum:
    """
    Sampled spectrum, resonance list, and auxiliary metadata.

    Attributes
    ----------
    energy_MeV : numpy.ndarray
        Output energy grid in MeV.
    sigma_barns : numpy.ndarray or None
        Total cross section on `energy_MeV`, in barns; None when the sampled
        widths are reduced widths (`widths_are_reduced`).
    resonances : list of Resonance
        Sampled resonance population used to build the spectrum.
    rho_energy_MeV : numpy.ndarray
        Energy grid used for the HFB density evaluation, in MeV.
    rho_levels_per_MeV : numpy.ndarray
        Level density evaluated on `rho_energy_MeV`, in levels/MeV.
    metadata : dict
        Auxiliary scalar information such as expected level count, sample size,
        widths, and masses used by downstream consumers.
    channel_rho : dict or None
        Level density (levels/MeV) on `rho_energy_MeV` of each sampled
        (J, parity) sequence, for spacings D_Jpi = 1/rho_Jpi.
    """

    energy_MeV: np.ndarray
    sigma_barns: Optional[np.ndarray]
    resonances: List[Resonance]
    rho_energy_MeV: np.ndarray
    rho_levels_per_MeV: np.ndarray
    metadata: Dict[str, Any]
    channel_rho: Optional[Dict[Tuple[float, int], np.ndarray]] = None

    @property
    def energy_eV(self) -> np.ndarray:
        """Return the sampled energy grid in eV."""
        return self.energy_MeV * 1e6

    def compute_rate(
        self,
        temperatures,
        *,
        temperature_unit: str = "GK",
        result_unit: str = "cm^3/mol/s",
        energy_unit: str = "eV",
        sigma_unit: str = "barn",
        m1: Optional[float] = None,
        m2: Optional[float] = None,
    ) -> ReactionRateResult:
        r"""
        Integrate the stored cross section over the requested temperatures.

        Parameters
        ----------
        temperatures : float or array-like
            Temperature samples to evaluate.
        temperature_unit : str, default="GK"
            Unit label understood by `na_sigma_v_from_sigma`.
        result_unit : str, default="cm^3/mol/s"
            Output rate unit.
        energy_unit : str, default="eV"
            Unit label passed to `na_sigma_v_from_sigma`. The stored grid is
            converted from MeV to eV before integration.
        sigma_unit : str, default="barn"
            Unit label for `sigma_barns`.
        m1, m2 : float or None
            Optional mass overrides in kg. When omitted, values are pulled from
            `metadata` and fall back to proton mass.

        Returns
        -------
        ReactionRateResult
            Tabulated reaction-rate result.
        """
        if self.sigma_barns is None:
            raise ValueError(
                "This spectrum was sampled with reduced widths "
                "(widths_are_reduced=True), so it has no cross section. Convert "
                "the widths to partial widths first, or sample with partial widths."
            )
        m1_eff = m1 if m1 is not None else self.metadata.get("m1", MASS_PROTON)
        m2_eff = m2 if m2 is not None else self.metadata.get("m2", MASS_PROTON)
        return na_sigma_v_from_sigma(
            self.energy_eV,
            self.sigma_barns,
            temperatures,
            m1=m1_eff,
            m2=m2_eff,
            energy_unit=energy_unit,
            sigma_unit=sigma_unit,
            temperature_unit=temperature_unit,
            result_unit=result_unit,
        )


def _interp_rhoJ_at_U(block, U_mev: float) -> np.ndarray:
    U_grid = block.U
    rhoJ = block.rho_J
    if U_mev <= U_grid[0]:
        return rhoJ[0, :]
    if U_mev >= U_grid[-1]:
        return rhoJ[-1, :]
    idx = int(np.searchsorted(U_grid, U_mev) - 1)
    x0, x1 = U_grid[idx], U_grid[idx + 1]
    y0, y1 = rhoJ[idx, :], rhoJ[idx + 1, :]
    t = (U_mev - x0) / (x1 - x0)
    return y0 * (1.0 - t) + y1 * t


def _allowed_L_values(
    J: float, s1: float, s2: float, pi_res: int, pi_intrinsic: int = 1
) -> List[int]:
    """
    Entrance orbital angular momenta l that can form a J^pi_res resonance.

    `pi_intrinsic` is the product of the projectile and target intrinsic
    parities, so the parity condition is pi_res = pi_intrinsic * (-1)^l.
    """
    min_I = abs(s1 - s2)
    max_I = s1 + s2
    start = int(round(2 * min_I))
    end = int(round(2 * max_I))
    wanted = int(pi_res) * int(pi_intrinsic)
    L_vals: List[int] = []
    for two_I in range(start, end + 1, 2):
        I = two_I / 2.0
        L_min = int(np.ceil(abs(J - I)))
        L_max = int(np.floor(J + I))
        for L in range(L_min, L_max + 1):
            if (-1) ** L == wanted:
                L_vals.append(L)
    return sorted(set(L_vals))


def _pick_L1(
    J: float, s1: float, s2: float, pi_res: int, pi_intrinsic: int = 1
) -> Optional[int]:
    allowed = _allowed_L_values(J, s1, s2, pi_res, pi_intrinsic)
    if not allowed:
        return None
    return int(allowed[0])


def _exit_L_values(
    J: float,
    pi_res: int,
    exit_kind: str,
    final_spin: float,
    final_parity: int,
    ejectile_spin: float = 0.5,
    ejectile_parity: int = 1,
) -> List[int]:
    """
    Allowed exit-channel angular momenta for a J^pi_res resonance decaying
    to a final state J_f^pi_f.

    Particle exits: orbital l with |J - S| <= l <= J + S for a channel spin
    S = |s_e - J_f| .. s_e + J_f, and pi_res = pi_e * pi_f * (-1)^l.
    Gamma exits: multipolarities L = max(1, |J - J_f|) .. J + J_f (no
    monopole, so 0 -> 0 has none); each L is E or M according to the parity
    change, so every L in that range is allowed.
    """
    if exit_kind == "gamma":
        L_min = max(1, int(round(abs(J - final_spin))))
        L_max = int(round(J + final_spin))
        return list(range(L_min, L_max + 1))
    if exit_kind == "particle":
        return _allowed_L_values(
            J, ejectile_spin, final_spin, pi_res, ejectile_parity * final_parity
        )
    raise ValueError(f"exit_kind must be 'particle' or 'gamma'; got {exit_kind!r}")


def _pick_L2(J: float, pi_res: int, config: "HFBSamplerConfig") -> Optional[int]:
    """Lowest allowed exit L (see _exit_L_values); None if none is allowed."""
    allowed = _exit_L_values(
        J, pi_res, config.exit_kind, config.final_spin, config.final_parity,
        config.ejectile_spin, config.ejectile_parity,
    )
    return int(allowed[0]) if allowed else None


def _is_natural_parity(J: float, parity: int) -> bool:
    """pi = (-1)^J for integer J; half-integer J has no natural parity, so any."""
    if abs(J - round(J)) > 1e-6:
        return True
    return int(parity) == (-1) ** int(round(J))


def _truncated_lognormal(rng, n: int, median: float, sigma_ln: float, upper: float) -> np.ndarray:
    """`n` log-normal draws (median, log width sigma_ln) truncated above at `upper`."""
    from scipy.special import ndtr, ndtri

    if sigma_ln == 0.0:
        return np.full(n, min(median, upper))
    p_max = float(ndtr(np.log(upper / median) / sigma_ln))
    return median * np.exp(sigma_ln * ndtri(rng.random(n) * p_max))


def _apply_cluster_states(
    resonances: List[Resonance],
    channels: List[tuple[float, int]],
    config: "HFBSamplerConfig",
    pi_intrinsic: int,
) -> tuple[List[Resonance], Dict[str, Any]]:
    """
    Enhance the entrance width of a few existing levels into alpha-cluster states.

    N ~ Poisson(cluster_density * width of the window [max(E_min, 0),
    min(E_max, cluster_window_mev)]) states are drawn. Each gets an energy
    uniform in the window, an entrance l from `cluster_l_weights` among the l
    that are the lowest entrance l (L1, the one RatesMC uses) of some formable
    natural-parity J^pi sequence with levels in the window, and theta^2 from
    the truncated log-normal. The not-yet-chosen level in the window of such
    a sequence nearest to that energy gets
    its reduced width raised to max(current, theta^2 * cluster_wigner_eV).
    The level count is unchanged. All draws use their own stream, so the
    ladder and the Porter-Thomas widths do not depend on the cluster settings.
    """
    if not config.widths_are_reduced:
        raise ValueError("Cluster states need reduced widths (widths_are_reduced=True).")
    if config.cluster_wigner_eV is None or not config.cluster_wigner_eV > 0.0:
        raise ValueError("Cluster states need the entrance Wigner limit cluster_wigner_eV > 0.")
    if not (config.cluster_theta2_median > 0.0 and config.cluster_theta2_max > 0.0
            and config.cluster_sigma_ln >= 0.0 and config.cluster_window_mev > 0.0):
        raise ValueError("Cluster theta^2 median, maximum and window must be positive "
                         "and sigma_ln non-negative.")

    def l1_of(J: float, parity: int) -> Optional[int]:
        return _pick_L1(J, config.s1, config.s2, parity, pi_intrinsic)

    lo = max(config.E_min_mev, 0.0)
    hi = min(config.E_max_mev, config.cluster_window_mev)
    span = max(hi - lo, 0.0)
    E_res = np.array([res.E_r * 1e-6 for res in resonances], dtype=float)
    in_window = (E_res >= lo) & (E_res <= hi)

    seq_l = {ch: l1_of(*ch) for ch in channels if _is_natural_parity(*ch)}
    # Entrance l of each level's sequence; -1 for unnatural parity, no l, or
    # outside the window. Only l with levels in the window can be drawn (the
    # spin grid runs to J ~ 50, whose sequences hold no levels here).
    res_l = np.array([
        -1 if seq_l.get((res.J, res.parity)) is None else seq_l[(res.J, res.parity)]
        for res in resonances
    ], dtype=int)
    res_l[~in_window] = -1
    l_vals = sorted({int(l) for l in res_l if l >= 0})
    if config.cluster_l_weights is None:
        weights = np.ones(len(l_vals))
    else:
        w = list(config.cluster_l_weights)
        weights = np.array([float(w[l]) if l < len(w) else 0.0 for l in l_vals])
    if np.any(weights < 0.0):
        raise ValueError("cluster_l_weights must be non-negative.")

    rng = np.random.default_rng(
        None if config.seed is None else [int(config.seed), _CLUSTER_STREAM_SALT]
    )
    n = int(rng.poisson(config.cluster_density * span)) if span > 0.0 else 0
    # Draw every random number up front, in a fixed order.
    E_draw = rng.uniform(lo, hi, n) if n else np.empty(0)
    u_l = rng.random(n)
    theta2 = _truncated_lognormal(rng, n, config.cluster_theta2_median,
                                  config.cluster_sigma_ln, config.cluster_theta2_max)

    taken = np.zeros(len(resonances), dtype=bool)
    out = list(resonances)
    states: List[Dict[str, Any]] = []
    n_unplaced = 0
    for k in range(n):
        if not l_vals or weights.sum() <= 0.0:
            n_unplaced += 1
            continue
        cdf = np.cumsum(weights) / weights.sum()
        l = int(l_vals[min(int(np.searchsorted(cdf, u_l[k], side="right")), len(l_vals) - 1)])
        cand = np.flatnonzero((res_l == l) & ~taken)
        if cand.size == 0:
            n_unplaced += 1
            continue
        i = int(cand[np.argmin(np.abs(E_res[cand] - E_draw[k]))])
        taken[i] = True
        res = out[i]
        gamma2 = float(theta2[k]) * float(config.cluster_wigner_eV)
        out[i] = replace(res, Gamma_i=max(float(res.Gamma_i), gamma2))
        states.append({
            "E_MeV": float(E_res[i]),
            "E_drawn_MeV": float(E_draw[k]),
            "J": float(res.J),
            "parity": int(res.parity),
            "l": l,
            "theta2": float(theta2[k]),
            "theta2_before": float(res.Gamma_i) / float(config.cluster_wigner_eV),
        })
    info = {"n_requested": n, "n_unplaced": n_unplaced, "allowed_l": l_vals,
            "states": states}
    return out, info


def _selected_parities(pi: int) -> tuple[int, ...]:
    pi = int(pi)
    if pi == 0:
        return (+1, -1)
    if pi in (+1, -1):
        return (pi,)
    raise ValueError(f"pi must be +1, -1, or 0 (both parities); got {pi!r}.")


def synthesize_sigma_from_hfb(config: HFBSamplerConfig) -> GeneratedSpectrum:
    r"""
    Generate a synthetic cross section by sampling resonances from HFB densities.

    The workflow is:

    1. Build the spin- and parity-resolved HFB level density \(\rho_{J\pi}(E)\)
       of the compound nucleus over the configured energy range, for every
       J^pi sequence (or only the fixed `J` when `sample_J` is false, and only
       one parity when `pi` is nonzero).
    2. Drop the J^pi sequences the entrance channel cannot form (no l satisfies
       the angular-momentum and parity selection rules), when
       `drop_forbidden` is true.
    3. Place resonances from the remaining sequences. `"poisson"` draws counts
       per `delta_E_mev` bin from the summed density and assigns each level a
       J^pi with probability proportional to \(\rho_{J\pi}(E_r)\);
       `"wigner"` builds an independent Wigner ladder per J^pi sequence.
    4. Sample widths from Porter-Thomas fluctuations and sum the resulting
       Breit-Wigner contributions.

    Parameters
    ----------
    config : HFBSamplerConfig
        Sampling configuration, units, and HFB lookup settings.

    Returns
    -------
    GeneratedSpectrum
        Synthetic spectrum, sampled resonances, level-density grid, and metadata.

    Notes
    -----
    The returned `sigma_barns` is evaluated on a uniform MeV grid, while each
    resonance energy stored in `resonances` is recorded in eV.
    Missing HFB files propagate as `FileNotFoundError` from the adapter layer.
    """
    for dof in (config.Gamma_i_dof, config.Gamma_o_dof):
        if dof != np.inf and (not np.isfinite(dof) or dof <= 0):
            raise ValueError("Width degrees of freedom must be positive or infinity")

    spacing_model = str(config.spacing_model).strip().lower()
    if spacing_model not in {"poisson", "wigner"}:
        raise ValueError(
            "spacing_model must be either 'poisson' or 'wigner'; "
            f"got {config.spacing_model!r}."
        )
    entrance_model = _check_entrance_model(config)
    theta2_distribution = _check_theta2_distribution(config)
    empirical_messages = empirical_warnings(config)
    for message in empirical_messages:
        warnings.warn(message, stacklevel=2)
    parities = _selected_parities(config.pi)
    pi_intrinsic = int(config.projectile_parity) * int(config.target_parity)

    rng = np.random.default_rng(config.seed)

    def _U_of_E_mev(E_eV: np.ndarray) -> np.ndarray:
        return np.asarray(E_eV, dtype=float) * 1e-6 + float(config.U_offset_mev)

    # Resolve the level-density table once, up front, so the exact files and
    # the isotope actually tabulated in them (record.header.Z/A) can be
    # reported in the output metadata, and so the one load (with corrections
    # applied if requested) feeds every J^pi channel density built below.
    record, ld_info = load_level_density_record(
        config.Z, config.A,
        source=config.level_density_source,
        data_root=config.data_root,
        talys_ld_dir=config.talys_ld_dir,
        use_hfb_corrections=config.use_hfb_corrections,
        hfb_correction=config.hfb_correction,
        level_density_jpi=config.level_density_jpi,
        spin_cutoff_sigma2=config.spin_cutoff_sigma2,
    )
    is_hfb = ld_info["source"] == "hfb"
    sigma2_table = ld_info["sigma2_table"]

    # ── Spin/parity-resolved densities rho_{J pi}(E) on the energy grid ──────
    E_mev = np.linspace(config.E_min_mev, config.E_max_mev, config.n_density_points)
    U_values = np.asarray(_U_of_E_mev(E_mev * 1e6), dtype=float)
    J_grid = spin_grid(config.A)
    J_columns = (
        range(len(J_grid)) if config.sample_J else [J_index(config.J, config.A)]
    )

    channels: List[tuple[float, int]] = []
    channel_rho: List[np.ndarray] = []
    dropped: List[tuple[float, int]] = []
    expected_dropped = 0.0
    for parity in parities:
        block = record.positive if parity == +1 else record.negative
        if block.rho_J.shape[1] != len(J_grid):
            raise ValueError(
                "HFB spin-density columns do not match the physical spin grid: "
                f"{block.rho_J.shape[1]} columns versus {len(J_grid)} spins."
            )
        for idx in J_columns:
            J_val = float(J_grid[idx])
            rho = np.interp(
                U_values,
                block.U,
                block.rho_J[:, idx],
                left=block.rho_J[0, idx],
                right=block.rho_J[-1, idx],
            )
            rho = np.clip(rho, a_min=0.0, a_max=None)
            formable = bool(
                _allowed_L_values(J_val, config.s1, config.s2, parity, pi_intrinsic)
            )
            if config.drop_forbidden and not formable:
                dropped.append((J_val, parity))
                expected_dropped += float(np.trapezoid(rho, E_mev))
                continue
            channels.append((J_val, parity))
            channel_rho.append(rho)

    rho_matrix = (
        np.column_stack(channel_rho)
        if channel_rho
        else np.zeros((E_mev.size, 0), dtype=float)
    )
    rho_per_mev = rho_matrix.sum(axis=1)
    total_levels = float(np.trapezoid(rho_per_mev, E_mev))
    U_mid = float(_U_of_E_mev(np.array([0.5 * (config.E_min_mev + config.E_max_mev) * 1e6]))[0])
    U_lo = float(U_values[0])

    def _sigma2_at(U: float) -> Dict[str, Any]:
        table = float(np.interp(U, record.positive.U, sigma2_table))
        if config.spin_cutoff_sigma2 is not None:
            used = float(config.spin_cutoff_sigma2)
        else:
            used = float(spin_cutoff_sigma2(U, record.header.Z, record.header.A))
        return {"U_MeV": U, "systematic_or_override": used,
                "hfb_table": None if not np.isfinite(table) else table}

    n_bins = max(
        1, int(np.ceil((config.E_max_mev - config.E_min_mev) / config.delta_E_mev))
    )
    edges_mev = np.linspace(config.E_min_mev, config.E_max_mev, n_bins + 1)
    lambdas = np.zeros(n_bins, dtype=float)

    for k in range(n_bins):
        a, b = edges_mev[k], edges_mev[k + 1]
        mask = (E_mev >= a) & (E_mev <= b)
        if np.count_nonzero(mask) >= 2:
            lambdas[k] = np.trapezoid(rho_per_mev[mask], E_mev[mask])
        else:
            ra = np.interp(a, E_mev, rho_per_mev)
            rb = np.interp(b, E_mev, rho_per_mev)
            lambdas[k] = 0.5 * (ra + rb) * (b - a)

    nz_bins = int((lambdas > 0).sum())

    def sample_E_in_bin(a_mev: float, b_mev: float, n: int) -> np.ndarray:
        if n <= 0:
            return np.empty(0, dtype=float)
        mask = (E_mev >= a_mev) & (E_mev <= b_mev)
        Ex = E_mev[mask]
        rhx = rho_per_mev[mask]
        if Ex.size == 0:
            Ex = np.array([a_mev, b_mev], dtype=float)
            rhx = np.array(
                [
                    np.interp(a_mev, E_mev, rho_per_mev),
                    np.interp(b_mev, E_mev, rho_per_mev),
                ],
                dtype=float,
            )
        else:
            if Ex[0] > a_mev:
                Ex = np.concatenate([[a_mev], Ex])
                rhx = np.concatenate([[np.interp(a_mev, E_mev, rho_per_mev)], rhx])
            if Ex[-1] < b_mev:
                Ex = np.concatenate([Ex, [b_mev]])
                rhx = np.concatenate([rhx, [np.interp(b_mev, E_mev, rho_per_mev)]])
        dE = np.diff(Ex)
        accum = np.concatenate([[0.0], np.cumsum(0.5 * (rhx[:-1] + rhx[1:]) * dE)])
        total = accum[-1]
        if total <= 0:
            return rng.uniform(a_mev, b_mev, n)
        u = rng.random(n) * total
        return np.interp(u, accum, Ex)

    # ── Place levels: list of (E_r [MeV], channel index) ─────────────────────
    levels: List[tuple[float, int]] = []
    n_ladders = 0
    if channels and spacing_model == "poisson":
        counts = rng.poisson(lambdas)
        Er_all = np.concatenate(
            [
                sample_E_in_bin(edges_mev[k], edges_mev[k + 1], int(Nk))
                for k, Nk in enumerate(counts)
            ]
        ) if counts.sum() else np.empty(0, dtype=float)
        if Er_all.size:
            # J^pi for each level, with probability proportional to rho_{J pi}(E_r).
            weights = np.column_stack(
                [np.interp(Er_all, E_mev, rho_matrix[:, c]) for c in range(len(channels))]
            )
            cdf = np.cumsum(weights, axis=1)
            u = rng.random(Er_all.size) * cdf[:, -1]
            picks = np.minimum((cdf < u[:, None]).sum(axis=1), len(channels) - 1)
            levels = [(float(e), int(c)) for e, c in zip(Er_all, picks)]
    elif channels:
        for c in range(len(channels)):
            Er_values = unfolded_wigner_placements(E_mev, rho_matrix[:, c], rng=rng)
            if Er_values.size:
                n_ladders += 1
                levels.extend((float(Er), c) for Er in Er_values)
        levels.sort(key=lambda item: item[0])
    n_drawn = len(levels)

    E_plot_MeV = np.linspace(config.E_min_mev, config.E_max_mev, config.n_sigma_points)
    E_plot_eV = E_plot_MeV * 1e6
    sigma_tot = np.zeros_like(E_plot_MeV)
    resonances: List[Resonance] = []

    def pt_width(mean_eV: float, dof: float) -> float:
        if dof == np.inf:
            return float(mean_eV)
        return float(mean_eV * rng.chisquare(df=dof) / dof)

    choose_L2 = (
        config.exit_kind is not None
        and config.final_spin is not None
        and (config.exit_kind == "gamma" or config.final_parity is not None)
    )
    n_exit_forbidden = 0
    strength = entrance_model == "strength_function"
    empirical = None
    if theta2_distribution == "empirical":
        empirical = _EmpiricalTheta2(config.seed, config.empirical_sigma_w, config.empirical_tau,
                                     config.empirical_block_mev, config.E_min_mev)
    per_level_mean = strength or config.entrance_sum_l or empirical is not None
    n_theta2_ceiling = 0
    n_multi_l = 0
    for Er, c in levels:
        J_val, parity = channels[c]
        L1_val = (
            _pick_L1(J_val, config.s1, config.s2, parity, pi_intrinsic)
            if config.auto_l1
            else None
        )
        L2_val = _pick_L2(J_val, parity, config) if choose_L2 else None
        if choose_L2 and L2_val is None and config.drop_exit_forbidden:
            n_exit_forbidden += 1
            continue
        gamma_i_mean = float(config.Gamma_i_mean_eV)
        if strength:
            # <gamma^2>_Jpi(E_r) = s D_Jpi(E_r), D from the level's own sequence.
            rho_c = float(np.interp(Er, E_mev, rho_matrix[:, c]))
            gamma_i_mean = float(config.entrance_strength) * 1e6 / rho_c if rho_c > 0.0 else 0.0
        # Mean of the chi-square draw. The empirical envelope M is part of the
        # level's local mean (gamma_i_mean, used by the unitarity cap); the
        # per-level factor m, like the chi-square draw, is a fluctuation about it.
        draw_mean = gamma_i_mean
        if empirical is not None:
            gamma_i_mean *= empirical.envelope(J_val, parity, Er)
            draw_mean = gamma_i_mean * empirical.window()
        if strength and config.entrance_theta2_max is not None:
            ceiling = float(config.entrance_theta2_max) * float(config.entrance_wigner_eV)
            if draw_mean > ceiling:
                draw_mean = ceiling
                n_theta2_ceiling += 1
            gamma_i_mean = min(gamma_i_mean, ceiling)
        if config.entrance_sum_l and L1_val is not None:
            ls = _allowed_L_values(J_val, config.s1, config.s2, parity, pi_intrinsic)
            if len(ls) > 1:
                P = [float(config.entrance_penetrability(int(l), float(Er))) for l in ls]
                P1 = P[ls.index(L1_val)]
                if P1 > 0.0:
                    gamma_i_mean *= sum(P) / P1
                    draw_mean *= sum(P) / P1
                    n_multi_l += 1
        resonance = Resonance(
            E_r=float(Er * 1e6),
            J=J_val,
            s1=config.s1,
            s2=config.s2,
            m1=config.m1,
            m2=config.m2,
            Gamma_i=pt_width(draw_mean, config.Gamma_i_dof),
            Gamma_o=pt_width(config.Gamma_o_mean_eV, config.Gamma_o_dof),
            L1=L1_val,
            L2=L2_val,
            parity=parity,
            Gamma_i_mean=gamma_i_mean if per_level_mean else None,
        )
        resonances.append(resonance)
        if not config.widths_are_reduced:
            sigma_tot += sigma_bw_constant(E_plot_eV, resonance)

    cluster_info = None
    if config.cluster_density > 0.0:
        resonances, cluster_info = _apply_cluster_states(
            resonances, channels, config, pi_intrinsic
        )

    metadata: Dict[str, Any] = {
        "expected_levels": total_levels,
        "expected_levels_dropped": expected_dropped,
        "dropped_Jpi": dropped,
        "parities": parities,
        "n_exit_forbidden": n_exit_forbidden,
        "n_bins": n_bins,
        "nonzero_lambda_bins": nz_bins,
        "n_drawn": n_drawn,
        "spacing_model": spacing_model,
        "n_spacing_ladders": n_ladders if spacing_model == "wigner" else None,
        "seed": config.seed,
        "m1": config.m1,
        "m2": config.m2,
        "Gamma_i_mean_eV": config.Gamma_i_mean_eV,
        "Gamma_o_mean_eV": config.Gamma_o_mean_eV,
        "widths_are_reduced": config.widths_are_reduced,
        "Gamma_i_dof": config.Gamma_i_dof,
        "Gamma_o_dof": config.Gamma_o_dof,
        # Implicit level-density provenance: which files were actually read,
        # which isotope they are tabulated for (per the file's own header),
        # and whether the requested compound nucleus (config.Z/A) matches it.
        "level_density_source": ld_info["source"],
        "level_density_table": ld_info["tab_path"],
        "talys_ldmodel": ld_info["talys_ldmodel"],
        "hfb_Z_requested": config.Z,
        "hfb_A_requested": config.A,
        "hfb_tab_path": ld_info["tab_path"] if is_hfb else None,
        "hfb_cor_path": ld_info["cor_path"],
        "hfb_corrections_applied": ld_info["corrections_applied"],
        "hfb_correction_override": (list(map(float, config.hfb_correction))
                                    if config.hfb_correction is not None else None),
        "level_density_jpi": str(config.level_density_jpi).strip().lower(),
        "spin_cutoff_sigma2_override": config.spin_cutoff_sigma2,
        "spin_cutoff_sigma2": [_sigma2_at(U_lo), _sigma2_at(U_mid)],
        "hfb_header_Z": record.header.Z,
        "hfb_header_A": record.header.A,
        "hfb_Z_mismatch": record.header.Z != config.Z,
        # read_hfb_tab now raises if config.A isn't actually in the .tab file,
        # so by the time we get here this is always False in practice; kept
        # for transparency and as a guard against a future caller that
        # catches that error and proceeds anyway.
        "hfb_A_mismatch": record.header.A != config.A,
        "hfb_deformation": {
            "beta2": record.header.beta2,
            "beta3": record.header.beta3,
            "beta4": record.header.beta4,
        },
        "sample_J": config.sample_J,
        "entrance_width_model": entrance_model,
        "entrance_strength": config.entrance_strength if strength else None,
        "entrance_theta2_max": config.entrance_theta2_max if strength else None,
        "n_entrance_theta2_ceiling": n_theta2_ceiling,
        "entrance_sum_l": bool(config.entrance_sum_l),
        "n_entrance_multi_l": n_multi_l,
        "entrance_theta2_distribution": theta2_distribution,
        "entrance_theta2_empirical": None if empirical is None else {
            "sigma_w": empirical.sigma_w,
            "tau": empirical.tau,
            "block_MeV": empirical.block_mev,
            "E_ref_MeV": empirical.E_ref_mev,
            "warnings": empirical_messages,
        },
        "cluster": None if cluster_info is None else {
            "density_per_MeV": config.cluster_density,
            "window_MeV": config.cluster_window_mev,
            "theta2_median": config.cluster_theta2_median,
            "sigma_ln": config.cluster_sigma_ln,
            "theta2_max": config.cluster_theta2_max,
            "l_weights": (None if config.cluster_l_weights is None
                          else list(map(float, config.cluster_l_weights))),
            "wigner_eV": config.cluster_wigner_eV,
            "allowed_l": cluster_info["allowed_l"],
        },
        "cluster_states": None if cluster_info is None else {
            "n_requested": cluster_info["n_requested"],
            "n_unplaced": cluster_info["n_unplaced"],
            "states": cluster_info["states"],
        },
    }

    return GeneratedSpectrum(
        energy_MeV=E_plot_MeV,
        sigma_barns=None if config.widths_are_reduced else sigma_tot,
        resonances=resonances,
        rho_energy_MeV=E_mev,
        rho_levels_per_MeV=rho_per_mev,
        metadata=metadata,
        channel_rho={ch: rho_matrix[:, c] for c, ch in enumerate(channels)},
    )
