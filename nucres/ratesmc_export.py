from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from .physics import spin_stat_factor
from .resonance import Resonance


@dataclass
class RatesMCExportOptions:
    """
    Controls how `Resonance` objects are converted into RatesMC resonant rows.

    Attributes
    ----------
    use_strength : bool
        Emit analytical strength `wg` instead of relying solely on width columns.
    default_frac_unc : float or None
        Fractional uncertainty applied uniformly to energies, widths, or strengths.
    l1, l2, l3 : int
        Orbital angular momenta or multipolarities for channels 1-3.
    exf_keV : float
        Excitation energy of the populated final state in keV.
    int_flag : int
        RatesMC integration flag, typically `0` for analytical or `1` for numerical.
    int_width_cutoff : float or None
        Optional dimensionless threshold for (Gamma_i + Gamma_o + Gamma_3)/E_r.
        When set, the flag is chosen per positive-energy resonance by the
        hybrid rule: numerical integration (Int = 1) if the ratio exceeds the
        threshold, or the entrance theta^2 (`Resonance.theta2_i`) is at least
        `int_theta2_min`, or the resonance is among the `int_lowest_n`
        lowest-energy ones (`render_rows`); otherwise the analytical
        narrow-resonance approximation. This is not an error bound.
    int_theta2_min : float
        theta^2 criterion of the hybrid rule (default 0.1): narrow
        cluster-like states keep their low-energy tails. inf disables it.
    int_lowest_n : int
        Lowest-energy criterion of the hybrid rule (default 20): the
        resonances that set the rate at the lowest temperatures. 0 disables
        it; with both disabled the rule is the width/energy cutoff alone.
    int_min_width_ratio : float
        Floor on (Gamma_i + Gamma_o + Gamma_3)/E_r below which the theta^2 and
        lowest-energy criteria do not apply (default 1e-12). RatesMC's numerical
        integration does not finish for such extremely narrow peaks (e.g. a
        J = 10 state with Gamma ~ 3e-14 eV at 0.7 MeV ran > 12 h), and their
        tails are negligible.
    include_g3 : bool
        Kept for compatibility; no effect. G3 is `Resonance.Gamma_3` (0 when
        it is None), written whenever the third-channel model set it.
    include_corr_frac : bool
        Whether to emit the `Corr/Frac` column.
    corr_frac_value : int
        Integer value written to the `Corr/Frac` column when enabled.
    exit_q_keV : float or None
        Exit-channel Q value (keV) as RatesMC reads it from the template
        (S_proj - S_exit for particle exits, S_proj for gamma exits). When set,
        each row's DEcm is capped at its exit energy (Ecm + Q - Exf) divided by
        `min_exit_sigmas`, so RatesMC's Gaussian sampling of Ecm cannot close
        the exit channel (which makes RatesMC report a zero rate at every
        temperature).
    min_exit_sigmas : float
        Minimum exit energy in units of DEcm when `exit_q_keV` is set.
    ch3_q_keV : float or None
        Channel-3 energy offset (keV) of a particle third channel: its
        energy at Ecm is Ecm + ch3_q_keV (S_proj - S_3, ground state, as
        RatesMC reads it). When set, a row with G3 > 0 also has its DEcm
        capped at that energy divided by `min_exit_sigmas`, so the sampled
        Ecm cannot close the third channel. None for a gamma third channel
        (always open) or none at all.
    j_proj, j_targ : float or None
        Optional spin overrides used in the statistical factor.
    precision : int
        Decimal precision for non-`Ecm` floating columns.
    ecm_decimals : int
        Decimal precision for the `Ecm` column.
    """

    # Toggle between emitting an analytical strength (omega-gamma) or explicit widths
    use_strength: bool = False
    # If set, apply this fractional uncertainty to all energies/widths/strengths; else 0
    default_frac_unc: Optional[float] = None
    # Orbital angular momenta / multipolarities for channels 1–3
    l1: int = 0
    l2: int = 1
    l3: int = 0
    # Excitation energy of populated level (keV)
    exf_keV: float = 0.0
    # Int flag (0 = analytical, 1 = numerical)
    int_flag: int = 1
    int_width_cutoff: Optional[float] = None
    # Hybrid-rule criteria added to the width cutoff (see docstring)
    int_theta2_min: float = 0.1
    int_lowest_n: int = 20
    int_min_width_ratio: float = 1e-12
    # No effect (compatibility): G3 is Resonance.Gamma_3, 0 when unset
    include_g3: bool = False
    # Include Corr/Frac column when template expects it.
    include_corr_frac: bool = False
    # Value for Corr/Frac column (0 = no correlation by default).
    corr_frac_value: int = 0
    # Exit-channel Q value (keV); caps DEcm so sampled Ecm keeps the exit open
    exit_q_keV: Optional[float] = None
    min_exit_sigmas: float = 10.0
    # Channel-3 energy offset (keV) of a particle third channel; caps DEcm too
    ch3_q_keV: Optional[float] = None
    # Optional override of projectile/target spins used in the statistical factor
    j_proj: Optional[float] = None
    j_targ: Optional[float] = None
    # Formatting
    precision: int = 3  # decimals for non-Ecm columns
    ecm_decimals: int = 3

    def __post_init__(self):
        if self.int_width_cutoff is not None:
            if not isfinite(self.int_width_cutoff) or self.int_width_cutoff < 0:
                raise ValueError('Integration width cutoff must be finite and nonnegative')
        if not self.int_theta2_min >= 0:
            raise ValueError('int_theta2_min must be nonnegative (inf disables it)')
        if int(self.int_lowest_n) != self.int_lowest_n or self.int_lowest_n < 0:
            raise ValueError('int_lowest_n must be a nonnegative integer')
        if not self.int_min_width_ratio >= 0:
            raise ValueError('int_min_width_ratio must be nonnegative')


@dataclass
class RatesMCRow:
    """
    Structured representation of one formatted RatesMC resonance row.

    Attributes
    ----------
    Ecm, DEcm : float
        Resonance energy and uncertainty in keV.
    wg, Dwg : float
        Resonance strength and uncertainty in eV.
    Jr : float
        Resonance spin.
    G1, DG1, G2, DG2, G3, DG3 : float
        Partial widths and uncertainties in eV.
    L1, L2, L3 : int
        Orbital angular momenta or multipolarities for channels 1-3.
    Exf : float
        Final-state excitation energy in keV.
    Int : int
        RatesMC integration flag.
    corr_frac : int
        Correlation/fraction flag when that column is enabled.
    """

    Ecm: float
    DEcm: float
    wg: float
    Dwg: float
    Jr: float
    G1: float
    DG1: float
    L1: int
    G2: float
    DG2: float
    L2: int
    G3: float
    DG3: float
    L3: int
    Exf: float
    Int: int
    corr_frac: int


BASE_COLUMN_SPECS = [
    ("Ecm", 9, "float"),
    ("DEcm", 6, "float"),
    ("wg", 11, "sci"),
    ("Dwg", 5, "sci"),
    ("Jr", 3, "spin"),
    ("G1", 11, "sci"),
    ("DG1", 5, "sci"),
    ("L1", 3, "int"),
    ("G2", 11, "sci"),
    ("DG2", 5, "sci"),
    ("L2", 3, "int"),
    ("G3", 11, "sci"),
    ("DG3", 5, "sci"),
    ("L3", 3, "int"),
    ("Exf", 6, "float"),
    ("Int", 3, "int"),
]


def _column_specs(opts: Optional[RatesMCExportOptions]) -> List[Tuple[str, int, str]]:
    specs = list(BASE_COLUMN_SPECS)
    if opts is not None and opts.include_corr_frac:
        specs.append(("Corr/Frac", 9, "int"))
    return specs


def omega_gamma(
    res: Resonance, j_proj: Optional[float] = None, j_targ: Optional[float] = None
) -> float:
    r"""
    Compute the resonance strength \(\omega \gamma\) in eV from partial widths.

    Parameters
    ----------
    res : Resonance
        Resonance containing the widths and spin to use.
    j_proj, j_targ : float or None, optional
        Optional projectile and target spin overrides.

    Returns
    -------
    float
        Resonance strength in eV. Returns `0.0` if the total width is nonpositive.
    """
    g = spin_stat_factor(
        res.J,
        j_proj if j_proj is not None else res.s1,
        j_targ if j_targ is not None else res.s2,
    )
    gt = res.Gamma_i + res.Gamma_o + (res.Gamma_3 or 0.0)
    if gt <= 0.0:
        return 0.0
    return g * (res.Gamma_i * res.Gamma_o) / gt


def _frac_unc(value: float, frac: Optional[float]) -> float:
    if frac is None:
        return 0.0
    return abs(value) * frac


def resonance_to_row(res: Resonance, opts: RatesMCExportOptions,
                     among_lowest: bool = False) -> RatesMCRow:
    """
    Map a `Resonance` object into a `RatesMCRow`, converting units to keV/eV.

    `among_lowest` marks a resonance as one of the `opts.int_lowest_n`
    lowest-energy ones (set by `render_rows`) for the hybrid Int rule.

    Parameters
    ----------
    res : Resonance
        Resonance to serialize.
    opts : RatesMCExportOptions
        Formatting and conversion controls.

    Returns
    -------
    RatesMCRow
        Structured row ready for text formatting.
    """
    Ecm_keV = res.E_r * 1e-3
    DEcm = _frac_unc(Ecm_keV, opts.default_frac_unc)
    Exf_keV = res.Exf_keV if res.Exf_keV is not None else opts.exf_keV
    if opts.exit_q_keV is not None and DEcm > 0.0:
        exit_energy_keV = Ecm_keV + opts.exit_q_keV - Exf_keV
        if exit_energy_keV > 0.0:
            DEcm = min(DEcm, exit_energy_keV / opts.min_exit_sigmas)
    G3 = res.Gamma_3 if res.Gamma_3 is not None else 0.0
    if opts.ch3_q_keV is not None and DEcm > 0.0 and G3 > 0.0:
        ch3_energy_keV = Ecm_keV + opts.ch3_q_keV
        if ch3_energy_keV > 0.0:
            DEcm = min(DEcm, ch3_energy_keV / opts.min_exit_sigmas)

    if opts.use_strength:
        wg_val = omega_gamma(res, opts.j_proj, opts.j_targ)
        Dwg = _frac_unc(wg_val, opts.default_frac_unc)
    else:
        wg_val = 0.0
        Dwg = 0.0

    G1 = res.Gamma_i if not opts.use_strength else res.Gamma_i
    DG1 = _frac_unc(G1, opts.default_frac_unc)
    G2 = res.Gamma_o if not opts.use_strength else res.Gamma_o
    DG2 = _frac_unc(G2, opts.default_frac_unc)

    DG3 = _frac_unc(G3, opts.default_frac_unc)

    integration_flag = opts.int_flag
    if opts.int_width_cutoff is not None and res.E_r > 0.0:
        width_energy_ratio = (G1 + G2 + G3) / res.E_r
        broad = width_energy_ratio > opts.int_width_cutoff
        clustered = res.theta2_i is not None and res.theta2_i >= opts.int_theta2_min
        integrable = width_energy_ratio >= opts.int_min_width_ratio
        integration_flag = 1 if (broad or (integrable and (clustered or among_lowest))) else 0

    return RatesMCRow(
        Ecm=Ecm_keV,
        DEcm=DEcm,
        wg=wg_val,
        Dwg=Dwg,
        Jr=res.J,
        G1=G1,
        DG1=DG1,
        L1=res.L1 if res.L1 is not None else opts.l1,
        G2=G2,
        DG2=DG2,
        L2=res.L2 if res.L2 is not None else opts.l2,
        G3=G3,
        DG3=DG3,
        L3=res.L3 if res.L3 is not None else opts.l3,
        Exf=Exf_keV,
        Int=integration_flag,
        corr_frac=opts.corr_frac_value,
    )


def _format_value(value: float, decimals: int, kind: str) -> str:
    if kind == "int":
        text = str(int(round(value)))
    elif kind == "spin":
        # Spins are integer or half-integer; never round 3/2 to 2.
        two_j = round(2 * float(value))
        text = str(two_j // 2) if two_j % 2 == 0 else f"{two_j / 2:.1f}"
    else:
        scientific = kind == "sci"
        if abs(value) < 1e-300:
            text = "0"
        else:
            fmt = f"{{:.{decimals}{'e' if scientific else 'f'}}}"
            text = fmt.format(value)
    return text


def _row_as_strings(row: RatesMCRow, opts: RatesMCExportOptions) -> List[str]:
    values = {
        "Ecm": row.Ecm,
        "DEcm": row.DEcm,
        "wg": row.wg,
        "Dwg": row.Dwg,
        "Jr": row.Jr,
        "G1": row.G1,
        "DG1": row.DG1,
        "L1": row.L1,
        "G2": row.G2,
        "DG2": row.DG2,
        "L2": row.L2,
        "G3": row.G3,
        "DG3": row.DG3,
        "L3": row.L3,
        "Exf": row.Exf,
        "Int": row.Int,
        "Corr/Frac": row.corr_frac,
    }
    formatted = []
    specs = _column_specs(opts)
    for label, _, kind in specs:
        decimals = opts.ecm_decimals if label == "Ecm" else opts.precision
        formatted.append(_format_value(values[label], decimals, kind))
    return formatted


def resonances_to_rows(
    resonances: Iterable[Resonance], opts: RatesMCExportOptions
) -> List[RatesMCRow]:
    """
    `resonance_to_row` for every resonance, marking the `opts.int_lowest_n`
    lowest positive-energy resonances for the hybrid integration rule.
    """
    resonances = list(resonances)
    positive = sorted((i for i, r in enumerate(resonances) if r.E_r > 0.0),
                      key=lambda i: resonances[i].E_r)
    lowest = set(positive[: int(opts.int_lowest_n)])
    return [resonance_to_row(res, opts, among_lowest=i in lowest)
            for i, res in enumerate(resonances)]


def render_rows(
    resonances: Iterable[Resonance], opts: RatesMCExportOptions
) -> Tuple[List[str], List[int]]:
    """
    Convert resonances to aligned text rows ready for a RatesMC input block.

    Parameters
    ----------
    resonances : iterable of Resonance
        Resonances to serialize.
    opts : RatesMCExportOptions
        Formatting and conversion controls.

    Returns
    -------
    tuple[list[str], list[int]]
        Formatted lines and the computed column widths used to align them.
    """
    rows_raw = [_row_as_strings(row, opts) for row in resonances_to_rows(resonances, opts)]
    specs = _column_specs(opts)
    widths = [len(label) for label, _, _ in specs]
    for row in rows_raw:
        for idx, val in enumerate(row):
            widths[idx] = max(widths[idx], len(val))
    lines = [
        " ".join(val.rjust(widths[idx]) for idx, val in enumerate(row))
        for row in rows_raw
    ]
    return lines, widths


def resonant_header_line(
    widths: Optional[List[int]] = None, opts: Optional[RatesMCExportOptions] = None
) -> str:
    """
    Render the header line corresponding to the active RatesMC columns.

    Parameters
    ----------
    widths : list of int or None, optional
        Column widths to use for alignment. Defaults to label lengths.
    opts : RatesMCExportOptions or None, optional
        Options controlling whether optional columns are present.

    Returns
    -------
    str
        Space-aligned header line.
    """
    specs = _column_specs(opts)
    active_widths = widths or [len(label) for label, _, _ in specs]
    return " ".join(
        label.ljust(active_widths[idx]) for idx, (label, _, _) in enumerate(specs)
    )


def write_resonant_block(
    dest: Path, rows: List[str], header: Optional[str] = None
) -> None:
    """
    Write a resonant contribution block, including an optional header, to disk.

    Parameters
    ----------
    dest : Path
        Output file path.
    rows : list of str
        Preformatted resonance rows.
    header : str or None, optional
        Optional header line written before the rows.
    """
    parts: List[str] = []
    if header:
        parts.append(header.rstrip("\n"))
    parts.extend(rows)
    dest.write_text("\n".join(parts) + "\n", encoding="ascii")
