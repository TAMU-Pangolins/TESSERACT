from __future__ import annotations

from pathlib import Path

import numpy as np

from common.densities_retrieval import (
    J_index,
    apply_hfb_corrections,
    apply_level_density_jpi,
    build_rho_interpolator,
    hfb_sigma2,
    read_hfb_cor,
    read_hfb_tab,
    read_talys_nld,
    talys_nld_ldmodel,
)

from .config import resolve_data_root
from .data import ensure_hfb_dataset


def resolve_density_paths(
    Z: int,
    data_root: str | Path | None = None,
) -> tuple[Path, Path | None]:
    r"""
    Resolve canonical HFB level-density paths for proton number `Z`.

    Returns `(tab_path, cor_path_or_None)` for the conventional filenames
    `zXXX.tab` and `zXXX.cor`.

    Raises
    ------
    FileNotFoundError
        If the required `.tab` file is missing.
    """
    if data_root is None:
        root = resolve_data_root()
    else:
        root = Path(data_root)
    root = ensure_hfb_dataset(root)
    tab = root / f"z{Z:03d}.tab"
    if not tab.exists():
        raise FileNotFoundError(f"Missing level-density .tab file: {tab}")
    cor = root / f"z{Z:03d}.cor"
    return tab, (cor if cor.exists() else None)


def _corrected(rec, cor_path):
    """Apply the RIPL-3 (ctable, ptable) normalisation if the .cor file has this isotope."""
    cor = read_hfb_cor(cor_path) if cor_path else {}
    try:
        return apply_hfb_corrections(rec, cor)
    except KeyError:
        print(
            f"[info] No level-density correction for Z={rec.header.Z}, A={rec.header.A}"
            f"{' in ' + str(cor_path) if cor_path else ''}; using the uncorrected HFB table."
        )
        return rec


def load_rho_function(
    tab_path, cor_path=None, *, A=None, use_corrections=False, warn_if_ignored=True,
    level_density_jpi="hfb", spin_cutoff_sigma2=None,
):
    r"""
    Load the interpolator for \(\rho(U, J, \pi)\) from a `zXXX.tab` file.

    Parameters
    ----------
    tab_path : str or Path
        Path to the required HFB `.tab` file.
    cor_path : str or Path or None, optional
        Optional path to the corresponding `.cor` file.
    A : int or None, optional
        Mass number of the isotope to read. Required when the `.tab` file
        holds several isotopes (the usual RIPL-3 layout).
    use_corrections : bool, default=False
        Renormalise with the RIPL-3 `.cor` (ctable, ptable) entry for this
        isotope: rho(U) = exp(ctable sqrt(U - ptable)) rho_HFB(U - ptable).
    warn_if_ignored : bool, default=True
        Emit an informational message when a corrections file is available but not used.
    level_density_jpi : {"hfb", "equilibrated"}, default="hfb"
        J^pi split: the table's own, or the parity-equilibrated spin-cutoff
        split of the (corrected) total (see `equilibrate_jpi`).
    spin_cutoff_sigma2 : float or None
        Constant sigma^2 for the equilibrated split instead of the RIPL-3
        systematic.

    Returns
    -------
    callable
        Interpolator `rho(U, Jcol, pi)` in levels/MeV.
    """
    rec = read_hfb_tab(tab_path, A=A)
    if use_corrections:
        rec = _corrected(rec, cor_path)
    elif cor_path and warn_if_ignored:
        # Soft notice; flip use_corrections=True later to re-enable.
        print(
            f"[info] Ignoring corrections file for now: {cor_path} (set use_corrections=True to apply)"
        )
    rec = apply_level_density_jpi(rec, level_density_jpi, spin_cutoff_sigma2)
    return build_rho_interpolator(rec)


def load_hfb_record(
    tab_path, cor_path=None, *, A=None, use_corrections=False, warn_if_ignored=True,
    level_density_jpi="hfb", spin_cutoff_sigma2=None,
):
    r"""
    Load the full HFB record, including spin-resolved \(\rho_J\), from disk.

    Parameters
    ----------
    tab_path : str or Path
        Path to the required HFB `.tab` file.
    cor_path : str or Path or None, optional
        Optional path to the corresponding `.cor` file.
    A : int or None, optional
        Mass number of the isotope to read. Required when the `.tab` file
        holds several isotopes (the usual RIPL-3 layout).
    use_corrections : bool, default=False
        Renormalise with the RIPL-3 `.cor` (ctable, ptable) entry for this
        isotope: rho(U) = exp(ctable sqrt(U - ptable)) rho_HFB(U - ptable).
    warn_if_ignored : bool, default=True
        Emit an informational message when a corrections file is available but not used.
    level_density_jpi : {"hfb", "equilibrated"}, default="hfb"
        J^pi split: the table's own, or the parity-equilibrated spin-cutoff
        split of the (corrected) total (see `equilibrate_jpi`).
    spin_cutoff_sigma2 : float or None
        Constant sigma^2 for the equilibrated split instead of the RIPL-3
        systematic.

    Returns
    -------
    object
        Parsed HFB record as returned by `read_hfb_tab` / `apply_hfb_corrections`.
    """
    rec = read_hfb_tab(tab_path, A=A)
    if use_corrections:
        rec = _corrected(rec, cor_path)
    elif cor_path and warn_if_ignored:
        print(
            f"[info] Ignoring corrections file for now: {cor_path} (set use_corrections=True to apply)"
        )
    rec = apply_level_density_jpi(rec, level_density_jpi, spin_cutoff_sigma2)
    return rec


# ─────────────────────────────────────────────────────────────────────────────
# Level-density source: RIPL-3 HFB tables or TALYS phenomenological models
# ─────────────────────────────────────────────────────────────────────────────
LEVEL_DENSITY_SOURCES = ("hfb", "talys_ld1", "talys_ld2")

# Checked-in TALYS tables: <DEFAULT_TALYS_LD_DIR>/talys-ld<N>/nldZZZAAA.tab
# (scripts/make_talys_ld_tables.py).
DEFAULT_TALYS_LD_DIR = Path(__file__).resolve().parent.parent / "data" / "densities"


def talys_ldmodel(source: str) -> int | None:
    """TALYS ldmodel of a level-density source ("talys_ld1" -> 1); None for "hfb"."""
    source = str(source).strip().lower()
    if source not in LEVEL_DENSITY_SOURCES:
        raise ValueError(
            f"level_density_source must be one of {LEVEL_DENSITY_SOURCES}; got {source!r}."
        )
    return None if source == "hfb" else int(source[len("talys_ld"):])


def resolve_talys_ld_path(Z: int, A: int, ldmodel: int,
                          talys_ld_dir: str | Path | None = None) -> Path:
    """
    Path of the TALYS ldmodel `ldmodel` table nldZZZAAA.tab for (Z, A).

    `talys_ld_dir` (default: the checked-in data/densities) is searched as
    `<dir>/talys-ld<N>/` and then as `<dir>/` itself, so it may name either
    the root of the per-model directories or one model's directory. The
    table's banner must state the same ldmodel.
    """
    root = Path(talys_ld_dir) if talys_ld_dir is not None else DEFAULT_TALYS_LD_DIR
    name = f"nld{int(Z):03d}{int(A):03d}.tab"
    for cand in (root / f"talys-ld{int(ldmodel)}" / name, root / name):
        if cand.is_file():
            stated = talys_nld_ldmodel(str(cand))
            if stated != int(ldmodel):
                raise ValueError(f"{cand} is a TALYS ldmodel {stated} table, "
                                 f"not ldmodel {ldmodel}.")
            return cand
    raise FileNotFoundError(
        f"No TALYS ldmodel {ldmodel} table {name} for Z={Z}, A={A} under {root} "
        f"(looked in {root / f'talys-ld{int(ldmodel)}'} and {root}); generate it with "
        f"scripts/make_talys_ld_tables.py."
    )


def load_level_density_record(
    Z: int, A: int, *, source: str = "hfb", data_root=None, talys_ld_dir=None,
    use_hfb_corrections: bool = False, hfb_correction=None,
    level_density_jpi: str = "hfb", spin_cutoff_sigma2=None,
):
    r"""
    Level-density record of nucleus (Z, A) from the configured source.

    `source = "hfb"`: the RIPL-3 HFB table `zZZZ.tab`, renormalised with the
    `.cor` entry when `use_hfb_corrections` (or with the explicit
    `hfb_correction` = (ctable, ptable)), then given the `level_density_jpi`
    split. `source = "talys_ld1"` / `"talys_ld2"`: the TALYS constant
    temperature + Fermi gas (ldmodel 1) or back-shifted Fermi gas
    (ldmodel 2) table with TALYS's own spin-cutoff, equal-parity J^pi split
    (`resolve_talys_ld_path`, `read_talys_nld`). The HFB-specific options
    are then not applicable: `use_hfb_corrections` (on by default in
    tesseract.py) is ignored, while an explicit `hfb_correction` or
    `level_density_jpi = "equilibrated"` raises ValueError rather than being
    silently dropped.

    Returns `(record, info)`; `info` holds the provenance (source, table and
    .cor paths, ldmodel, whether corrections were applied) and the table's
    own spin cutoff `sigma2_table` (`hfb_sigma2`, before any J^pi
    replacement) on the record's U grid.
    """
    ldmodel = talys_ldmodel(source)
    if ldmodel is not None:
        if hfb_correction is not None:
            raise ValueError(f"hfb_correction applies to the HFB tables only, not to "
                             f"level_density_source = {source}.")
        if str(level_density_jpi).strip().lower() != "hfb":
            raise ValueError(
                f"level_density_jpi = {level_density_jpi!r} applies to the HFB tables only; "
                f"level_density_source = {source} uses TALYS's own spin-cutoff J^pi split."
            )
        tab = resolve_talys_ld_path(Z, A, ldmodel, talys_ld_dir)
        record = read_talys_nld(str(tab))
        if (record.header.Z, record.header.A) != (int(Z), int(A)):
            raise ValueError(f"{tab} is tabulated for Z={record.header.Z}, A={record.header.A}, "
                             f"not Z={Z}, A={A}.")
        info = {"source": f"talys_ld{ldmodel}", "talys_ldmodel": ldmodel,
                "tab_path": str(tab), "cor_path": None, "corrections_applied": False,
                "sigma2_table": hfb_sigma2(record)}
        return record, info

    tab_p, cor_p = resolve_density_paths(Z, data_root=data_root)
    record = load_hfb_record(
        tab_path=str(tab_p),
        cor_path=(str(cor_p) if cor_p is not None else None),
        A=A,
        use_corrections=(use_hfb_corrections and hfb_correction is None),
        warn_if_ignored=False,
    )
    if hfb_correction is not None:
        key = (record.header.Z, record.header.A)
        record = apply_hfb_corrections(record, {key: tuple(map(float, hfb_correction))})
        applied = True
    else:
        applied = bool(
            use_hfb_corrections and cor_p is not None
            and (record.header.Z, record.header.A) in read_hfb_cor(str(cor_p))
        )
    sigma2_table = hfb_sigma2(record)
    record = apply_level_density_jpi(record, level_density_jpi, spin_cutoff_sigma2)
    info = {"source": "hfb", "talys_ldmodel": None, "tab_path": str(tab_p),
            "cor_path": (str(cor_p) if cor_p is not None else None),
            "corrections_applied": applied, "sigma2_table": sigma2_table}
    return record, info


def rho_levels_per_eV_from_E(rho_UJpi, A, J_phys, pi, U_of_E_mev):
    r"""
    Return \(\rho(E)\) in levels/eV for fixed `(J_phys, pi)`.

    Parameters
    ----------
    rho_UJpi : callable
        HFB interpolator in excitation energy \(U\), spin-grid column, and parity.
    A : int
        Mass number used to map physical spin to the tabulated spin grid.
    J_phys : float
        Physical spin to extract.
    pi : int
        Parity selector, typically `+1` or `-1`.
    U_of_E_mev : callable
        Mapping from lab/CM energy in eV to excitation energy in MeV.

    Returns
    -------
    callable
        Function `rho_E(E_eV)` returning levels/eV.
    """
    Jcol = J_index(J_phys, A)

    def rho_E(E_eV):
        U = np.asarray(U_of_E_mev(np.asarray(E_eV, dtype=float)), dtype=float)
        rho_mev = rho_UJpi(U, Jcol, pi)  # levels / MeV
        return np.asarray(rho_mev, dtype=float) * 1e-6  # -> levels / eV

    return rho_E


def rho_total_levels_per_eV_from_E(record, pi, U_of_E_mev):
    r"""
    Return total \(\rho(E)\) in levels/eV for a fixed parity.

    Parameters
    ----------
    record : object
        Parsed HFB record containing total level-density arrays.
    pi : int
        Parity selector, typically `+1` or `-1`.
    U_of_E_mev : callable
        Mapping from energy in eV to excitation energy in MeV.

    Returns
    -------
    callable
        Function `rho_E(E_eV)` returning levels/eV after summing over spins.
    """
    block = record.positive if pi == +1 else record.negative
    U_grid = block.U
    rho_level = block.Rho_level

    def rho_E(E_eV):
        U = np.asarray(U_of_E_mev(np.asarray(E_eV, dtype=float)), dtype=float)
        rho_mev = np.interp(
            U, U_grid, rho_level, left=rho_level[0], right=rho_level[-1]
        )
        return np.asarray(rho_mev, dtype=float) * 1e-6

    return rho_E


def build_density_grid(
    *,
    # choose by Z (preferred) or override with explicit tab_path
    Z: int | None = None,
    data_root: str | Path | None = None,
    tab_path: str | Path | None = None,
    # physics/indexing knobs used by your existing adapter
    A: int = 24,
    J_phys: float = 1.0,
    pi: int = 1,
    # energy grid
    E_min_mev: float = 0.1,
    E_max_mev: float = 2.0,
    n_points: int = 2001,
    # mapping from lab energy (eV) to excitation U (MeV)
    U_of_E_mev=None,
    use_corrections: bool = False,
    level_density_jpi: str = "hfb",
    spin_cutoff_sigma2: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Build a uniform MeV energy grid and evaluate the fixed-spin level density.

    Parameters
    ----------
    Z : int or None, optional
        Proton number used to resolve canonical HFB filenames.
    data_root : str or Path or None, optional
        Optional directory holding the HFB density files.
    tab_path : str or Path or None, optional
        Explicit override for the `.tab` path. If provided, `Z` is ignored.
    A : int, default=24
        Mass number used for spin-grid indexing.
    J_phys : float, default=1.0
        Physical spin to extract from the spin-resolved density.
    pi : int, default=1
        Parity selector.
    E_min_mev, E_max_mev : float
        Returned energy-grid bounds in MeV.
    n_points : int, default=2001
        Number of samples in the returned grid.
    U_of_E_mev : callable, optional
        Mapping from energy in eV to excitation energy in MeV. Defaults to \(U = E\).
    use_corrections : bool, default=False
        Renormalise with the RIPL-3 `.cor` entry for this isotope, if any.
    level_density_jpi, spin_cutoff_sigma2
        J^pi split, as in `load_hfb_record`.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        `(E_mev, rho_per_mev)` on a uniform grid.

    Raises
    ------
    ValueError
        If neither `Z` nor `tab_path` is provided.
    FileNotFoundError
        If the chosen `.tab` file does not exist.
    """
    # lazy import of your already-defined helpers in this module
    from .hfb_adapter import (
        load_rho_function,
        resolve_density_paths,
        rho_levels_per_eV_from_E,
    )

    # Resolve files
    if tab_path is None:
        if Z is None:
            raise ValueError("build_density_grid needs either tab_path=... or Z=...")
        tab_p, cor_p = resolve_density_paths(Z, data_root=data_root)
    else:
        tab_p = Path(tab_path)
        if not tab_p.exists():
            raise FileNotFoundError(f"tab_path does not exist: {tab_p}")
        # try canonical .cor next to it
        candidate_cor = tab_p.with_suffix(".cor")
        cor_p = candidate_cor if candidate_cor.exists() else None

    # Default U≈E if not provided
    if U_of_E_mev is None:
        def U_of_E_mev(E_eV):
            return np.asarray(E_eV, dtype=float) * 1e-6

    rho_UJpi = load_rho_function(
        tab_path=str(tab_p),
        cor_path=(str(cor_p) if cor_p is not None else None),
        A=A,
        use_corrections=use_corrections,
        level_density_jpi=level_density_jpi,
        spin_cutoff_sigma2=spin_cutoff_sigma2,
    )

    rho_E_eV_fn = rho_levels_per_eV_from_E(
        rho_UJpi, A=A, J_phys=J_phys, pi=pi, U_of_E_mev=U_of_E_mev
    )

    # Build grid in MeV, evaluate ρ (levels/eV) then convert to levels/MeV
    E_mev = np.linspace(float(E_min_mev), float(E_max_mev), int(n_points))
    rho_per_eV = np.asarray(rho_E_eV_fn(E_mev * 1e6), dtype=float)
    rho_per_mev = np.clip(rho_per_eV * 1e6, a_min=0.0, a_max=None)
    return E_mev, rho_per_mev


def build_total_density_grid(
    *,
    Z: int | None = None,
    data_root: str | Path | None = None,
    tab_path: str | Path | None = None,
    A: int | None = None,
    pi: int = 1,
    E_min_mev: float = 0.1,
    E_max_mev: float = 2.0,
    n_points: int = 2001,
    U_of_E_mev=None,
    use_corrections: bool = False,
    level_density_jpi: str = "hfb",
    spin_cutoff_sigma2: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Build a uniform MeV grid using the total level density for fixed parity.

    Parameters
    ----------
    Z : int or None, optional
        Proton number used to resolve canonical HFB filenames.
    data_root : str or Path or None, optional
        Optional directory holding the HFB density files.
    tab_path : str or Path or None, optional
        Explicit override for the `.tab` path. If provided, `Z` is ignored.
    A : int or None, optional
        Mass number of the isotope to read from the `.tab` file.
    pi : int, default=1
        Parity selector.
    E_min_mev, E_max_mev : float
        Returned energy-grid bounds in MeV.
    n_points : int, default=2001
        Number of samples in the returned grid.
    U_of_E_mev : callable, optional
        Mapping from energy in eV to excitation energy in MeV. Defaults to \(U = E\).
    use_corrections : bool, default=False
        Renormalise with the RIPL-3 `.cor` entry for this isotope, if any.
    level_density_jpi, spin_cutoff_sigma2
        J^pi split, as in `load_hfb_record`.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        `(E_mev, rho_per_mev)` on a uniform grid after summing over spins.

    Raises
    ------
    ValueError
        If neither `Z` nor `tab_path` is provided.
    FileNotFoundError
        If the chosen `.tab` file does not exist.
    """
    from .hfb_adapter import (
        load_hfb_record,
        resolve_density_paths,
        rho_total_levels_per_eV_from_E,
    )

    if tab_path is None:
        if Z is None:
            raise ValueError(
                "build_total_density_grid needs either tab_path=... or Z=..."
            )
        tab_p, cor_p = resolve_density_paths(Z, data_root=data_root)
    else:
        tab_p = Path(tab_path)
        if not tab_p.exists():
            raise FileNotFoundError(f"tab_path does not exist: {tab_p}")
        candidate_cor = tab_p.with_suffix(".cor")
        cor_p = candidate_cor if candidate_cor.exists() else None

    if U_of_E_mev is None:
        def U_of_E_mev(E_eV):
            return np.asarray(E_eV, dtype=float) * 1e-6

    record = load_hfb_record(
        tab_path=str(tab_p),
        cor_path=(str(cor_p) if cor_p is not None else None),
        A=A,
        use_corrections=use_corrections,
        level_density_jpi=level_density_jpi,
        spin_cutoff_sigma2=spin_cutoff_sigma2,
    )

    rho_E_eV_fn = rho_total_levels_per_eV_from_E(record, pi=pi, U_of_E_mev=U_of_E_mev)

    E_mev = np.linspace(float(E_min_mev), float(E_max_mev), int(n_points))
    rho_per_eV = np.asarray(rho_E_eV_fn(E_mev * 1e6), dtype=float)
    rho_per_mev = np.clip(rho_per_eV * 1e6, a_min=0.0, a_max=None)
    return E_mev, rho_per_mev
