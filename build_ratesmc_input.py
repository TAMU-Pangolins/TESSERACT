from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from common.atomic_io import atomic_open, exit_on_sigterm, run_exiting_on_host_failure
from nucres.generator import HFBSamplerConfig, synthesize_sigma_from_hfb
from nucres.physics import MASS_PROTON
from nucres.ratesmc_export import (
    RatesMCExportOptions,
    render_rows,
    resonances_to_rows,
    resonant_header_line,
)
from nucres.read_qvals import (
    ground_state_jpi,
    interpret_z_token,
    load_ame,
    mass_from_token,
    split_nuclide_token,
)
from nucres.resonance import make_penetrability_interp, penetrability_P_l_mev


def _find_resonant_block(lines: List[str]) -> Tuple[int, int, int]:
    """
    Locate the resonant contribution section and return (header_idx, data_start_idx, data_end_idx).
    data_end_idx points to the first line after the data rows (typically the next star divider).
    """
    start = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("resonant contribution"):
            start = i
            break
    if start is None:
        raise ValueError("Could not find 'Resonant Contribution' section in template.")

    header_idx = None
    for j in range(start + 1, len(lines)):
        if lines[j].strip().startswith("Ecm"):
            header_idx = j
            break
    if header_idx is None:
        raise ValueError(
            "Could not find the resonant contribution header line following the section marker."
        )

    data_start = header_idx + 1
    data_end = len(lines)
    for k in range(data_start, len(lines)):
        stripped = lines[k].strip().lower()
        if stripped.startswith("*") or stripped.startswith("upper limits"):
            data_end = k
            break

    return header_idx, data_start, data_end


def _clear_upper_limits(lines: List[str]) -> int:
    """
    Remove the data rows of every "Upper Limits of Resonances" section in
    place. A template may contain more than one such section (e.g. one per
    exit channel); all of them are cleared, not just the first.

    TESSERACT assumes every resonance is known, so the template's upper-limit
    resonances (which RatesMC would otherwise add to the rate) are removed.
    The section markers and column header are kept so RatesMC's parser still
    finds the section; if no comment row remains, a commented-out zero row is
    left in the same form the empty templates use. Returns the total number
    of rows removed across all sections.
    """
    total_removed = 0
    search_from = 0
    while True:
        start = next(
            (i for i in range(search_from, len(lines))
             if lines[i].strip().lower().startswith("upper limits of resonances")),
            None,
        )
        if start is None:
            break
        header = next(
            (j for j in range(start + 1, len(lines)) if lines[j].strip().startswith("Ecm")),
            None,
        )
        if header is None:
            # Malformed section; skip past it and keep looking for others.
            search_from = start + 1
            continue
        end = next(
            (k for k in range(header + 1, len(lines)) if lines[k].strip().startswith("*")),
            len(lines),
        )
        body = lines[header + 1:end]
        kept = [ln for ln in body if ln.strip().startswith("!") or not ln.strip()]
        removed = len(body) - len(kept)
        if not any(ln.strip().startswith("!") for ln in kept):
            n_cols = len(lines[header].split())
            kept = ["!" + " ".join(["0.0"] * n_cols)]
        lines[header + 1:end] = kept
        total_removed += removed
        search_from = header + 1 + len(kept)
    return total_removed


def _template_has_corr_frac(lines: List[str]) -> bool:
    header_idx, _, _ = _find_resonant_block(lines)
    return "corr/frac" in lines[header_idx].lower()


def _override_random_samples(lines: List[str], n_samples: int) -> None:
    """
    Replace the line that sets the number of random samples with the provided value.
    """
    pattern = re.compile(
        r"^(\s*)[-+]?\d+(?:\.\d+)?(\s*!\s*Number of random samples.*)$", re.IGNORECASE
    )
    for idx, line in enumerate(lines):
        match = pattern.match(line)
        if match:
            lines[idx] = f"{match.group(1)}{n_samples}{match.group(2)}"
            return
    raise ValueError("Could not find the 'Number of random samples' line in template.")


def _override_header_values(lines: List[str], overrides: dict) -> None:
    """Replace the value of each reaction-header line whose comment starts with a key of `overrides`."""
    header_end = next((i for i, ln in enumerate(lines)
                       if ln.strip().lower().startswith("resonant contribution")), len(lines))
    missing = set(overrides)
    for idx in range(header_end):
        line = lines[idx]
        if "!" not in line:
            continue
        comment = line.split("!", 1)[1].strip()
        for key, value in overrides.items():
            if comment.lower().startswith(key.lower()) and key in missing:
                lines[idx] = f"{value} !{line.split('!', 1)[1]}"
                missing.discard(key)
                break
    if missing:
        raise ValueError(f"Template header has no line for {sorted(missing)}.")


def inject_rows(
    template: Path,
    out_path: Path,
    rows: List[str],
    header_line: Optional[str] = None,
    n_random_samples: Optional[int] = None,
    clear_upper_limits: bool = True,
    header_overrides: Optional[dict] = None,
) -> None:
    """
    Replace the resonant contribution rows in the template with the provided rows and write to out_path.

    With `clear_upper_limits` (default), the template's upper-limit resonances
    are removed as well, so the output contains only the supplied resonances.
    `header_overrides` maps a header comment (e.g. "Zexitparticle") to the
    value written in front of it instead of the template's.
    """
    text = template.read_text(encoding="utf-8").splitlines()
    if n_random_samples is not None:
        _override_random_samples(text, n_random_samples)
    if header_overrides:
        _override_header_values(text, header_overrides)
    if clear_upper_limits:
        n_removed = _clear_upper_limits(text)
        if n_removed:
            print(f"Removed {n_removed} upper-limit resonance rows from the template.")
    header_idx, data_start, data_end = _find_resonant_block(text)
    if header_line:
        text[header_idx] = header_line
    new_lines = text[:data_start] + rows + text[data_end:]
    # Atomic: tesseract.py skips a run whose .in exists, so never leave a partial one.
    with atomic_open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(new_lines) + "\n")


def _sanitize_reaction_name(name: str) -> str:
    invalid = '<>:"/\\|?*'
    for ch in invalid:
        name = name.replace(ch, "")
    return name.strip().replace(" ", "")


@dataclass
class TemplateMetadata:
    reaction: str
    Z: Optional[int]
    A: Optional[int]
    proj_Z: Optional[int]
    s1: Optional[float]
    s2: Optional[float]
    J: Optional[float]
    proj_Z_token: Optional[str]
    proj_A_token: Optional[str]
    targ_Z_token: Optional[str]
    targ_A_token: Optional[str]


_LIGHT_PARTICLES = {
    "n": (0, 1),
    "p": (1, 1),
    "d": (1, 2),
    "t": (1, 3),
    "a": (2, 4),
    "alpha": (2, 4),
    "g": None,
    "gamma": None,
}

_PARTICLE_EXIT_CHANNELS = {"n", "p", "d", "t", "a", "alpha"}


def _resolve_paths(
    template_arg: Optional[Path], output_arg: Optional[Path], output_dir: Optional[Path]
) -> Tuple[Path, Optional[Path], Optional[Path]]:
    script_dir = Path(__file__).resolve().parent
    default_template = script_dir / "RatesMC.in"
    template = template_arg if template_arg is not None else default_template
    if template is None or not template.exists():
        print(f"{script_dir}")
        raise FileNotFoundError(
            f"Template RatesMC.in not provided and default ./RatesMC.in not found."
        )
    return template, output_arg, output_dir


def _parse_first_value(line: str) -> Optional[str]:
    if not line:
        return None
    part = line.split("!", 1)[0].strip()
    if not part:
        return None
    return part.split()[0]


def _parse_float_value(line: str) -> Optional[float]:
    val = _parse_first_value(line)
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_int_value(line: str) -> Optional[int]:
    val = _parse_first_value(line)
    if val is None:
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


def _parse_reaction_quantities(reaction: str) -> Tuple[Optional[int], Optional[str]]:
    match = re.match(r"\s*(\d+)([A-Za-z]+)", reaction)
    if not match:
        return None, None
    return int(match.group(1)), match.group(2)


def _mass_number_from_token(token: Optional[str]) -> Optional[int]:
    if token is None:
        return None
    try:
        # Templates give masses in u (e.g. 26.9815 for 27Al): round, don't truncate.
        return int(round(float(token)))
    except ValueError:
        return split_nuclide_token(token)[0]


def _channel_numbers_from_token(token: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    if token is None:
        return None, None
    mass_number, symbol = split_nuclide_token(token)
    if symbol is None:
        return None, None
    # Light-particle names (p, n, d, t, a) only without a mass number: "29P"
    # is phosphorus and "14N" nitrogen, not a proton or a neutron.
    if mass_number is None:
        special = _LIGHT_PARTICLES.get(symbol.lower())
        if special is not None:
            return special
    return interpret_z_token(token), mass_number


def _parse_reaction_channels(
    reaction: str,
) -> Tuple[
    Tuple[Optional[int], Optional[int]],
    Tuple[Optional[int], Optional[int]],
    Tuple[Optional[int], Optional[int]],
]:
    match = re.match(r"\s*([^(]+)\(([^,]+),([^)]+)\)\s*([^\s]+)?", reaction)
    if not match:
        return (None, None), (None, None), (None, None)
    projectile = _channel_numbers_from_token(match.group(2).strip())
    ejectile = _channel_numbers_from_token(match.group(3).strip())
    residual = _channel_numbers_from_token(match.group(4).strip() if match.group(4) else None)
    return projectile, ejectile, residual


def _reaction_exit_symbol(reaction: str) -> Optional[str]:
    match = re.match(r"\s*([^(]+)\(([^,]+),([^)]+)\)\s*([^\s]+)?", reaction)
    if not match:
        return None
    _, symbol = split_nuclide_token(match.group(3).strip())
    return symbol.lower() if symbol is not None else None


def projectile_separation_energy_mev(
    z_proj: int,
    a_proj: int,
    z_targ: int,
    a_targ: int,
    ame=None,
) -> float:
    """
    Compute the projectile separation energy of the compound nucleus in MeV.

    This is the excitation-energy offset used for HFB density lookup:
    U = E_cm + S_projectile.
    """
    ame = ame or load_ame()
    z_comp = z_proj + z_targ
    a_comp = a_proj + a_targ
    return (
        ame[(z_proj, a_proj)]
        + ame[(z_targ, a_targ)]
        - ame[(z_comp, a_comp)]
    ) * 1e-3


def _infer_u_offset_mev(metadata: TemplateMetadata) -> float:
    z_proj = metadata.proj_Z
    a_proj = _mass_number_from_token(metadata.proj_A_token)
    z_targ = metadata.Z
    a_targ = _mass_number_from_token(metadata.targ_A_token)
    missing = []
    if z_proj is None:
        missing.append("Zproj")
    if a_proj is None:
        missing.append("Aproj")
    if z_targ is None:
        missing.append("Ztarget")
    if a_targ is None:
        missing.append("Atarget")
    if missing:
        raise ValueError(
            "Unable to infer --U-offset-mev from template; please supply it explicitly. "
            "Missing: " + ", ".join(missing)
        )
    return projectile_separation_energy_mev(z_proj, a_proj, z_targ, a_targ)


def _infer_compound_nucleus(metadata: TemplateMetadata) -> Tuple[int, int]:
    """
    Infer the compound nucleus used for HFB level-density lookup.

    Resonances are sampled in the compound system, so the density table
    coordinates are target + projectile, not the target nucleus alone.
    """
    z_proj = metadata.proj_Z
    a_proj = _mass_number_from_token(metadata.proj_A_token)
    z_targ = metadata.Z
    a_targ = _mass_number_from_token(metadata.targ_A_token)
    missing = []
    if z_proj is None:
        missing.append("Zproj")
    if a_proj is None:
        missing.append("Aproj")
    if z_targ is None:
        missing.append("Ztarget")
    if a_targ is None:
        missing.append("Atarget")
    if missing:
        raise ValueError(
            "Unable to infer compound nucleus from template; please supply --Z/--A explicitly. "
            "Missing: " + ", ".join(missing)
        )
    return z_targ + z_proj, a_targ + a_proj


def _resolve_intrinsic_parity(
    label: str,
    Z: Optional[int],
    A: Optional[int],
    override: Optional[int],
    template_spin: Optional[float],
) -> int:
    """
    Ground-state parity of the projectile or target.

    An explicit override wins; otherwise the NUBASE2020 ground state is used,
    and failure to resolve it (missing nuclide, or an undetermined parity)
    raises rather than silently assuming +1 -- a wrong default here would be
    hard to notice and would misidentify which resonance J^pi sequences the
    entrance channel can form. A NUBASE spin that disagrees with the
    template's spin is reported, since the template spin is what enters the
    statistical factor.
    """
    if override is not None:
        return int(override)
    if Z is None or A is None:
        raise ValueError(
            f"Cannot look up the {label} parity without its Z and A; "
            f"pass --{label}-parity explicitly."
        )
    try:
        J_nb, parity = ground_state_jpi(Z, A)
    except KeyError:
        parity = None
    if parity is None:
        raise ValueError(
            f"NUBASE failed to retrieve the spin/parity for the {label} "
            f"(Z={Z}, A={A}) because it either doesn't exist or its parity "
            f"is not recorded in the NUBASE file. Pass --{label}-parity explicitly."
        )
    if template_spin is not None and J_nb is not None and abs(J_nb - template_spin) > 1e-6:
        print(
            f"WARNING: template {label} spin {template_spin} differs from "
            f"NUBASE ground-state spin {J_nb} (Z={Z}, A={A})."
        )
    return int(parity)


def _exit_channel_settings(metadata: TemplateMetadata, args) -> dict:
    """
    Exit-channel information for choosing L2 per resonance.

    Decay is assumed to go to the ground state: the ejectile's J^pi and the
    final state's J^pi both come from NUBASE2020 ground states (the residual
    for particle exits, the compound nucleus for gamma exits) unless
    --final-spin/--final-parity are given; they are required when --exf-kev
    populates an excited final state, since NUBASE only has ground states.
    """
    exit_symbol = _reaction_exit_symbol(metadata.reaction)
    if exit_symbol in ("g", "gamma"):
        kind = "gamma"
    elif exit_symbol in _PARTICLE_EXIT_CHANNELS:
        kind = "particle"
    else:
        return {"exit_kind": None}

    settings: dict = {"exit_kind": kind}
    dof = getattr(args, "Gamma_o_dof", None)
    settings["Gamma_o_dof"] = float(dof) if dof is not None else 1.0
    if not getattr(args, "auto_l2", True):
        settings["exit_kind"] = None
        return settings

    if kind == "particle":
        _, ejectile, residual = _parse_reaction_channels(metadata.reaction)
        ej_Z, ej_A = ejectile
        if ej_Z is None or ej_A is None:
            raise ValueError(
                f"Cannot look up the ejectile parity: {metadata.reaction!r} did not "
                "parse into Z/A for it. Pass --final-spin/--final-parity or --no-auto-l2."
            )
        try:
            s_e, pi_e = ground_state_jpi(ej_Z, ej_A)
        except KeyError:
            s_e, pi_e = None, None
        if s_e is None or pi_e is None:
            raise ValueError(
                f"NUBASE failed to retrieve the spin/parity for the ejectile "
                f"(Z={ej_Z}, A={ej_A}) because it either doesn't exist or its parity "
                "is not recorded in the NUBASE file. Pass --final-spin/--final-parity "
                "or --no-auto-l2."
            )
        settings.update(ejectile_spin=float(s_e), ejectile_parity=int(pi_e))
        final_nucleus = residual
    else:
        final_nucleus = _infer_compound_nucleus(metadata)

    if getattr(args, "exit_width_model", "ground-state") == "summed":
        return settings

    J_f = getattr(args, "final_spin", None)
    pi_f = getattr(args, "final_parity", None)
    if J_f is None or pi_f is None:
        if (getattr(args, "exf_kev", 0.0) or 0.0) > 0.0:
            raise ValueError(
                "--exf-kev populates an excited final state; give its J^pi "
                "with --final-spin and --final-parity (or use --no-auto-l2)."
            )
        f_Z, f_A = final_nucleus
        try:
            J_nb, pi_nb = (
                ground_state_jpi(f_Z, f_A) if f_Z is not None and f_A is not None else (None, None)
            )
        except KeyError:
            J_nb, pi_nb = None, None
        J_f = J_nb if J_f is None else J_f
        pi_f = pi_nb if pi_f is None else pi_f
    if J_f is None or (kind == "particle" and pi_f is None):
        raise ValueError(
            f"NUBASE failed to retrieve the spin/parity for the final nucleus "
            f"(Z={final_nucleus[0]}, A={final_nucleus[1]}) because it either doesn't "
            "exist or its parity is not recorded in the NUBASE file. Pass "
            "--final-spin/--final-parity or --no-auto-l2."
        )
    settings.update(final_spin=float(J_f), final_parity=(int(pi_f) if pi_f is not None else None))
    return settings


def _final_state_model(metadata: TemplateMetadata, args, exit_settings: dict,
                       compound: Tuple[int, int], template_path: Path):
    """
    FinalStateModel for summing exit widths over discrete levels (TALYS/RIPL
    level files) and the level-density continuum of the final nucleus (HFB
    or TALYS, per --level-density-source).
    """
    from extract_resonance_data import load_reaction_params

    kind = exit_settings.get("exit_kind")
    if kind is None:
        raise ValueError("--exit-width-model summed needs a particle or gamma exit channel.")
    rx = load_reaction_params(template_path)
    if kind == "particle":
        _, _, residual = _parse_reaction_channels(metadata.reaction)
        final_Z, final_A = residual
        ejectile = dict(Z=rx.Z_exit, M=rx.M_exit, spin=exit_settings["ejectile_spin"],
                        parity=exit_settings["ejectile_parity"])
        return _summed_width_model("particle", final_Z, final_A, rx.S_exit_mev, args, rx,
                                   ejectile=ejectile, gamma2_mean_eV=float(args.Gamma_o_mean_eV),
                                   label="Summed exit widths")
    final_Z, final_A = compound
    return _summed_width_model("gamma", final_Z, final_A, rx.S_exit_mev, args, rx,
                               label="Summed exit widths")


def _summed_width_model(kind: str, final_Z: int, final_A: int, S_exit_mev: float, args, rx, *,
                        ejectile: Optional[dict] = None, gamma2_mean_eV: Optional[float] = None,
                        excited_only: bool = False, label: str = "Summed exit widths"):
    """
    FinalStateModel of one decay channel: discrete levels of the final
    nucleus up to the complete part of its scheme, then its level-density
    continuum (--level-density-source) up to the largest decay energy.

    kind "particle": `ejectile` gives Z, M (u), spin and parity of the
    emitted particle, `S_exit_mev` its separation energy from the compound
    nucleus and `gamma2_mean_eV` the mean reduced width per final state; the
    residual is compound minus ejectile with the template's masses, as
    RatesMC computes it. kind "gamma": the final nucleus is the compound
    nucleus, whose level density also gives D. `excited_only` drops the
    ground state (inelastic scattering of the projectile, whose ground-state
    exit is the entrance channel).
    """
    from nucres.final_states import (
        FinalStateModel, default_levels_dir, discrete_final_states, hfb_continuum,
        residual_cor_path,
    )
    from nucres.hfb_adapter import load_level_density_record

    levels_dir = getattr(args, "levels_dir", None) or default_levels_dir()
    if levels_dir is None:
        raise ValueError(
            "--exit-width-model summed needs discrete levels: give --levels-dir "
            "(TALYS structure/levels/final), set TALYS_LEVELS, or put talys on PATH."
        )
    source = getattr(args, "level_density_source", "hfb")
    record, ld_info = load_level_density_record(
        final_Z, final_A, source=source, data_root=args.data_root,
        talys_ld_dir=getattr(args, "talys_ld_dir", None),
        use_hfb_corrections=getattr(args, "hfb_corrections", False),
        level_density_jpi=getattr(args, "level_density_jpi", "hfb"),
        spin_cutoff_sigma2=getattr(args, "spin_cutoff_sigma2", None))
    # The RIPL-3 .cor file also gives n_high, the last level of the complete
    # discrete scheme; use it whatever the continuum source. With a TALYS
    # continuum the HFB dataset is otherwise never touched, so a missing
    # data/densities/level-densities-hfb (e.g. a git-archive deploy) used to
    # drop silently to the "consecutive measured levels" cut and change E_cut
    # and every summed exit width. residual_cor_path raises if the dataset is
    # missing; it returns None only for a Z that RIPL-3 has no .cor for.
    cor = ld_info["cor_path"]
    if cor is None:
        cor = residual_cor_path(args.data_root, final_Z)
    levels, E_cut = discrete_final_states(str(levels_dir), final_Z, final_A,
                                          str(cor) if cor else None)
    if excited_only:
        levels = tuple(lv for lv in levels if lv.E > 0.0)
    E_r_max = float(args.E_max_mev)
    if kind == "particle":
        U_max = E_r_max + rx.S_proj_mev - S_exit_mev
    else:
        U_max = E_r_max + rx.S_proj_mev
    continuum = hfb_continuum(record, final_A, E_cut, U_max, float(getattr(args, "continuum_dU", 0.1)))

    common = dict(kind=kind, final_Z=final_Z, final_A=final_A, levels=levels,
                  continuum=continuum, S_proj=rx.S_proj_mev, S_exit=S_exit_mev)
    if kind == "particle":
        M_ej, Z_ej = ejectile["M"], ejectile["Z"]
        M_res = rx.M_proj + rx.M_targ - M_ej
        Z_res = rx.Z_proj + rx.Z_targ - Z_ej
        cache = {}

        def pen(l):
            if l not in cache:
                cache[l] = make_penetrability_interp(
                    l, Z_ej, Z_res, M_ej, M_res, r0=rx.R0_fm,
                    Emin_mev=5e-3, Emax_mev=max(U_max + E_cut, 1.0) + 1.0, npts=400)
            return cache[l]

        ecm = _exit_channel_model_settings(args)
        extra = {}
        if ecm["model"] != "theta2":   # default: the theta2 model as before
            from nucres.physics import wigner_limit_eV
            extra = dict(exit_channel_model=ecm["model"],
                         wigner_eV=wigner_limit_eV(M_ej, M_res, rx.R0_fm))
            if ecm["model"] == "hfsf":
                extra["strength_function"] = _exit_strength_function(ecm, Z_ej, M_ej, label)
        model = FinalStateModel(
            **common, ejectile_spin=ejectile["spin"],
            ejectile_parity=ejectile["parity"], pen=pen,
            gamma2_mean_eV=float(gamma2_mean_eV), **extra)
    else:
        model = FinalStateModel(**common, compound_record=record, compound_A=final_A,
                                gamma_width_scale=_gamma_width_scale(args))
    model.level_density_info = {
        "Z": final_Z, "A": final_A, "source": ld_info["source"],
        "table": ld_info["tab_path"], "cor_path": cor,
        "corrections_applied": ld_info["corrections_applied"],
    }
    print(f"{label}: {len(levels)} discrete levels of Z={final_Z} A={final_A} "
          f"up to {E_cut:.3f} MeV, {ld_info['source']} continuum ({ld_info['tab_path']}) above "
          f"({continuum.U.size} bins of {getattr(args, 'continuum_dU', 0.1)} MeV).")
    return model


def _exit_channel_model_settings(args) -> dict:
    """
    --exit-channel-model and the hfsf nucleon strength functions (MeV^-1).

    "theta2" (default): one channel per final state with the constant theta^2
    of --Gamma-o-mean-eV (unchanged). "hf": every (l, s) channel with
    l <= l_min + 4, constant theta^2 per channel. "hfsf": the same channel sum
    with <gamma_c^2> = S_x gamma_W^2 D_Jpi(CN, E). S_p, S_n come from
    --exit-S-p / --exit-S-n, else from the per-source table
    nucres.final_states.NUCLEON_STRENGTH_FUNCTIONS (derived for the default
    level-density treatment of each source: HFB with the RIPL-3 corrections,
    or an explicit correction of the compound nucleus, and its own J^pi split). Applies to particle exits and particle third
    channels; gamma widths never change.
    """
    from nucres.final_states import EXIT_CHANNEL_MODELS, NUCLEON_STRENGTH_FUNCTIONS

    raw = getattr(args, "exit_channel_model", None)
    model = "theta2" if raw is None else str(raw).strip().lower()
    if model not in EXIT_CHANNEL_MODELS:
        raise ValueError(f"--exit-channel-model must be one of {', '.join(EXIT_CHANNEL_MODELS)}; "
                         f"got {raw!r}.")
    given = {}
    for key, flag in (("S_p", "--exit-S-p"), ("S_n", "--exit-S-n")):
        v = getattr(args, f"exit_{key}", None)
        if v is None:
            continue
        v = float(v)
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{flag} must be finite and positive; got {v!r}.")
        given[key] = v
    if given and model != "hfsf":
        raise ValueError(f"--exit-S-p / --exit-S-n apply to --exit-channel-model hfsf only "
                         f"(it is {model}).")
    out = {"model": model, "S_p": None, "S_n": None, "S_source": {}}
    if model != "hfsf":
        return out
    source = str(getattr(args, "level_density_source", "hfb") or "hfb")
    default_ld = (source != "hfb"
                  or ((bool(getattr(args, "hfb_corrections", False))
                       or getattr(args, "hfb_correction", None) is not None)
                      and str(getattr(args, "level_density_jpi", "hfb") or "hfb") == "hfb"
                      and getattr(args, "spin_cutoff_sigma2", None) is None))
    table = NUCLEON_STRENGTH_FUNCTIONS.get(source) if default_ld else None
    for key in ("S_p", "S_n"):
        if key in given:
            out[key], out["S_source"][key] = given[key], "--exit-" + key.replace("_", "-")
        elif table is not None:
            out[key], out["S_source"][key] = float(table[key]), f"table ({source})"
    out["table_key"] = source if table is not None else None
    return out


def _exit_channel_model_meta(ecm: dict) -> dict:
    """Run-metadata record of a non-default --exit-channel-model."""
    from nucres.final_states import EXIT_L_WINDOW, NUCLEON_STRENGTH_FUNCTIONS
    out = {"model": ecm["model"], "l_window": EXIT_L_WINDOW,
           "unitarity_cap": "per (l, s) channel"}
    if ecm["model"] == "hfsf":
        out.update(S_p_per_MeV=ecm["S_p"], S_n_per_MeV=ecm["S_n"], S_source=dict(ecm["S_source"]),
                   strength_function_table=(dict(NUCLEON_STRENGTH_FUNCTIONS[ecm["table_key"]])
                                            if ecm.get("table_key") else None))
    return out


def _exit_strength_function(ecm: dict, Z_ej: int, M_ej: float, label: str) -> float:
    """S (MeV^-1) of the hfsf model for one ejectile: protons S_p, neutrons S_n."""
    A_ej = int(round(float(M_ej)))
    key = {(1, 1): "S_p", (0, 1): "S_n"}.get((int(Z_ej), A_ej))
    if key is None:
        raise ValueError(f"{label}: --exit-channel-model hfsf has nucleon strength functions only "
                         f"(p, n); the ejectile Z={Z_ej} A={A_ej} is not supported.")
    S = ecm.get(key)
    if S is None:
        raise ValueError(
            f"{label}: --exit-channel-model hfsf has no default {key} for this level-density "
            f"treatment (defaults exist for {', '.join(_nucleon_sf_sources())} with their "
            f"default options); give --exit-{key.replace('_', '-')}.")
    return float(S)


def _nucleon_sf_sources():
    from nucres.final_states import NUCLEON_STRENGTH_FUNCTIONS
    return tuple(NUCLEON_STRENGTH_FUNCTIONS)


def _gamma_width_scale(args) -> float:
    """
    --gamma-width-scale: factor on every summed-model gamma width (the gamma
    exit G2 of an (a,g)-type reaction, a gamma G3, the gamma lumped into a
    particle G3). Particle widths are never scaled. Default 1.0 (unchanged).
    """
    raw = getattr(args, "gamma_width_scale", 1.0)
    scale = 1.0 if raw is None else float(raw)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"--gamma-width-scale must be finite and positive; got {raw!r}.")
    return scale


# Third decay channel (RatesMC G3). Its widths come from a separate RNG
# stream, [seed, _CH3_STREAM_SALT], drawn after the ladder, the entrance and
# the summed exit widths, so those are identical with and without it.
_CH3_STREAM_SALT = 4177
_THIRD_CHANNEL_CHOICES = ("none", "auto", "gamma", "p", "n", "a")
_CH3_PARTICLES = {"n": (0, 1), "p": (1, 1), "a": (2, 4)}
_AMU_KEV = 931494.10242


def _particle_symbol(Z: Optional[int], A: Optional[int]) -> Optional[str]:
    """'n', 'p' or 'a' for a neutron, proton or alpha (Z, A); else None."""
    for sym, za in _CH3_PARTICLES.items():
        if (Z, A) == za:
            return sym
    return None


def _third_channel_settings(metadata: TemplateMetadata, args, rx, exit_settings: dict,
                            compound: Tuple[int, int]) -> dict:
    """
    What the third channel (RatesMC G3) is, and how RatesMC is told.

    --third-channel none (default): no third channel; the output is unchanged.
    gamma: gamma decay of the compound nucleus (particle exits only).
    p, n, a: that particle, summed over the final states of its residual;
      the projectile itself means inelastic scattering to excited states of
      the target. auto (plan 1.1): the competing particle (n, p or a, other
      than the projectile and the ejectile) open anywhere in the window, i.e.
      at --E-max-mev, with the largest s-wave penetrability there; with none,
      gamma for a particle exit and no third channel for a gamma exit.

    RatesMC modes: a gamma third channel of a particle exit is native
    (template "Gamma-ray channel number" 3); a particle third channel of a
    gamma exit is native as the template's spectator particle (channel
    number 2; the header's exit-particle lines are rewritten when they name
    another particle); a particle third channel of a particle exit needs the
    patched RatesMC (patches/ratesmc_ch3.patch), told through
    RATESMC_CH3_PARTICLE = "Z3 M3 S3_keV" (written to the sidecar). There,
    the gamma width is lumped into G3 (--g3-lump-gamma) with the particle's
    energy dependence, since RatesMC has three channels only; below the
    particle's threshold a resonance's G3 is the gamma width alone, with
    gamma scaling (the patched RatesMC decides per resonance).

    Separation energies and masses of a third-channel particle are AME2020
    values (masses in u, residual = compound - particle with the template's
    masses, as RatesMC computes it), except for a native spectator already
    named in the template header, whose header values RatesMC reads and the
    widths therefore use too. Inelastic scattering carries the energy of its
    first excited state: S3 = S_proj + E_x,1.
    """
    choice = str(getattr(args, "third_channel", "none") or "none").strip().lower()
    if choice not in _THIRD_CHANNEL_CHOICES:
        raise ValueError(f"--third-channel must be one of {', '.join(_THIRD_CHANNEL_CHOICES)}; "
                         f"got {choice!r}.")
    if choice == "none":
        return {"requested": "none", "kind": None, "mode": "none"}
    if getattr(args, "exit_width_model", "ground-state") != "summed":
        raise ValueError("--third-channel needs --exit-width-model summed.")
    exit_kind = exit_settings.get("exit_kind")
    if exit_kind not in ("particle", "gamma"):
        raise ValueError("--third-channel needs a particle or gamma exit channel.")
    projectile, ejectile, _ = _parse_reaction_channels(metadata.reaction)
    proj_sym = _particle_symbol(*projectile)
    exit_sym = _particle_symbol(*ejectile) if exit_kind == "particle" else "g"
    Zc, Ac = compound
    ame = load_ame()
    S_proj_keV = rx.S_proj_mev * 1e3

    def particle(sym: str) -> dict:
        Z3, A3 = _CH3_PARTICLES[sym]
        Z_res, A_res = Zc - Z3, Ac - A3
        inelastic = sym == proj_sym
        Ex1 = 0.0
        if inelastic:
            from nucres.final_states import default_levels_dir, read_levels
            levels_dir = getattr(args, "levels_dir", None) or default_levels_dir()
            if levels_dir is None:
                raise ValueError("--third-channel with inelastic scattering needs --levels-dir.")
            excited = [lv.E for lv in read_levels(str(levels_dir), Z_res, A_res) if lv.E > 0.0]
            if not excited:
                raise ValueError(f"No excited level of Z={Z_res} A={A_res} for inelastic scattering.")
            Ex1 = min(excited)
            S3 = S_proj_keV + Ex1 * 1e3
            S_width = rx.S_proj_mev
        else:
            S3 = projectile_separation_energy_mev(Z3, A3, Z_res, A_res, ame) * 1e3
            S_width = None
        spin, parity = ground_state_jpi(Z3, A3)
        out = dict(kind="particle", particle=sym, Z3=Z3, A3=A3,
                   M3_u=round(A3 + ame[(Z3, A3)] / _AMU_KEV, 6), S3_keV=round(S3, 3),
                   Z_res=Z_res, A_res=A_res, spin=float(spin), parity=int(parity),
                   inelastic=inelastic, Ex1_mev=Ex1)
        out["S_width_mev"] = S_width if S_width is not None else out["S3_keV"] * 1e-3
        return out

    def open_P0(info: dict) -> float:
        """s-wave penetrability at E_max if the channel is open there, else 0."""
        threshold = (info["S3_keV"] - S_proj_keV) * 1e-3
        E = float(args.E_max_mev) - threshold
        if E <= 0.0:
            return 0.0
        M_res = rx.M_proj + rx.M_targ - info["M3_u"]
        return float(penetrability_P_l_mev(0, info["Z3"], info["Z_res"], info["M3_u"], M_res,
                                           E, rx.R0_fm))

    auto = None
    if choice == "gamma":
        if exit_kind == "gamma":
            raise ValueError("--third-channel gamma: the exit channel is already gamma decay.")
        ch3 = {"kind": "gamma", "particle": None}
    elif choice == "auto":
        auto = {}
        best = None
        for sym in ("n", "p", "a"):
            if sym in (exit_sym, proj_sym):
                continue
            info = particle(sym)
            P0 = open_P0(info)
            auto[sym] = {"S3_keV": info["S3_keV"], "P0_at_E_max": P0,
                         "threshold_mev": (info["S3_keV"] - S_proj_keV) * 1e-3}
            if P0 > 0.0 and (best is None or P0 > best[0]):
                best = (P0, info)
        if best is not None:
            ch3 = best[1]
        elif exit_kind == "particle":
            ch3 = {"kind": "gamma", "particle": None}
        else:
            return {"requested": "auto", "kind": None, "mode": "none", "auto_candidates": auto}
    else:
        if choice == exit_sym:
            raise ValueError(f"--third-channel {choice}: that is the exit channel.")
        ch3 = particle(choice)

    ch3.update(requested=choice, auto_candidates=auto, header_overrides={},
               ratesmc_env=None, ch3_q_keV=None, lump_gamma=False)
    gc = rx.gamma_channel
    if ch3["kind"] == "gamma":
        if gc != 3:
            raise ValueError(f"A gamma third channel needs the template's 'Gamma-ray channel number' "
                             f"3 (it is {gc}).")
        ch3["mode"] = "native_gamma"
        return ch3
    if exit_kind == "particle":
        if gc != 3:
            raise ValueError(f"A particle third channel of a particle exit needs the template's "
                             f"'Gamma-ray channel number' 3 (it is {gc}).")
        ch3["mode"] = "ratesmc_ch3_particle"
        ch3["ratesmc_env"] = f"{ch3['Z3']} {ch3['M3_u']:.6f} {ch3['S3_keV']:.3f}"
        ch3["lump_gamma"] = bool(getattr(args, "g3_lump_gamma", True))
    else:
        if gc != 2:
            raise ValueError(f"A spectator particle of a gamma exit needs the template's "
                             f"'Gamma-ray channel number' 2 (it is {gc}).")
        ch3["mode"] = "native_spectator"
        same = (rx.Z_exit == ch3["Z3"] and round(rx.M_exit) == ch3["A3"] and rx.S_exit_mev != 0.0
                and not ch3["inelastic"])
        if same:
            # RatesMC reads the header's spectator particle: use its values.
            ch3.update(M3_u=float(rx.M_exit), S3_keV=rx.S_exit_mev * 1e3,
                       S_width_mev=rx.S_exit_mev, header_source="template")
        else:
            ch3["header_source"] = "rewritten"
            ch3["header_overrides"] = {
                "Zexitparticle": str(ch3["Z3"]),
                "Aexitparticle": f"{ch3['M3_u']:.6f}",
                "Jexitparticle": f"{ch3['spin']:g}",
                "exit particle separation energy": f"{ch3['S3_keV']:.3f}",
            }
    ch3["ch3_q_keV"] = S_proj_keV - ch3["S3_keV"]
    return ch3


def _third_channel_models(ch3: dict, args, rx, compound: Tuple[int, int], exit_settings: dict):
    """(particle model or None, gamma model or None, record) of the third channel."""
    from nucres.physics import wigner_limit_eV

    info = {}
    particle_model = gamma_model = None
    if ch3["kind"] == "particle":
        theta2 = getattr(args, "g3_theta2_mean", None)
        if theta2 is None:
            if exit_settings.get("exit_kind") != "particle":
                raise ValueError("A particle third channel of a gamma exit needs --g3-theta2-mean.")
            M_res_exit = rx.M_proj + rx.M_targ - rx.M_exit
            theta2 = float(args.Gamma_o_mean_eV) / wigner_limit_eV(rx.M_exit, M_res_exit, rx.R0_fm)
            info["theta2_source"] = "exit channel (Gamma_o_mean_eV / its Wigner limit)"
        else:
            info["theta2_source"] = "--g3-theta2-mean"
        if not theta2 > 0.0:
            raise ValueError("--g3-theta2-mean must be positive.")
        M_res3 = rx.M_proj + rx.M_targ - ch3["M3_u"]
        wigner3 = wigner_limit_eV(ch3["M3_u"], M_res3, rx.R0_fm)
        gamma2 = float(theta2) * wigner3
        info.update(theta2_mean=float(theta2), wigner_eV=wigner3, gamma2_mean_eV=gamma2)
        ejectile = dict(Z=ch3["Z3"], M=ch3["M3_u"], spin=ch3["spin"], parity=ch3["parity"])
        particle_model = _summed_width_model(
            "particle", ch3["Z_res"], ch3["A_res"], ch3["S_width_mev"], args, rx,
            ejectile=ejectile, gamma2_mean_eV=gamma2, excited_only=ch3["inelastic"],
            label=f"Third channel ({ch3['particle']})")
        info["particle_level_density"] = particle_model.level_density_info
        if particle_model.exit_channel_model != "theta2":
            info["exit_channel_model"] = {"model": particle_model.exit_channel_model,
                                          "strength_function_per_MeV": particle_model.strength_function}
    if ch3["kind"] == "gamma" or ch3.get("lump_gamma"):
        gamma_model = _summed_width_model("gamma", compound[0], compound[1], 0.0, args, rx,
                                          label="Third channel (gamma)")
        info["gamma_level_density"] = gamma_model.level_density_info
    return particle_model, gamma_model, info


def _add_third_channel(resonances, ch3: dict, models, args, generated, opts) -> Tuple[list, dict]:
    """
    Resonances with Gamma_3 (eV), L3 and channel3 set, drawn on the stream
    [seed, _CH3_STREAM_SALT] in ladder order: per resonance the particle
    final states, then (lumped or gamma channel) the gamma final states.

    Whether the particle is open is decided at E_r as written (to
    `ecm_decimals`), where RatesMC decides it: E_r + S_proj - S_3 > 0 (S_3
    of the first excited state for inelastic scattering). With the gamma
    width lumped in (patched RatesMC), channel 3 of a resonance below the
    particle's threshold is gamma rays alone, Gamma_3 = Gamma_gamma with
    gamma scaling: the patched RatesMC and ResonanceSum switch per
    resonance on the same test. A native spectator (gamma exit) has
    Gamma_3 = 0 below its threshold. A resonance exactly at the threshold as
    written (channel energy 0 keV) gets Gamma_3 = 0, since the two codes'
    rounding could disagree there. L3 is the l (or gamma multipolarity) of
    the largest particle (gamma) contribution; rows with Gamma_3 = 0 keep L3
    unset (the template default).
    """
    particle_model, gamma_model, _ = models
    rng = np.random.default_rng(None if args.seed is None else [int(args.seed), _CH3_STREAM_SALT])
    T = getattr(args, "g3_unitarity_limit", None)
    if T is None:
        T = getattr(args, "unitarity_limit", None)
    needs_D = particle_model is not None and particle_model.needs_spacing
    spacing = _spacing_lookup(generated, strict=needs_D) if (T or needs_D) else None
    tag = ch3["particle"] or "g"
    out = []
    stats = {"n_ch3_open": 0, "n_ch3_closed": 0, "n_ch3_gamma_below_threshold": 0,
             "n_ch3_at_threshold": 0, "n_ch3_zero": 0, "n_ch3_final_states": 0}
    for res in resonances:
        E = res.E_r * 1e-6
        pi = res.parity or 1
        G, L, label = 0.0, None, tag
        if ch3["kind"] == "particle":
            E3_written = round(round(res.E_r * 1e-3, opts.ecm_decimals) + ch3["ch3_q_keV"], 6)
            if abs(E3_written) < 0.5 * 10.0 ** -opts.ecm_decimals:
                stats["n_ch3_at_threshold"] += 1
                out.append(res)
                continue
            if E3_written < 0.0:
                if gamma_model is None:
                    stats["n_ch3_closed"] += 1
                    out.append(res)
                    continue
                gw = gamma_model.exit_width(E, res.J, pi, rng)
                stats["n_ch3_gamma_below_threshold"] += 1
                stats["n_ch3_final_states"] += gw.n_open
                if gw.Gamma_eV > 0.0:
                    out.append(replace(res, Gamma_3=gw.Gamma_eV, L3=gw.L, channel3="g"))
                else:
                    stats["n_ch3_zero"] += 1
                    out.append(res)
                continue
            cap = dict(D_eV=spacing(res), unitarity_limit=T) if spacing else {}
            pw = particle_model.exit_width(E, res.J, pi, rng, **cap)
            G, L = pw.Gamma_eV, pw.L
            stats["n_ch3_final_states"] += pw.n_open
            if gamma_model is not None:
                gw = gamma_model.exit_width(E, res.J, pi, rng)
                G += gw.Gamma_eV
                stats["n_ch3_final_states"] += gw.n_open
            if L is None:
                L = 0   # only lumped gamma: it follows the s-wave particle energy dependence
        else:
            gw = gamma_model.exit_width(E, res.J, pi, rng)
            G, L = gw.Gamma_eV, gw.L
            stats["n_ch3_final_states"] += gw.n_open
        stats["n_ch3_open"] += 1
        if G > 0.0:
            out.append(replace(res, Gamma_3=G, L3=L, channel3=label))
        else:
            stats["n_ch3_zero"] += 1
            out.append(res)
    return out, stats


def _write_ch3_sidecar(path: Path, reaction: str, ch3: dict, info: dict) -> None:
    """<reaction>.ch3.json beside the .in: what G3 is, for RatesMC and the cross sections."""
    keys = ("requested", "kind", "mode", "particle", "Z3", "A3", "M3_u", "S3_keV", "ch3_q_keV",
            "inelastic", "Ex1_mev", "spin", "parity", "lump_gamma", "ratesmc_env",
            "header_source", "header_overrides", "auto_candidates")
    data = {"reaction": reaction, "format": 1, "rng_stream_salt": _CH3_STREAM_SALT,
            **{k: ch3.get(k) for k in keys},
            "theta2_mean": info.get("theta2_mean"), "gamma2_mean_eV": info.get("gamma2_mean_eV")}
    if info.get("exit_channel_model"):   # only when not theta2: default sidecars unchanged
        data["exit_channel_model"] = info["exit_channel_model"]
    with atomic_open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True, default=str)


def _convert_reduced_to_partial_widths(
    resonances,
    metadata: TemplateMetadata,
    l1_default: int,
    l2_default: int,
    r0: float = 1.25,
    Q_mev: float = 0.0,
    Exf_mev: float = 0.0,
    convert_exit: Optional[bool] = None,
    unitarity_limit: Optional[float] = None,
    spacing_eV=None,
    gamma_i_mean_eV: Optional[float] = None,
    gamma_o_mean_eV: Optional[float] = None,
    entrance_wigner_eV: Optional[float] = None,
    entrance_l_values=None,
    entrance_penetrability=None,
):
    """
    Partial widths Gamma = 2 gamma^2 P_l(E) from the sampled reduced widths.

    With `entrance_wigner_eV` (hbar^2 / (mu R^2) of the entrance channel),
    each resonance also gets its entrance theta^2 = gamma^2 / gamma_W^2 (after
    any unitarity scaling below) in `theta2_i`, for the hybrid integration
    rule of the export.

    With `unitarity_limit` T, the mean reduced width of a channel is scaled
    down where the input mean would give a transmission 2 pi <Gamma> / D above
    T: <gamma^2> -> min(<gamma^2>, T D / (4 pi P_l)), D being the spacing of the
    resonance's own J^pi sequence (`spacing_eV(res)`). Each sampled width is
    scaled by the same factor, so its Porter-Thomas fluctuation is kept. At low
    energies (small P_l, large D) the input mean is used unchanged. The
    entrance mean is the resonance's own `Gamma_i_mean` when the generator set
    one (strength-function model, summed-l factor), else `gamma_i_mean_eV`.
    Cluster-boosted widths are scaled by their level's statistical factor.

    With `entrance_l_values` (res -> allowed entrance l, for the summed-l
    model) and more than one l, the entrance mean carries the summed
    transmission T = 4 pi <gamma^2>_L1 P_L1 / D = sum_l T_l with
    T_l proportional to P_l(E_r); the cap then applies per l,
    T -> sum_l min(T_l, T_max), so a J^pi formed by n open l can reach n T_max.
    `entrance_penetrability` ((l, E_MeV) -> P_l, e.g. the generator's
    interpolator) gives the P_l of that split; default: exact Coulomb P_l.
    """
    projectile = (metadata.proj_Z, _mass_number_from_token(metadata.proj_A_token))
    target = (metadata.Z, _mass_number_from_token(metadata.targ_A_token))
    _, ejectile, residual = _parse_reaction_channels(metadata.reaction)
    if convert_exit is None:
        convert_exit = _reaction_exit_symbol(metadata.reaction) in _PARTICLE_EXIT_CHANNELS
    def unitarity_factor(P, mean_eV, res):
        if not (unitarity_limit and spacing_eV is not None and mean_eV and P > 0.0):
            return 1.0
        D = spacing_eV(res)
        if not np.isfinite(D):
            return 1.0
        return min(1.0, unitarity_limit * D / (4.0 * np.pi * P * mean_eV))

    pen_cache = {}

    def entrance_P(l, E_mev):
        key = (l, E_mev)
        if key not in pen_cache:
            pen_cache[key] = float(entrance_penetrability(l, E_mev)) if entrance_penetrability \
                else penetrability_P_l_mev(l, z1, zt, a1, at, E_mev, r0)
        return pen_cache[key]

    def entrance_factor(P1, l1, res, er_mev):
        mean_eV = res.Gamma_i_mean if res.Gamma_i_mean is not None else gamma_i_mean_eV
        ls = entrance_l_values(res) if entrance_l_values is not None else None
        if not ls or len(ls) < 2 or l1 not in ls:
            return unitarity_factor(P1, mean_eV, res)
        if not (unitarity_limit and spacing_eV is not None and mean_eV and P1 > 0.0):
            return 1.0
        D = spacing_eV(res)
        if not np.isfinite(D):
            return 1.0
        P = np.array([entrance_P(l, er_mev) for l in ls])
        T_tot = 4.0 * np.pi * P1 * mean_eV / D
        if not (T_tot > 0.0 and P.sum() > 0.0):
            return 1.0
        T_l = T_tot * P / P.sum()
        return float(np.minimum(T_l, unitarity_limit).sum() / T_tot)

    converted = []
    n_scaled_in = n_scaled_out = 0
    z1, a1 = projectile
    zt, at = target
    for res in resonances:
        er_mev = max(res.E_r, 0.0) * 1e-6
        g1 = res.Gamma_i
        g2 = res.Gamma_o
        l1 = res.L1 if res.L1 is not None else l1_default
        l2 = res.L2 if res.L2 is not None else l2_default

        theta2 = None
        if None not in (z1, a1, zt, at):
            p1 = penetrability_P_l_mev(l1, z1, zt, a1, at, er_mev, r0)
            f1 = entrance_factor(p1, l1, res, er_mev)
            n_scaled_in += f1 < 1.0
            if entrance_wigner_eV:
                theta2 = g1 * f1 / entrance_wigner_eV
            g1 = 2.0 * g1 * p1 * f1

        z2, a2 = ejectile
        zr, ar = residual
        if convert_exit and None not in (z2, a2, zr, ar):
            e2_mev = max(er_mev + Q_mev - Exf_mev, 0.0)
            p2 = penetrability_P_l_mev(l2, z2, zr, a2, ar, e2_mev, r0)
            f2 = unitarity_factor(p2, gamma_o_mean_eV, res)
            n_scaled_out += f2 < 1.0
            g2 = 2.0 * g2 * p2 * f2

        converted.append(replace(res, Gamma_i=g1, Gamma_o=g2, theta2_i=theta2))
    if unitarity_limit:
        print(f"Unitarity limit T <= {unitarity_limit:g}: scaled the mean reduced width of "
              f"{n_scaled_in} of {len(converted)} entrance channels"
              + (f" and {n_scaled_out} exit channels." if convert_exit else "."))
    return converted


def _entrance_wigner_eV(args, template_path: Path, opts) -> Optional[float]:
    """
    Entrance Wigner limit hbar^2/(mu R^2) (eV) for the theta^2 integration
    criterion: --entrance-wigner-eV, else --cluster-wigner-eV, else from the
    template's masses and R0 (as tesseract.py computes it). None when the
    criterion cannot select anything (no width cutoff, or theta2_min = inf).
    """
    if opts.int_width_cutoff is None or not math.isfinite(opts.int_theta2_min):
        return None
    for name in ("entrance_wigner_eV", "cluster_wigner_eV"):
        value = getattr(args, name, None)
        if value is not None:
            if not value > 0.0:
                raise ValueError(f"--{name.replace('_', '-')} must be positive.")
            return float(value)
    from extract_resonance_data import load_reaction_params
    from nucres.physics import wigner_limit_eV

    rx = load_reaction_params(template_path)
    return wigner_limit_eV(rx.M_proj, rx.M_targ, rx.R0_fm)


def _exf_open_as_written(E_r_keV: float, Exf_keV: float, q_keV: float, opts) -> float:
    """
    Exf (keV) to write so that an exit channel open at E_r stays open in the
    rounded row: E_r is written to `ecm_decimals` and Exf to `precision`
    decimals, and a final state opening within that rounding of E_r would
    otherwise read back as closed (exit energy E_r + Q - Exf <= 0), which the
    cross-section integration rejects. Exf is lowered by at most one unit of
    its last written decimal.
    """
    if E_r_keV + q_keV - Exf_keV <= 0.0:
        return Exf_keV   # genuinely closed: leave it for the caller to report
    E_r_written = round(E_r_keV, opts.ecm_decimals)
    if E_r_written + q_keV - round(Exf_keV, opts.precision) > 0.0:
        return Exf_keV
    unit = 10.0 ** -opts.precision
    exf = math.floor((E_r_written + q_keV) / unit) * unit
    if E_r_written + q_keV - round(exf, opts.precision) <= 0.0:
        exf -= unit
    return max(exf, 0.0)


def _cluster_settings(args) -> dict:
    """HFBSamplerConfig keywords of the alpha-cluster component (off unless --cluster-density > 0)."""
    density = float(getattr(args, "cluster_density", 0.0) or 0.0)
    if density < 0.0:
        raise ValueError("--cluster-density must be non-negative.")
    if density == 0.0:
        return {}
    if getattr(args, "cluster_wigner_eV", None) is None:
        raise ValueError("--cluster-density needs --cluster-wigner-eV, the entrance "
                         "Wigner limit hbar^2/(mu R^2) in eV.")
    weights = getattr(args, "cluster_l_weights", None)
    return dict(
        cluster_density=density,
        cluster_window_mev=args.cluster_window_mev,
        cluster_theta2_median=args.cluster_theta2_median,
        cluster_sigma_ln=args.cluster_sigma_ln,
        cluster_theta2_max=args.cluster_theta2_max,
        cluster_l_weights=tuple(weights) if weights else None,
        cluster_wigner_eV=args.cluster_wigner_eV,
    )


def _entrance_settings(args, metadata: TemplateMetadata, template_path: Path,
                       s1: float, s2: float, pi_intrinsic: int) -> dict:
    """
    HFBSamplerConfig keywords of the entrance-width model, plus the per-resonance
    allowed-l callable for the cap ("_l_values", popped by the caller).

    `--entrance-width-model strength_function` needs `--s-alpha`; the summed-l
    factor (`--entrance-sum-l`) defaults to on with the strength-function model
    and off with theta2. Penetrabilities use the same channel radius
    (r0 = 1.25 fm, integer mass numbers) as the partial-width conversion.
    `--entrance-theta2-distribution empirical` passes its log-normal widths and
    block length through (unset ones keep the generator defaults); the
    generator warns about a clipping ceiling or a cluster component.
    """
    model = str(getattr(args, "entrance_width_model", "theta2") or "theta2").strip().lower()
    s_alpha = getattr(args, "s_alpha", None)
    if model == "strength_function" and (s_alpha is None or not s_alpha > 0.0):
        raise ValueError("--entrance-width-model strength_function needs --s-alpha > 0.")
    if model == "theta2" and s_alpha is not None:
        print("WARNING: --s-alpha is ignored with --entrance-width-model theta2.")
    sum_l = getattr(args, "entrance_sum_l", None)
    if sum_l is None:
        sum_l = model == "strength_function"
    out = dict(entrance_width_model=model,
               entrance_strength=float(s_alpha) if model == "strength_function" else None,
               entrance_sum_l=bool(sum_l))
    theta2_max = getattr(args, "entrance_theta2_max", None)
    if model == "strength_function" and theta2_max is not None:
        wigner = getattr(args, "entrance_wigner_eV", None)
        if wigner is None:
            from extract_resonance_data import load_reaction_params
            from nucres.physics import wigner_limit_eV
            rx = load_reaction_params(template_path)
            wigner = wigner_limit_eV(rx.M_proj, rx.M_targ, rx.R0_fm)
        out.update(entrance_theta2_max=float(theta2_max), entrance_wigner_eV=float(wigner))
    dist = str(getattr(args, "entrance_theta2_distribution", None) or "porter_thomas").strip().lower()
    out["entrance_theta2_distribution"] = dist
    if dist == "empirical":
        for key in ("empirical_sigma_w", "empirical_tau", "empirical_block_mev"):
            if getattr(args, key, None) is not None:
                out[key] = float(getattr(args, key))
    out["_l_values"] = None
    if sum_l:
        z1 = metadata.proj_Z
        a1 = _mass_number_from_token(metadata.proj_A_token)
        zt = metadata.Z
        at = _mass_number_from_token(metadata.targ_A_token)
        if None in (z1, a1, zt, at):
            raise ValueError("--entrance-sum-l needs the projectile and target Z/A from the template.")
        e_lo = max(float(args.E_min_mev), 1e-3)
        e_hi = max(float(args.E_max_mev), e_lo) + 0.01
        cache = {}

        def pen(l: int, E_mev: float) -> float:
            if l not in cache:
                cache[l] = make_penetrability_interp(int(l), z1, zt, a1, at, r0=1.25,
                                                     Emin_mev=e_lo, Emax_mev=e_hi)
            return float(cache[l](E_mev))

        from nucres.generator import _allowed_L_values

        def l_values(res):
            return _allowed_L_values(res.J, s1, s2, res.parity or 1, pi_intrinsic)

        out["entrance_penetrability"] = pen
        out["_l_values"] = l_values
    return out


def _spacing_lookup(generated, strict: bool = False):
    """
    Callable res -> D (eV) of the resonance's own J^pi sequence at E_r (inf if
    unknown). `strict` (widths that scale with D, --exit-channel-model hfsf)
    raises instead of returning inf: an unknown spacing would give the
    resonance an infinite or zero exit width.
    """
    E_grid = generated.rho_energy_MeV
    channel_rho = generated.channel_rho or {}

    def spacing_eV(res) -> float:
        rho = channel_rho.get((float(res.J), int(res.parity or 1)))
        if rho is None:
            D = float("inf")
        else:
            r = float(np.interp(res.E_r * 1e-6, E_grid, rho))
            D = 1e6 / r if r > 0.0 else float("inf")
        if strict and not math.isfinite(D):
            raise ValueError(
                f"--exit-channel-model hfsf needs the level spacing D of the resonance at "
                f"E_r = {res.E_r * 1e-3:.3f} keV, J^pi = {res.J:g}{'+' if (res.parity or 1) > 0 else '-'}, "
                f"but the compound level density of that J^pi is zero or unknown there.")
        return D
    return spacing_eV


def _parse_template_metadata(lines: List[str]) -> TemplateMetadata:
    reaction_line = next((ln.strip() for ln in lines if ln.strip()), "")
    Z_target = None
    Z_target_token = None
    Z_proj = None
    Z_proj_token = None
    A_proj_token = None
    A_target_token = None
    s1 = None
    s2 = None
    header_count = 0
    for line in lines:
        if "! Ztarget" in line:
            Z_target_token = _parse_first_value(line)
            Z_target = interpret_z_token(Z_target_token)
        elif "! Zproj" in line:
            Z_proj_token = _parse_first_value(line)
            Z_proj = interpret_z_token(Z_proj_token)
        elif "! Jproj" in line:
            s1 = _parse_float_value(line)
        elif "! Jtarget" in line:
            s2 = _parse_float_value(line)
        elif "! Aproj" in line:
            A_proj_token = _parse_first_value(line)
        elif "! Atarget" in line:
            A_target_token = _parse_first_value(line)
        header_count += 1
        if (
            header_count > 40
            and Z_target is not None
            and Z_proj is not None
            and s1 is not None
            and s2 is not None
            and A_proj_token is not None
            and A_target_token is not None
        ):
            break

    header_idx, data_start, data_end = _find_resonant_block(lines)
    J_res = None
    for idx in range(data_start, data_end):
        raw = lines[idx].strip()
        if not raw or raw.startswith("!"):
            continue
        tokens = raw.split()
        if len(tokens) >= 5:
            try:
                J_res = float(tokens[4])
                break
            except ValueError:
                continue

    A_target, _ = _parse_reaction_quantities(reaction_line.split("(")[0])

    return TemplateMetadata(
        reaction=reaction_line,
        Z=Z_target,
        A=A_target,
        proj_Z=Z_proj,
        s1=s1,
        s2=s2,
        J=J_res,
        proj_Z_token=Z_proj_token,
        proj_A_token=A_proj_token,
        targ_Z_token=Z_target_token,
        targ_A_token=A_target_token,
    )


def build_ratesmc_input(args) -> None:
    gamma_width_scale = _gamma_width_scale(args)   # validated before any work
    exit_channel_model = _exit_channel_model_settings(args)
    template_path, output_arg, output_dir = _resolve_paths(
        args.template, args.output, args.output_dir
    )
    lines = template_path.read_text(encoding="utf-8").splitlines()
    metadata = _parse_template_metadata(lines)
    include_corr_frac = _template_has_corr_frac(lines)
    reaction_line = metadata.reaction or "RatesMC"
    auto_output = template_path.parent / f"{_sanitize_reaction_name(reaction_line)}.in"
    if output_dir is not None:
        auto_output = (
            Path(output_dir)
            / _sanitize_reaction_name(reaction_line)
            / f"{_sanitize_reaction_name(reaction_line)}.in"
        )
        auto_output.parent.mkdir(parents=True, exist_ok=True)
    output_path = output_arg if output_arg is not None else auto_output

    compound_Z_auto, compound_A_auto = _infer_compound_nucleus(metadata)
    Z_val = args.Z if args.Z is not None else compound_Z_auto
    A_val = args.A if args.A is not None else compound_A_auto
    s1_val = args.s1 if args.s1 is not None else metadata.s1
    s2_val = args.s2 if args.s2 is not None else metadata.s2
    J_val = args.J if args.J is not None else metadata.J
    if J_val is None and args.sample_J and A_val is not None:
        J_val = 0.5 if (A_val % 2 == 1) else 0.0
    try:
        proj_mass_auto = mass_from_token(metadata.proj_A_token, metadata.proj_Z)
    except KeyError:
        proj_mass_auto = None
    try:
        targ_mass_auto = mass_from_token(metadata.targ_A_token, metadata.Z)
    except KeyError:
        targ_mass_auto = None
    m1_val = (
        args.m1
        if args.m1 is not None
        else (proj_mass_auto if proj_mass_auto is not None else MASS_PROTON)
    )
    m2_val = (
        args.m2
        if args.m2 is not None
        else (targ_mass_auto if targ_mass_auto is not None else MASS_PROTON)
    )

    missing = []
    if Z_val is None:
        missing.append("Z")
    if A_val is None:
        missing.append("A")
    if s1_val is None:
        missing.append("s1 (projectile spin)")
    if s2_val is None:
        missing.append("s2 (target spin)")
    if J_val is None and not args.sample_J:
        missing.append("J (resonance spin)")
    if missing:
        raise ValueError(
            "Unable to infer required parameters from template; please supply: "
            + ", ".join(missing)
        )

    U_offset_mev = (
        args.U_offset_mev
        if args.U_offset_mev is not None
        else _infer_u_offset_mev(metadata)
    )

    projectile_parity = _resolve_intrinsic_parity(
        "projectile",
        metadata.proj_Z,
        _mass_number_from_token(metadata.proj_A_token),
        getattr(args, "projectile_parity", None),
        s1_val,
    )
    target_parity = _resolve_intrinsic_parity(
        "target",
        metadata.Z,
        _mass_number_from_token(metadata.targ_A_token),
        getattr(args, "target_parity", None),
        s2_val,
    )
    summed = getattr(args, "exit_width_model", "ground-state") == "summed"
    if summed and not getattr(args, "auto_l2", True):
        raise ValueError("The summed exit-width model requires auto_l2; use --exit-width-model ground-state with --no-auto-l2.")
    exit_settings = _exit_channel_settings(metadata, args)
    gen_exit = {"exit_kind": None} if summed else exit_settings
    ch3 = {"requested": "none", "kind": None, "mode": "none"}
    if str(getattr(args, "third_channel", "none") or "none").strip().lower() != "none":
        from extract_resonance_data import load_reaction_params
        ch3 = _third_channel_settings(metadata, args, load_reaction_params(template_path),
                                      exit_settings, (Z_val, A_val))
        if ch3["mode"] == "ratesmc_ch3_particle" and getattr(args, "keep_upper_limits", False):
            raise ValueError("--keep-upper-limits cannot be combined with a particle third "
                             "channel: the template's upper-limit G3 widths are gamma widths.")
    if gamma_width_scale != 1.0 and not (
            (summed and exit_settings.get("exit_kind") == "gamma")
            or ch3["kind"] == "gamma" or ch3.get("lump_gamma")):
        print(f"[warning] --gamma-width-scale {gamma_width_scale:g} has no effect: this run has "
              "no summed-model gamma width (no summed gamma exit, no gamma or lumped-gamma "
              "third channel).", flush=True)
    if exit_channel_model["model"] != "theta2" and not (
            (summed and exit_settings.get("exit_kind") == "particle") or ch3["kind"] == "particle"):
        print(f"[warning] --exit-channel-model {exit_channel_model['model']} has no effect: this "
              "run has no summed-model particle width (no summed particle exit, no particle "
              "third channel).", flush=True)
    entrance = _entrance_settings(args, metadata, template_path, s1_val, s2_val,
                                  int(projectile_parity) * int(target_parity))
    entrance_l_values = entrance.pop("_l_values")

    cfg = HFBSamplerConfig(
        Z=Z_val,
        data_root=args.data_root,
        A=A_val,
        J=J_val,
        pi=args.pi,
        s1=s1_val,
        s2=s2_val,
        projectile_parity=projectile_parity,
        target_parity=target_parity,
        drop_forbidden=getattr(args, "drop_forbidden", True),
        **gen_exit,
        Gamma_i_dof=float(getattr(args, "Gamma_i_dof", 1.0)),
        m1=m1_val,
        m2=m2_val,
        Gamma_i_mean_eV=args.Gamma_i_mean_eV,
        Gamma_o_mean_eV=args.Gamma_o_mean_eV,
        delta_E_mev=args.delta_E_mev,
        E_min_mev=args.E_min_mev,
        E_max_mev=args.E_max_mev,
        n_density_points=args.n_density_points,
        n_sigma_points=args.n_sigma_points,
        U_offset_mev=U_offset_mev,
        seed=args.seed,
        sample_J=args.sample_J,
        auto_l1=args.auto_l1,
        spacing_model=getattr(args, "spacing_model", "poisson"),
        # --Gamma-*-mean-eV are reduced widths here; they are converted to
        # partial widths below, so the generator must not build sigma from them.
        widths_are_reduced=True,
        use_hfb_corrections=getattr(args, "hfb_corrections", False),
        hfb_correction=(tuple(args.hfb_correction)
                        if getattr(args, "hfb_correction", None) else None),
        level_density_jpi=getattr(args, "level_density_jpi", "hfb"),
        spin_cutoff_sigma2=getattr(args, "spin_cutoff_sigma2", None),
        level_density_source=getattr(args, "level_density_source", "hfb"),
        talys_ld_dir=getattr(args, "talys_ld_dir", None),
        **_cluster_settings(args),
        **entrance,
    )
    try:
        generated = synthesize_sigma_from_hfb(cfg)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Unable to load or download the {cfg.level_density_source} level-density "
            f"file for Z={Z_val}, A={A_val}: {exc}"
        ) from exc

    opts = RatesMCExportOptions(
        use_strength=args.use_strength,
        default_frac_unc=args.default_frac_unc,
        l1=args.l1,
        l2=args.l2,
        l3=args.l3,
        exf_keV=args.exf_kev,
        int_flag=args.int_flag,
        int_width_cutoff=getattr(args, 'int_width_cutoff', None),
        int_theta2_min=float(getattr(args, 'int_theta2_min', 0.1)),
        int_lowest_n=int(getattr(args, 'int_lowest_n', 20)),
        int_min_width_ratio=float(getattr(args, 'int_min_width_ratio', 1e-12)),
        include_g3=args.include_g3,
        include_corr_frac=include_corr_frac,
        corr_frac_value=0,
        j_proj=args.j_proj,
        j_targ=args.j_targ,
        precision=args.precision,
    )

    # Parse Q-value from template separation energies (temporary fix)
    S_proj = S_exit = None
    for line in lines:
        idx = line.find("!")
        if idx == -1:
            continue
        comment = line[idx + 1:].strip().lower()
        raw = line[:idx].strip().split()
        if not raw:
            continue
        if "projectile separation energy" in comment and S_proj is None:
            try:
                S_proj = float(raw[0])
            except ValueError:
                pass
        elif "exit particle separation energy" in comment and S_exit is None:
            try:
                S_exit = float(raw[0])
            except ValueError:
                pass
        if S_proj is not None and S_exit is not None:
            break
    Q_mev = (S_proj - S_exit) * 1e-3 if (S_proj is not None and S_exit is not None) else 0.0
    print(f"Q-value: {Q_mev*1e3:.2f} keV  (S_proj={S_proj}, S_exit={S_exit})")

    # Exit energy at E_r is E_r + exit_q - Exf, from the template's own
    # separation energies (keV), as RatesMC and the cross-section integration read them.
    if exit_settings.get("exit_kind") == "gamma":
        exit_q_keV = S_proj
    else:
        exit_q_keV = S_proj - S_exit if None not in (S_proj, S_exit) else None
    opts = replace(opts, exit_q_keV=exit_q_keV)

    resonances = generated.resonances
    unitarity_limit = getattr(args, "unitarity_limit", None)
    if unitarity_limit is not None and not unitarity_limit > 0.0:
        raise ValueError("--unitarity-limit must be positive.")
    n_closed = 0
    final_state_ld = None
    if summed:
        import numpy as np
        model = _final_state_model(metadata, args, exit_settings,
                                   (Z_val, A_val), template_path)
        final_state_ld = getattr(model, "level_density_info", None)
        rng = np.random.default_rng(None if args.seed is None else [int(args.seed), 1])
        needs_D = getattr(model, "needs_spacing", False)
        spacing = (_spacing_lookup(generated, strict=needs_D)
                   if (unitarity_limit or needs_D) else None)
        summed_res = []
        for res in resonances:
            cap = dict(D_eV=spacing(res), unitarity_limit=unitarity_limit) if spacing else {}
            ew = model.exit_width(res.E_r * 1e-6, res.J, res.parity or 1, rng, **cap)
            if ew.Gamma_eV <= 0.0:
                n_closed += 1   # no open final state: contributes nothing
                continue
            exf_keV = ew.Exf_MeV * 1e3
            if exit_q_keV is not None:
                exf_keV = _exf_open_as_written(res.E_r * 1e-3, exf_keV, exit_q_keV, opts)
            summed_res.append(replace(res, Gamma_o=ew.Gamma_eV, L2=ew.L, Exf_keV=exf_keV))
        resonances = summed_res
        if n_closed:
            print(f"Dropped {n_closed} resonances with no open final state.")

    ch3_info, ch3_stats = {}, {}
    if ch3["kind"] is not None:
        from extract_resonance_data import load_reaction_params
        models = _third_channel_models(ch3, args, load_reaction_params(template_path),
                                       (Z_val, A_val), exit_settings)
        ch3_info = models[2]
        resonances, ch3_stats = _add_third_channel(resonances, ch3, models, args, generated, opts)
        if ch3["ch3_q_keV"] is not None:
            opts = replace(opts, ch3_q_keV=ch3["ch3_q_keV"])
        what = ch3["particle"] or "gamma"
        print(f"Third channel ({what}, {ch3['mode']}): G3 > 0 for "
              f"{len(resonances) - ch3_stats['n_ch3_closed'] - ch3_stats['n_ch3_zero']} of "
              f"{len(resonances)} resonances ({ch3_stats['n_ch3_closed']} below its threshold).")

    export_resonances = _convert_reduced_to_partial_widths(
        resonances,
        metadata,
        l1_default=args.l1,
        l2_default=args.l2,
        Q_mev=Q_mev,
        Exf_mev=args.exf_kev * 1e-3,
        convert_exit=False if summed else None,
        unitarity_limit=unitarity_limit,
        spacing_eV=_spacing_lookup(generated) if unitarity_limit else None,
        gamma_i_mean_eV=float(args.Gamma_i_mean_eV),
        gamma_o_mean_eV=float(args.Gamma_o_mean_eV),
        entrance_wigner_eV=_entrance_wigner_eV(args, template_path, opts),
        entrance_l_values=entrance_l_values,
        entrance_penetrability=entrance.get("entrance_penetrability"),
    )
    rows, widths = render_rows(export_resonances, opts)
    n_int = sum(row.Int for row in resonances_to_rows(export_resonances, opts))
    if opts.int_width_cutoff is not None:
        print(f"Hybrid integration rule (Gamma/E > {opts.int_width_cutoff:g}, "
              f"theta^2 >= {opts.int_theta2_min:g}, lowest {opts.int_lowest_n}): "
              f"Int = 1 for {n_int} of {len(rows)} resonances.")
    header_line = resonant_header_line(widths, opts)
    count = len(rows)
    if generated.metadata.get("n_exit_forbidden"):
        print(
            f"Dropped {generated.metadata['n_exit_forbidden']} resonances that cannot "
            "decay to the final state (no allowed exit l / gamma multipolarity)."
        )
    if generated.metadata.get("dropped_Jpi"):
        dropped = ", ".join(
            f"{J:g}{'+' if p > 0 else '-'}" for J, p in generated.metadata["dropped_Jpi"][:12]
        )
        more = " ..." if len(generated.metadata["dropped_Jpi"]) > 12 else ""
        print(
            f"Dropped {len(generated.metadata['dropped_Jpi'])} J^pi sequences the entrance "
            f"channel cannot form ({dropped}{more}); expected levels removed: "
            f"{generated.metadata['expected_levels_dropped']:.1f}"
        )
    if count == 0:
        print(
            "No resonances generated; check binning widths (E-min, E-max, delta-E) and related inputs."
        )

    # "common" holds everything that is identical across every RUN_j of this
    # reaction (same template, same inferred Z/A/masses/HFB files); "run"
    # holds only what actually depends on this invocation's seed. The caller
    # (tesseract.py) merges "common" once and "run" per RUN_j into a single
    # consolidated <reaction>_meta.json, then deletes this per-run file.
    level_density = dict(generated.metadata)
    run_only_keys = ("seed", "n_drawn", "n_spacing_ladders", "cluster_states")
    level_density_run = {k: level_density.pop(k, None) for k in run_only_keys}

    implicit_meta = {
        "reaction": reaction_line,
        "common": {
            "exit_width_model": "summed" if summed else "ground-state",
            "unitarity_limit": unitarity_limit,
            "entrance_width_model": {
                "model": entrance["entrance_width_model"],
                "s_alpha": entrance["entrance_strength"],
                "theta2_max": entrance.get("entrance_theta2_max"),
                "sum_l": entrance["entrance_sum_l"],
                "theta2_distribution": entrance["entrance_theta2_distribution"],
                "empirical": level_density.get("entrance_theta2_empirical"),
                "Gamma_i_mean_eV_theta2_model": float(args.Gamma_i_mean_eV),
            },
            "integration_rule": {
                "int_flag": opts.int_flag,
                "int_width_cutoff": opts.int_width_cutoff,
                "int_theta2_min": opts.int_theta2_min,
                "int_lowest_n": opts.int_lowest_n,
            },
            "third_channel": {
                **{k: v for k, v in ch3.items() if k != "S_width_mev"},
                "rng_stream_salt": _CH3_STREAM_SALT if ch3["kind"] is not None else None,
                "unitarity_limit": (getattr(args, "g3_unitarity_limit", None)
                                    if getattr(args, "g3_unitarity_limit", None) is not None
                                    else unitarity_limit) if ch3["kind"] is not None else None,
                **ch3_info,
            },
            # only when set, so default metadata is unchanged
            **({"gamma_width_scale": gamma_width_scale} if gamma_width_scale != 1.0 else {}),
            **({"exit_channel_model": _exit_channel_model_meta(exit_channel_model)}
               if exit_channel_model["model"] != "theta2" else {}),
            "levels_dir": str(args.levels_dir) if getattr(args, "levels_dir", None) is not None else None,
            "continuum_dU": getattr(args, "continuum_dU", 0.1),
            "final_state_level_density": final_state_ld,
            "compound_nucleus": {
                "Z": Z_val,
                "Z_source": "explicit (--Z)" if args.Z is not None else "auto-inferred from template",
                "A": A_val,
                "A_source": "explicit (--A)" if args.A is not None else "auto-inferred from template",
            },
            "spins": {
                "s1": s1_val,
                "s1_source": "explicit (--s1)" if args.s1 is not None else "auto-inferred from template",
                "s2": s2_val,
                "s2_source": "explicit (--s2)" if args.s2 is not None else "auto-inferred from template",
                "J": J_val,
                "J_source": (
                    "explicit (--J)" if args.J is not None
                    else "auto-inferred from template" if metadata.J is not None
                    else "sampled per-resonance from the level density (--sample-J)" if args.sample_J
                    else "fallback: parity-of-A guess (0.5 odd-A / 0.0 even-A)"
                ),
            },
            "masses_kg": {
                "m1": m1_val,
                "m1_source": (
                    "explicit (--m1)" if args.m1 is not None
                    else f"AME mass table (proj token={metadata.proj_A_token!r}, Z={metadata.proj_Z!r})"
                    if proj_mass_auto is not None
                    else "FALLBACK: proton mass used (AME lookup failed for projectile token)"
                ),
                "m2": m2_val,
                "m2_source": (
                    "explicit (--m2)" if args.m2 is not None
                    else f"AME mass table (targ token={metadata.targ_A_token!r}, Z={metadata.Z!r})"
                    if targ_mass_auto is not None
                    else "FALLBACK: proton mass used (AME lookup failed for target token)"
                ),
            },
            "U_offset_mev": {
                "value": U_offset_mev,
                "source": (
                    "explicit (--U_offset_mev)" if args.U_offset_mev is not None
                    else "auto-inferred from template (_infer_u_offset_mev)"
                ),
            },
            "q_value": {
                "Q_mev": Q_mev,
                "S_proj_kev": S_proj,
                "S_exit_kev": S_exit,
                "source": (
                    "parsed from template separation-energy comments"
                    if (S_proj is not None and S_exit is not None)
                    else "FALLBACK: Q=0.0 assumed (one or both separation energies missing from template)"
                ),
            },
            "pi_sampled": args.pi,
            "spacing_model": getattr(args, "spacing_model", "poisson"),
            "auto_l1": args.auto_l1,
            "upper_limits_cleared": not getattr(args, "keep_upper_limits", False),
            "level_density": level_density,
        },
        "run": {
            "n_closed_final_states": n_closed,
            "third_channel": ch3_stats,
            "seed": args.seed,
            "n_resonances_generated": count,
            "n_int_numerical": n_int,
            "n_drawn": level_density_run["n_drawn"],
            "n_spacing_ladders": level_density_run["n_spacing_ladders"],
            "cluster_states": level_density_run["cluster_states"],
        },
    }
    meta_path = output_path.with_name(output_path.stem + "_meta.json")
    with atomic_open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(implicit_meta, fh, indent=2, sort_keys=True, default=str)
    print(f"Wrote implicit-value metadata to {meta_path}")
    stale = output_path.with_name(output_path.stem + ".ch3.json")
    if ch3["kind"] is None and stale.exists():
        stale.unlink()   # a sidecar from an earlier build with a third channel
    if ch3["kind"] is not None:
        sidecar = output_path.with_name(output_path.stem + ".ch3.json")
        _write_ch3_sidecar(sidecar, reaction_line, ch3, ch3_info)
        print(f"Wrote third-channel sidecar {sidecar}")
    # The .in is written last: tesseract.py skips a run whose .in exists.
    inject_rows(
        template_path,
        output_path,
        rows,
        header_line=header_line,
        n_random_samples=args.n_random_samples,
        clear_upper_limits=not getattr(args, "keep_upper_limits", False),
        header_overrides=ch3.get("header_overrides") or None,
    )
    print(f"Wrote RatesMC.in with {count} resonances to {output_path}")
    if level_density.get("hfb_A_mismatch") or level_density.get("hfb_Z_mismatch"):
        print(
            f"[warning] HFB level-density file header (Z={level_density['hfb_header_Z']}, "
            f"A={level_density['hfb_header_A']}) does not match the requested compound "
            f"nucleus (Z={Z_val}, A={A_val}); see {meta_path}."
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a RatesMC.in with resonant rows from the model output."
    )
    p.add_argument(
        "--template",
        type=Path,
        default=None,
        help="Template RatesMC.in to start from (defaults to ./RatesMC.in next to this script).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path for the filled RatesMC.in (defaults to <reaction>.in next to the template, or inside --output-dir/<reaction>/ if provided).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional base directory; if set, outputs go to <output-dir>/<reaction>/<reaction>.in.",
    )

    # Export options
    strength_group = p.add_mutually_exclusive_group()
    strength_group.add_argument(
        "--use-strength",
        dest="use_strength",
        action="store_true",
        default=False,
        help="Emit omega-gamma instead of explicit widths.",
    )
    strength_group.add_argument(
        "--use-widths",
        dest="use_strength",
        action="store_false",
        help="Emit explicit partial widths instead of omega-gamma (default).",
    )
    p.add_argument(
        "--default-frac-unc",
        type=float,
        default=0.001,
        help="Fractional uncertainty to apply to Ecm and widths (default 0.001 = 0.1%%).",
    )
    p.add_argument(
        "--l1",
        type=int,
        default=0,
        help="Entrance channel orbital angular momentum L1.",
    )
    p.add_argument(
        "--l2",
        type=int,
        default=1,
        help=(
            "Exit channel orbital angular momentum / multipolarity L2, used only "
            "with --no-auto-l2 or when the final-state J^pi is unknown."
        ),
    )
    p.add_argument(
        "--l3",
        type=int,
        default=0,
        help="Spectator channel orbital angular momentum L3.",
    )
    p.add_argument(
        "--exf-kev",
        type=float,
        default=0.0,
        help="Excitation energy of populated level (keV).",
    )
    p.add_argument(
        "--int-flag",
        type=int,
        choices=(0, 1),
        default=1,
        help="RatesMC integration flag (0 analytical, 1 numerical).",
    )
    p.add_argument(
        '--unitarity-limit', type=float, default=None,
        help='Cap the mean particle width of each channel so its transmission '
             '2*pi*<Gamma>/D (D: spacing of the resonance J^pi sequence) is at most this '
             'value; the input mean reduced width is kept where it is below the cap. '
             'Default: no cap.',
    )
    p.add_argument(
        '--int-width-cutoff', type=float, default=None,
        help='Optional width/energy threshold for numerical integration; '
             'overrides --int-flag for positive-energy resonances. Not an accuracy bound. '
             'With it set, a resonance is also integrated numerically when '
             '--int-theta2-min or --int-lowest-n selects it.',
    )
    p.add_argument(
        '--int-theta2-min', type=float, default=0.1,
        help='With --int-width-cutoff: also integrate numerically every resonance whose '
             'entrance dimensionless reduced width theta^2 = gamma^2 / (hbar^2/(mu R^2)) '
             'is at least this (default 0.1; inf disables).',
    )
    p.add_argument(
        '--int-lowest-n', type=int, default=20,
        help='With --int-width-cutoff: also integrate numerically the N lowest-energy '
             'positive-energy resonances (default 20; 0 disables).',
    )
    p.add_argument(
        '--int-min-width-ratio', type=float, default=1e-12,
        help='With --int-width-cutoff: the theta^2 and lowest-n criteria only apply '
             'to resonances with Gamma_tot/E_r at least this (default 1e-12); RatesMC '
             'cannot integrate narrower peaks in reasonable time.',
    )
    p.add_argument(
        '--entrance-wigner-eV', type=float, default=None,
        help='Entrance Wigner limit hbar^2/(mu R^2) in eV for --int-theta2-min '
             '(default: --cluster-wigner-eV, else computed from the template masses and R0).',
    )
    p.add_argument(
        "--include-g3",
        action="store_true",
        help="If set, keep G3/DG3 columns (default zeros).",
    )
    p.add_argument(
        "--j-proj",
        type=float,
        default=None,
        help="Override projectile spin for omega-gamma (defaults to Resonance.s1).",
    )
    p.add_argument(
        "--j-targ",
        type=float,
        default=None,
        help="Override target spin for omega-gamma (defaults to Resonance.s2).",
    )
    p.add_argument(
        "--precision",
        type=int,
        default=3,
        help="Decimal digits for non-Ecm columns (mantissa).",
    )
    p.add_argument(
        "--keep-upper-limits",
        action="store_true",
        default=False,
        help=(
            "Keep the template's upper-limit resonances in the output "
            "(default: remove them, since TESSERACT assumes all resonances are known)."
        ),
    )
    p.add_argument(
        "--n-random-samples",
        type=int,
        default=1,
        help="Number of random samples (>5000 recommended for better statistics).",
    )

    # HFB sampler / generator options
    p.add_argument(
        "--Z",
        type=int,
        default=None,
        help="Proton number for the density grid lookup (default: compound target+projectile).",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override the local cache path for HFB density tables.",
    )
    p.add_argument(
        "--hfb-corrections",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Renormalise the HFB level densities with the RIPL-3 .cor "
            "(ctable, ptable) entry of the compound nucleus (default). The raw "
            "tables overestimate natural-parity level counts in A=28-36 by ~6x "
            "relative to the observed sequences of Pogrebnyak et al., PRC 88, "
            "015808 (2013)."
        ),
    )
    p.add_argument(
        "--hfb-correction",
        nargs=2,
        type=float,
        metavar=("CTABLE", "PTABLE"),
        default=None,
        help=(
            "Explicit (ctable, ptable) level-density correction for the compound "
            "nucleus, used instead of its RIPL-3 .cor entry, e.g. interpolated "
            "from neighbours for an isotope the .cor file does not list."
        ),
    )
    p.add_argument(
        "--level-density-jpi",
        choices=("hfb", "equilibrated"),
        default="hfb",
        help=(
            "J^pi split of the HFB densities (compound ladder, spacings for "
            "--unitarity-limit, and the summed-exit continuum): 'hfb' (default) "
            "the table's own; 'equilibrated' 1/2 rho_tot(U) P(J; sigma^2(U)) of "
            "the (corrected) table total, with the RIPL-3 BSFG spin cutoff."
        ),
    )
    p.add_argument(
        "--spin-cutoff-sigma2",
        type=float,
        default=None,
        help="Constant spin-cutoff sigma^2 for --level-density-jpi equilibrated "
             "(default: RIPL-3 BSFG systematic).",
    )
    p.add_argument(
        "--level-density-source",
        choices=("hfb", "talys_ld1", "talys_ld2"),
        default="hfb",
        help=(
            "Level densities of the compound ladder (and its spacings for "
            "--unitarity-limit) and of the summed-exit final nucleus: 'hfb' "
            "(default) the RIPL-3 HFB tables; 'talys_ld1' / 'talys_ld2' the "
            "TALYS ldmodel 1 (constant temperature + Fermi gas) / 2 "
            "(back-shifted Fermi gas) tables with TALYS's own J^pi split. The "
            "TALYS sources ignore --hfb-corrections and reject --hfb-correction "
            "and --level-density-jpi equilibrated."
        ),
    )
    p.add_argument(
        "--talys-ld-dir",
        type=Path,
        default=None,
        help="Directory of the TALYS tables, holding talys-ld<N>/nldZZZAAA.tab "
             "(default: the checked-in data/densities).",
    )
    p.add_argument(
        "--A",
        type=int,
        default=None,
        help="Mass number slice for density grid (default: compound target+projectile).",
    )
    p.add_argument(
        "--J",
        type=float,
        default=None,
        help="Resonance spin used in generated spectrum (default: first J in template).",
    )
    p.add_argument(
        "--pi",
        type=int,
        choices=(-1, 0, 1),
        default=0,
        help="Resonance parity to sample: +1 or -1 for one parity, 0 for both (default).",
    )
    p.add_argument(
        "--target-parity",
        type=int,
        choices=(-1, 1),
        default=None,
        help="Target ground-state parity (default: NUBASE2020).",
    )
    p.add_argument(
        "--projectile-parity",
        type=int,
        choices=(-1, 1),
        default=None,
        help="Projectile ground-state parity (default: NUBASE2020).",
    )
    p.add_argument(
        "--keep-forbidden",
        dest="drop_forbidden",
        action="store_false",
        default=True,
        help=(
            "Keep J^pi sequences the entrance channel cannot form "
            "(default: drop them)."
        ),
    )
    p.add_argument(
        "--s1",
        type=float,
        default=None,
        help="Projectile spin (default: template Jproj).",
    )
    p.add_argument(
        "--s2",
        type=float,
        default=None,
        help="Target spin (default: template Jtarget).",
    )
    p.add_argument("--m1", type=float, default=None, help="Projectile mass (kg).")
    p.add_argument("--m2", type=float, default=None, help="Target mass (kg).")
    p.add_argument(
        "--Gamma-i-mean-eV",
        type=float,
        default=1.0,
        help="Mean entrance REDUCED width gamma^2 for PT sampling (eV); converted to Gamma = 2 gamma^2 P.",
    )
    p.add_argument(
        "--Gamma-o-mean-eV",
        type=float,
        default=1.0,
        help="Mean exit REDUCED width gamma^2 for PT sampling (eV); converted to Gamma = 2 gamma^2 P for particle exits.",
    )
    p.add_argument(
        "--final-spin",
        type=float,
        default=None,
        help="Spin of the final state (default: NUBASE ground state of the residual).",
    )
    p.add_argument(
        "--final-parity",
        type=int,
        choices=(-1, 1),
        default=None,
        help="Parity of the final state (default: NUBASE ground state of the residual).",
    )
    p.add_argument(
        "--no-auto-l2",
        dest="auto_l2",
        action="store_false",
        default=True,
        help="Use the fixed --l2 for every resonance instead of the lowest allowed exit l.",
    )
    p.add_argument(
        "--delta-E-mev",
        type=float,
        default=0.05,
        help="Bin width for level placements (MeV).",
    )
    p.add_argument(
        "--spacing-model",
        choices=("poisson", "wigner"),
        default="poisson",
        help=(
            "Resonance-energy spacing model: independent Poisson placement "
            "(default) or Wigner-surmise repulsion within each J-parity ladder."
        ),
    )
    p.add_argument(
        "--E-min-mev", type=float, default=0.1, help="Lower energy bound (MeV)."
    )
    p.add_argument(
        "--E-max-mev", type=float, default=2.0, help="Upper energy bound (MeV)."
    )
    p.add_argument(
        "--n-density-points",
        type=int,
        default=2001,
        help="Grid points for density interpolation.",
    )
    p.add_argument(
        "--n-sigma-points",
        type=int,
        default=4000,
        help="Resolution for sigma(E) (used only for plotting/save).",
    )
    p.add_argument(
        "--U-offset-mev",
        type=float,
        default=None,
        help=(
            "Excitation offset added to E_lab in density lookup. "
            "Defaults to projectile separation energy inferred from AME2020."
        ),
    )
    p.add_argument("--seed", type=int, default=None, help="RNG seed.")
    p.add_argument(
        "--sample-J",
        dest="sample_J",
        action="store_true",
        default=True,
        help="Sample J from HFB rho_J (uses total density for placements).",
    )
    p.add_argument(
        "--no-sample-J",
        dest="sample_J",
        action="store_false",
        help="Disable sampling J from HFB rho_J and use fixed J instead.",
    )
    p.add_argument(
        "--auto-l1",
        dest="auto_l1",
        action="store_true",
        default=True,
        help="Set L1 to the smallest l allowed by J, s1, s2 and the parities.",
    )
    p.add_argument(
        "--no-auto-l1",
        dest="auto_l1",
        action="store_false",
        help="Disable auto L1 and use the fixed --l1 value instead.",
    )

    p.add_argument(
        "--Gamma-i-dof",
        type=float,
        default=1.0,
        help="Degrees of freedom of the chi^2 fluctuation of the entrance width (default 1, Porter-Thomas).",
    )

    p.add_argument(
        "--Gamma-o-dof",
        type=float,
        default=None,
        help=(
            "Degrees of freedom of the chi^2 fluctuation of the exit width "
            "(default: 1, preserving Porter-Thomas fluctuations). "
            "Use inf for no fluctuation."
        ),
    )

    p.add_argument(
        "--entrance-width-model", choices=("theta2", "strength_function"), default="theta2",
        help="Mean entrance reduced width: theta2 (default) uses --Gamma-i-mean-eV for every "
             "level; strength_function uses <gamma^2> = s_alpha * D_Jpi(E_r), D_Jpi the "
             "spacing of the level's own J^pi sequence (needs --s-alpha).",
    )
    p.add_argument(
        "--s-alpha", type=float, default=None,
        help="Entrance strength function s = <gamma^2>/D (dimensionless, R = 1.25 "
             "(A1^1/3 + A2^1/3) fm) for --entrance-width-model strength_function.",
    )
    p.add_argument(
        "--entrance-theta2-max", type=float, default=None,
        help="Optional ceiling on the per-level mean theta^2 of the strength-function "
             "model (default: none).",
    )
    p.add_argument(
        "--entrance-theta2-distribution", choices=("porter_thomas", "empirical"),
        default="porter_thomas",
        help="Distribution of the entrance reduced width about its mean: porter_thomas "
             "(default) or empirical, Porter-Thomas times two mean-preserving log-normals "
             "(per level, sigma --empirical-sigma-w; per J^pi energy block, sigma "
             "--empirical-tau) fitted to measured alpha widths. Pair with "
             "--entrance-theta2-max >= 0.5 (or none) and no cluster component.",
    )
    p.add_argument(
        "--empirical-sigma-w", type=float, default=None,
        help="Log width of the per-level empirical factor (default 0.8).",
    )
    p.add_argument(
        "--empirical-tau", type=float, default=None,
        help="Log width of the empirical envelope factor (default 0.6 sd-shell; 0.85 light).",
    )
    p.add_argument(
        "--empirical-block-mev", type=float, default=None,
        help="Energy block (MeV, from E_min) sharing one envelope factor per J^pi (default 2.5).",
    )
    p.add_argument(
        "--entrance-sum-l", dest="entrance_sum_l", action="store_true", default=None,
        help="Scale the statistical entrance mean of a J^pi formed by several l by "
             "sum_l P_l(E_r)/P_L1(E_r) and cap each l separately (default: on with "
             "strength_function, off with theta2).",
    )
    p.add_argument(
        "--no-entrance-sum-l", dest="entrance_sum_l", action="store_false",
        help="Disable the summed-l entrance factor.",
    )

    p.add_argument(
        "--cluster-density", type=float, default=0.0,
        help="Strong-alpha cluster states per MeV: existing levels whose entrance reduced "
             "width is raised to theta^2 * Wigner limit (default 0: off).",
    )
    p.add_argument(
        "--cluster-window-mev", type=float, default=4.0,
        help="Cluster states lie within this many MeV above the entrance threshold (default 4).",
    )
    p.add_argument(
        "--cluster-theta2-median", type=float, default=0.45,
        help="Median of the log-normal cluster theta^2 (default 0.45).",
    )
    p.add_argument(
        "--cluster-sigma-ln", type=float, default=0.9,
        help="Log width of the cluster theta^2 distribution (default 0.9).",
    )
    p.add_argument(
        "--cluster-theta2-max", type=float, default=2.0,
        help="Upper truncation of the cluster theta^2 (default 2).",
    )
    p.add_argument(
        "--cluster-l-weights", type=float, nargs="+", default=None,
        help="Relative weights of entrance l = 0, 1, 2, ... for cluster states "
             "(default: equal over the allowed l).",
    )
    p.add_argument(
        "--cluster-wigner-eV", type=float, default=None,
        help="Entrance Wigner limit hbar^2/(mu R^2) in eV, converting the cluster theta^2 "
             "to reduced widths (required with --cluster-density).",
    )

    p.add_argument(
        "--exit-width-model",
        choices=("summed", "ground-state"),
        default="ground-state",
        help=(
            "summed (opt-in): exit width = sum of Porter-Thomas draws over all "
            "open final states (discrete levels, then the HFB continuum); "
            "ground-state (default): one width to the ground state (or --final-spin/parity)."
        ),
    )

    p.add_argument(
        "--levels-dir",
        type=Path,
        default=None,
        help="TALYS/RIPL discrete-level directory (structure/levels/final); "
             "default $TALYS_LEVELS or next to talys on PATH.",
    )

    p.add_argument(
        "--third-channel",
        choices=_THIRD_CHANNEL_CHOICES,
        default="none",
        help=(
            "Third decay channel (RatesMC G3): none (default; output unchanged), auto (the "
            "competing particle open at --E-max-mev with the largest s-wave penetrability "
            "there, else gamma for a particle exit), "
            "gamma, or a particle p, n, a (the projectile "
            "itself: inelastic scattering to excited target states). Needs "
            "--exit-width-model summed. A particle third channel of a particle exit needs "
            "the patched RatesMC (patches/ratesmc_ch3.patch)."
        ),
    )
    p.add_argument(
        "--g3-theta2-mean", type=float, default=None,
        help="Mean dimensionless reduced width theta^2 of a particle third channel "
             "(times its Wigner limit hbar^2/(mu R^2)); default: the exit channel's "
             "(--Gamma-o-mean-eV over the exit Wigner limit), required for a gamma exit.",
    )
    p.add_argument(
        "--g3-unitarity-limit", type=float, default=None,
        help="Unitarity cap of the third-channel particle final states (default: --unitarity-limit).",
    )
    p.add_argument(
        "--exit-channel-model", type=lambda v: str(v).strip().lower(),
        choices=("theta2", "hf", "hfsf"), default="theta2",
        help="Particle widths of the summed exit and of a particle third channel: 'theta2' "
             "(default) one channel per final state (lowest l), constant theta^2, cap per "
             "state; 'hf' every (l, s) channel with l <= l_min + 4, constant theta^2, cap per "
             "channel; 'hfsf' the same channel sum with a constant nucleon strength function, "
             "<gamma_c^2> = S gamma_W^2 D_Jpi (see docs/configuration.md). Gamma widths are "
             "unchanged.",
    )
    p.add_argument(
        "--exit-S-p", dest="exit_S_p", type=float, default=None,
        help="Proton strength function S_p (MeV^-1) of --exit-channel-model hfsf (default: the "
             "per-level-density-source table, Pogrebnyak 2013 proton sequences).",
    )
    p.add_argument(
        "--exit-S-n", dest="exit_S_n", type=float, default=None,
        help="Neutron strength function S_n (MeV^-1) of --exit-channel-model hfsf (default: the "
             "per-level-density-source table, RIPL-3 S0).",
    )
    p.add_argument(
        "--gamma-width-scale", type=float, default=1.0,
        help="Factor on every summed-model gamma width: the gamma exit (G2) of a gamma exit "
             "channel, a gamma third channel and the gamma lumped into a particle G3. "
             "Particle widths are unchanged. Default 1.0; truth v2 uses 1/2.41 = 0.414938 "
             "(RIPL-3 <Gamma_gamma>, see docs/configuration.md).",
    )
    p.add_argument(
        "--g3-lump-gamma", action=argparse.BooleanOptionalAction, default=True,
        help="With a particle third channel of a particle exit, add the gamma width to G3 "
             "(default), since RatesMC has three channels.",
    )
    p.add_argument(
        "--continuum-dU",
        type=float,
        default=0.1,
        help="Bin width (MeV) of the HFB continuum of final states (default 0.1).",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    build_ratesmc_input(args)


if __name__ == "__main__":
    exit_on_sigterm()
    run_exiting_on_host_failure(main)   # EIO, ESTALE, ...: exit 75, retry the job
