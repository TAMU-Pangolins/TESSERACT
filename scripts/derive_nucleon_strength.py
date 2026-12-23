#!/usr/bin/env python3
"""
Nucleon strength functions S_p, S_n (MeV^-1) of the `hfsf` exit-channel model,
per level-density source, by the frozen rule of the exit-channel preregistration
(prereg_exit_v1, section 3). Data only: nothing here is fitted to a model output.

S_x = <theta_x^2> rho_Jpi(CN) is the reduced-width strength function: with it a
channel's mean reduced width is <gamma_c^2> = S_x gamma_W^2 D_Jpi(CN, E).

* S_p(src): geometric mean of <theta_p^2> rho_Jpi(src; CN, E_x) over the 12
  proton sequences of 36Ar, 40Ca, 43Sc and 45Sc in Table II of Pogrebnyak et
  al., PRC 88, 015808 (2013) (TUNL high-resolution (p,p) R-matrix fits,
  R0 = 1.25 fm, gamma_W^2 = hbar^2 / (mu R^2)); E_x is the middle of the
  sequence's E_x range. These are the Table-II sequences whose compound nucleus
  has a talys_ld1 table; the same 12 are used for every source.
* S_n(src): geometric mean of theta^2_eq rho_bar_Jpi(src; CN, S_n) over the
  RIPL-3 s-wave strength functions S0 of the 8 targets 25Mg, 27Al, 28Si, 31P,
  32S, 35Cl, 39K and 40Ca (RIPL-3 resonance parameters, Mughabghab; the
  TALYS-2 copy structure/resonances/*.res), rho_bar the mean over the s-wave J values
  (parity of the target), and
      theta^2_eq = S0 D0 / (2 k(1 eV) R <g> gamma_W^2),
  k(1 eV) = sqrt(2 mu c^2 * 1 eV) / (hbar c) with mu in u, R = 1.25 (1 + A_t^(1/3)) fm, <g> the (2J+1)-weighted mean of
  g_J = (2J+1) / (2 (2I+1)) over the s-wave J, gamma_W^2 = hbar^2 / (mu R'^2)
  with R' = 1.25 (m_n^(1/3) + m_t^(1/3)) fm (nucres.physics.wigner_limit_eV).

The scatter is the geometric standard deviation (a factor) of the per-sequence
(per-target) products. A source without a table for some compound nucleus uses
the available subset and reports n.

Usage:
  python scripts/derive_nucleon_strength.py --talys-ld-dir DIR [--data-root HFB_DIR]
DIR holds talys-ld1/ and talys-ld2/ (nldZZZAAA.tab); the default, the
repository's data/densities, has every compound nucleus used. A source with
missing tables stops the script unless --allow-subset is given.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from nucres.final_states import level_density_Jpi  # noqa: E402
from nucres.hfb_adapter import load_level_density_record  # noqa: E402
from nucres.physics import AMU_MEV, HBARC_MEV_FM, wigner_limit_eV  # noqa: E402
from nucres.read_qvals import load_ame  # noqa: E402

AMU_KEV = AMU_MEV * 1e3

# Pogrebnyak et al. 2013, Table II: (CN Z, CN A, label, J, parity, l, Ex_lo, Ex_hi MeV,
# N observed, <theta^2>, error)
PROTON_SEQUENCES = [
    (18, 36, "36Ar", 1.0, -1, 1, 9.982, 12.296, 20, 0.0067, 0.0021),
    (18, 36, "36Ar", 1.0, -1, 1, 9.982, 12.274, 37, 0.0055, 0.0013),
    (18, 36, "36Ar", 2.0, +1, 2, 10.700, 11.861, 15, 0.0031, 0.0011),
    (20, 40, "40Ca", 0.0, +1, 2, 10.541, 11.962, 15, 0.0053, 0.0019),
    (20, 40, "40Ca", 1.0, +1, 2, 10.722, 12.237, 21, 0.00202, 0.00062),
    (20, 40, "40Ca", 2.0, +1, 0, 10.657, 12.226, 37, 0.00050, 0.00012),
    (21, 43, "43Sc", 0.5, +1, 0, 6.408, 7.831, 37, 0.00083, 0.00019),
    (21, 45, "45Sc", 0.5, +1, 0, 8.528, 10.515, 198, 0.000238, 0.000024),
    (21, 45, "45Sc", 1.5, +1, 2, 9.334, 10.516, 238, 0.000192, 0.000018),
    (21, 45, "45Sc", 1.5, -1, 1, 8.894, 10.497, 182, 0.000096, 0.000010),
    (21, 45, "45Sc", 2.5, +1, 2, 9.336, 10.518, 144, 0.000156, 0.000018),
    (21, 45, "45Sc", 2.5, -1, 3, 9.334, 10.332, 72, 0.000489, 0.000081),
]

# RIPL-3 s-wave resonance parameters of the compound nucleus (target + n):
# (target label, target Z, target A, target spin I, target parity, S0 (1e-4), D0 (eV))
NEUTRON_TARGETS = [
    ("25Mg", 12, 25, 2.5, +1, 3.50, 5.00e4),
    ("27Al", 13, 27, 2.5, +1, 2.30, 5.50e4),
    ("28Si", 14, 28, 0.0, +1, 0.50, 3.32e5),
    ("31P", 15, 31, 0.5, +1, 0.42, 5.00e4),
    ("32S", 16, 32, 0.0, +1, 0.75, 1.90e5),
    ("35Cl", 17, 35, 1.5, +1, 0.33, 2.30e4),
    ("39K", 19, 39, 1.5, +1, 0.75, 1.30e4),
    ("40Ca", 20, 40, 0.0, +1, 2.70, 4.50e4),
]

SOURCES = ("talys_ld1", "talys_ld2", "hfb")


def _record(Z, A, source, talys_ld_dir, data_root):
    try:
        return load_level_density_record(Z, A, source=source, data_root=data_root,
                                         talys_ld_dir=talys_ld_dir,
                                         use_hfb_corrections=(source == "hfb"))[0]
    except (FileNotFoundError, KeyError):
        return None


def _gm(x):
    lx = np.log(np.asarray(x, float))
    return float(math.exp(lx.mean())), float(math.exp(lx.std())), int(lx.size)


def theta2_eq(Z, A_t, I, S0_1e4, D0_eV, ame):
    """Equivalent mean theta^2 of an s-wave neutron strength function S0."""
    Mn = 1.0 + ame[(0, 1)] / AMU_KEV
    Mt = A_t + ame[(Z, A_t)] / AMU_KEV
    mu = Mn * Mt / (Mn + Mt)
    R = 1.25 * (1.0 + A_t ** (1.0 / 3.0))
    k1 = math.sqrt(2.0 * mu * AMU_MEV * 1e-6) / HBARC_MEV_FM   # fm^-1 at E = 1 eV, mu in u
    Js = [abs(I - 0.5)] if I == 0 else [I - 0.5, I + 0.5]
    w = [2 * J + 1 for J in Js]
    g = [(2 * J + 1) / (2 * (2 * I + 1)) for J in Js]
    gbar = sum(gi * wi for gi, wi in zip(g, w)) / sum(w)
    return S0_1e4 * 1e-4 * D0_eV / (2.0 * k1 * R * gbar * wigner_limit_eV(Mn, Mt, 1.25)), Js


def derive(talys_ld_dir, data_root=None, verbose=True, allow_subset=False):
    ame = load_ame()
    out = {}
    for src in SOURCES:
        sp = []
        for Z, A, lab, J, pi, l, lo, hi, N, th, _ in PROTON_SEQUENCES:
            r = _record(Z, A, src, talys_ld_dir, data_root)
            if r is None:
                continue
            rho = level_density_Jpi(r, A, 0.5 * (lo + hi), J, pi)
            if rho > 0.0:
                sp.append(th * rho)
                if verbose:
                    print(f"  {src:9s} p {lab:5s} {J:g}{'+' if pi > 0 else '-'} "
                          f"Ex {0.5 * (lo + hi):6.3f}  th2 {th:.3g}  rho {rho:8.2f}  S {th * rho:.4g}")
        sn = []
        for lab, Z, A_t, I, pt, S0, D0 in NEUTRON_TARGETS:
            r = _record(Z, A_t + 1, src, talys_ld_dir, data_root)
            if r is None:
                continue
            th, Js = theta2_eq(Z, A_t, I, S0, D0, ame)
            Sn = (ame[(0, 1)] + ame[(Z, A_t)] - ame[(Z, A_t + 1)]) * 1e-3
            rho = float(np.mean([level_density_Jpi(r, A_t + 1, Sn, J, pt) for J in Js]))
            if rho > 0.0:
                sn.append(th * rho)
                if verbose:
                    print(f"  {src:9s} n {lab:5s} S_n {Sn:6.3f}  th2_eq {th:.4g}  rho {rho:8.2f}  "
                          f"S {th * rho:.4g}")
        out[src] = {"S_p": _gm(sp) if sp else None, "S_n": _gm(sn) if sn else None}
        if len(sp) < len(PROTON_SEQUENCES) or len(sn) < len(NEUTRON_TARGETS):
            msg = (f"{src}: {len(sp)} of {len(PROTON_SEQUENCES)} proton sequences and {len(sn)} of "
                   f"{len(NEUTRON_TARGETS)} neutron targets have a table (TALYS dir {talys_ld_dir})")
            if not allow_subset:
                raise SystemExit(f"ERROR: {msg}; give --talys-ld-dir with the full set, or "
                                 "--allow-subset to use the available subset.")
            print(f"  [note] {msg}; the available subset is used.")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--talys-ld-dir", type=Path, default=REPO / "data" / "densities",
                   help="Directory with talys-ld1/ and talys-ld2/ (default: data/densities).")
    p.add_argument("--data-root", type=Path, default=None,
                   help="HFB dataset (default: as resolved by nucres, data/densities/level-densities-hfb).")
    p.add_argument("--allow-subset", action="store_true",
                   help="Use the available subset when a source lacks some compound-nucleus tables "
                        "(default: stop).")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)
    res = derive(a.talys_ld_dir, a.data_root, verbose=not a.quiet, allow_subset=a.allow_subset)
    print(f"TALYS tables: {a.talys_ld_dir}; HFB: {a.data_root or 'resolved by nucres'}")
    print("source     | S_p (MeV^-1) n  scatter | S_n (MeV^-1) n  scatter")
    for src, v in res.items():
        cells = []
        for k in ("S_p", "S_n"):
            cells.append("-" if v[k] is None else f"{v[k][0]:.4g} {v[k][2]:2d}  x{v[k][1]:.2f}")
        print(f"{src:10s} | {cells[0]:22s} | {cells[1]}")


if __name__ == "__main__":
    main()
