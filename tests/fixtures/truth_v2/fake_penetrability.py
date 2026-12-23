"""
Cheap stand-in for the Coulomb penetrabilities of build_ratesmc_input.py.

The golden .in files of tests/fixtures/truth_v2 were written with these
functions in place of the exact Coulomb-wave penetrabilities (which take
minutes per reaction through mpmath), both by commit b838ed8 and by the code
under test. The byte-identity test checks the ladder, width and export
pipeline; the penetrability itself is tested elsewhere.
"""

import numpy as np


def _log_p(l, Z1, Z2, A1, A2, E_mev, r0=1.25):
    E = np.asarray(E_mev, dtype=float)
    mu = A1 * A2 / (A1 + A2)
    R = r0 * (A1 ** (1 / 3) + A2 ** (1 / 3))
    e = np.where(E > 0.0, E, 1.0)
    rho = 0.2187 * np.sqrt(mu * e) * R
    eta = 0.1575 * Z1 * Z2 * np.sqrt(mu / e)
    logp = np.log(rho) - 0.6 * np.pi * eta - l * np.log1p(l * (l + 1) / rho ** 2)
    return np.where(E > 0.0, logp, -np.inf)


def make_penetrability_interp(l, Z1, Z2, A1, A2, r0=1.25, Emin_mev=1e-6, Emax_mev=5.0, npts=600):
    def P(E_mev):
        with np.errstate(under="ignore"):
            return np.exp(_log_p(l, Z1, Z2, A1, A2, E_mev, r0))
    return P


def penetrability_P_l_mev(l, Z1, Z2, A1, A2, E_mev, r0=1.25):
    with np.errstate(under="ignore"):
        return float(np.exp(_log_p(l, Z1, Z2, A1, A2, E_mev, r0)))


def install(builder):
    """Replace the builder module's penetrabilities; returns the originals."""
    old = (builder.make_penetrability_interp, builder.penetrability_P_l_mev)
    builder.make_penetrability_interp = make_penetrability_interp
    builder.penetrability_P_l_mev = penetrability_P_l_mev
    return old
