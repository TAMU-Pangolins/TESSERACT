from __future__ import annotations

import numpy as np

# Physical constants and simple unit conversions plus kinematic helpers.

HBAR = 1.054571817e-34  # J*s
EV_TO_J = 1.602176634e-19  # J / eV
M_TO_BARNS = 1e28  # barns / m^2
BARNS_TO_M2 = 1e-28  # m^2 / barn
MASS_PROTON = 1.672621898e-27  # kg
PI = 3.141592653589793
BOLTZMANN = 1.380649e-23  # J / K
AVOGADRO = 6.02214076e23  # 1 / mol
HBARC_MEV_FM = 197.3269804  # MeV fm
AMU_MEV = 931.49410242  # MeV / u


def wigner_limit_eV(m1_u: float, m2_u: float, r0_fm: float) -> float:
    """
    Wigner limit gamma_W^2 = hbar^2 / (mu R^2) in eV, R = r0 (m1^1/3 + m2^1/3).

    This is the convention of Pogrebnyak et al., PRC 88, 015808 (2013), eq. 1,
    and of RatesMC (Gamma = 2 P theta^2 hbar^2 / (mu R^2)), in which the mean
    reduced widths mean_i = 0.018 and mean_o = 0.0045 are quoted; the
    3 hbar^2 / (2 mu R^2) form is 1.5x larger. Masses in u.
    """
    mu = m1_u * m2_u / (m1_u + m2_u) * AMU_MEV
    R = r0_fm * (m1_u ** (1 / 3) + m2_u ** (1 / 3))
    return HBARC_MEV_FM ** 2 / (mu * R ** 2) * 1e6


def ev_to_j(x):
    """
    Convert energies from eV to J.

    Parameters
    ----------
    x : float or array-like
        Energy values in eV.

    Returns
    -------
    numpy.ndarray
        Energies converted to joules.
    """
    return np.asarray(x, dtype=float) * EV_TO_J


def reduced_mass(m1, m2):
    r"""
    Return the reduced mass \(\mu = m_1 m_2 / (m_1 + m_2)\) in kg.

    Parameters
    ----------
    m1, m2 : float
        Projectile and target masses in kg.
    """
    return (m1 * m2) / (m1 + m2)


def wavenumber_from_E_eV(E_eV, mu):
    r"""
    Return the wave number \(k = \sqrt{2 \mu E} / \hbar\) for energies in eV.

    Parameters
    ----------
    E_eV : float or array-like
        Energy values in eV.
    mu : float
        Reduced mass in kg.
    """
    E_J = ev_to_j(E_eV)
    return (2.0 * mu * E_J) ** 0.5 / HBAR


def spin_stat_factor(J, s1, s2):
    r"""
    Return the statistical factor \((2J + 1) / [(2s_1 + 1)(2s_2 + 1)]\).

    Parameters
    ----------
    J : float
        Resonance spin.
    s1, s2 : float
        Projectile and target spins.
    """
    return (2 * J + 1) / ((2 * s1 + 1) * (2 * s2 + 1))


def energy_grid(center_eV, half_width_eV=25.0, n=200):
    """
    Build a uniformly spaced energy grid centered on `center_eV`.

    Parameters
    ----------
    center_eV : float
        Grid center in eV.
    half_width_eV : float, default=25.0
        Half-width in eV on either side of the center.
    n : int, default=200
        Number of samples.
    """
    return np.linspace(center_eV - half_width_eV, center_eV + half_width_eV, n)
