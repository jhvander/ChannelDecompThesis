"""
Vanilla option pricing formulas.

Contains Black (lognormal) and Bachelier (normal) model prices and Greeks.
All formulas reference Hagan et al., "Managing Smile Risk."

Functions
---------
black_call, black_put     — Eq. 2.4a–2.4c
black_vega                — dC/dσ under Black
normal_call, normal_put   — Eq. B.54a  (Bachelier)
normal_vega               — dC/dσ_N under Bachelier
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Black (log-normal) formulas  — Eq. 2.4a-2.4c
# ---------------------------------------------------------------------------

def black_call(
    f: float,
    K: float,
    sigma: float,
    T: float,
    df: float = 1.0,
) -> float:
    """
    Black's formula for a European call.

    Parameters
    ----------
    f     : forward price
    K     : strike
    sigma : Black (log-normal) volatility
    T     : time to expiry  (years)
    df    : discount factor  P(0, T_settle)

    Returns
    -------
    Call price.
    """
    if T <= 0 or sigma <= 0:
        return max(df * (f - K), 0.0)

    sqrt_T = np.sqrt(T)
    sv = sigma * sqrt_T
    d1 = (np.log(f / K) + 0.5 * sigma ** 2 * T) / sv
    d2 = d1 - sv
    return df * (f * norm.cdf(d1) - K * norm.cdf(d2))


def black_put(
    f: float,
    K: float,
    sigma: float,
    T: float,
    df: float = 1.0,
) -> float:
    """Black's formula for a European put (via put-call parity)."""
    return black_call(f, K, sigma, T, df) + df * (K - f)


def black_vega(
    f: float,
    K: float,
    sigma: float,
    T: float,
    df: float = 1.0,
) -> float:
    """Black vega: ∂C/∂σ."""
    if T <= 0 or sigma <= 0:
        return 0.0
    sqrt_T = np.sqrt(T)
    sv = sigma * sqrt_T
    d1 = (np.log(f / K) + 0.5 * sigma ** 2 * T) / sv
    return df * f * sqrt_T * norm.pdf(d1)


# ---------------------------------------------------------------------------
# Normal / Bachelier formulas — Eq. B.54a
# ---------------------------------------------------------------------------

def normal_call(
    f: float,
    K: float,
    sigma_n: float,
    T: float,
    df: float = 1.0,
) -> float:
    """
    Bachelier (normal) model call price.

    Parameters
    ----------
    f       : forward price
    K       : strike
    sigma_n : normal (absolute) volatility
    T       : time to expiry
    df      : discount factor
    """
    if T <= 0 or sigma_n <= 0:
        return max(df * (f - K), 0.0)

    sv = sigma_n * np.sqrt(T)
    d = (f - K) / sv
    return df * ((f - K) * norm.cdf(d) + sv * norm.pdf(d))


def normal_put(
    f: float,
    K: float,
    sigma_n: float,
    T: float,
    df: float = 1.0,
) -> float:
    """Bachelier (normal) model put price (put-call parity)."""
    return normal_call(f, K, sigma_n, T, df) + df * (K - f)


def normal_vega(
    f: float,
    K: float,
    sigma_n: float,
    T: float,
    df: float = 1.0,
) -> float:
    """Normal vega: ∂C/∂σ_N."""
    if T <= 0 or sigma_n <= 0:
        return 0.0
    sv = sigma_n * np.sqrt(T)
    d = (f - K) / sv
    return df * np.sqrt(T) * norm.pdf(d)

# Add this to core.py
def normal_vega_weight(f: float, K: float, sigma_n: float, T: float) -> float:
    """
    Bachelier vega for use as a strike-dependent weight in calibration.
    
    Returns φ((f - K) / (σ_N √T)) · √T, which is proportional to the
    derivative of the option price with respect to σ_N. Used as a weight
    in the calibration objective to focus the fit on strikes with the
    highest information content (typically near at-the-money).
    """
    if sigma_n <= 0 or T <= 0:
        return 0.0
    sqrt_T = np.sqrt(T)
    d = (f - K) / (sigma_n * sqrt_T)
    return float(norm.pdf(d) * sqrt_T)

    