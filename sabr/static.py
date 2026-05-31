"""
Static SABR model.

Implements the stochastic-αβρ model of Hagan, Kumar, Lesniewski & Woodward,
"Managing Smile Risk."

    dF̂ = α̂ · F̂^β · dW₁      F̂(0) = f
    dα̂ = ν · α̂  · dW₂      α̂(0) = α
    dW₁ · dW₂ = ρ · dt

Key formulas
------------
Implied Black  vol  : Eq. 2.17a–2.17c  (general),  Eq. 2.18 (ATM)
Implied Normal vol  : Eq. B.67a–B.67b   (exact integral form)
                      Eq. B.69a–B.69b   (expanded series form)
Greeks              : Section 3.2

Design notes
------------
* ``implied_vol``        returns *Black* (log-normal) vol  σ_B.
* ``implied_normal_vol`` returns *Normal* (Bachelier) vol  σ_N.
* ``call_price`` / ``put_price`` price via Bachelier + σ_N because the
  normal model handles low / negative rates gracefully.
* Greeks are computed by finite-difference bumping to avoid differentiating
  the complex closed-form formulas (footnote 1, Section 3).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from typing import Optional, Tuple

from .core import black_call, normal_call, normal_put, normal_vega
from .config import (
    CALIBRATION_TOL,
    MAX_NEWTON_ITER,
    DEFAULT_BETA,
)


class StaticSABR:
    """
    Static SABR model (Eq. 2.15a–2.15c).

    Parameters
    ----------
    alpha : float
        Initial volatility level  α = α̂(0).
    beta : float
        CEV exponent,  0 ≤ β ≤ 1.
    rho : float
        Instantaneous correlation,  −1 < ρ < 1.
    nu : float
        Vol-of-vol,  ν ≥ 0.
    """

    __slots__ = ("alpha", "beta", "rho", "nu")

    def __init__(
        self,
        alpha: float,
        beta: float = DEFAULT_BETA,
        rho: float = 0.0,
        nu: float = 0.0,
    ):
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        if not (-1.0 < rho < 1.0):
            raise ValueError(f"rho must be in (-1, 1), got {rho}")
        if nu < 0:
            raise ValueError(f"nu must be >= 0, got {nu}")
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.nu = nu

    # ------------------------------------------------------------------
    # Implied BLACK (log-normal) volatility  —  Eq. 2.17a–2.17c
    # ------------------------------------------------------------------

    def implied_vol(self, f: float, K: float, T: float) -> float:
        """
        SABR implied Black volatility  σ_B(K, f).

        Implements Eq. 2.17a–2.17c, with the ATM special case Eq. 2.18
        used when K ≈ f  to avoid 0/0.

        Parameters
        ----------
        f : forward price
        K : strike
        T : time to expiry (years)

        Returns
        -------
        Implied Black volatility (decimal).
        """
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu

        if a <= 0 or T <= 0:
            return 0.0

        # Near-ATM  →  simplified formula (Eq. 2.18)
        if abs(f - K) < 1e-12 * f:
            return self._atm_black_vol(f, T)

        log_fK = np.log(f / K)
        fK = f * K
        fK_half_1mb = fK ** ((1 - b) / 2)          # (fK)^{(1-β)/2}

        # z  (Eq. 2.17b)
        z = (v / a) * fK_half_1mb * log_fK

        # z / χ(z)  (Eq. 2.17c)
        zx = _chi_ratio(z, r)

        # Denominator series in log(f/K)
        c1 = (1 - b) ** 2 / 24
        c2 = (1 - b) ** 4 / 1920
        denom = fK_half_1mb * (1 + c1 * log_fK ** 2 + c2 * log_fK ** 4)

        # Correction factor  {1 + [...] T}
        fK_1mb = fK ** (1 - b)                      # (fK)^{1−β}
        corr1 = (1 - b) ** 2 / 24 * a ** 2 / fK_1mb
        corr2 = r * b * v * a / (4 * fK_half_1mb)
        corr3 = (2 - 3 * r ** 2) / 24 * v ** 2

        vol = (a / denom) * zx * (1 + (corr1 + corr2 + corr3) * T)
        return max(vol, 0.0)

    def _atm_black_vol(self, f: float, T: float) -> float:
        """ATM implied Black vol  σ_B(f, f)  — Eq. 2.18."""
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu
        f_1mb = f ** (1 - b)

        corr1 = (1 - b) ** 2 / 24 * a ** 2 / f_1mb ** 2
        corr2 = r * b * v * a / (4 * f_1mb)
        corr3 = (2 - 3 * r ** 2) / 24 * v ** 2

        vol = (a / f_1mb) * (1 + (corr1 + corr2 + corr3) * T)
        return max(vol, 0.0)

    # ------------------------------------------------------------------
    # Implied NORMAL (Bachelier) volatility  —  Eq. B.67a–B.67b
    # ------------------------------------------------------------------

    def implied_normal_vol(self, f: float, K: float, T: float) -> float:
        """
        SABR implied normal volatility  σ_N(K, f).

        Uses the *exact* integral form of Eq. B.67a–B.67b rather than the
        series expansion B.69a, which avoids truncation error for strikes
        far from the money.

        Parameters
        ----------
        f : forward price
        K : strike
        T : time to expiry (years)

        Returns
        -------
        Implied normal (Bachelier) volatility (decimal, same units as f).
        """
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu

        if a <= 0 or T <= 0:
            return 0.0

        # ------ ATM case ------
        if abs(f - K) < 1e-12 * max(abs(f), 1e-8):
            return self._atm_normal_vol(f, T)

        # I_β  =  ∫_K^f ds / s^β  =  (f^{1−β} − K^{1−β}) / (1 − β)
        if abs(1 - b) > 1e-12:
            I_beta = (f ** (1 - b) - K ** (1 - b)) / (1 - b)
        else:
            I_beta = np.log(f / K)                   # β = 1 limit

        if abs(b) < 1e-12:
            # β = 0: stochastic normal SABR.
            # z uses (f − K) directly — valid for negative strikes (B.67b, β→0 limit).
            # Backbone correction (corr1) is dropped: for β=0 the ATM vol level does not
            # depend on the forward rate, so the −α²/(6f²) term is zero by construction.
            # Keeping it causes formula breakdown for low rates (f → 0) and long maturities.
            z = (v / a) * (f - K)
            corr1 = 0.0
            corr2 = 0.0                              # β = 0 kills this term
        else:
            # General β: geometric midpoint requires K > 0.
            fmid = np.sqrt(f * K)
            fmid_1mb = fmid ** (1 - b)               # m̄^{1−β}
            z = (v / a) * fmid_1mb * np.log(f / K)
            corr1 = -(2 - b) ** 2 / 24 * a ** 2 / fmid ** (2 - 2 * b)
            corr2 = r * b * v * a / (4 * fmid_1mb)

        corr3 = (2 - 3 * r ** 2) / 24 * v ** 2

        # z / χ(z)   (Eq. B.67b)
        zx = _chi_ratio(z, r)

        # Correction factor  {1 + [...] T}  (B.67a)
        vol = a * (f - K) / I_beta * zx * (1 + (corr1 + corr2 + corr3) * T)
        return max(vol, 0.0)

    def _atm_normal_vol(self, f: float, T: float) -> float:
        """ATM implied normal vol  σ_N(f, f)."""
        a, b, r, v = self.alpha, self.beta, self.rho, self.nu
        f_b = f ** b
        f_1mb = f ** (1 - b)

        # β = 0: backbone correction dropped (see implied_normal_vol for rationale).
        corr1 = 0.0 if abs(b) < 1e-12 else -(2 - b) ** 2 / 24 * a ** 2 / f_1mb ** 2
        corr2 = r * b * v * a / (4 * f_1mb)
        corr3 = (2 - 3 * r ** 2) / 24 * v ** 2

        vol = a * f_b * (1 + (corr1 + corr2 + corr3) * T)
        return max(vol, 0.0)

    # ------------------------------------------------------------------
    # Option pricing  (via Bachelier + σ_N)
    # ------------------------------------------------------------------

    def call_price(
        self, f: float, K: float, T: float, df: float = 1.0
    ) -> float:
        """European call priced with Bachelier formula + SABR normal vol."""
        sigma_n = self.implied_normal_vol(f, K, T)
        return normal_call(f, K, sigma_n, T, df)

    def put_price(
        self, f: float, K: float, T: float, df: float = 1.0
    ) -> float:
        """European put priced with Bachelier formula + SABR normal vol."""
        sigma_n = self.implied_normal_vol(f, K, T)
        return normal_put(f, K, sigma_n, T, df)

    # ------------------------------------------------------------------
    # Greeks  (Section 3.2, finite-difference bumping per footnote 1)
    # ------------------------------------------------------------------

    def delta(
        self,
        f: float,
        K: float,
        T: float,
        df: float = 1.0,
        bump: float = 1e-4,
    ) -> float:
        """
        ∆ = ∂V/∂f  (Eq. 3.9).

        Uses the (f, α, ρ, ν) parameterisation, so the correction includes
        the backbone effect.
        """
        h = f * bump
        v_up = self.call_price(f + h, K, T, df)
        v_dn = self.call_price(f - h, K, T, df)
        return (v_up - v_dn) / (2 * h)

    def vega(
        self,
        f: float,
        K: float,
        T: float,
        df: float = 1.0,
        bump: float = 0.01,
    ) -> float:
        """
        Vega = ∂V/∂σ_ATM  (Eq. 3.7a).

        Bumps α and reports the change in price, scaled so that the result
        equals ∂V when σ_N_ATM changes by one unit.
        """
        a0 = self.alpha
        self.alpha = a0 + bump * a0
        v_up = self.call_price(f, K, T, df)
        self.alpha = max(a0 - bump * a0, 1e-10)
        v_dn = self.call_price(f, K, T, df)
        self.alpha = a0
        return (v_up - v_dn) / (2 * bump * a0)

    def vanna(
        self,
        f: float,
        K: float,
        T: float,
        df: float = 1.0,
        bump: float = 0.01,
    ) -> float:
        """Vanna = ∂V/∂ρ  (Eq. 3.8a).  Risk to correlation changing."""
        r0 = self.rho
        self.rho = np.clip(r0 + bump, -0.999, 0.999)
        v_up = self.call_price(f, K, T, df)
        self.rho = np.clip(r0 - bump, -0.999, 0.999)
        v_dn = self.call_price(f, K, T, df)
        self.rho = r0
        return (v_up - v_dn) / (2 * bump)

    def volga(
        self,
        f: float,
        K: float,
        T: float,
        df: float = 1.0,
        bump: float = 0.01,
    ) -> float:
        """Volga = ∂V/∂ν  (Eq. 3.8b).  Risk to vol-of-vol changing."""
        nu0 = self.nu
        self.nu = nu0 + bump
        v_up = self.call_price(f, K, T, df)
        self.nu = max(nu0 - bump, 1e-8)
        v_dn = self.call_price(f, K, T, df)
        self.nu = nu0
        return (v_up - v_dn) / (2 * bump)

    # ------------------------------------------------------------------
    # Smile generation
    # ------------------------------------------------------------------

    def smile(
        self,
        f: float,
        T: float,
        strikes: Optional[np.ndarray] = None,
        n_strikes: int = 50,
        spread: float = 0.5,
        vol_type: str = "normal",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the implied volatility smile.

        Parameters
        ----------
        f         : forward price
        T         : time to expiry
        strikes   : explicit strike array (optional)
        n_strikes : number of auto-generated strikes
        spread    : fraction of f for auto strike range  [f(1−s), f(1+s)]
        vol_type  : ``"normal"`` or ``"black"``

        Returns
        -------
        (strikes, vols)
        """
        if strikes is None:
            K_lo = max(f * (1 - spread), 1e-6)
            K_hi = f * (1 + spread)
            strikes = np.linspace(K_lo, K_hi, n_strikes)

        vol_func = (
            self.implied_normal_vol if vol_type == "normal" else self.implied_vol
        )
        vols = np.array([vol_func(f, K, T) for K in strikes])
        return strikes, vols

    # ------------------------------------------------------------------
    # Calibration helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_atm_vol(
        cls,
        sigma_atm: float,
        f: float,
        T: float,
        beta: float,
        rho: float,
        nu: float,
    ) -> StaticSABR:
        """
        Construct model from ATM *Black* vol (Section 3.1 parameterisation).

        Inverts Eq. 2.18 via Newton iteration to find α given σ_ATM.
        """
        alpha = sigma_atm * f ** (1 - beta)         # initial guess

        for _ in range(MAX_NEWTON_ITER):
            m = cls(alpha, beta, rho, nu)
            vol = m._atm_black_vol(f, T)
            dvol = _atm_black_vol_dalpha(alpha, f, T, beta, rho, nu)
            if abs(dvol) < 1e-16:
                break
            alpha -= (vol - sigma_atm) / dvol
            alpha = max(alpha, 1e-10)
            if abs(vol - sigma_atm) < CALIBRATION_TOL:
                break

        return cls(alpha, beta, rho, nu)

    @classmethod
    def from_atm_normal_vol(
        cls,
        sigma_n_atm: float,
        f: float,
        T: float,
        beta: float,
        rho: float,
        nu: float,
    ) -> StaticSABR:
        """
        Construct model from ATM *normal* vol.

        Inverts  σ_N_ATM = α f^β {1 + [...]T}  via Newton iteration.
        """
        alpha = sigma_n_atm / max(f ** beta, 1e-10)
        alpha = max(alpha, 1e-10)

        for _ in range(MAX_NEWTON_ITER):
            m = cls(alpha, beta, rho, nu)
            vol = m._atm_normal_vol(f, T)
            dvol = _atm_normal_vol_dalpha(alpha, f, T, beta, rho, nu)
            if abs(dvol) < 1e-16:
                break
            alpha -= (vol - sigma_n_atm) / dvol
            alpha = max(alpha, 1e-10)
            if abs(vol - sigma_n_atm) < CALIBRATION_TOL:
                break

        return cls(alpha, beta, rho, nu)

    # ------------------------------------------------------------------
    # repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"StaticSABR(α={self.alpha:.6f}, β={self.beta:.2f}, "
            f"ρ={self.rho:.4f}, ν={self.nu:.4f})"
        )


# ======================================================================
# Module-level helpers (not part of the public API)
# ======================================================================

def _chi_ratio(z: float, rho: float) -> float:
    """
    Compute  z / χ(z)  where χ(z) = log[…]  (Eq. 2.17c).

    Handles the limits  z → 0  and  ρ → ±1  gracefully.
    """
    if abs(z) < 1e-10:
        # Taylor expansion:  z/χ(z) ≈ 1 + ½ρz + (ρ²/3 − 1/6)z² + …
        return 1.0 + 0.5 * rho * z

    disc = np.sqrt(1 - 2 * rho * z + z ** 2)
    numer = disc + z - rho
    denom = 1 - rho

    # Guard against ρ → 1
    if abs(denom) < 1e-14 or numer / denom <= 0:
        # Use L'Hôpital / Taylor when ρ → 1:  χ(z) ≈ z/(1 + z) ?
        # Actually for ρ=1, χ(z) = log(1+z) exactly (when z > 0)
        if z > 0:
            chi = np.log(1 + z)
        else:
            chi = z  # fallback
        return z / chi if abs(chi) > 1e-14 else 1.0

    chi = np.log(numer / denom)
    if abs(chi) < 1e-14:
        return 1.0
    return z / chi


def _atm_black_vol_dalpha(
    alpha: float,
    f: float,
    T: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """∂σ_B_ATM / ∂α  for the Newton inversion of Eq. 2.18."""
    f_1mb = f ** (1 - beta)

    corr1 = (1 - beta) ** 2 / 24 * alpha ** 2 / f_1mb ** 2
    corr2 = rho * beta * nu * alpha / (4 * f_1mb)
    corr3 = (2 - 3 * rho ** 2) / 24 * nu ** 2

    dcorr1 = (1 - beta) ** 2 / 24 * 2 * alpha / f_1mb ** 2
    dcorr2 = rho * beta * nu / (4 * f_1mb)

    base = 1 / f_1mb
    return base * (1 + (corr1 + corr2 + corr3) * T) + \
           (alpha / f_1mb) * (dcorr1 + dcorr2) * T


def _atm_normal_vol_dalpha(
    alpha: float,
    f: float,
    T: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """∂σ_N_ATM / ∂α  for Newton inversion."""
    f_b = f ** beta
    f_1mb = f ** (1 - beta)

    corr1 = -(2 - beta) ** 2 / 24 * alpha ** 2 / f_1mb ** 2
    corr2 = rho * beta * nu * alpha / (4 * f_1mb)
    corr3 = (2 - 3 * rho ** 2) / 24 * nu ** 2

    dcorr1 = -(2 - beta) ** 2 / 24 * 2 * alpha / f_1mb ** 2
    dcorr2 = rho * beta * nu / (4 * f_1mb)

    return f_b * ((1 + (corr1 + corr2 + corr3) * T) + alpha * (dcorr1 + dcorr2) * T)
