"""
SABR calibration utilities.

Provides routines for:
* Calibrating a *single* smile  (strike array → StaticSABR)
* Calibrating an *entire* surface  (DataFrame → DataFrame of params)
* Building dynamic SABR term structures from static calibrations

All routines log progress and handle errors gracefully, recording NaN
for smiles that fail to calibrate rather than aborting.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from typing import Optional

from .static import StaticSABR
from .dynamic import DynamicSABR
from .core import normal_vega_weight
from .config import DEFAULT_BETA, RHO_BOUNDS, NU_BOUNDS

logger = logging.getLogger(__name__)


# ======================================================================
# Single-smile calibration
# ======================================================================

def calibrate_sabr(
    f: float,
    T: float,
    beta: float,
    strikes: np.ndarray,
    market_vols: np.ndarray,
    sigma_n_atm: Optional[float] = None,
) -> StaticSABR:
    """
    Calibrate static SABR to a market normal vol smile.

    Strategy (Section 3.1):
    1.  Fix β (given externally).
    2.  Take σ_N_ATM from the market (or interpolate).
    3.  Fit ρ, ν by vega-weighted least-squares.
    4.  For each trial (ρ, ν), invert σ_N_ATM → α via Newton.

    Parameters
    ----------
    f           : forward price
    T           : time to expiry  (years)
    beta        : CEV exponent  (fixed)
    strikes     : observed strikes  (decimal)
    market_vols : observed normal implied vols  (decimal, NOT bp)
    sigma_n_atm : ATM normal vol  (if None, interpolated from market)

    Returns
    -------
    Calibrated ``StaticSABR`` model.

    Notes
    -----
    The objective is a vega-weighted sum of squared residuals across
    strikes.  Weights are computed once per smile using ``sigma_n_atm``
    as the reference vol and are normalised to mean one, so that the
    overall scale of the objective is comparable to the unweighted
    version.  This focuses the fit on near-ATM strikes where market
    quotes carry the most information, while the deep wings (which
    have lower vega and wider bid-ask spreads in practice) influence
    the fit less.
    """
    from scipy.optimize import minimize

    if sigma_n_atm is None:
        sigma_n_atm = float(np.interp(f, strikes, market_vols))

    # Vega weights, computed once outside the optimisation loop.
    weights = np.array([
        normal_vega_weight(f, float(K), sigma_n_atm, T)
        for K in strikes
    ])
    # Normalise to mean one so the objective magnitude is comparable
    # to the unweighted case.  Guard against the degenerate case where
    # all weights are zero (e.g. T = 0 or σ_N_ATM = 0).
    mean_w = float(np.mean(weights))
    if mean_w > 0:
        weights = weights / mean_w
    else:
        weights = np.ones_like(weights)

    def _objective(params):
        rho_try = np.clip(params[0], *RHO_BOUNDS)
        nu_try = max(params[1], NU_BOUNDS[0])
        try:
            model = StaticSABR.from_atm_normal_vol(
                sigma_n_atm, f, T, beta, rho_try, nu_try,
            )
            model_vols = np.array([
                model.implied_normal_vol(f, K, T) for K in strikes
            ])
            return float(np.sum(weights * (model_vols - market_vols) ** 2))
        except Exception:
            return 1e10

    # Multi-start: try several (ρ, ν) seeds and keep the best.
    # Covers the typical range of smile shapes: flat, skewed, and strongly curved.
    seeds = [
        [0.0,  0.5],
        [0.5,  0.5],
        [-0.5, 0.5],
        [0.0,  1.5],
        [0.0,  0.1],
    ]
    best_result = None
    for x0 in seeds:
        res = minimize(
            _objective,
            x0,
            bounds=[RHO_BOUNDS, NU_BOUNDS],
            method="L-BFGS-B",
        )
        if best_result is None or res.fun < best_result.fun:
            best_result = res
    result = best_result

    rho_opt = float(np.clip(result.x[0], *RHO_BOUNDS))
    nu_opt = float(max(result.x[1], NU_BOUNDS[0]))

    return StaticSABR.from_atm_normal_vol(
        sigma_n_atm, f, T, beta, rho_opt, nu_opt,
    )


# ======================================================================
# Full-surface calibration
# ======================================================================

def calibrate_surface(
    data: pd.DataFrame,
    beta: float = DEFAULT_BETA,
    log_every: int = 500,
) -> pd.DataFrame:
    """
    Calibrate static SABR to every (date, expiry, swap_tenor) smile.

    Expects ``data`` to contain at least:
        date, expiry, swap_tenor, t_expiry, atmf_fwd_rate,
        df_expiry, normal_vol_bp, strike_decimal, moneyness_label

    Returns
    -------
    DataFrame with one row per smile:
        date, expiry, swap_tenor, f, T, df, alpha, beta, rho, nu, rmse_bp
    """
    records = []
    groups = data.groupby(["date", "expiry", "swap_tenor"])
    n_groups = len(groups)

    for i, ((date, expiry, tenor), grp) in enumerate(groups):
        if i % log_every == 0:
            logger.info("  %d / %d  —  %s  %s  %s", i, n_groups, date, expiry, tenor)

        T = grp["t_expiry"].iloc[0]
        f = grp["atmf_fwd_rate"].iloc[0]
        discount = grp["df_expiry"].iloc[0]

        market_vols = grp["normal_vol_bp"].values / 1e4
        strikes = grp["strike_decimal"].values

        # ATM vol
        atm_rows = grp[grp["moneyness_label"] == "ATM"]
        sigma_n_atm = (
            atm_rows["normal_vol_bp"].iloc[0] / 1e4 if len(atm_rows) else None
        )

        try:
            model = calibrate_sabr(f, T, beta, strikes, market_vols, sigma_n_atm)

            model_vols = np.array([
                model.implied_normal_vol(f, K, T) for K in strikes
            ])
            # The reported RMSE is *unweighted* in basis points, so that
            # it remains directly comparable across calibrations and to
            # the previous (unweighted-objective) results.
            rmse = float(np.sqrt(np.mean(
                (model_vols * 1e4 - market_vols * 1e4) ** 2
            )))

            records.append(dict(
                date=date, expiry=expiry, swap_tenor=tenor,
                f=f, T=T, df=discount,
                alpha=model.alpha, beta=beta,
                rho=model.rho, nu=model.nu,
                rmse_bp=rmse,
            ))

        except Exception as exc:
            logger.warning(
                "Calibration failed for %s / %s / %s: %s",
                date, expiry, tenor, exc,
            )
            records.append(dict(
                date=date, expiry=expiry, swap_tenor=tenor,
                f=f, T=T, df=discount,
                alpha=np.nan, beta=beta,
                rho=np.nan, nu=np.nan,
                rmse_bp=np.nan,
            ))

    return pd.DataFrame(records)


# ======================================================================
# Dynamic SABR term structure
# ======================================================================

def build_dynamic_sabr(
    static_params: pd.DataFrame,
    beta: float = DEFAULT_BETA,
    log_every: int = 2000,
) -> pd.DataFrame:
    """
    Build dynamic SABR term structures for each (date, swap_tenor).

    Uses static calibrations across expiries as piece-wise-constant
    local parameters.  The ``DynamicSABR`` effective medium theory
    collapses these into a single effective parameter set.

    Parameters
    ----------
    static_params : output of ``calibrate_surface``
    beta          : CEV exponent (should match calibration)

    Returns
    -------
    DataFrame with one row per (date, swap_tenor):
        date, swap_tenor, n_expiries, T_max, f_last,
        alpha_eff, rho_eff, nu_eff, T_eff
    """
    valid = static_params.dropna(subset=["alpha", "rho", "nu"])
    groups = valid.groupby(["date", "swap_tenor"])
    n_groups = len(groups)
    records = []

    for i, ((date, tenor), grp) in enumerate(groups):
        if i % log_every == 0:
            logger.info("  %d / %d  —  %s  %s", i, n_groups, date, tenor)

        grp = grp.sort_values("T")
        if len(grp) < 2:
            continue

        ts = [
            (row["T"], row["alpha"], row["rho"], row["nu"])
            for _, row in grp.iterrows()
        ]

        try:
            dyn = DynamicSABR(ts, beta=beta)
            eff = dyn.effective_params()
            records.append(dict(
                date=date, swap_tenor=tenor,
                n_expiries=len(grp),
                T_max=grp["T"].max(),
                f_last=grp["f"].iloc[-1],
                alpha_eff=eff["alpha_eff"],
                rho_eff=eff["rho_eff"],
                nu_eff=eff["nu_eff"],
                T_eff=eff["T_eff"],
            ))
        except Exception as exc:
            logger.warning("Dynamic SABR failed for %s / %s: %s", date, tenor, exc)

    return pd.DataFrame(records)