"""
Joint (direct) SABR calibration across the expiry term structure.

Fits the entire piece-wise-constant term structure {γ_i, ρ_i, ν_i} in a
single optimisation per (date, swap_tenor), minimising aggregate RMSE
across *all* expiries simultaneously.  This gives properly-identified
local slice parameters — unlike the two-step pipeline, where each
static per-expiry fit is already an *average* over earlier slices and
therefore biased when interpreted as a local parameter.

Downstream code continues to consume (α_eff, ρ_eff, ν_eff, T_eff) via
effective medium theory (Appendix C).  The only thing that changes is
what slices are fed into DynamicSABR: here, the slices come from a
joint optimisation rather than from five independent per-expiry fits.

Public functions
----------------
calibrate_joint_surface         : (date, tenor) → joint slices
build_dynamic_sabr_from_joint   : drop-in replacement for build_dynamic_sabr,
                                   consuming joint slices instead of static fits

Design choices
--------------
* Parameters: 3N free variables (γ_i, ρ_i, ν_i for each of N expiries).
  ATM matching is *part of the objective* rather than imposed exactly;
  this keeps the problem well-behaved under L-BFGS-B and avoids the
  nested root-finding an exact ATM bootstrap would require.
* Warm start: a three-tier hierarchy.  First, yesterday's joint solution
  for the same tenor and expiry composition is used if available — this
  gives the optimiser a starting point typically very close to today's
  solution and dramatically reduces day-to-day calibration discontinuities
  (which would otherwise contaminate the analytical decomposition through
  spurious large parameter moves).  Second, if no previous solution is
  cached (first day of sample, or after a regime break), the static
  per-expiry fit is used.  Third, if no static fit is available either,
  a fixed default seed is used.  The cache is keyed by (tenor, expiry
  tuple) so that a change in expiry composition automatically invalidates
  the warm start.
* Objective: vega-weighted sum of squared residuals across all strikes
  and expiries.  Weights are computed once per smile using the market
  ATM vol as reference, and are normalised so that each smile contributes
  with mean weight one.  This focuses the fit on near-ATM strikes where
  market quotes are most informative, without over- or under-weighting
  any single expiry relative to the others.
* Regularisation: optional L2 penalty on slice-to-slice differences
  in ρ and ν.  Leave at 0 by default; increase if day-to-day stability
  of the ξ_i time series is poor.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Dict, Any

from scipy.optimize import minimize

from .dynamic import DynamicSABR
from .core import normal_vega_weight
from .config import DEFAULT_BETA, RHO_BOUNDS, NU_BOUNDS

logger = logging.getLogger(__name__)


# Reasonable bounds on γ (same role as α in static SABR).  Normal vols
# in bp rarely exceed ~2% (0.02) even in stressed markets.
GAMMA_BOUNDS: Tuple[float, float] = (1e-6, 1.0)


# ======================================================================
# Per-group joint calibration (internal)
# ======================================================================

def _calibrate_joint_for_group(
    expiry_data: List[Dict[str, Any]],
    beta: float,
    warm_start_params: Optional[np.ndarray] = None,
    regularization: float = 0.0,
) -> Dict[str, Any]:
    """
    Joint SABR calibration for one (date, swap_tenor) group.

    Parameters
    ----------
    expiry_data : list of dicts, sorted by T ascending.  Each entry has
        keys: T, f, strikes, market_vols, sigma_atm
    beta : CEV exponent (held fixed across slices)
    warm_start_params : flat array [γ_1, ρ_1, ν_1, γ_2, ρ_2, ν_2, …]
        length 3 × N.  If None, a default seed is used.
    regularization : λ for L2 penalty on (ρ_i − ρ_{i-1})² + (ν_i − ν_{i-1})²

    Returns
    -------
    dict with keys:
        slices              : list of (t_end, γ, ρ, ν) tuples
        total_rmse_bp       : aggregate RMSE across all expiries (bp)
        per_expiry_rmse_bp  : list of per-expiry RMSEs (bp)
        converged           : bool from scipy.optimize
        n_iter              : int, optimiser iteration count
    """
    N = len(expiry_data)
    expiries = np.array([e["T"] for e in expiry_data])

    # Pre-extract to avoid dict lookup in inner loop.
    fs = [e["f"] for e in expiry_data]
    strike_arrays = [np.asarray(e["strikes"]) for e in expiry_data]
    market_arrays = [np.asarray(e["market_vols"]) for e in expiry_data]
    sigma_atm_arr = [e["sigma_atm"] for e in expiry_data]

    # Pre-compute vega weights for each expiry using the market ATM vol
    # as the reference normal vol.  Each weight vector is normalised to
    # mean one, so that all three expiries contribute on equal footing
    # to the joint objective and the magnitude is comparable to the
    # unweighted case.
    weight_arrays: List[np.ndarray] = []
    for j in range(N):
        K = strike_arrays[j]
        w_j = np.array([
            normal_vega_weight(fs[j], float(Kk), sigma_atm_arr[j], float(expiries[j]))
            for Kk in K
        ])
        mean_w = float(np.mean(w_j))
        if mean_w > 0:
            w_j = w_j / mean_w
        else:
            w_j = np.ones_like(w_j)
        weight_arrays.append(w_j)

    def _objective(flat: np.ndarray) -> float:
        params = flat.reshape(N, 3)
        gammas = params[:, 0]
        rhos = params[:, 1]
        nus = params[:, 2]

        # Guard: any non-finite or clearly-degenerate parameter → big penalty
        if not np.all(np.isfinite(params)) or np.any(gammas <= 0):
            return 1e10

        total_sq = 0.0
        try:
            for j in range(N):
                # Term structure built from slices 1..j+1 (inclusive of T_{j+1})
                ts = [
                    (float(expiries[i]), float(gammas[i]),
                     float(rhos[i]), float(nus[i]))
                    for i in range(j + 1)
                ]
                dyn = DynamicSABR(ts, beta=beta)

                K = strike_arrays[j]
                mkt = market_arrays[j]
                model_vols = np.array([
                    dyn.implied_normal_vol(fs[j], float(Kk)) for Kk in K
                ])
                total_sq += float(np.sum(
                    weight_arrays[j] * (model_vols - mkt) ** 2
                ))
        except Exception:
            return 1e10

        # Smoothness regularisation on (ρ, ν) across slices
        if regularization > 0 and N > 1:
            reg = (
                np.sum(np.diff(rhos) ** 2)
                + np.sum(np.diff(nus) ** 2)
            )
            total_sq += regularization * float(reg)

        return total_sq

    # Bounds: one triple per slice
    single_slice_bounds = [GAMMA_BOUNDS, RHO_BOUNDS, NU_BOUNDS]
    bounds = single_slice_bounds * N

    # Warm start
    if warm_start_params is None or len(warm_start_params) != 3 * N:
        default = []
        for e in expiry_data:
            default.extend([max(e["sigma_atm"], GAMMA_BOUNDS[0]), 0.0, 0.3])
        x0 = np.array(default)
    else:
        x0 = np.clip(
            np.asarray(warm_start_params, dtype=float),
            [b[0] for b in bounds],
            [b[1] for b in bounds],
        )

    result = minimize(
        _objective,
        x0,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-10},
    )

    # Extract and clip defensively
    opt = result.x.reshape(N, 3)
    slices = [
        (
            float(expiries[i]),
            float(np.clip(opt[i, 0], *GAMMA_BOUNDS)),
            float(np.clip(opt[i, 1], *RHO_BOUNDS)),
            float(np.clip(opt[i, 2], *NU_BOUNDS)),
        )
        for i in range(N)
    ]

    # Per-expiry RMSE post-fit, computed *unweighted* in basis points so
    # that the reported diagnostic remains directly comparable across
    # calibration runs and to the previous unweighted-objective results.
    per_expiry_rmse: List[float] = []
    for j in range(N):
        ts = slices[: j + 1]
        dyn = DynamicSABR(ts, beta=beta)
        model_vols = np.array([
            dyn.implied_normal_vol(fs[j], float(K)) for K in strike_arrays[j]
        ])
        rmse_bp = float(np.sqrt(np.mean(
            (model_vols * 1e4 - market_arrays[j] * 1e4) ** 2
        )))
        per_expiry_rmse.append(rmse_bp)

    total_rmse_bp = float(np.sqrt(np.mean(np.array(per_expiry_rmse) ** 2)))

    return {
        "slices": slices,
        "total_rmse_bp": total_rmse_bp,
        "per_expiry_rmse_bp": per_expiry_rmse,
        "converged": bool(result.success),
        "n_iter": int(getattr(result, "nit", -1)),
    }


# ======================================================================
# Public: full-surface joint calibration
# ======================================================================

def calibrate_joint_surface(
    data: pd.DataFrame,
    static_params: Optional[pd.DataFrame] = None,
    beta: float = DEFAULT_BETA,
    regularization: float = 0.0,
    log_every: int = 200,
) -> pd.DataFrame:
    """
    Joint SABR calibration across the full term structure.

    For each (date, swap_tenor), finds the piece-wise-constant term
    structure {γ_i, ρ_i, ν_i}_{i=1..N} that minimises aggregate RMSE
    across all expiries simultaneously, with each expiry T_j predicted
    by DynamicSABR built on slices 1..j.

    Parameters
    ----------
    data : raw market data (same schema as input to ``calibrate_surface``):
        date, expiry, swap_tenor, t_expiry, atmf_fwd_rate,
        df_expiry, normal_vol_bp, strike_decimal, moneyness_label
    static_params : output of ``calibrate_surface``.  Used as warm start
        on the first day of the sample (and as a fallback whenever
        yesterday's joint solution is unavailable for the current
        (tenor, expiry-set) — e.g. on the first day, after a calibration
        failure, or after a change in expiry composition).
    beta : CEV exponent (must match the expansion used in DynamicSABR)
    regularization : λ ≥ 0 for slice-to-slice smoothness on (ρ, ν).
        0 disables.  Try 1e-3 to 1e-1 if ξ_i time series is too noisy.
    log_every : progress log frequency (number of (date, tenor) groups)

    Returns
    -------
    DataFrame with one row per slice per (date, swap_tenor):
        date, swap_tenor, slice_idx, expiry, t_end, f, df,
        gamma, beta, rho, nu,
        rmse_bp_smile, rmse_bp_total,
        n_expiries, converged, n_iter

    Notes
    -----
    Rows are sorted so that for each (date, swap_tenor), slice_idx
    increases with t_end.  To feed this into DynamicSABR downstream,
    use ``build_dynamic_sabr_from_joint`` (this module).

    Groups are processed in chronological order so that yesterday's
    joint solution is well-defined as a warm start for today.
    """
    records = []
    groups = data.groupby(["date", "swap_tenor"])
    n_groups = len(groups)

    # Index static_params for warm start lookup (done once, outside loop)
    warm_lookup: Dict[Tuple[Any, Any], pd.DataFrame] = {}
    if static_params is not None:
        valid = static_params.dropna(subset=["alpha", "rho", "nu"])
        for (d, t), grp in valid.groupby(["date", "swap_tenor"]):
            warm_lookup[(d, t)] = grp.sort_values("T")

    # Cache of yesterday's joint solution per tenor.  Keyed by
    # (tenor, expiry-tuple) so that a change in expiry composition
    # invalidates the warm start automatically.
    prev_solution: Dict[Tuple[Any, Tuple[Any, ...]], np.ndarray] = {}

    # Iterate in chronological order so "yesterday's solution" is
    # well-defined.  pandas.DataFrameGroupBy does not guarantee any
    # particular order across groups, so we sort explicitly here.
    sorted_groups = sorted(groups, key=lambda kv: (kv[0][0], kv[0][1]))

    for i, ((date, tenor), grp) in enumerate(sorted_groups):
        if i % log_every == 0:
            logger.info("  %d / %d  —  %s  %s", i, n_groups, date, tenor)

        # Organise per-expiry data
        expiry_data: List[Dict[str, Any]] = []
        for expiry, eg in grp.groupby("expiry"):
            T = float(eg["t_expiry"].iloc[0])
            f = float(eg["atmf_fwd_rate"].iloc[0])
            discount = float(eg["df_expiry"].iloc[0])

            strikes = eg["strike_decimal"].values.astype(float)
            market_vols = eg["normal_vol_bp"].values.astype(float) / 1e4

            atm_rows = eg[eg["moneyness_label"] == "ATM"]
            if len(atm_rows):
                sigma_atm = float(atm_rows["normal_vol_bp"].iloc[0]) / 1e4
            else:
                sigma_atm = float(np.interp(f, strikes, market_vols))

            expiry_data.append(dict(
                expiry=expiry, T=T, f=f, df=discount,
                strikes=strikes, market_vols=market_vols,
                sigma_atm=sigma_atm,
            ))

        expiry_data.sort(key=lambda e: e["T"])
        N = len(expiry_data)

        if N < 2:
            # Joint calibration requires ≥ 2 expiries to be meaningful
            continue

        # Build cache key — invalidates the warm start if the expiry
        # composition changes (e.g. an expiry is missing on one day)
        expiry_key = tuple(e["expiry"] for e in expiry_data)
        cache_key = (tenor, expiry_key)

        # Build warm start with three-tier preference:
        #   1. Yesterday's joint solution (cached from previous date)
        #   2. Today's static per-expiry fit
        #   3. Default seed (built inside _calibrate_joint_for_group)
        warm = None

        # Tier 1: yesterday's joint solution for this (tenor, expiry-set)
        if cache_key in prev_solution:
            candidate = prev_solution[cache_key]
            if len(candidate) == 3 * N:
                warm = candidate

        # Tier 2: static per-expiry fit for today
        if warm is None and (date, tenor) in warm_lookup:
            sp = warm_lookup[(date, tenor)]
            flat: List[float] = []
            for e in expiry_data:
                match = sp[np.isclose(sp["T"], e["T"], atol=1e-6)]
                if len(match) == 1:
                    row = match.iloc[0]
                    flat.extend([
                        float(row["alpha"]),
                        float(row["rho"]),
                        float(row["nu"]),
                    ])
                else:
                    flat.extend([
                        max(e["sigma_atm"], GAMMA_BOUNDS[0]),
                        0.0,
                        0.3,
                    ])
            if len(flat) == 3 * N:
                warm = np.array(flat)

        # Run joint calibration
        try:
            result = _calibrate_joint_for_group(
                expiry_data,
                beta=beta,
                warm_start_params=warm,
                regularization=regularization,
            )

            # Update the warm-start cache only on convergence; never
            # propagate a failed solution forward (that would poison
            # subsequent days)
            if result["converged"]:
                flat_solution = np.array([
                    v
                    for (_, gamma, rho, nu) in result["slices"]
                    for v in (gamma, rho, nu)
                ])
                prev_solution[cache_key] = flat_solution

            for j, (t_end, gamma, rho, nu) in enumerate(result["slices"]):
                records.append(dict(
                    date=date, swap_tenor=tenor,
                    slice_idx=j,
                    expiry=expiry_data[j]["expiry"],
                    t_end=t_end,
                    f=expiry_data[j]["f"],
                    df=expiry_data[j]["df"],
                    gamma=gamma, beta=beta,
                    rho=rho, nu=nu,
                    rmse_bp_smile=result["per_expiry_rmse_bp"][j],
                    rmse_bp_total=result["total_rmse_bp"],
                    n_expiries=N,
                    converged=result["converged"],
                    n_iter=result["n_iter"],
                ))

        except Exception as exc:
            logger.warning(
                "Joint calibration failed for %s / %s: %s",
                date, tenor, exc,
            )
            for j, e in enumerate(expiry_data):
                records.append(dict(
                    date=date, swap_tenor=tenor,
                    slice_idx=j,
                    expiry=e["expiry"],
                    t_end=e["T"],
                    f=e["f"],
                    df=e["df"],
                    gamma=np.nan, beta=beta,
                    rho=np.nan, nu=np.nan,
                    rmse_bp_smile=np.nan,
                    rmse_bp_total=np.nan,
                    n_expiries=N,
                    converged=False,
                    n_iter=-1,
                ))

    return pd.DataFrame(records)


# ======================================================================
# Public: effective parameters from joint slices
# ======================================================================

def build_dynamic_sabr_from_joint(
    joint_slices: pd.DataFrame,
    beta: float = DEFAULT_BETA,
    log_every: int = 2000,
) -> pd.DataFrame:
    """
    Compute effective SABR parameters from joint-calibrated slices.

    Drop-in replacement for ``build_dynamic_sabr``: same output schema,
    consumable by all downstream code (CMS convexity, Δξ̄ decomposition,
    PCA, etc.).  The difference is that slices come from a proper joint
    fit rather than from biased per-expiry static calibrations.

    Parameters
    ----------
    joint_slices : output of ``calibrate_joint_surface``
    beta         : CEV exponent (must match calibration)

    Returns
    -------
    DataFrame with one row per (date, swap_tenor):
        date, swap_tenor, n_expiries, T_max, f_last,
        alpha_eff, rho_eff, nu_eff, T_eff
    """
    valid = joint_slices.dropna(subset=["gamma", "rho", "nu"])
    groups = valid.groupby(["date", "swap_tenor"])
    n_groups = len(groups)
    records = []

    for i, ((date, tenor), grp) in enumerate(groups):
        if i % log_every == 0:
            logger.info("  %d / %d  —  %s  %s", i, n_groups, date, tenor)

        grp = grp.sort_values("t_end")
        if len(grp) < 2:
            continue

        ts = [
            (
                float(row["t_end"]),
                float(row["gamma"]),
                float(row["rho"]),
                float(row["nu"]),
            )
            for _, row in grp.iterrows()
        ]

        try:
            dyn = DynamicSABR(ts, beta=beta)
            eff = dyn.effective_params()
            records.append(dict(
                date=date, swap_tenor=tenor,
                n_expiries=len(grp),
                T_max=float(grp["t_end"].max()),
                f_last=float(grp["f"].iloc[-1]),
                alpha_eff=eff["alpha_eff"],
                rho_eff=eff["rho_eff"],
                nu_eff=eff["nu_eff"],
                T_eff=eff["T_eff"],
            ))
        except Exception as exc:
            logger.warning(
                "DynamicSABR (from joint) failed for %s / %s: %s",
                date, tenor, exc,
            )

    return pd.DataFrame(records)