#!/usr/bin/env python
"""
End-to-end SABR calibration pipeline.

Usage
-----
    python run.py                          # full pipeline
    python run.py --step surface           # only build surface CSV
    python run.py --step calibrate         # only calibrate (needs surface CSV)
    python run.py --step dynamic           # only build dynamic (needs static CSV)
    python run.py --beta 0.0              # use β = 0  (stochastic normal)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure the package is importable when running from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sabr.config import OUTPUT_DIR, SURFACE_CSV, STATIC_CALIB_CSV, DYNAMIC_CALIB_CSV, DEFAULT_BETA
from sabr.calibration import calibrate_surface, build_dynamic_sabr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-5s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def step_calibrate(beta: float) -> pd.DataFrame:
    """Load surface CSV → calibrate static SABR → save."""
    surface_path = OUTPUT_DIR / SURFACE_CSV
    if not surface_path.exists():
        raise FileNotFoundError(
            f"Surface CSV not found at {surface_path}.\n"
            "Run with --step surface first, or place your surface_data.csv there."
        )

    logger.info("Loading surface from %s", surface_path)
    df = pd.read_csv(surface_path)
    logger.info(
        "Loaded %s rows | %d dates | %d expiries | %d tenors",
        f"{len(df):,}",
        df["date"].nunique(),
        df["expiry"].nunique(),
        df["swap_tenor"].nunique(),
    )

    logger.info("Calibrating static SABR (β = %.2f) …", beta)
    results = calibrate_surface(df, beta=beta)

    out_path = OUTPUT_DIR / STATIC_CALIB_CSV
    results.to_csv(out_path, index=False)
    logger.info("Saved %s static calibrations → %s", f"{len(results):,}", out_path)

    n_failed = results["alpha"].isna().sum()
    if n_failed:
        logger.warning("%d smiles failed to calibrate", n_failed)

    logger.info("\n%s", results[["alpha", "rho", "nu", "rmse_bp"]].describe().round(4))
    return results


def step_dynamic(beta: float) -> pd.DataFrame:
    """Load static calibrations → build dynamic term structures → save."""
    static_path = OUTPUT_DIR / STATIC_CALIB_CSV
    if not static_path.exists():
        raise FileNotFoundError(
            f"Static calibration CSV not found at {static_path}.\n"
            "Run with --step calibrate first."
        )

    logger.info("Loading static calibrations from %s", static_path)
    static = pd.read_csv(static_path)

    logger.info("Building dynamic SABR term structures …")
    dynamic = build_dynamic_sabr(static, beta=beta)

    out_path = OUTPUT_DIR / DYNAMIC_CALIB_CSV
    dynamic.to_csv(out_path, index=False)
    logger.info("Saved %s dynamic models → %s", f"{len(dynamic):,}", out_path)
    logger.info("\n%s", dynamic[["alpha_eff", "rho_eff", "nu_eff", "T_eff"]].describe().round(4))
    return dynamic


def main():
    parser = argparse.ArgumentParser(description="SABR calibration pipeline")
    parser.add_argument(
        "--step",
        choices=["surface", "calibrate", "dynamic", "all"],
        default="all",
        help="Which step to run (default: all)",
    )
    parser.add_argument(
        "--beta", type=float, default=DEFAULT_BETA,
        help=f"CEV exponent (default: {DEFAULT_BETA})",
    )
    args = parser.parse_args()

    if args.step in ("surface", "all"):
        logger.info("Step: building surface … (requires Excel files in INPUT_DIR)")
        try:
            from sabr.data import build_surface
            build_surface()
        except FileNotFoundError as e:
            logger.error(str(e))
            if args.step == "surface":
                return

    if args.step in ("calibrate", "all"):
        logger.info("Step: calibrating static SABR …")
        step_calibrate(args.beta)

    if args.step in ("dynamic", "all"):
        logger.info("Step: building dynamic SABR …")
        step_dynamic(args.beta)

    logger.info("Done.")


if __name__ == "__main__":
    main()
