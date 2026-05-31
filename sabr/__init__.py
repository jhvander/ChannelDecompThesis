"""
SABR Volatility Model
=====================

Implementation of the SABR stochastic volatility model following
Hagan, Kumar, Lesniewski & Woodward, "Managing Smile Risk."

Quick start
-----------
>>> from sabr import StaticSABR, DynamicSABR

>>> # Fit a single smile
>>> model = StaticSABR(alpha=0.04, beta=0.5, rho=-0.3, nu=0.4)
>>> vol   = model.implied_vol(f=0.05, K=0.06, T=1.0)
>>> price = model.call_price(f=0.05, K=0.06, T=1.0, df=0.98)

>>> # Dynamic SABR with piecewise-constant term structure
>>> ts = [(0.25, 0.04, -0.1, 0.6),
...       (0.50, 0.038, -0.2, 0.5),
...       (1.00, 0.035, -0.3, 0.4)]
>>> dyn = DynamicSABR(ts, beta=0.5)
>>> vol = dyn.implied_vol(f=0.05, K=0.06)
"""

from .static import StaticSABR
from .dynamic import DynamicSABR, SABRSlice
from .core import (
    black_call,
    black_put,
    black_vega,
    normal_call,
    normal_put,
    normal_vega,
)
from .calibration import (
    calibrate_sabr,
    calibrate_surface,
    build_dynamic_sabr,
)
from .data import build_surface, ingest_raw_files

__all__ = [
    # Models
    "StaticSABR",
    "DynamicSABR",
    "SABRSlice",
    # Vanilla pricing
    "black_call",
    "black_put",
    "black_vega",
    "normal_call",
    "normal_put",
    "normal_vega",
    # Calibration
    "calibrate_sabr",
    "calibrate_surface",
    "build_dynamic_sabr",
    # Data pipeline
    "build_surface",
    "ingest_raw_files",
]
