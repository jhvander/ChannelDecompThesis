"""
Data pipeline for swaption vol surfaces.

Responsibilities
----------------
1.  **Ingest** — rename and organise raw Bloomberg Excel files.
2.  **Extract** — pull normal vol grids and discount curves from each workbook.
3.  **Enrich** — compute ATMF forward swap rates, annuities, PV scales.
4.  **Merge**  — join vols with ATMF data and write the final surface CSV.

All directory paths are read from ``sabr.config``; nothing is hard-coded.
"""

from __future__ import annotations

import re
import logging
from datetime import datetime, date
from pathlib import Path
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd
import openpyxl

from .config import (
    INPUT_DIR,
    OUTPUT_DIR,
    FILE_PREFIX,
    CELL_DATE,
    CELL_EXPIRY,
    ZERO_CURVE_SHEET,
    RANGE_TENORS,
    RANGE_MONEYNESS,
    RANGE_NORMAL_VOLS,
    FIXED_LEG_FREQ_PER_YEAR,
    ATMF_CSV,
    SURFACE_CSV,
)

logger = logging.getLogger(__name__)

_SAFE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1F]')
_FILENAME_RE = re.compile(r"^SWPN_(\d{8})_.*\.xlsx$", re.IGNORECASE)


# ======================================================================
# Parsing helpers
# ======================================================================

def parse_excel_date(x) -> Optional[date]:
    """Convert an Excel cell value to a ``date``."""
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    if x is None:
        return None
    s = str(x).strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def infer_date_from_filename(fname: str) -> Optional[date]:
    """Extract YYYYMMDD from a filename like ``SWPN_20220331_2Y.xlsx``."""
    m = re.search(r"SWPN_(\d{8})_", fname)
    return datetime.strptime(m.group(1), "%Y%m%d").date() if m else None


def parse_number(x) -> Optional[float]:
    """Robustly parse a number from an Excel cell."""
    if x is None or x == "":
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def tenor_to_years(s) -> Optional[float]:
    """``'2Y'`` → 2.0, ``'6M'`` → 0.5, etc."""
    if s is None:
        return None
    s = str(s).strip().upper()
    m = re.fullmatch(r"(\d+)([MY])", s)
    if not m:
        return None
    n = int(m.group(1))
    return n / 12.0 if m.group(2) == "M" else float(n)


def parse_moneyness_label(x) -> Optional[float]:
    """``'ATM'`` → 0.0, ``'+100'`` → 100.0, etc."""
    if x is None:
        return None
    s = str(x).strip().upper()
    if s == "ATM":
        return 0.0
    s = s.replace(",", ".").replace("%", "").replace("+", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def yearfrac_act36525(d0: date, d1: date) -> float:
    """Year fraction using ACT/365.25."""
    return (pd.Timestamp(d1) - pd.Timestamp(d0)).days / 365.25


def interp_df(tgrid: np.ndarray, dfgrid: np.ndarray, t: float) -> float:
    """Linearly interpolate a discount factor curve."""
    if t <= tgrid[0]:
        return float(dfgrid[0])
    if t >= tgrid[-1]:
        return float(dfgrid[-1])
    return float(np.interp(t, tgrid, dfgrid))


# ======================================================================
# Step 1 — Ingest raw Excel files
# ======================================================================

def ingest_raw_files(
    source_dir: Path,
    target_dir: Optional[Path] = None,
) -> int:
    """
    Rename and move raw Bloomberg swaption workbooks into ``target_dir``.

    Naming convention:  ``SWPN_{YYYYMMDD}_{expiry_label}.xlsx``

    Parameters
    ----------
    source_dir : where the raw .xlsx files are  (e.g. ~/Downloads)
    target_dir : where to move them  (defaults to INPUT_DIR from config)

    Returns
    -------
    Number of files moved.
    """
    target_dir = target_dir or INPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for f in sorted(source_dir.glob("*.xlsx")):
        if f.name.startswith("~$"):
            continue
        try:
            wb = openpyxl.load_workbook(f, data_only=True, read_only=True)
            ws = wb.worksheets[0]
            h1, k35 = ws[CELL_DATE].value, ws[CELL_EXPIRY].value
            wb.close()

            d = h1.strftime("%Y%m%d")
            k = _SAFE_RE.sub("_", str(k35).strip())

            target = target_dir / f"{FILE_PREFIX}_{d}_{k}.xlsx"
            i = 2
            while target.exists():
                target = target_dir / f"{FILE_PREFIX}_{d}_{k}_{i}.xlsx"
                i += 1

            f.replace(target)
            logger.info("%s → %s", f.name, target.name)
            count += 1
        except Exception as exc:
            logger.warning("Skipping %s: %s", f.name, exc)

    return count


def validate_date_coverage(input_dir: Optional[Path] = None) -> dict:
    """
    Check that every date has exactly 3 files (one per expiry).

    Returns dict of ``{date_str: file_count}`` for anomalous dates.
    """
    input_dir = input_dir or INPUT_DIR
    counts: Counter = Counter()
    for fp in input_dir.iterdir():
        if fp.is_file():
            m = _FILENAME_RE.match(fp.name)
            if m:
                counts[m.group(1)] += 1
    return {d: c for d, c in sorted(counts.items()) if c != 3}


# ======================================================================
# Step 2 — Extract surface & discount curve from one workbook
# ======================================================================

def extract_surface_long(ws, source_file: str) -> pd.DataFrame:
    """Extract the normal vol grid from the 'Main' sheet into long format."""
    file_date = parse_excel_date(ws[CELL_DATE].value) or infer_date_from_filename(source_file)
    expiry_label = ws[CELL_EXPIRY].value
    expiry_label = None if expiry_label is None else str(expiry_label).strip()

    tenors = [
        str(row[0].value).strip()
        for row in ws[RANGE_TENORS]
        if row[0].value is not None
    ]
    moneyness_raw = [c.value for c in ws[RANGE_MONEYNESS][0]]
    shift_pctpt = [parse_moneyness_label(x) for x in moneyness_raw]

    vols = [[parse_number(c.value) for c in row] for row in ws[RANGE_NORMAL_VOLS]]

    records = []
    for i, swap_tenor in enumerate(tenors):
        for j, mny_lbl in enumerate(moneyness_raw):
            records.append(dict(
                date=file_date,
                expiry=expiry_label,
                swap_tenor=swap_tenor,
                moneyness_label=(None if mny_lbl is None else str(mny_lbl).strip()),
                shift_pctpt=shift_pctpt[j],
                normal_vol_bp=vols[i][j],
                source_file=source_file,
            ))

    return pd.DataFrame(records)


def extract_discount_curve(wb, file_date: date, source_file: str) -> pd.DataFrame:
    """Extract the discount curve from the 'Zero Curves' sheet."""
    ws = wb[ZERO_CURVE_SHEET]
    START_ROW, END_ROW = 9, 43
    COL_TENOR, COL_DATE, COL_DF = 1, 2, 5

    rows = []
    for r in range(START_ROW, END_ROW + 1):
        tenor = ws.cell(r, COL_TENOR).value
        if tenor in (None, ""):
            continue
        rows.append(dict(
            date=file_date,
            pillar_tenor=str(tenor).strip(),
            pillar_date=parse_excel_date(ws.cell(r, COL_DATE).value),
            discount_factor=parse_number(ws.cell(r, COL_DF).value),
            source_file=source_file,
        ))

    return pd.DataFrame(rows).dropna(subset=["pillar_date", "discount_factor"])


# ======================================================================
# Step 3 — ATMF table (forward swap rates, annuities, PV scales)
# ======================================================================

def compute_atmf_table(
    surface_long: pd.DataFrame,
    curves: pd.DataFrame,
    fixed_freq: int = FIXED_LEG_FREQ_PER_YEAR,
) -> pd.DataFrame:
    """
    Compute ATMF forward swap rates for each (date, expiry, swap_tenor).

    Uses the par-swap-rate formula:
        F = (P(0,E) − P(0,E+T)) / A(E,T)
    where  A = Σ α_i P(0, t_i)  is the fixed-leg annuity.
    """
    nodes = (
        surface_long[["date", "expiry", "swap_tenor"]]
        .drop_duplicates()
        .copy()
    )
    nodes["expiry_years"] = nodes["expiry"].map(tenor_to_years)
    nodes["swap_tenor_years"] = nodes["swap_tenor"].map(tenor_to_years)
    nodes = nodes.dropna(subset=["expiry_years", "swap_tenor_years"])

    out = []
    for d in sorted(nodes["date"].unique()):
        c = curves[curves["date"] == d].copy()
        if c.empty:
            continue

        c["t_years"] = c.apply(
            lambda r: yearfrac_act36525(r["date"], r["pillar_date"]), axis=1,
        )
        c = c.sort_values("t_years")
        tgrid = c["t_years"].to_numpy()
        dfgrid = c["discount_factor"].to_numpy()

        for _, r in nodes[nodes["date"] == d].iterrows():
            E = float(r["expiry_years"])
            T_swap = float(r["swap_tenor_years"])

            P_start = interp_df(tgrid, dfgrid, E)
            P_end = interp_df(tgrid, dfgrid, E + T_swap)

            # Fixed-leg annuity
            n_pay = int(round(T_swap * fixed_freq))
            alpha_j = 1.0 / fixed_freq
            pay_times = E + np.arange(1, n_pay + 1) / fixed_freq
            A = alpha_j * sum(interp_df(tgrid, dfgrid, tt) for tt in pay_times)

            F = (P_start - P_end) / A if A != 0 else np.nan

            out.append(dict(
                date=d,
                expiry=r["expiry"],
                swap_tenor=r["swap_tenor"],
                atmf_fwd_rate=F,
                df_expiry=P_start,
                annuity=A,
                pv_scale=A,
                t_expiry=E,
            ))

    return pd.DataFrame(out)


# ======================================================================
# Step 4 — Build the full surface CSV
# ======================================================================

def build_surface(
    input_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    End-to-end pipeline: read all Excel files → produce enriched surface CSV.

    Returns the merged DataFrame and writes CSVs to ``output_dir``.
    """
    input_dir = input_dir or INPUT_DIR
    output_dir = output_dir or OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("SWPN_*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No SWPN_*.xlsx files found in {input_dir}")

    logger.info("Found %d workbooks in %s", len(files), input_dir)

    surface_all, curve_all = [], []

    for fp in files:
        wb = openpyxl.load_workbook(fp, data_only=True, read_only=True)
        ws = wb["Main"]
        file_date = (
            parse_excel_date(ws[CELL_DATE].value)
            or infer_date_from_filename(fp.name)
        )
        surface_all.append(extract_surface_long(ws, fp.name))
        curve_all.append(extract_discount_curve(wb, file_date, fp.name))
        wb.close()

    surface_long = pd.concat(surface_all, ignore_index=True)
    curves = pd.concat(curve_all, ignore_index=True)

    logger.info("Extracted %d vol points, %d curve pillars", len(surface_long), len(curves))

    atmf = compute_atmf_table(surface_long, curves)

    surface = surface_long.merge(
        atmf, on=["date", "expiry", "swap_tenor"], how="left",
    )

    # Shifts are in percentage points → convert to decimal rate
    surface["shift_decimal"] = surface["shift_pctpt"] / 100.0
    surface["strike_decimal"] = surface["atmf_fwd_rate"] + surface["shift_decimal"]
    surface["strike_pct"] = 100.0 * surface["strike_decimal"]

    # Write outputs
    atmf_path = output_dir / ATMF_CSV
    surface_path = output_dir / SURFACE_CSV
    atmf.to_csv(atmf_path, index=False)
    surface.to_csv(surface_path, index=False)
    logger.info("Wrote %s  (%d rows)", atmf_path.name, len(atmf))
    logger.info("Wrote %s  (%d rows)", surface_path.name, len(surface))

    return surface

