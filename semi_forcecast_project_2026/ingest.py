"""Load raw data into one monthly panel, with timestamped, hashed caches.

Uses real sources when available; otherwise falls
back to a labelled SYNTHETIC panel.

Usage:  python ingest.py [--synthetic] [--refresh]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as C

MANIFEST = C.RAW / "manifest.json"


# --------------------------------------------------------------------------- utils
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path, source: str, **extra) -> None:
    """Log download time and SHA-256 so a run can be reproduced."""
    m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    m[path.name] = dict(source=source, downloaded_utc=datetime.now(timezone.utc).isoformat(),
                        sha256=sha256(path), **extra)
    MANIFEST.write_text(json.dumps(m, indent=2))


def _month_index(s: pd.Series) -> pd.Series:
    s = s.copy()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    return s[~s.index.duplicated(keep="last")].sort_index()


# --------------------------------------------------------------------------- real sources
def fetch_fred(refresh=False) -> pd.DataFrame:
    """Fetch FRED series (needs FRED_API_KEY); cached as CSV and hashed."""
    cache = C.RAW / "fred.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not set")
    from fredapi import Fred

    fred = Fred(api_key=key)
    cols = {name: _month_index(fred.get_series(spec["id"])) for name, spec in C.FRED_SERIES.items()}
    df = pd.DataFrame(cols)
    df.to_csv(cache)
    record(cache, "FRED", series={k: v["id"] for k, v in C.FRED_SERIES.items()})
    return df


def fetch_gscpi(refresh=False) -> pd.Series:
    cache = C.RAW / "gscpi.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0].rename(C.GSCPI)
    import requests

    r = requests.get(C.GSCPI_URL, timeout=30)
    r.raise_for_status()
    xlsx = C.RAW / "gscpi_data.xlsx"
    xlsx.write_bytes(r.content)
    raw = pd.read_excel(xlsx, sheet_name="GSCPI Monthly Data")
    raw = raw.dropna(how="all").iloc[:, :2]
    raw.columns = ["date", C.GSCPI]
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    s = raw.dropna().set_index("date")[C.GSCPI].astype(float)
    s = _month_index(s)
    s.to_csv(cache)
    record(xlsx, "NY Fed GSCPI")
    return s.rename(C.GSCPI)


def load_wsts() -> pd.Series:
    """WSTS/SIA sales have no free API: supply data/raw/wsts_monthly.csv with columns date,chip_sales."""
    p = C.RAW / "wsts_monthly.csv"
    if not p.exists():
        raise FileNotFoundError(f"Put WSTS/SIA monthly sales CSV at {p} (columns: date,{C.TARGET})")
    s = pd.read_csv(p, index_col=0, parse_dates=True)[C.TARGET]
    record(p, "WSTS/SIA (manual)")
    return _month_index(s).rename(C.TARGET)


def fetch_real() -> pd.DataFrame:
    """Join target, FRED and GSCPI; optionally merge comtrade_monthly.csv / company_monthly.csv from data/raw/."""
    df = pd.concat([load_wsts(), fetch_fred(), fetch_gscpi()], axis=1)
    for fname in ("comtrade_monthly.csv", "company_monthly.csv"):
        p = C.RAW / fname
        if p.exists():
            df = df.join(pd.read_csv(p, index_col=0, parse_dates=True))
            record(p, "manual/derived")
    return df.loc[C.START:]


# --------------------------------------------------------------------------- synthetic
def make_synthetic(end="2026-08-01", seed=C.SEED) -> pd.DataFrame:
    """Deterministic fake panel for testing code. Inventories/orders lead sales by 4 months; a 2020-22 shock lifts GSCPI."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(C.START, end, freq="MS")
    n = len(idx)
    t = np.arange(n)
    # latent business cycle (persistent AR(1))
    cyc = np.zeros(n)
    for i in range(1, n):
        cyc[i] = 0.95 * cyc[i - 1] + rng.normal(0, 0.05)
    shock = np.where((idx >= "2020-03-01") & (idx <= "2022-06-01"), 1.0, 0.0)
    shock = pd.Series(shock).rolling(6, min_periods=1, center=True).mean().to_numpy()
    season = 0.04 * np.sin(2 * np.pi * (idx.month - 3) / 12)
    lead = 4  # indicators lead the cycle by this many months
    cyc_lead = np.r_[cyc[lead:], np.zeros(lead)]  # leading indicators see the cycle early
    log_sales = (3.9 + 0.0045 * t + cyc + 0.10 * shock * (1 + 0.3 * np.sin(t / 5))
                 + season + rng.normal(0, 0.012, n))
    sales = np.exp(log_sales)
    df = pd.DataFrame(index=idx)
    df[C.TARGET] = sales
    df["new_orders"] = 100 * np.exp(0.003 * t + cyc_lead + rng.normal(0, 0.015, n))
    df["mfg_sales"] = 100 * np.exp(0.003 * t + 0.6 * cyc + rng.normal(0, 0.01, n))
    df["mfg_inventory"] = df["mfg_sales"] * (1.4 - 0.5 * cyc_lead + 0.3 * shock + rng.normal(0, 0.02, n))
    df["ip_semis"] = 60 * np.exp(0.006 * t + 0.5 * cyc + rng.normal(0, 0.02, n))
    df["ppi_semis"] = 100 * np.exp(-0.001 * t + 0.1 * np.cumsum(rng.normal(0, 0.01, n)) + 0.05 * shock)
    gs = np.zeros(n)
    for i in range(1, n):
        gs[i] = 0.8 * gs[i - 1] + rng.normal(0, 0.25)
    df[C.GSCPI] = gs + 3.2 * shock
    # trade flows, weakly tied to the cycle
    for k, name in enumerate(["trade_us", "trade_tw", "trade_kr", "trade_cn", "trade_jp"]):
        df[name] = 10 * np.exp(0.004 * t + (0.3 + 0.05 * k) * cyc + rng.normal(0, 0.05, n))
    # company signals, noisy
    for name in ["tsmc", "micron", "intel", "nxp"]:
        df[f"{name}_inv_days"] = 90 + 40 * (-cyc_lead) + 15 * shock + rng.normal(0, 6, n)
        df[f"{name}_revenue"] = 5 * np.exp(0.004 * t + 0.4 * cyc + rng.normal(0, 0.08, n))
    df.index.name = "date"
    return df


# --------------------------------------------------------------------------- main
def load_raw(synthetic=False, refresh=False) -> tuple[pd.DataFrame, str]:
    if not synthetic:
        try:
            return fetch_real(), "real"
        except Exception as e:  # noqa: BLE001 - deliberate fallback, reported loudly
            print(f"[ingest] real data unavailable ({e}); falling back to SYNTHETIC data.")
    return make_synthetic(), "synthetic"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    C.RAW.mkdir(parents=True, exist_ok=True)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    df, kind = load_raw(a.synthetic, a.refresh)
    out = C.PROCESSED / "raw_panel.csv"
    df.to_csv(out)
    (C.PROCESSED / "data_kind.txt").write_text(kind)
    print(f"[ingest] {kind} panel: {df.shape} {df.index.min():%Y-%m} -> {df.index.max():%Y-%m} -> {out}")


if __name__ == "__main__":
    main()
