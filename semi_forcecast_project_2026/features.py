"""Build features and targets.

Each row is a forecast origin t. A series with release lag L is shifted by L months, so row t
holds only what was public at t. Target = log chip sales in month t+h. Rolling stats use past data only.

Usage:  python features.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

COMPANY_PREFIXES = ("tsmc", "micron", "intel", "nxp")
LEVEL_SERIES_LOG = True  # log positive level series


def release_lag(col: str) -> int:
    if col == C.TARGET:
        return C.TARGET_LAG
    if col == C.GSCPI:
        return C.GSCPI_LAG
    if col in C.FRED_SERIES:
        return C.FRED_SERIES[col]["lag"]
    return 2  # conservative default for trade/company data


def feature_group(col: str) -> str:
    base = col.split("__")[0]
    if base.startswith("trade_"):
        return "trade"
    if base.startswith(COMPANY_PREFIXES):
        return "company"
    if base in (C.TARGET, "season", "regime") or base.startswith(("month_", "regime_")):
        return "core"
    return "macro"


def _slope(x: np.ndarray) -> float:
    n = len(x)
    if np.isnan(x).any():
        return np.nan
    t = np.arange(n) - (n - 1) / 2
    return float((t * (x - x.mean())).sum() / (t ** 2).sum())


def shift_by_release(raw: pd.DataFrame) -> pd.DataFrame:
    """Row t gets the value for month t-lag, i.e. what was known at t (prevents leakage)."""
    return pd.DataFrame({c: raw[c].shift(release_lag(c)) for c in raw.columns})


def build_features(raw: pd.DataFrame, regime_flags: bool = False) -> pd.DataFrame:
    avail = shift_by_release(raw)
    feats: dict[str, pd.Series] = {}

    for c in avail.columns:
        s = avail[c]
        if c == C.GSCPI:
            lvl = s                               # GSCPI is already in SD units
            feats[f"{c}__lvl"] = lvl
            feats[f"{c}__mom3"] = lvl.diff(3)    # 3-month momentum
            base = lvl
        else:
            lg = np.log(s.where(s > 0))
            feats[f"{c}__yoy"] = lg.diff(12)
            base = lg.diff(1)                     # month-on-month growth
            feats[f"{c}__mom"] = base
        for L in C.LAGS:
            feats[f"{c}__lag{L}"] = base.shift(L)
        for w in C.ROLL_WINDOWS:
            r = base.rolling(w)
            feats[f"{c}__rmean{w}"] = r.mean()
            feats[f"{c}__rstd{w}"] = r.std()
            if w >= 6:
                feats[f"{c}__rslope{w}"] = base.rolling(w).apply(_slope, raw=True)
        # z-score vs trailing 36 months
        m, sd = base.rolling(36).mean(), base.rolling(36).std()
        feats[f"{c}__z36"] = (base - m) / sd.replace(0, np.nan)

    # ratios, using release-aligned values
    if {"mfg_inventory", "mfg_sales"} <= set(avail.columns):
        feats["inv_to_sales__ratio"] = avail["mfg_inventory"] / avail["mfg_sales"]
        feats["inv_to_sales__chg3"] = feats["inv_to_sales__ratio"].diff(3)
    if {"new_orders", "mfg_sales"} <= set(avail.columns):
        feats["book_to_bill__proxy"] = avail["new_orders"] / avail["mfg_sales"]
    # growth spreads between trade partners
    tr = [c for c in avail.columns if c.startswith("trade_")]
    if len(tr) >= 2:
        g = {c: np.log(avail[c].where(avail[c] > 0)).diff(12) for c in tr}
        feats["trade_spread__cn_minus_us"] = g.get("trade_cn", 0) - g.get("trade_us", 0)
        feats["trade_spread__tw_minus_kr"] = g.get("trade_tw", 0) - g.get("trade_kr", 0)

    X = pd.DataFrame(feats, index=raw.index)

    # month-of-year Fourier terms
    m = raw.index.month
    X["season__sin"] = np.sin(2 * np.pi * m / 12)
    X["season__cos"] = np.cos(2 * np.pi * m / 12)

    if regime_flags:  # only for the regime ablation
        X["regime__pre2020"] = (raw.index < C.SHOCK[0]).astype(int)
        X["regime__shock"] = ((raw.index >= C.SHOCK[0]) & (raw.index <= C.SHOCK[1])).astype(int)
        X["regime__post"] = (raw.index > C.SHOCK[1]).astype(int)
    return X.replace([np.inf, -np.inf], np.nan)


def build_targets(raw: pd.DataFrame, stress_sd: float = C.STRESS_SD) -> pd.DataFrame:
    """y{h} = log sales at t+h; stress{h} = 1 if GSCPI > stress_sd in every one of the next h months."""
    out = {}
    ls = np.log(raw[C.TARGET])
    g = raw[C.GSCPI]
    for h in C.HORIZONS:
        out[f"y{h}"] = ls.shift(-h)
        fwd = pd.concat([g.shift(-k) for k in range(1, h + 1)], axis=1)
        stress = (fwd > stress_sd).all(axis=1).astype(float)
        stress[fwd.isna().any(axis=1)] = np.nan
        out[f"stress{h}"] = stress
    out["log_sales_now"] = ls.shift(C.TARGET_LAG)  # last known log sales (released with a lag)
    return pd.DataFrame(out, index=raw.index)


def stress_sensitivity(raw: pd.DataFrame) -> pd.DataFrame:
    """Stress-label frequency per threshold and horizon, to justify the 1.0 SD choice."""
    rows = []
    for th in C.STRESS_SENSITIVITY:
        t = build_targets(raw, th)
        rows.append({"threshold_sd": th, **{f"h{h}_pos_rate": t[f"stress{h}"].mean() for h in C.HORIZONS},
                     **{f"h{h}_n_pos": int(t[f"stress{h}"].sum()) for h in C.HORIZONS}})
    return pd.DataFrame(rows)


def main():
    raw = pd.read_csv(C.PROCESSED / "raw_panel.csv", index_col=0, parse_dates=True)
    X = build_features(raw)
    Y = build_targets(raw)
    panel = X.join(Y)
    panel.to_csv(C.PROCESSED / "panel.csv")
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    sens = stress_sensitivity(raw)
    sens.to_csv(C.RESULTS / "stress_threshold_sensitivity.csv", index=False)
    print(f"[features] panel {panel.shape}\n{sens.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
