"""Walk-forward evaluation, Diebold-Mariano, regime test, ablations, stress classification, SHAP.
Run: python evaluate.py [--fast]
  * features are release-lag shifted (features.py)
  * training rows satisfy s + h + target_lag <= t, so their targets were public at t
  * imputers/scalers sit inside Pipelines, fit on training data only
  * Optuna tunes on the initial window only
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

import config as C
import features as F
import models as M

LSTM_COLS = ["chip_sales__mom", "new_orders__mom", "ip_semis__mom", "ppi_semis__mom",
             "inv_to_sales__ratio", "book_to_bill__proxy", "gscpi__lvl", "gscpi__mom3",
             "season__sin", "season__cos"]
WARMUP = 48  # rows dropped while lags/z-scores warm up


# --------------------------------------------------------------------------- data
def load_panel():
    raw = pd.read_csv(C.PROCESSED / "raw_panel.csv", index_col=0, parse_dates=True)
    X = F.build_features(raw)
    Xr = F.build_features(raw, regime_flags=True)
    Y = F.build_targets(raw)
    return raw, X, Xr, Y


def cols_without(X: pd.DataFrame, drop_groups=()) -> list[str]:
    return [c for c in X.columns if F.feature_group(c) not in drop_groups]


# --------------------------------------------------------------------------- metrics
def reg_metrics(df: pd.DataFrame) -> dict:
    e = df["y_pred"] - df["y_true"]
    ape = np.abs(np.exp(df["y_pred"]) / np.exp(df["y_true"]) - 1)
    return dict(n=len(df), MAPE=100 * ape.mean(), RMSE=float(np.sqrt((e ** 2).mean())))


def add_mase(tab: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """MASE-style: model MAE divided by seasonal-naive MAE on the same origins (<1 beats it)."""
    out = []
    for (h, m), g in preds.groupby(["h", "model"]):
        sn = preds[(preds.h == h) & (preds.model == "snaive")].set_index("origin")
        g = g.set_index("origin").join(sn["y_pred"].rename("sn"), how="inner")
        mae = (g.y_pred - g.y_true).abs().mean()
        mae_sn = (g.sn - g.y_true).abs().mean()
        out.append(dict(h=h, model=m, MASE=mae / mae_sn))
    return tab.merge(pd.DataFrame(out), on=["h", "model"], how="left")


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Diebold-Mariano test on squared error (Newey-West variance, Harvey fix). Negative => model 1 is better."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    dm = d - d.mean()
    lrv = (dm @ dm) / n
    for k in range(1, h):
        lrv += 2 * (1 - k / h) * (dm[k:] @ dm[:-k]) / n
    if lrv <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(lrv / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * (1 - stats.t.cdf(abs(stat), n - 1)))


# --------------------------------------------------------------------------- walk-forward (regression)
def run_walk_forward(raw, X, Xr, Y, *, origin_start, refit_every=3, stat_refit_every=12,
                     include=None, drop_groups=(), tuned=None, horizons=C.HORIZONS,
                     verbose=True) -> pd.DataFrame:
    """Expanding-window walk-forward: for each origin, fit on past data only and predict. Returns one row per origin/horizon/model."""
    idx = raw.index
    ls = np.log(raw[C.TARGET])
    include = set(include or ["naive", "snaive", "ets", "sarima", "ridge", "lgbm", "lgbm_regime",
                              "rf", "lstm", "ens_avg", "ens_stack"])
    first = WARMUP
    base_cols = cols_without(X, drop_groups)
    reg_cols = cols_without(Xr, drop_groups)
    rows = []
    for h in horizons:
        yh = Y[f"y{h}"]
        base = Y["log_sales_now"]          # models predict change from last known log sales (trees can't extrapolate a trend)
        dh = yh - base
        origins = [i for i in range(len(idx)) if idx[i] >= pd.Timestamp(origin_start) and not np.isnan(yh.iloc[i])]
        fitted, lstm_m, stat_m = {}, None, {}
        hist = []  # past out-of-sample preds, used to fit stacking weights
        for k, i in enumerate(origins):
            last_train = i - (h + C.TARGET_LAG)           # newest row whose target was public at origin i
            tr = slice(first, last_train + 1)
            refit = (k % refit_every == 0)
            y_tr = dh.iloc[tr]
            preds = {}
            # naive baselines
            preds["naive"] = ls.iloc[i - C.TARGET_LAG]
            preds["snaive"] = ls.iloc[i + h - 12]
            # ETS/SARIMA on history known at i
            y_hist = ls.iloc[: i - C.TARGET_LAG + 1]
            for nm in ("ets", "sarima"):
                if nm in include:
                    if k % stat_refit_every == 0 or nm not in stat_m:
                        stat_m[nm] = M.StatForecaster(nm).fit(y_hist)
                    preds[nm] = stat_m[nm].forecast(y_hist, h + C.TARGET_LAG)[-1]
            # feature-based models
            for nm, XX, cols in (("ridge", X, base_cols), ("lgbm", X, base_cols),
                                 ("rf", X, base_cols), ("lgbm_regime", Xr, reg_cols)):
                if nm not in include:
                    continue
                if refit or nm not in fitted:
                    mdl = M.make_ridge() if nm == "ridge" else M.make_rf() if nm == "rf" \
                        else M.make_lgbm((tuned or {}).get(h))
                    mdl.fit(XX.iloc[tr][cols].to_numpy() if nm != "ridge" else XX.iloc[tr][cols].to_numpy(),
                            y_tr.to_numpy())
                    fitted[nm] = (mdl, cols)
                mdl, cc = fitted[nm]
                preds[nm] = float(mdl.predict(XX.iloc[[i]][cc].to_numpy())[0]) + base.iloc[i]
            # LSTM (only if torch is installed)
            if "lstm" in include and M.HAS_TORCH:
                lc = [c for c in LSTM_COLS if c in X.columns]
                if refit and k % (2 * refit_every) == 0 or lstm_m is None:
                    lstm_m = M.LSTMForecaster().fit(X.iloc[tr][lc], y_tr)
                preds["lstm"] = lstm_m.predict_last(X.iloc[: i + 1][lc]) + base.iloc[i]
            # ensembles: average, and stacked weights from matured past predictions
            comp = [m for m in ("sarima", "lgbm", "lstm") if m in preds]
            if "ens_avg" in include and comp:
                preds["ens_avg"] = float(np.mean([preds[m] for m in comp]))
            if "ens_stack" in include and comp:
                matured = [(p, d) for p, d in hist if p + h + C.TARGET_LAG <= i]
                if len(matured) >= 24:
                    P = np.array([[d[m] for m in comp] for _, d in matured])
                    yy = np.array([d["_y"] for _, d in matured])
                    w = M.stacked_weights(P, yy)
                    preds["ens_stack"] = float(np.dot(w, [preds[m] for m in comp]))
                else:
                    preds["ens_stack"] = preds["ens_avg"]
            hist.append((i, {**{m: preds[m] for m in comp}, "_y": yh.iloc[i]}))
            for m, p in preds.items():
                rows.append(dict(origin=idx[i], h=h, model=m, y_true=yh.iloc[i], y_pred=p))
        if verbose:
            print(f"[eval] h={h}: {len(origins)} origins done")
    return pd.DataFrame(rows)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    rows = [dict(h=h, model=m, **reg_metrics(g)) for (h, m), g in preds.groupby(["h", "model"])]
    return add_mase(pd.DataFrame(rows), preds)


def dm_table(preds: pd.DataFrame, baselines=("naive", "snaive", "ets", "sarima", "ridge")) -> pd.DataFrame:
    rows = []
    for h, g in preds.groupby("h"):
        piv = g.pivot(index="origin", columns="model", values="y_pred")
        yt = g.drop_duplicates("origin").set_index("origin")["y_true"].reindex(piv.index)
        err = piv.sub(yt, axis=0)
        bl = [b for b in baselines if b in err]
        best = min(bl, key=lambda b: (err[b] ** 2).mean())
        for m in err.columns:
            if m == best:
                continue
            d = err[[m, best]].dropna()
            s, p = dm_test(d[m].to_numpy(), d[best].to_numpy(), h)
            rows.append(dict(h=h, model=m, vs=best, dm_stat=s, p_value=p,
                             rmse_ratio=np.sqrt((d[m] ** 2).mean() / (d[best] ** 2).mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- regime analysis
def period_of(ts: pd.Timestamp) -> str:
    if ts < pd.Timestamp(C.SHOCK[0]):
        return "calm_pre2020"
    return "shock_2020_22" if ts <= pd.Timestamp(C.SHOCK[1]) else "post_2023"


def regime_table(wf: pd.DataFrame, frozen: pd.DataFrame) -> pd.DataFrame:
    """RMSE by period for the walk-forward and for a model frozen at 2019. calm = 2015-19 walk-forward; degradation = RMSE / calm RMSE."""
    rows = []
    for name, df in (("walk_forward", wf), ("frozen_2019", frozen)):
        df = df.assign(period=df["origin"].map(period_of))
        for (h, m, p), g in df.groupby(["h", "model", "period"]):
            rows.append(dict(scheme=name, h=h, model=m, period=p, **reg_metrics(g)))
    t = pd.DataFrame(rows)
    calm = t[(t.scheme == "walk_forward") & (t.period == "calm_pre2020")] \
        .set_index(["h", "model"])["RMSE"].rename("calm_rmse")
    t = t.join(calm, on=["h", "model"])
    t["degradation_x"] = t["RMSE"] / t["calm_rmse"]
    return t


# --------------------------------------------------------------------------- ablations
def ablation(raw, X, Xr, Y, tuned, fast) -> pd.DataFrame:
    rows = []
    for h in (3, 6):
        base = None
        for drop in [(), ("trade",), ("company",), ("macro",)]:
            p = run_walk_forward(raw, X, Xr, Y, origin_start="2015-01-01",
                                 refit_every=6 if fast else 3, include={"snaive", "lgbm"},
                                 drop_groups=drop, tuned=tuned, horizons=(h,), verbose=False)
            r = reg_metrics(p[p.model == "lgbm"])["RMSE"]
            base = r if base is None else base
            rows.append(dict(h=h, dropped="none" if not drop else drop[0], RMSE=r,
                             delta_vs_full=r - base, pct_change=100 * (r / base - 1)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- classification
def run_stress(raw, X, Y, refit_every=3, origin_start="2015-01-01") -> pd.DataFrame:
    idx = raw.index
    cols = cols_without(X)
    rows = []
    for h in C.HORIZONS:
        yh = Y[f"stress{h}"]
        origins = [i for i in range(len(idx)) if idx[i] >= pd.Timestamp(origin_start) and not np.isnan(yh.iloc[i])]
        mdl = pers = None
        for k, i in enumerate(origins):
            last_train = i - (h + C.GSCPI_LAG)
            tr = slice(WARMUP, last_train + 1)
            ytr = yh.iloc[tr].to_numpy()
            if k % refit_every == 0 or mdl is None:
                ok = len(np.unique(ytr)) == 2
                mdl = M.make_lgbm_clf().fit(X.iloc[tr][cols].to_numpy(), ytr) if ok else float(ytr.mean())
                pc = [c for c in ("gscpi__lvl", "gscpi__mom3") if c in X.columns]
                pers = M.make_logit_persistence().fit(X.iloc[tr][pc].to_numpy(), ytr) if ok else float(ytr.mean())
            p_gb = mdl.predict_proba(X.iloc[[i]][cols].to_numpy())[0, 1] if hasattr(mdl, "predict_proba") else mdl
            p_lg = pers.predict_proba(X.iloc[[i]][pc].to_numpy())[0, 1] if hasattr(pers, "predict_proba") else pers
            for nm, p in (("lgbm_clf", p_gb), ("logit_persistence", p_lg)):
                rows.append(dict(origin=idx[i], h=h, model=nm, y_true=yh.iloc[i], p=p))
    return pd.DataFrame(rows)


def stress_metrics(sp: pd.DataFrame, raw: pd.DataFrame, thr=0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, lead_rows = [], []
    g = raw[C.GSCPI]
    stressed = (g > C.STRESS_SD)
    onsets = [t for t in g.index[1:] if stressed[t] and not stressed.shift(1)[t]]
    for (h, m), d in sp.groupby(["h", "model"]):
        y, p = d.y_true.to_numpy(), d.p.to_numpy()
        pred = (p >= thr).astype(int)
        rows.append(dict(h=h, model=m, n=len(d), positives=int(y.sum()),
                         precision=precision_score(y, pred, zero_division=0),
                         recall=recall_score(y, pred, zero_division=0),
                         F1=f1_score(y, pred, zero_division=0),
                         PR_AUC=average_precision_score(y, p) if y.sum() > 0 else np.nan))
        d = d.set_index("origin")
        for o in onsets:
            if o < d.index.min():
                continue
            win = d[(d.index >= o - pd.DateOffset(months=12)) & (d.index < o) & (d.p >= thr)]
            lead = (o.year - win.index[0].year) * 12 + (o.month - win.index[0].month) if len(win) else np.nan
            lead_rows.append(dict(h=h, model=m, episode_onset=o.date(), first_warning_lead_months=lead,
                                  meets_2m_requirement=bool(lead >= 2) if lead == lead else False))
    return pd.DataFrame(rows), pd.DataFrame(lead_rows)


# --------------------------------------------------------------------------- SHAP
def shap_analysis(raw, X, Y, tuned, outdir=C.FIGURES, h=6) -> pd.DataFrame:
    """Mean |SHAP| of a full-sample LightGBM, calm vs shock rows (in-sample, so descriptive only)."""
    import lightgbm as lgb
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = cols_without(X)
    lab = Y[f"y{h}"].dropna().index
    lab = lab[WARMUP:]
    mdl = M.make_lgbm((tuned or {}).get(h)).fit(X.loc[lab, cols], Y.loc[lab, f"y{h}"] - Y.loc[lab, "log_sales_now"])
    contrib = mdl.predict(X.loc[lab, cols], pred_contrib=True)[:, :-1]
    S = pd.DataFrame(contrib, index=lab, columns=cols)
    calm = S[S.index < C.SHOCK[0]].abs().mean()
    shock = S[(S.index >= C.SHOCK[0]) & (S.index <= C.SHOCK[1])].abs().mean()
    tab = pd.DataFrame({"mean_abs_shap_calm": calm, "mean_abs_shap_shock": shock}) \
        .assign(overall=S.abs().mean()).sort_values("overall", ascending=False)
    outdir.mkdir(parents=True, exist_ok=True)
    top = tab.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(top))
    ax.barh(y - 0.2, top.mean_abs_shap_calm, 0.4, label="calm (pre-2020)")
    ax.barh(y + 0.2, top.mean_abs_shap_shock, 0.4, label="shock (2020-22)")
    ax.set_yticks(y, top.index, fontsize=7)
    ax.set_xlabel("mean |SHAP| (log-sales units)")
    ax.set_title(f"Drivers of {h}-month forecast: calm vs shock")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "shap_calm_vs_shock.png", dpi=150)
    plt.close(fig)
    try:  # standard SHAP plots if the package is installed
        import shap
        shap.summary_plot(contrib, X.loc[lab, cols], show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(outdir / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        for f in tab.index[:2]:
            shap.dependence_plot(f, contrib, X.loc[lab, cols], show=False)
            plt.savefig(outdir / f"shap_dependence_{f.replace('__', '_')}.png", dpi=150, bbox_inches="tight")
            plt.close()
    except Exception as e:  # noqa: BLE001
        print(f"[shap] summary/dependence plots skipped: {e}")
    return tab


# --------------------------------------------------------------------------- figures
def plot_forecasts(preds, outdir=C.FIGURES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True, exist_ok=True)
    g = preds[preds.h == 6]
    fig, ax = plt.subplots(figsize=(9, 4))
    t = g[g.model == "lgbm"].set_index("origin")
    ax.plot(t.index + pd.DateOffset(months=6), np.exp(t.y_true), "k", label="actual")
    for m in ("snaive", "sarima", "lgbm", "ens_avg"):
        d = g[g.model == m].set_index("origin")
        if len(d):
            ax.plot(d.index + pd.DateOffset(months=6), np.exp(d.y_pred), label=m, alpha=.8)
    ax.axvspan(pd.Timestamp(C.SHOCK[0]), pd.Timestamp(C.SHOCK[1]), color="grey", alpha=.15)
    ax.set_title("6-month-ahead forecasts (walk-forward)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "forecasts_h6.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="fewer Optuna trials / less frequent refits")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--skip-ablation", action="store_true")
    a = ap.parse_args(argv)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    raw, X, Xr, Y = load_panel()
    kind = (C.PROCESSED / "data_kind.txt").read_text() if (C.PROCESSED / "data_kind.txt").exists() else "unknown"
    n_trials = a.trials or (5 if a.fast else 40)
    refit = 6 if a.fast else 3

    # tune once per horizon, on the initial window only
    tuned = {}
    init_end = raw.index.get_indexer([pd.Timestamp(C.TRAIN_START_END)], method="pad")[0]
    for h in C.HORIZONS:
        tr = slice(WARMUP, init_end - (h + C.TARGET_LAG) + 1)
        tuned[h] = M.tune_lgbm(X.iloc[tr][cols_without(X)], (Y[f"y{h}"] - Y["log_sales_now"]).iloc[tr], n_trials)
        print(f"[tune] h={h} best={tuned[h]}")
    (C.RESULTS / "best_params.json").write_text(json.dumps({str(k): v for k, v in tuned.items()}, indent=2))

    start = pd.Timestamp(C.TRAIN_START_END) + pd.DateOffset(months=1)
    wf = run_walk_forward(raw, X, Xr, Y, origin_start=start, refit_every=refit, tuned=tuned)
    wf.to_csv(C.RESULTS / "predictions_walk_forward.csv", index=False)
    tab = summarize(wf)
    tab.to_csv(C.RESULTS / "regression_results.csv", index=False)
    dm_table(wf).to_csv(C.RESULTS / "diebold_mariano.csv", index=False)

    frozen = run_walk_forward(raw, X, Xr, Y, origin_start=C.SHOCK[0], refit_every=10 ** 6,
                              stat_refit_every=10 ** 6, tuned=tuned,
                              include={"naive", "snaive", "ets", "sarima", "ridge", "lgbm", "lgbm_regime", "rf"})
    rt = regime_table(wf, frozen)
    rt.to_csv(C.RESULTS / "regime_test.csv", index=False)

    if not a.skip_ablation:
        ablation(raw, X, Xr, Y, tuned, a.fast).to_csv(C.RESULTS / "ablation.csv", index=False)

    sp = run_stress(raw, X, Y, refit_every=refit)
    sm, lead = stress_metrics(sp, raw)
    sm.to_csv(C.RESULTS / "stress_classification.csv", index=False)
    lead.to_csv(C.RESULTS / "stress_lead_times.csv", index=False)
    sp.to_csv(C.RESULTS / "predictions_stress.csv", index=False)

    shap_analysis(raw, X, Y, tuned).to_csv(C.RESULTS / "shap_importance.csv")
    plot_forecasts(wf)
    (C.RESULTS / "run_info.json").write_text(json.dumps(dict(data_kind=kind, n_trials=n_trials,
                                                           refit_every=refit, fast=a.fast), indent=2))
    pd.set_option("display.width", 160)
    print(f"\n[eval] data kind: {kind}\n")
    print(tab.pivot(index="model", columns="h", values="RMSE").round(4))
    print("\n[eval] done ->", C.RESULTS)


if __name__ == "__main__":
    main()
