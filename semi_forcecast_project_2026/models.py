"""Model builders.

Baselines: ETS, SARIMA (small AIC grid), ridge. ML: LightGBM (one per horizon), random forest.
DL: small LSTM (optional, needs torch). Ensembles: average and non-negative stacking.
Imputers/scalers sit inside Pipelines so they only see training data.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:  # noqa: BLE001
    HAS_TORCH = False


# --------------------------------------------------------------------------- sklearn-style models
def make_ridge():
    return GridSearchCV(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()),
        {"ridge__alpha": [1, 10, 100, 1000]}, cv=TimeSeriesSplit(4),
        scoring="neg_mean_squared_error")


def make_lgbm(params: dict | None = None):
    import lightgbm as lgb
    p = dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=10,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
             random_state=C.SEED, verbose=-1)
    p.update(params or {})
    return lgb.LGBMRegressor(**p)


def make_rf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(300, min_samples_leaf=3, max_features=0.33,
                                               n_jobs=-1, random_state=C.SEED))


def make_lgbm_clf(params: dict | None = None):
    import lightgbm as lgb
    p = dict(n_estimators=200, learning_rate=0.03, num_leaves=6, min_child_samples=8,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
             random_state=C.SEED, verbose=-1)
    p.update(params or {})
    return lgb.LGBMClassifier(**p)


def make_logit_persistence():
    """Simple stress baseline: logistic regression on current GSCPI level and momentum."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=500))


def tune_lgbm(X: pd.DataFrame, y: pd.Series, n_trials: int = 30) -> dict:
    """Optuna search with time-series CV; call only on the initial training window to avoid test leakage."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xv, yv = X.to_numpy(), y.to_numpy()
    tscv = TimeSeriesSplit(4)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, step=100),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 4, 16),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 30),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 0.9),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 30, log=True),
        )
        errs = []
        for tr, va in tscv.split(Xv):
            m = make_lgbm(params).fit(Xv[tr], yv[tr])
            errs.append(np.mean((m.predict(Xv[va]) - yv[va]) ** 2))
        return float(np.mean(errs))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


# --------------------------------------------------------------------------- statistical baselines
def _sarima_grid():
    return [((1, 1, 1), (0, 1, 1, 12)), ((1, 1, 0), (0, 1, 1, 12)),
            ((0, 1, 1), (0, 1, 1, 12)), ((2, 1, 0), (1, 1, 0, 12))]


class StatForecaster:
    """ETS/SARIMA on log sales. Refit occasionally; in between, reuse fitted parameters on the longer history (cheap, no look-ahead)."""

    def __init__(self, kind: str):
        assert kind in ("ets", "sarima")
        self.kind, self.res, self.spec = kind, None, None

    def fit(self, y: pd.Series):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        y = y.asfreq("MS")
        if self.kind == "ets":
            self.res = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                            seasonal_periods=12).fit()
        else:
            best = None
            for order, sorder in _sarima_grid():
                try:
                    r = SARIMAX(y, order=order, seasonal_order=sorder).fit(disp=False)
                    if best is None or r.aic < best[0]:
                        best = (r.aic, r, (order, sorder))
                except Exception:  # noqa: BLE001
                    continue
            _, self.res, self.spec = best
        return self

    def forecast(self, y_hist: pd.Series, steps: int) -> np.ndarray:
        """Forecast `steps` months ahead from the given history, without refitting."""
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        y_hist = y_hist.asfreq("MS")
        if self.kind == "ets":
            p = self.res.params
            m = ExponentialSmoothing(y_hist, trend="add", damped_trend=True, seasonal="add",
                                     seasonal_periods=12)
            r = m.fit(smoothing_level=p["smoothing_level"], smoothing_trend=p["smoothing_trend"],
                      smoothing_seasonal=p["smoothing_seasonal"], damping_trend=p["damping_trend"],
                      optimized=False)
            return np.asarray(r.forecast(steps))
        r = self.res.apply(y_hist, refit=False)
        return np.asarray(r.forecast(steps))


# --------------------------------------------------------------------------- deep learning
if HAS_TORCH:
    class _LSTM(nn.Module):
        def __init__(self, n_in, hidden=16):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.out(self.drop(o[:, -1])).squeeze(-1)


class LSTMForecaster:
    """Small LSTM on a `window`-month feature sequence. Scales with training stats; early-stops on the last 15% of training data."""

    def __init__(self, window=12, hidden=16, epochs=80, seed=C.SEED):
        self.window, self.hidden, self.epochs, self.seed = window, hidden, epochs, seed

    def _seqs(self, X: np.ndarray):
        w = self.window
        return np.stack([X[i - w + 1:i + 1] for i in range(w - 1, len(X))])

    def fit(self, X: pd.DataFrame, y: pd.Series):
        torch.manual_seed(self.seed)
        self.cols = list(X.columns)
        self.imp = SimpleImputer(strategy="median").fit(X)
        self.sc = StandardScaler().fit(self.imp.transform(X))
        Z = self.sc.transform(self.imp.transform(X))
        self.ym, self.ys = y.mean(), y.std() + 1e-9
        S = self._seqs(Z)
        t = ((y.to_numpy() - self.ym) / self.ys)[self.window - 1:]
        S, t = torch.tensor(S, dtype=torch.float32), torch.tensor(t, dtype=torch.float32)
        n_val = max(5, int(0.15 * len(S)))
        self.m = _LSTM(S.shape[2], self.hidden)
        opt = torch.optim.Adam(self.m.parameters(), 1e-2, weight_decay=1e-3)
        best, best_state, bad = 1e9, None, 0
        for _ in range(self.epochs):
            self.m.train()
            opt.zero_grad()
            loss = ((self.m(S[:-n_val]) - t[:-n_val]) ** 2).mean()
            loss.backward()
            opt.step()
            self.m.eval()
            with torch.no_grad():
                v = ((self.m(S[-n_val:]) - t[-n_val:]) ** 2).mean().item()
            if v < best:
                best, bad = v, 0
                best_state = {k: x.clone() for k, x in self.m.state_dict().items()}
            else:
                bad += 1
                if bad >= 10:
                    break
        self.m.load_state_dict(best_state)
        return self

    def predict_last(self, X_hist: pd.DataFrame) -> float:
        """Predict for the last row of X_hist (needs at least `window` rows)."""
        Z = self.sc.transform(self.imp.transform(X_hist[self.cols]))
        s = torch.tensor(Z[-self.window:][None], dtype=torch.float32)
        self.m.eval()
        with torch.no_grad():
            return float(self.m(s).item() * self.ys + self.ym)


# --------------------------------------------------------------------------- ensembling
def stacked_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-negative weights (sum to 1) that best combine past out-of-sample predictions P (n x k)."""
    w, _ = nnls(P, y)
    return w / w.sum() if w.sum() > 0 else np.full(P.shape[1], 1 / P.shape[1])
