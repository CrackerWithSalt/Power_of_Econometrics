
"""ARMA / ARIMAX mean-forecast race: EURO STOXX Banks (SX7E).

Forecasts the h-day bank return with an ARMA model (no outside variables) and an
ARIMAX model (spread change + VSTOXX), on an expanding window, against two naive
benchmarks (zero and historical mean). Scores them with RMSE / MAE, loss ratios
and Diebold-Mariano tests.

Uses the same data loader and DM test as OLS_model.py, so the sample, the
calendar and the forecast origins match the OLS race.

Typical use from the app:
    df   = load_data(file_name)
    sel  = select_orders(df)                         # training sample only
    ins  = insample_fit(df, sel["orders"])           # estimates + residual diagnostics
    fc   = build_forecast_table(df, sel["orders"])   # slow: refits every day
    fc_w = slice_eval(fc, n_eval)                    # fast: change window length
    board = scoreboard(fc_w, h)
    dm    = dm_table(fc_w, h)
"""
import os
import warnings
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

from OLS_model import load_data, freq_cfg, out_dir, FILE_NAME, TRAIN_END, FREQ
from forecast_tests import dm_test, dm_lags

# ============================================================================
# CONFIG
# ============================================================================
OUTPUT_DIR = "arima_output"
HORIZONS = [1, 5]   # daily default; run_all uses the horizons of its frequency
PREDICTORS = ["spread_change_bps", "VSTOXX"]  # same as the OLS baseline
MAX_ORDER = 2  # AR and MA orders tried: 0, 1, 2
MIN_TRAIN = 500  # smallest estimation sample allowed (daily; weekly: see OLS_model.FREQS)
# How outside variables are assumed to behave on forecast days 2..h
# (day 1 uses the real values known at the origin).
FUTURE_RULE = {"spread_change_bps": "zero", "VSTOXX": "last"}  # "zero" or "last"
MODEL_NAMES = ["arma", "arimax"]
BENCHMARKS = ["zero", "mean"]


# ============================================================================
# DATA
# ============================================================================
def prepare_data(df: pd.DataFrame, predictors: list = PREDICTORS) -> pd.DataFrame:
    """Keep the return and the predictors; drop rows where any of them is missing.

    `df` comes from OLS_model.load_data (SX7E calendar, past-only forward fill),
    so there are no multi-day returns. With the default 'ffill' policy only the
    first row is dropped.
    """
    cols = ["bank_return"] + list(predictors)
    out = df[cols].dropna()
    dropped = len(df) - len(out)
    if dropped > 1:
        warnings.warn(f"{dropped} rows dropped for missing values; the one-day "
                      "delay of the predictors then skips those days. Use "
                      "MISSING_POLICY='ffill' in OLS_model for a clean calendar.")
    return out


def _arrays(data: pd.DataFrame, predictors: list):
    """Return series, predictors at t, and predictors delayed one day (row t = t-1)."""
    r = data["bank_return"].to_numpy()
    X = data[predictors].to_numpy()
    X_lag = np.vstack([np.full((1, X.shape[1]), np.nan), X[:-1]])
    return r, X, X_lag


# ============================================================================
# STEP 1: STATIONARITY + ORDER SELECTION (training data only)
# ============================================================================
def adf_table(df: pd.DataFrame, train_end: str = TRAIN_END,
              predictors: list = PREDICTORS) -> pd.DataFrame:
    """ADF p-values on the training sample (below 0.05 = looks stationary)."""
    data = prepare_data(df, predictors).loc[:pd.Timestamp(train_end)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = [{"variable": c, "adf_p": adfuller(data[c])[1]}
                for c in ["bank_return"] + list(predictors)]
    return pd.DataFrame(rows).set_index("variable")


def select_orders(df: pd.DataFrame, train_end: str = TRAIN_END,
                  predictors: list = PREDICTORS, max_order: int = MAX_ORDER,
                  min_train: int = MIN_TRAIN) -> dict:
    """Choose (p, q) for ARMA and ARIMAX by BIC on the training sample ONLY.

    (0, 0) is excluded from the choice: it is just a constant, which the 'mean'
    benchmark already is. Returns {"orders", "bic_table", "adf"}.
    """
    data = prepare_data(df, predictors)
    r, _, X_lag = _arrays(data, predictors)
    last_train = data.index.searchsorted(pd.Timestamp(train_end), side="right") - 1
    if last_train + 1 < min_train:
        raise ValueError("Training end leaves too few training observations.")
    y = r[1:last_train + 1]
    x = X_lag[1:last_train + 1]

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in MODEL_NAMES:
            for p in range(max_order + 1):
                for q in range(max_order + 1):
                    m = ARIMA(y, exog=x if name == "arimax" else None,
                              order=(p, 0, q), trend="c")
                    rows.append({"model": name, "p": p, "q": q, "BIC": m.fit().bic})
    bic_table = pd.DataFrame(rows)

    with_terms = bic_table[bic_table["p"] + bic_table["q"] >= 1]
    orders = {}
    for name in MODEL_NAMES:
        best = with_terms[with_terms["model"] == name].sort_values("BIC").iloc[0]
        orders[name] = (int(best["p"]), int(best["q"]))
    return {"orders": orders, "bic_table": bic_table,
            "adf": adf_table(df, train_end, predictors)}


def insample_fit(df: pd.DataFrame, orders: dict, train_end: str = TRAIN_END,
                 predictors: list = PREDICTORS) -> dict:
    """Fit the chosen ARMA and ARIMAX orders on the training sample ONLY and
    return their estimation output and residual diagnostics (report section 3.2).

    coef:        coefficient, standard error, z and p-value of every parameter
                 (maximum-likelihood standard errors, which assume constant variance)
    diagnostics: Ljung-Box(10) on the residuals (autocorrelation left?) and on the
                 squared residuals, ARCH-LM(5) (volatility clustering?) and
                 Jarque-Bera with skewness and kurtosis (normal shocks?), plus
                 n, log-likelihood, AIC and BIC.
    Nothing here is used by the forecasts: those re-estimate at every origin.
    """
    data = prepare_data(df, predictors)
    r, _, X_lag = _arrays(data, predictors)
    last_train = data.index.searchsorted(pd.Timestamp(train_end), side="right") - 1
    y = r[1:last_train + 1]
    x = X_lag[1:last_train + 1]
    names_x = {f"x{i + 1}": p for i, p in enumerate(predictors)}

    coef_rows, diag_rows = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in MODEL_NAMES:
            p, q = orders[name]
            fit = ARIMA(y, exog=x if name == "arimax" else None,
                        order=(p, 0, q), trend="c").fit()
            for par, c, se, z, pv in zip(fit.model.param_names, fit.params, fit.bse,
                                         fit.tvalues, fit.pvalues):
                coef_rows.append({"model": name, "order": f"({p},{q})",
                                  "parameter": names_x.get(par, par),
                                  "coef": c, "se": se, "z": z, "p_value": pv})
            e = np.asarray(fit.resid)
            lb = acorr_ljungbox(e, lags=[10])
            lb2 = acorr_ljungbox(e ** 2, lags=[10])
            lm, lm_p, _, _ = het_arch(e, nlags=5)
            jb, jb_p = stats.jarque_bera(e)
            diag_rows.append({"model": name, "order": f"({p},{q})", "n": len(y),
                              "logL": fit.llf, "AIC": fit.aic, "BIC": fit.bic,
                              "LB10": lb["lb_stat"].iloc[0], "LB10_p": lb["lb_pvalue"].iloc[0],
                              "LB10_sq": lb2["lb_stat"].iloc[0], "LB10_sq_p": lb2["lb_pvalue"].iloc[0],
                              "ARCH_LM5": lm, "ARCH_LM5_p": lm_p, "JB": jb, "JB_p": jb_p,
                              "skew": stats.skew(e), "kurtosis": stats.kurtosis(e, fisher=False)})
    return {"coef": pd.DataFrame(coef_rows),
            "diagnostics": pd.DataFrame(diag_rows).set_index("model")}


# ============================================================================
# STEP 2: EXPANDING-WINDOW FORECASTS
# ============================================================================
def _future_exog(x_now: np.ndarray, predictors: list, max_h: int) -> np.ndarray:
    """Outside variables for days T+1..T+max_h as seen from origin T.

    Day 1 is known (the delayed predictor is today's value). Later days are
    assumed: 'zero' for changes, 'last' (held constant) for levels.
    """
    fx = np.zeros((max_h, len(predictors)))
    for j, name in enumerate(predictors):
        if FUTURE_RULE.get(name, "last") == "last":
            fx[:, j] = x_now[j]
    fx[0, :] = x_now
    return fx


def arima_forecasts(df: pd.DataFrame, orders: dict, train_end: str = TRAIN_END,
                    horizons: list = HORIZONS, predictors: list = PREDICTORS,
                    progress: Optional[Callable[[int, int], None]] = None,
                    min_train: int = MIN_TRAIN) -> pd.DataFrame:
    """Re-estimate ARMA and ARIMAX at every origin T (expanding window) and
    forecast the cumulative return over T+1..T+h for each h in `horizons`.

    Leakage control: the model at origin T uses returns up to T and predictors
    up to T-1 (delayed one day); the forecast for day T+1 uses predictors dated T,
    which are known at T's close. The realised outcome is only used for scoring.
    `orders` is the result of select_orders()["orders"] (training sample only).
    `progress(done, total)` is an optional callback, e.g. for a Streamlit bar.
    """
    data = prepare_data(df, predictors)
    r, X, X_lag = _arrays(data, predictors)
    dates = data.index
    max_h = max(horizons)

    first = dates.searchsorted(pd.Timestamp(train_end), side="right") - 1
    if first + 1 < min_train or first >= len(data) - 1:
        raise ValueError("Training end leaves too few training or evaluation observations.")
    total = len(data) - 1 - first

    prev = {}  # last day's parameters: only a faster starting point
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, T in enumerate(range(first, len(data) - 1)):
            past_y = r[1:T + 1]
            row = {"origin": dates[T], "date": dates[T + 1], "n_train": len(past_y)}
            fx = _future_exog(X[T], predictors, max_h)

            for name in MODEL_NAMES:
                use_x = name == "arimax"
                model = ARIMA(past_y, exog=X_lag[1:T + 1] if use_x else None,
                              order=(orders[name][0], 0, orders[name][1]), trend="c")
                try:
                    fit = model.fit(start_params=prev.get(name))
                except Exception:
                    fit = model.fit()
                prev[name] = fit.params
                f = np.asarray(fit.forecast(steps=max_h, exog=fx if use_x else None))
                for h in horizons:
                    row[f"{name}_h{h}"] = f[:h].sum()  # h-day return = sum of daily forecasts

            for h in horizons:
                row[f"zero_h{h}"] = 0.0
                row[f"mean_h{h}"] = h * past_y.mean()
                row[f"actual_h{h}"] = r[T + 1:T + 1 + h].sum() if T + h < len(data) else np.nan
            rows.append(row)
            if progress is not None:
                progress(i + 1, total)

    return pd.DataFrame(rows).set_index("origin")


def build_forecast_table(df: pd.DataFrame, orders: dict, train_end: str = TRAIN_END,
                         horizons: list = HORIZONS, predictors: list = PREDICTORS,
                         cache_path: Optional[str] = None,
                         progress: Optional[Callable[[int, int], None]] = None,
                         min_train: int = MIN_TRAIN) -> pd.DataFrame:
    """Forecast table, read from `cache_path` if it exists (the daily refits take
    minutes), otherwise computed and saved there."""
    if cache_path and os.path.exists(cache_path):
        fc = pd.read_csv(cache_path, index_col="origin", parse_dates=["origin", "date"])
        if all(f"{m}_h{h}" in fc.columns for m in MODEL_NAMES + BENCHMARKS for h in horizons):
            return fc
    fc = arima_forecasts(df, orders, train_end, horizons, predictors, progress, min_train)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        fc.to_csv(cache_path)
    return fc


def slice_eval(fc: pd.DataFrame, n_eval: int) -> pd.DataFrame:
    """Keep only the last n_eval forecast origins (for the app's window slider).
    With an expanding window each forecast uses only data up to its own origin,
    so a shorter evaluation window is just the last rows of the table."""
    n_eval = int(n_eval)
    if n_eval < 1 or n_eval > len(fc):
        raise ValueError(f"Evaluation window must be between 1 and {len(fc)} forecasts.")
    return fc.iloc[-n_eval:]


# ============================================================================
# STEP 3: EVALUATION
# ============================================================================
def _usable(fc: pd.DataFrame, h: int) -> pd.DataFrame:
    return fc.dropna(subset=[f"actual_h{h}"])


def scoreboard(fc: pd.DataFrame, h: int) -> pd.DataFrame:
    """RMSE, MAE, ratios to each benchmark (above 1 = the model LOSES) and the
    share of correct signs, for ARMA and ARIMAX."""
    d = _usable(fc, h)
    a = d[f"actual_h{h}"]
    rows = []
    for m in MODEL_NAMES:
        e_m = a - d[f"{m}_h{h}"]
        row = {"model": m, "n_forecasts": len(d),
               "RMSE": np.sqrt((e_m ** 2).mean()), "MAE": e_m.abs().mean(),
               "right_direction_%": 100 * np.mean(np.sign(d[f"{m}_h{h}"]) == np.sign(a))}
        for b in BENCHMARKS:
            e_b = a - d[f"{b}_h{h}"]
            row[f"RMSE_ratio_{b}"] = np.sqrt((e_m ** 2).mean() / (e_b ** 2).mean())
            row[f"MAE_ratio_{b}"] = e_m.abs().mean() / e_b.abs().mean()
        rows.append(row)
    for b in BENCHMARKS:  # benchmarks' own losses, for the full table
        e_b = a - d[f"{b}_h{h}"]
        rows.append({"model": b, "n_forecasts": len(d),
                     "RMSE": np.sqrt((e_b ** 2).mean()), "MAE": e_b.abs().mean()})
    return pd.DataFrame(rows).set_index("model")


def dm_table(fc: pd.DataFrame, h: int, lags: Optional[int] = None) -> pd.DataFrame:
    """Diebold-Mariano tests (positive = the model beats the one in 'vs').
    Pairs: each model vs each benchmark, and ARIMAX vs ARMA.
    lags=None uses forecast_tests.dm_lags (Newey-West rule, at least h - 1)."""
    d = _usable(fc, h)
    a = d[f"actual_h{h}"]
    if lags is None:
        lags = dm_lags(len(d), h)
    pairs = [(m, b) for m in MODEL_NAMES for b in BENCHMARKS] + [("arimax", "arma")]
    rows = []
    for m, b in pairs:
        e_m, e_b = a - d[f"{m}_h{h}"], a - d[f"{b}_h{h}"]
        dm_se, p_se = dm_test((e_b ** 2).values, (e_m ** 2).values, lags, h)
        dm_ae, p_ae = dm_test(e_b.abs().values, e_m.abs().values, lags, h)
        rows.append({"model": m, "vs": b, "lags": lags,
                     "DM_SE": dm_se, "p_SE": p_se, "DM_AE": dm_ae, "p_AE": p_ae})
    return pd.DataFrame(rows)


# ============================================================================
# MAIN
# ============================================================================
def run_all(file_name: str = FILE_NAME, train_end: str = TRAIN_END,
            freq: str = FREQ) -> pd.DataFrame:
    cfg = freq_cfg(freq)
    output_dir = out_dir(OUTPUT_DIR, freq)
    os.makedirs(output_dir, exist_ok=True)
    df = load_data(file_name, freq=freq)
    data = prepare_data(df)
    n_test = len(data) - 1 - (data.index.searchsorted(pd.Timestamp(train_end), side="right") - 1)
    print(f"Data ({freq}): {len(data)} {cfg['units']}, "
          f"{data.index.min().date()} to {data.index.max().date()}")
    print(f"Test period: {n_test} {cfg['units']} = {100 * n_test / len(data):.1f}% of the data")

    sel = select_orders(df, train_end, min_train=cfg["min_train"])
    print("\nADF p-values (training data):")
    print(sel["adf"].round(4).to_string())
    print("\nBest 3 by BIC for each model type:")
    print(sel["bic_table"].sort_values("BIC").groupby("model").head(3)
          .sort_values(["model", "BIC"]).round(2).to_string(index=False))
    print("Chosen orders (p, q):", sel["orders"])
    sel["bic_table"].to_csv(os.path.join(output_dir, "arima_bic.csv"), index=False)

    ins = insample_fit(df, sel["orders"], train_end)
    print("\nChosen orders, training-sample estimates:")
    print(ins["coef"].round(4).to_string(index=False))
    print("\nResidual diagnostics (p below 0.05 = problem detected):")
    print(ins["diagnostics"][["order", "LB10_p", "LB10_sq_p", "ARCH_LM5_p", "JB_p",
                              "skew", "kurtosis"]].to_string(float_format=lambda v: f"{v:.3g}"))
    ins["coef"].to_csv(os.path.join(output_dir, "arima_insample.csv"), index=False)
    ins["diagnostics"].to_csv(os.path.join(output_dir, "arima_diagnostics.csv"))

    print(f"\nRe-fitting 2 models on {n_test} {cfg['units']} (takes a few minutes)...")
    fc = build_forecast_table(
        df, sel["orders"], train_end, horizons=cfg["horizons"], min_train=cfg["min_train"],
        progress=lambda i, n: print(f"  {i} / {n}", flush=True) if i % 100 == 0 else None)
    fc.to_csv(os.path.join(output_dir, "arima_forecasts.csv"))

    for h in cfg["horizons"]:
        board, dm = scoreboard(fc, h), dm_table(fc, h)
        print(f"\n=== h = {h}, {len(_usable(fc, h))} forecasts "
              "(ratio above 1 = the model LOSES to the benchmark) ===")
        print(board.round(4).to_string())
        print(dm.round(4).to_string(index=False))
        board.to_csv(os.path.join(output_dir, f"arima_scoreboard_h{h}.csv"))
        dm.to_csv(os.path.join(output_dir, f"arima_dm_h{h}.csv"), index=False)
    print(f"\nSaved forecasts, scoreboards and DM tables to ./{output_dir}/")
    return fc


if __name__ == "__main__":
    run_all()
