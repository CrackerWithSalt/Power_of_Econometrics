"""OLS mean-forecast race + the shared data loader.

Every other module imports load_data() from here, so the sample, the trading
calendar and the treatment of missing values are the same everywhere.
"""
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

# Shared evaluation tools (dm_test and newey_west_cov are re-exported here so
# older imports such as `from OLS_model import dm_test` keep working).
from forecast_tests import dm_test, dm_lags, newey_west_cov  # noqa: F401

# ============================================================================
# CONFIG  -  team decisions live here (change in one place)
# ============================================================================
DATA_DIR = "data"              # one CSV per series (Date, Value); see data/SOURCES.md
FILE_NAME = DATA_DIR           # a folder of CSVs, or the original .xlsx workbook
END_DATE = "2026-11-18"        # last date kept (guide: 2026-11-18; file runs to 19th)
TRAIN_END = "2022-12-30"       # training sample ends here; evaluation = after
MISSING_POLICY = "ffill"       # "ffill" = carry last KNOWN value forward (past only)
                               # "drop"  = leave NaN, rows with NaN are skipped
DROP_STALE_HOLIDAYS = True     # drop exchange holidays (e.g. 1 May) on which the
                               # data repeats the previous close (see stale_days)
WINDOW = "expanding"           # "expanding" or "rolling"
ROLL_LEN = 1000                # observations in a rolling window (if rolling)
OUTPUT_DIR = "ols_output"
FREQ = "daily"                 # default data frequency: "daily" or "weekly"

# Everything that depends on the data frequency lives here.
#   horizons     forecast horizons (h = 5 trading days ~ 1 week; h = 4 weeks ~ 1 month)
#   min_train    smallest estimation sample allowed for ARIMA / GARCH
#   min_eval     smallest evaluation window (brief: 250 daily / 100 weekly forecasts)
#   ma_window    length of the moving-average volatility benchmark
#   per_year     periods per year, for annualising volatility
FREQS = {
    "daily":  {"horizons": [1, 5], "unit": "trading day", "units": "trading days",
               "adj": "daily", "min_train": 500, "min_eval": 250, "ma_window": 20,
               "per_year": 252},
    "weekly": {"horizons": [1, 4], "unit": "week", "units": "weeks",
               "adj": "weekly", "min_train": 150, "min_eval": 100, "ma_window": 13,
               "per_year": 52},
}
HORIZONS = FREQS[FREQ]["horizons"]


def freq_cfg(freq: str = FREQ) -> dict:
    if freq not in FREQS:
        raise ValueError(f"freq must be one of {list(FREQS)}, not {freq!r}")
    return FREQS[freq]


def out_dir(base: str, freq: str = FREQ) -> str:
    """Output folder for a frequency: daily keeps the original folder names
    (ols_output, ...), weekly gets a suffix (ols_output_weekly, ...)."""
    return base if freq == "daily" else f"{base}_{freq}"

HAC_LAGS_TRAIN = 5             # Newey-West lags for the training-sample table

# Specifications: predictors dated at the forecast origin t.
# Economic rationale (expected sign of the effect on bank returns):
#  * spread_change_bps: change in the Italy-Germany 10-year spread. Euro-area
#    banks hold large amounts of their own sovereign's debt (the "sovereign-bank
#    nexus"), so a widening spread hits their capital and funding costs (-).
#    A daily change rather than the level, because the level is near a unit root.
#  * VSTOXX: euro-area implied volatility, the market's "fear gauge". High fear
#    means a high risk premium, so higher expected returns afterwards (+),
#    while for volatility it signals turbulent days ahead.
#  * sx5e_return (robustness only): the broad market return, for momentum or
#    reversal spill-overs from the whole market into banks.
SPECS = {
    "baseline": ["spread_change_bps", "VSTOXX"],
    "with_sx5e": ["spread_change_bps", "VSTOXX", "sx5e_return"],  # robustness
}

SHEETS = {
    "EURO STOXX Banks": "SX7E",
    "GBTPGR10 Index": "Italy_10Y",
    "GDBR10 Index": "Germany_10Y",
    "VSTOXX": "VSTOXX",
    "EURO STOXX 50": "SX5E",
}


# ============================================================================
# STEP 1-2: DATA
# ============================================================================
def read_series(file_name: str = FILE_NAME) -> dict:
    """Raw series by name. `file_name` is either a folder holding <name>.csv for
    every series (the default, data/) or the original Excel workbook."""
    series = {}
    for sheet, name in SHEETS.items():
        if str(file_name).lower().endswith((".xlsx", ".xls")):
            d = pd.read_excel(file_name, sheet_name=sheet)
        else:
            d = pd.read_csv(os.path.join(file_name, f"{name}.csv"))
        d.columns = ["Date", "Value"]
        d["Date"] = pd.to_datetime(d["Date"])
        d = d.sort_values("Date")
        assert not d["Date"].duplicated().any(), f"{name}: duplicate dates"
        series[name] = d.set_index("Date")["Value"].rename(name)
    return series


def stale_days(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Exchange holidays that appear in the bank-index data with the previous
    close repeated: SX7E unchanged AND no VSTOXX print that day. In this data
    set these are exactly the eight 1 May holidays (2017-2020, 2023-2026).
    They are not trading days, and keeping them would add fake zero returns."""
    stale = (df["SX7E"].diff() == 0) & df["VSTOXX"].isna()
    return df.index[stale]


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Daily levels -> weekly levels: the last available value of each week
    (Friday close, or Thursday's when Friday is a holiday). Weeks are labelled
    by their Friday. A final week that the data does not cover to its end
    (the data stops before that week's Friday) is dropped, so every weekly
    return is a full week."""
    w = df.resample("W-FRI").last().dropna(subset=["SX7E"])
    if len(w) and (w.index[-1] - df.index[-1]).days > 1:
        w = w.iloc[:-1]
    w.index.name = "Date"
    return w


def load_data(file_name: str = FILE_NAME,
              end_date: Optional[str] = END_DATE,
              missing_policy: str = MISSING_POLICY,
              drop_stale: bool = DROP_STALE_HOLIDAYS,
              freq: str = FREQ) -> pd.DataFrame:
    """Read the data, put it on the SX7E calendar, build the model variables.

    freq="weekly" first cleans the DAILY data exactly as below, then keeps each
    week's last close (to_weekly) and builds weekly returns and spread changes.

    Non-trading days: the SX7E trading calendar is the master calendar (left
    join), so days on which only the bond or VSTOXX markets traded are
    ignored, and holidays with a repeated SX7E close are removed (stale_days).
    Missing values: predictor gaps on SX7E trading days are filled with the
    last known value (forward fill only, never from the future).
    missing_report() lists them.
    """
    series = read_series(file_name)

    # LEFT join onto the bank-index trading days (never an inner join:
    # that would delete bank trading days and create multi-day "returns")
    master = series["SX7E"].index
    df = pd.concat(series.values(), axis=1, sort=True).reindex(master)
    df.index.name = "Date"

    if end_date is not None:
        df = df.loc[: pd.Timestamp(end_date)]
    if drop_stale:
        df = df.drop(stale_days(df))

    if missing_policy == "ffill":
        # forward only (uses past values); never back-fill from the future
        df[["Italy_10Y", "Germany_10Y", "VSTOXX"]] = (
            df[["Italy_10Y", "Germany_10Y", "VSTOXX"]].ffill()
        )
    freq_cfg(freq)
    if freq == "weekly":
        df = to_weekly(df)

    df["bank_return"] = 100 * np.log(df["SX7E"] / df["SX7E"].shift(1))       # %
    df["spread_bps"] = 100 * (df["Italy_10Y"] - df["Germany_10Y"])           # bp
    df["spread_change_bps"] = df["spread_bps"].diff()
    df["sx5e_return"] = 100 * np.log(df["SX5E"] / df["SX5E"].shift(1))       # %
    return df


def missing_report(file_name: str = FILE_NAME, end_date: Optional[str] = END_DATE) -> pd.DataFrame:
    """Gaps on the SX7E calendar BEFORE any filling, one row per series:
    how many days are missing and which ones (for the README / app)."""
    raw = load_data(file_name, end_date, missing_policy="drop", drop_stale=False)
    stale = stale_days(raw)
    rows = []
    for c in ["SX7E", "SX5E", "Italy_10Y", "Germany_10Y", "VSTOXX"]:
        miss = raw.index[raw[c].isna()]
        rows.append({"series": c, "missing_days": len(miss),
                     "of_which_dropped_holidays": int(miss.isin(stale).sum()),
                     "filled_forward": int((~miss.isin(stale)).sum()),
                     "dates": ", ".join(d.strftime("%Y-%m-%d") for d in miss)})
    rows.append({"series": "stale SX7E holidays (dropped)", "missing_days": len(stale),
                 "of_which_dropped_holidays": len(stale), "filled_forward": 0,
                 "dates": ", ".join(d.strftime("%Y-%m-%d") for d in stale)})
    return pd.DataFrame(rows).set_index("series")


def add_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Cumulative return over t+1 ... t+horizon, stored on row t."""
    r = df["bank_return"]
    fwd_sum = r[::-1].rolling(horizon).sum()[::-1]   # r[t] + ... + r[t+h-1]
    return fwd_sum.shift(-1)                          # r[t+1] + ... + r[t+h]


# ============================================================================
# OLS helpers (numpy only)
# ============================================================================
def ols_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS coefficients with an intercept already included in X."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def add_const(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X])


# ============================================================================
# STEP 3: TRAINING-SAMPLE FIT + DIAGNOSTICS
# ============================================================================
def ljung_box(resid: np.ndarray, lags: int = 10):
    n = len(resid)
    e = resid - resid.mean()
    denom = (e ** 2).sum()
    rho = np.array([(e[k:] * e[:-k]).sum() / denom for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, lags + 1)))
    return q, 1 - stats.chi2.cdf(q, lags)


def arch_lm(resid: np.ndarray, lags: int = 5):
    e2 = resid ** 2
    y = e2[lags:]
    X = add_const(np.column_stack([e2[lags - k: -k] for k in range(1, lags + 1)]))
    b = ols_fit(X, y)
    r2 = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    lm = len(y) * r2
    return lm, 1 - stats.chi2.cdf(lm, lags)


def vif(X: np.ndarray, names: list[str]) -> dict:
    out = {}
    for j, nme in enumerate(names):
        others = add_const(np.delete(X, j, axis=1))
        b = ols_fit(others, X[:, j])
        r2 = 1 - ((X[:, j] - others @ b) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        out[nme] = float(1 / (1 - r2))
    return out


def fit_training_sample(df: pd.DataFrame, predictors: list[str], horizon: int = 1,
                        train_end: str = TRAIN_END, verbose: bool = True) -> dict:
    """Fit OLS on the training period only and (optionally) print a report."""
    d = df.copy()
    d["y"] = add_target(d, horizon)
    # only rows whose target window has fully ended by train_end
    train = d.loc[:pd.Timestamp(train_end)].iloc[: -horizon or None] if horizon > 0 else d
    train = train.dropna(subset=predictors + ["y"])
    X = add_const(train[predictors].values)
    y = train["y"].values
    beta = ols_fit(X, y)
    resid = y - X @ beta
    n, k = X.shape
    lags = max(HAC_LAGS_TRAIN, horizon - 1)
    se = np.sqrt(np.diag(newey_west_cov(X, resid, lags)))
    t = beta / se
    p = 2 * (1 - stats.norm.cdf(np.abs(t)))
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    adj = 1 - (1 - r2) * (n - 1) / (n - k)

    names = ["const"] + predictors
    table = pd.DataFrame({"coef": beta, "HAC_se": se, "t": t, "p_value": p}, index=names)
    lb_q, lb_p = ljung_box(resid)
    lm, lm_p = arch_lm(resid)
    jb, jb_p = stats.jarque_bera(resid)  # normality: skewness 0 and kurtosis 3
    out = {"table": table, "r2": r2, "adj_r2": adj, "n": n,
           "ljung_box_p": lb_p, "arch_lm": lm, "arch_lm_p": lm_p, "jb": jb, "jb_p": jb_p,
           "skew": stats.skew(resid), "kurt": stats.kurtosis(resid, fisher=False)}

    if not verbose:
        return out
    print(f"\n--- Training-sample OLS  (horizon={horizon}, n={n}, "
          f"{train.index.min().date()} to {train.index.max().date()}) ---")
    print(table.round(4).to_string())
    print(f"R2={r2:.4f}  adj R2={adj:.4f}  (HAC lags={lags})")
    print("Correlation of predictors:")
    print(train[predictors].corr().round(3).to_string())
    print("VIF:", {k_: round(v, 2) for k_, v in vif(train[predictors].values, predictors).items()})
    print(f"Ljung-Box(10) on residuals: Q={lb_q:.2f}, p={lb_p:.3f}"
          + ("  <- autocorrelation" if lb_p < 0.05 else ""))
    print(f"ARCH-LM(5) on residuals:   LM={lm:.2f}, p={lm_p:.4f}"
          + ("  <- volatility clustering (why GARCH exists)" if lm_p < 0.05 else ""))
    print(f"Jarque-Bera on residuals:  JB={jb:.1f}, p={jb_p:.4f}, skewness={out['skew']:.2f}, "
          f"kurtosis={out['kurt']:.1f}" + ("  <- not normal (fat tails)" if jb_p < 0.05 else ""))
    return out


# ============================================================================
# STEP 4: OUT-OF-SAMPLE FORECASTING
# ============================================================================
def ols_forecasts(df: pd.DataFrame,
                  predictors: list[str],
                  horizon: int = 1,
                  train_end: str = TRAIN_END,
                  window: str = WINDOW,
                  roll_len: int = ROLL_LEN) -> pd.DataFrame:
    """Re-estimate OLS at every origin and forecast `horizon` days ahead.

    Leakage control (the important part):
      * Predictors are dated at the origin T (known at T's close).
      * Training rows are those dated <= T - horizon, because only their
        target window (t+1..t+h) has fully ended by T.
      * The actual outcome of the forecast is only used for scoring.
    Benchmarks (identical to ARIMA3.py, so all mean-race tables agree):
      * zero forecast
      * historical mean: h x the mean of all daily returns up to T
    """
    d = df.copy()
    d["y"] = add_target(d, horizon)
    dates = d.index
    Xall = d[predictors].values
    yall = d["y"].values
    rall = d["bank_return"].values
    ok_train = ~np.isnan(Xall).any(axis=1) & ~np.isnan(yall)

    # first origin = last date inside the training period, so that the first
    # forecast targets the first trading day after TRAIN_END
    first_origin = np.searchsorted(dates, pd.Timestamp(train_end), side="right") - 1

    rows = []
    for T in range(first_origin, len(d)):
        if np.isnan(yall[T]):                    # no realised outcome yet
            continue
        if np.isnan(Xall[T]).any():              # predictor missing at origin
            continue
        last_train = T - horizon                 # last row with a finished target
        lo = 0 if window == "expanding" else max(0, last_train - roll_len + 1)
        idx = np.arange(lo, last_train + 1)
        idx = idx[ok_train[idx]]
        if len(idx) < 50:
            continue
        beta = ols_fit(add_const(Xall[idx]), yall[idx])
        f_ols = float(np.r_[1.0, Xall[T]] @ beta)
        f_mean = float(horizon * np.nanmean(rall[:T + 1]))
        rows.append({
            "origin": dates[T],
            "date": dates[T + 1],                         # first day of target window
            "target_end": dates[min(T + horizon, len(d) - 1)],
            "horizon": horizon,
            "n_train": len(idx),
            "actual": yall[T],
            "ols_forecast": f_ols,
            "bench_zero": 0.0,
            "bench_mean": f_mean,
        })
    out = pd.DataFrame(rows)
    for m in ["ols_forecast", "bench_zero", "bench_mean"]:
        out[f"se_{m}"] = (out["actual"] - out[m]) ** 2
        out[f"ae_{m}"] = (out["actual"] - out[m]).abs()
    return out


# ============================================================================
# STEP 5: EVALUATION
# ============================================================================
# dm_test lives in forecast_tests.py (imported at the top of this file).


def evaluate(fc: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """RMSE/MAE for OLS and both benchmarks + DM tests
    (HAC lags = forecast_tests.dm_lags, HLN-corrected)."""
    lags = dm_lags(len(fc), horizon)
    rows = []
    for bench in ["bench_zero", "bench_mean"]:
        rmse_o = np.sqrt(fc["se_ols_forecast"].mean())
        rmse_b = np.sqrt(fc[f"se_{bench}"].mean())
        mae_o = fc["ae_ols_forecast"].mean()
        mae_b = fc[f"ae_{bench}"].mean()
        dm_se, p_se = dm_test(fc[f"se_{bench}"].values, fc["se_ols_forecast"].values, lags, horizon)
        dm_ae, p_ae = dm_test(fc[f"ae_{bench}"].values, fc["ae_ols_forecast"].values, lags, horizon)
        rows.append({
            "horizon": horizon, "benchmark": bench, "n_forecasts": len(fc), "dm_lags": lags,
            "RMSE_ols": rmse_o, "RMSE_bench": rmse_b, "RMSE_ratio": rmse_o / rmse_b,
            "MAE_ols": mae_o, "MAE_bench": mae_b, "MAE_ratio": mae_o / mae_b,
            "DM_sqerr_stat": dm_se, "DM_sqerr_p": p_se,
            "DM_abserr_stat": dm_ae, "DM_abserr_p": p_ae,
        })
    return pd.DataFrame(rows)


# ============================================================================
# STEP 6: PLOTS
# ============================================================================
def make_plots(all_fc: dict, out_dir: str, units: str = "trading days"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available - skipping plots")
        return
    for (spec, h), fc in all_fc.items():
        if fc.empty:
            continue
        fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        ax[0].plot(fc["date"], fc["actual"], lw=0.6, label="actual", alpha=0.6)
        ax[0].plot(fc["date"], fc["ols_forecast"], lw=1.0, label="OLS forecast")
        ax[0].set_title(f"OLS [{spec}] horizon = {h} {units}: forecast vs actual (%)")
        ax[0].legend()
        gain = (fc["se_bench_zero"] - fc["se_ols_forecast"]).cumsum()
        ax[1].plot(fc["date"], gain, color="tab:green")
        ax[1].axhline(0, color="k", lw=0.6)
        ax[1].set_title("Cumulative squared-error gain vs zero forecast "
                        "(rising = OLS better)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"ols_{spec}_h{h}.png"), dpi=130)
        plt.close(fig)


# ============================================================================
# MAIN
# ============================================================================
def run_all(file_name: str = FILE_NAME, freq: str = FREQ) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = freq_cfg(freq)
    output_dir = out_dir(OUTPUT_DIR, freq)
    os.makedirs(output_dir, exist_ok=True)
    df = load_data(file_name, freq=freq)
    print(f"Data ({freq}): {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}  "
          f"(missing policy = {MISSING_POLICY})")

    miss = missing_report(file_name)
    miss.to_csv(os.path.join(output_dir, "missing_values.csv"))
    print("\nMissing values on the SX7E calendar (before filling):")
    print(miss.drop(columns="dates").to_string())

    all_fc, fc_frames, summaries, insample = {}, [], [], []
    for spec, preds in SPECS.items():
        print("\n" + "=" * 70 + f"\nSPECIFICATION: {spec}  predictors={preds}\n" + "=" * 70)
        for h in cfg["horizons"]:
            fit = fit_training_sample(df, preds, horizon=h)
            tab = fit["table"].assign(spec=spec, horizon=h, R2=fit["r2"], adj_R2=fit["adj_r2"],
                                      n=fit["n"], LB10_p=fit["ljung_box_p"], ARCH_LM5=fit["arch_lm"],
                                      ARCH_LM5_p=fit["arch_lm_p"],
                                      JB=fit["jb"], JB_p=fit["jb_p"], resid_skew=fit["skew"],
                                      resid_kurt=fit["kurt"])
            insample.append(tab.rename_axis("variable").reset_index())
            fc = ols_forecasts(df, preds, horizon=h)
            fc.insert(0, "spec", spec)
            all_fc[(spec, h)] = fc
            fc_frames.append(fc)
            ev = evaluate(fc, h)
            ev.insert(0, "spec", spec)
            summaries.append(ev)
            print(f"\nOut-of-sample, horizon={h} {cfg['units']}, {WINDOW} window, "
                  f"{len(fc)} forecasts ({fc['date'].min().date()} to {fc['date'].max().date()})")
            print(ev.drop(columns=["spec", "horizon", "n_forecasts"]).round(4).to_string(index=False))

    forecasts = pd.concat(fc_frames, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    forecasts.to_csv(os.path.join(output_dir, "ols_forecasts.csv"), index=False)
    summary.to_csv(os.path.join(output_dir, "ols_summary.csv"), index=False)
    pd.concat(insample, ignore_index=True).to_csv(
        os.path.join(output_dir, "ols_insample.csv"), index=False)
    make_plots(all_fc, output_dir, cfg["units"])
    print(f"\nSaved forecasts, summary and plots to ./{output_dir}/")
    return forecasts, summary


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else FILE_NAME
    run_all(path, sys.argv[2] if len(sys.argv) > 2 else FREQ)
