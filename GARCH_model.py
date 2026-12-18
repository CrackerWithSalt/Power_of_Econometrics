"""GARCH volatility race: EURO STOXX Banks (SX7E).

Forecasts the conditional variance of daily (or weekly) bank returns with
GJR-GARCH(1,1)-t (chosen on the daily training sample) and plain GARCH(1,1)-
normal, on an expanding window, at the horizons of the chosen frequency
(daily: h = 1, 5; weekly: h = 1, 4), against two naive benchmarks: the
historical average of squared returns and a moving average of the last
20 days (13 weeks). Scores them with
variance RMSE and QLIKE, loss ratios and Diebold-Mariano tests.
Uses the same data loader and DM test as OLS_model.py.
"""
import os

import numpy as np
import pandas as pd
from arch import arch_model

from OLS_model import load_data, freq_cfg, out_dir, FILE_NAME, TRAIN_END, FREQ
from forecast_tests import (dm_test, dm_lags, nw_lags, qlike, mz_test, verdict_table,  # noqa: F401
                            serial_corr_table)

# ============================================================================
# CONFIG                                                        
# ============================================================================
OUTPUT_DIR = "garch_output"
HORIZONS = [1, 5]               # daily default; run_all uses its frequency's horizons
MODELS = {"gjr": (1, "t"), "garchN": (0, "normal")}   # name: (o, dist)
BENCHMARKS = ["hist", "ma"]     # historical average; moving average (20 days / 13 weeks)
MIN_TRAIN = 500                 # smallest estimation sample (daily; weekly: OLS_model.FREQS)


def ma_label(freq=FREQ):
    """Readable name of the moving-average benchmark, e.g. '20-day average'."""
    cfg = freq_cfg(freq)
    return f"{cfg['ma_window']}-{cfg['unit'].split()[-1]} average"


# ============================================================================
# FORECASTS
# ============================================================================
def garch_forecasts(r, train_end, o=1, dist="t", horizons=HORIZONS,
                    ma_window=20, min_train=MIN_TRAIN):
    """Expanding-window forecasts of the variance over the next h periods
    (sum of the 1..h step variance forecasts) for every h in `horizons`.
    The model is re-estimated at every origin on all data up to that day."""
    cut = pd.Timestamp(train_end)
    first = r.index.searchsorted(cut, side="right") - 1
    if first + 1 < min_train or first >= len(r) - 1:
        raise ValueError("Training end leaves too few training or evaluation observations.")
    max_h = max(horizons)
    rows = []
    for T in range(first, len(r) - 1):
        past = r.iloc[: T + 1]
        model = arch_model(past, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=dist)
        res = model.fit(disp="off")
        f = res.forecast(horizon=max_h, reindex=False).variance.iloc[0]
        past_sq = past ** 2
        row = {"origin": r.index[T], "date": r.index[T + 1], "n_train": len(past)}
        for h in horizons:
            row[f"garch_h{h}"] = f.iloc[:h].sum()
            row[f"hist_h{h}"] = h * past_sq.mean()
            row[f"ma_h{h}"] = h * past_sq.iloc[-ma_window:].mean()
        rows.append(row)
    out = pd.DataFrame(rows).set_index("origin")
    r_sq = r ** 2
    for h in horizons:
        out[f"actual_h{h}"] = r_sq.rolling(h).sum().shift(-h)   # r[T+1]^2 + ... + r[T+h]^2
    return out


def build_forecast_table(r, train_end=TRAIN_END, freq=FREQ):
    """One table with both GARCH models, both benchmarks and the actuals."""
    cfg = freq_cfg(freq)
    fc = None
    for name, (o, dist) in MODELS.items():
        one = garch_forecasts(r, train_end, o=o, dist=dist, horizons=cfg["horizons"],
                              ma_window=cfg["ma_window"], min_train=cfg["min_train"])
        one = one.rename(columns={f"garch_h{h}": f"{name}_h{h}" for h in cfg["horizons"]})
        if fc is None:
            fc = one
        else:
            for h in cfg["horizons"]:
                fc[f"{name}_h{h}"] = one[f"{name}_h{h}"]
    return fc


def slice_eval(fc, n_eval):                                           
    """Keep only the last n_eval forecast origins (for the app's window slider).
    With an expanding window each forecast uses only data up to its own
    origin, so a shorter evaluation window is just the last rows of fc."""
    n_eval = int(n_eval)
    if n_eval < 1 or n_eval > len(fc):
        raise ValueError(f"Evaluation window must be between 1 and {len(fc)} forecasts.")
    return fc.iloc[-n_eval:]


# ============================================================================
# EVALUATION
# ============================================================================
# qlike() is imported from forecast_tests: the normalised form
# a/f - ln(a/f) - 1 (>= 0), so QLIKE ratios are meaningful. The previous form
# ln(f) + a/f gives the same DM tests and rankings but can be negative and
# depends on the units, so its ratios could mislead.


def scoreboard(fc, h):
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    rows = []
    for m in list(MODELS) + BENCHMARKS:                            
        f = d[f"{m}_h{h}"]
        se = (actual - f) ** 2
        ql = qlike(actual, f)
        rows.append({"model": m, "RMSE_var": np.sqrt(se.mean()), "QLIKE": ql.mean()})
    board = pd.DataFrame(rows).set_index("model")
    for b in BENCHMARKS:                                             
        board[f"RMSE_ratio_{b}"] = board["RMSE_var"] / board.loc[b, "RMSE_var"]
        board[f"QLIKE_ratio_{b}"] = board["QLIKE"] / board.loc[b, "QLIKE"]
    return board


def verdicts(board, dm):
    """Plain-words verdict for each GARCH model against each benchmark (QLIKE)."""
    return verdict_table(board, dm, list(MODELS), BENCHMARKS, "QLIKE", "p_QLIKE")


def mz_table(fc, h, lags=None):
    """Mincer-Zarnowitz regression of realised variance on each forecast
    (a = 0, b = 1 for an unbiased forecast; HAC Wald test)."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    if lags is None:
        lags = dm_lags(len(d), h)
    rows = {m: mz_test(d[f"actual_h{h}"], d[f"{m}_h{h}"], lags)
            for m in list(MODELS) + BENCHMARKS}
    return pd.DataFrame(rows).T.rename_axis("model")


DM_PAIRS = [("gjr", "hist"), ("gjr", "ma"), ("garchN", "hist"), ("garchN", "ma"), ("gjr", "garchN")]


def dm_serial_table(fc, h):
    """Ljung-Box test on every DM loss differential (QLIKE and squared error).
    Rejections mean the DM test needs HAC lags (0 lags would understate the
    uncertainty). Saved by run_all; the app uses it only to warn about 0 lags."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    items = []
    for m, b in DM_PAIRS:
        items.append((m, b, "QLIKE", qlike(actual, d[f"{b}_h{h}"]), qlike(actual, d[f"{m}_h{h}"])))
        items.append((m, b, "SE", (actual - d[f"{b}_h{h}"]) ** 2, (actual - d[f"{m}_h{h}"]) ** 2))
    return serial_corr_table(items)


def dm_table(fc, h, lags=None):
    """DM tests (positive = model beats the one in 'vs').
    lags=None: forecast_tests.dm_lags = max(h - 1, Newey-West rule). Squared-
    error and QLIKE differentials are autocorrelated even at h = 1, so 0 lags
    would overstate significance."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    if lags is None:
        lags = dm_lags(len(d), h)
    rows = []
    for m, b in DM_PAIRS:
        se_m = (actual - d[f"{m}_h{h}"]) ** 2
        se_b = (actual - d[f"{b}_h{h}"]) ** 2
        ql_m = qlike(actual, d[f"{m}_h{h}"])
        ql_b = qlike(actual, d[f"{b}_h{h}"])
        dm_se, p_se = dm_test(se_b.values, se_m.values, lags, h)
        dm_ql, p_ql = dm_test(ql_b.values, ql_m.values, lags, h)
        rows.append({"model": m, "vs": b, "lags": lags,
                     "DM_SE": dm_se, "p_SE": p_se, "DM_QLIKE": dm_ql, "p_QLIKE": p_ql})
    return pd.DataFrame(rows)


# ============================================================================
# PLOTS (return the figure so the app can show it)                  
# ============================================================================
def plot_forecast_vs_realised(fc, h, freq=FREQ):
    import matplotlib.pyplot as plt
    cfg = freq_cfg(freq)
    d = fc.dropna(subset=[f"actual_h{h}"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(d["date"], np.sqrt(d[f"actual_h{h}"]), color="lightgray", linewidth=0.8,
            label="realised (sqrt of squared returns)")
    ax.plot(d["date"], np.sqrt(d[f"ma_h{h}"]), color="tab:blue", linewidth=1.0,
            linestyle="--", label=f"naive: {ma_label(freq)}")
    ax.plot(d["date"], np.sqrt(d[f"gjr_h{h}"]), color="tab:red", linewidth=1.2,
            label="GJR-GARCH-t forecast")
    ax.set_title(f"EURO STOXX Banks: {cfg['adj']} volatility forecast vs realised, h = {h}")
    ax.set_ylabel(f"% over {h} {cfg['unit'] if h == 1 else cfg['units']}")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_cum_loss(fc, h):
    import matplotlib.pyplot as plt
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    pairs = [("gjr", "hist"), ("gjr", "ma"), ("garchN", "ma")]
    styles = ["-", "-", "--"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for (m, b), ls in zip(pairs, styles):
        ql_diff = qlike(actual, d[f"{b}_h{h}"]) - qlike(actual, d[f"{m}_h{h}"])
        se_diff = (actual - d[f"{b}_h{h}"]) ** 2 - (actual - d[f"{m}_h{h}"]) ** 2
        axes[0].plot(d["date"], ql_diff.cumsum(), linestyle=ls, label=f"{m} vs {b}")
        axes[1].plot(d["date"], se_diff.cumsum(), linestyle=ls, label=f"{m} vs {b}")
    for ax, name in zip(axes, ["QLIKE", "squared error"]):
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(f"Cumulative {name} gain, h = {h} (rising = GARCH winning)")
        ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ============================================================================
# MAIN                                                     
# ============================================================================
def run_all(file_name=FILE_NAME, train_end=TRAIN_END, freq=FREQ):
    import matplotlib
    matplotlib.use("Agg")
    cfg = freq_cfg(freq)
    output_dir = out_dir(OUTPUT_DIR, freq)
    os.makedirs(output_dir, exist_ok=True)
    r = load_data(file_name, freq=freq)["bank_return"].dropna()
    print(f"Bank returns ({freq}): {len(r)} {cfg['units']}, "
          f"training ends {pd.Timestamp(train_end).date()}; "
          f"moving-average benchmark = {ma_label(freq)}")
    fc = build_forecast_table(r, train_end, freq)
    fc.to_csv(os.path.join(output_dir, "garch_forecasts.csv"))
    for h in cfg["horizons"]:
        board = scoreboard(fc, h)
        dm = dm_table(fc, h)
        print(f"\n=== Volatility race, h = {h}, {len(fc.dropna(subset=[f'actual_h{h}']))} forecasts ===")
        print(board.round(4).to_string())
        print(dm.round(4).to_string(index=False))
        ver, mz = verdicts(board, dm), mz_table(fc, h)
        print(ver.round(4).to_string(index=False))
        print(mz.round(4).to_string())
        ver.to_csv(os.path.join(output_dir, f"garch_verdicts_h{h}.csv"), index=False)
        mz.to_csv(os.path.join(output_dir, f"garch_mz_h{h}.csv"))
        board.to_csv(os.path.join(output_dir, f"garch_scoreboard_h{h}.csv"))
        dm.to_csv(os.path.join(output_dir, f"garch_dm_h{h}.csv"), index=False)
        sc = dm_serial_table(fc, h)
        print(f"Ljung-Box on the DM loss differentials: {int(sc['serially_correlated_5%'].sum())} "
              f"of {len(sc)} serially correlated at 5%")
        sc.to_csv(os.path.join(output_dir, f"garch_dm_serialcorr_h{h}.csv"), index=False)
        plot_forecast_vs_realised(fc, h, freq).savefig(
            os.path.join(output_dir, f"fig_garch_forecast_h{h}.png"), dpi=150)
        plot_cum_loss(fc, h).savefig(os.path.join(output_dir, f"fig_garch_cumloss_h{h}.png"), dpi=150)
    print(f"\nSaved forecasts, scoreboards, DM tables and plots to ./{output_dir}/")
    return fc


if __name__ == "__main__":
    import sys
    run_all(freq=sys.argv[1] if len(sys.argv) > 1 else FREQ)