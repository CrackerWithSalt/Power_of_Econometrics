"""Mean race: OLS, ARMA and ARIMAX return forecasts in one table.

OLS comes from OLS_model.py and ARMA / ARIMAX from ARIMA3.py. All three use
the same data, the same forecast days and the same DM test, so this module
scores them side by side against the same two benchmarks (zero, mean).
"""
import os

import numpy as np
import pandas as pd

import ARIMA3 as am
from OLS_model import (load_data, ols_forecasts, freq_cfg, out_dir, SPECS, FILE_NAME,
                       TRAIN_END, FREQ)
from forecast_tests import dm_test, dm_lags, mz_test, verdict_table, serial_corr_table

# ============================================================================
# CONFIG
# ============================================================================
OUTPUT_DIR = "mean_output"
MODELS = ["ols", "arma", "arimax"]
BENCHMARKS = ["zero", "mean"]


def arima_cache(freq=FREQ):
    """Saved ARMA / ARIMAX forecasts for a frequency (written by ARIMA3.run_all)."""
    return os.path.join(out_dir(am.OUTPUT_DIR, freq), "arima_forecasts.csv")


ARIMA_CACHE = arima_cache("daily")      # kept for older code


# ============================================================================
# FORECASTS
# ============================================================================
def cache_matches(fc, dates, train_end=TRAIN_END, columns=()):
    """True if a saved forecast table has exactly the forecast origins the
    current data would give, and every column in `columns` (otherwise it was
    built from other data or by older code, and must be rebuilt)."""
    first = dates.searchsorted(pd.Timestamp(train_end), side="right") - 1
    expected = dates[first:len(dates) - 1]
    return (len(fc.index) == len(expected) and bool((fc.index == expected).all())
            and all(c in fc.columns for c in columns))


def build_mean_table(df, progress=None, freq=FREQ):
    """ARMA / ARIMAX table (read from its saved file if it still matches the
    data) with the OLS forecasts added as extra columns, matched on the origin.
    `df` must be load_data(..., freq=freq)."""
    cfg = freq_cfg(freq)
    cache = arima_cache(freq)
    needed = [f"{m}_h{h}" for m in am.MODEL_NAMES + am.BENCHMARKS + ["actual"]
              for h in cfg["horizons"]]
    fc = None
    if os.path.exists(cache):
        fc = pd.read_csv(cache, index_col="origin", parse_dates=["origin", "date"])
        if not cache_matches(fc, am.prepare_data(df).index, columns=needed):
            os.remove(cache)
            fc = None
    if fc is None:
        orders = am.select_orders(df, min_train=cfg["min_train"])["orders"]
        fc = am.build_forecast_table(df, orders, horizons=cfg["horizons"], cache_path=cache,
                                     progress=progress, min_train=cfg["min_train"])
    for h in cfg["horizons"]:
        ols = ols_forecasts(df, SPECS["baseline"], horizon=h).set_index("origin")
        fc[f"ols_h{h}"] = ols["ols_forecast"]
    return fc


# ============================================================================
# EVALUATION
# ============================================================================
def scoreboard(fc, h):
    """RMSE, MAE, % right direction and ratios to each benchmark
    (ratio above 1 = the model LOSES to that benchmark)."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    rows = []
    for m in MODELS + BENCHMARKS:
        err = actual - d[f"{m}_h{h}"]
        rows.append({"model": m,
                     "RMSE": np.sqrt((err ** 2).mean()),
                     "MAE": err.abs().mean(),
                     "right_direction_%": 100 * np.mean(np.sign(d[f"{m}_h{h}"]) == np.sign(actual))})
    board = pd.DataFrame(rows).set_index("model")
    board.loc["zero", "right_direction_%"] = np.nan      # a zero forecast has no direction
    for b in BENCHMARKS:
        board[f"RMSE_ratio_{b}"] = board["RMSE"] / board.loc[b, "RMSE"]
        board[f"MAE_ratio_{b}"] = board["MAE"] / board.loc[b, "MAE"]
    return board


def dm_pairs():
    """Every model vs every benchmark, and the mean models against each other."""
    return ([(m, b) for m in MODELS for b in BENCHMARKS]
            + [("arimax", "arma"), ("arimax", "ols"), ("arma", "ols")])


def dm_serial_table(fc, h):
    """Ljung-Box test on every DM loss differential (squared and absolute error).
    Rejections mean the DM test needs HAC lags (0 lags would understate the
    uncertainty). Saved by run_all; the app uses it only to warn about 0 lags."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    items = []
    for m, b in dm_pairs():
        e_m, e_b = actual - d[f"{m}_h{h}"], actual - d[f"{b}_h{h}"]
        items.append((m, b, "SE", e_b ** 2, e_m ** 2))
        items.append((m, b, "AE", e_b.abs(), e_m.abs()))
    return serial_corr_table(items)


def dm_table(fc, h, lags=None):
    """DM tests (positive = the model beats the one in 'vs').
    Pairs: every model vs every benchmark, and the mean models against each
    other (ARIMAX vs ARMA, ARIMAX vs OLS, ARMA vs OLS).
    lags=None: forecast_tests.dm_lags (Newey-West rule, at least h - 1),
    the same automatic rule as the volatility race."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    if lags is None:
        lags = dm_lags(len(d), h)
    rows = []
    for m, b in dm_pairs():
        e_m = actual - d[f"{m}_h{h}"]
        e_b = actual - d[f"{b}_h{h}"]
        dm_se, p_se = dm_test((e_b ** 2).values, (e_m ** 2).values, lags, h)
        dm_ae, p_ae = dm_test(e_b.abs().values, e_m.abs().values, lags, h)
        rows.append({"model": m, "vs": b, "lags": lags,
                     "DM_SE": dm_se, "p_SE": p_se, "DM_AE": dm_ae, "p_AE": p_ae})
    return pd.DataFrame(rows)


def verdicts(board, dm):
    """Plain-words verdict for every model against every benchmark (RMSE, DM on
    squared errors). A ratio above 1 = the model LOSES to the naive forecast."""
    return verdict_table(board, dm, MODELS, BENCHMARKS, "RMSE", "p_SE")


def extra_tests(fc, h, lags=None):
    """Optional test from the brief, for each mean model: Mincer-Zarnowitz
    (a = 0, b = 1, HAC Wald test). (A Pesaran-Timmermann direction test is
    available as forecast_tests.pt_test but is switched off for now; the
    share of right directions is in the scoreboard.)"""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    if lags is None:
        lags = dm_lags(len(d), h)
    rows = []
    for m in MODELS + ["mean"]:
        mz = mz_test(actual, d[f"{m}_h{h}"], lags)
        rows.append({"model": m, "MZ_a": mz["a"], "MZ_b": mz["b"], "MZ_R2": mz["R2"],
                     "MZ_Wald(a=0,b=1)": mz["Wald"], "MZ_p": mz["p_Wald"]})
    return pd.DataFrame(rows).set_index("model")


# ============================================================================
# PLOTS (return the figure so the app can show it)
# ============================================================================
def plot_forecast_vs_realised(fc, h, freq=FREQ):
    """Realised h-period return against each model's forecast over the evaluation
    window. Top: everything on the return scale. Bottom: zoom on the forecasts
    (they are tiny compared with the realised returns)."""
    import matplotlib.pyplot as plt
    d = fc.dropna(subset=[f"actual_h{h}"])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(d["date"], d[f"actual_h{h}"], color="lightgray", linewidth=0.8,
                 label=f"realised {h}-{freq_cfg(freq)['unit'].split()[-1]} return")
    styles = {"ols": "tab:green", "arma": "tab:blue", "arimax": "tab:red", "mean": "black"}
    for m, col in styles.items():
        for ax in axes:
            ax.plot(d["date"], d[f"{m}_h{h}"], color=col, linewidth=1.0,
                    linestyle="--" if m == "mean" else "-",
                    label=("historical mean (benchmark)" if m == "mean" else m.upper()))
    axes[0].axhline(0, color="black", linewidth=0.5)
    axes[0].set_title(f"EURO STOXX Banks: return forecasts vs realised, h = {h} (%)")
    axes[0].legend(ncol=5, fontsize=8, loc="upper left")
    axes[1].axhline(0, color="black", linewidth=0.5)
    axes[1].set_title("Zoom on the forecasts")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_cum_loss(fc, h):
    import matplotlib.pyplot as plt
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for m in MODELS:
        se_gain = (actual - d[f"mean_h{h}"]) ** 2 - (actual - d[f"{m}_h{h}"]) ** 2
        ae_gain = (actual - d[f"mean_h{h}"]).abs() - (actual - d[f"{m}_h{h}"]).abs()
        axes[0].plot(d["date"], se_gain.cumsum(), label=f"{m} vs mean")
        axes[1].plot(d["date"], ae_gain.cumsum(), label=f"{m} vs mean")
    for ax, name in zip(axes, ["squared error", "absolute error"]):
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(f"Cumulative {name} gain, h = {h} (rising = model winning)")
        ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ============================================================================
# MAIN
# ============================================================================
def run_all(file_name=FILE_NAME, freq=FREQ):
    import matplotlib
    matplotlib.use("Agg")
    cfg = freq_cfg(freq)
    output_dir = out_dir(OUTPUT_DIR, freq)
    os.makedirs(output_dir, exist_ok=True)
    fc = build_mean_table(load_data(file_name, freq=freq), freq=freq)
    fc.to_csv(os.path.join(output_dir, "mean_forecasts.csv"))
    for h in cfg["horizons"]:
        board, dm = scoreboard(fc, h), dm_table(fc, h)
        print(f"\n=== Mean race, h = {h}, {len(fc.dropna(subset=[f'actual_h{h}']))} forecasts ===")
        print(board.round(4).to_string())
        print(dm.round(4).to_string(index=False))
        ver, extra = verdicts(board, dm), extra_tests(fc, h)
        print(ver.round(4).to_string(index=False))
        print(extra.round(4).to_string())
        board.to_csv(os.path.join(output_dir, f"mean_scoreboard_h{h}.csv"))
        dm.to_csv(os.path.join(output_dir, f"mean_dm_h{h}.csv"), index=False)
        ver.to_csv(os.path.join(output_dir, f"mean_verdicts_h{h}.csv"), index=False)
        extra.to_csv(os.path.join(output_dir, f"mean_mz_h{h}.csv"))
        sc = dm_serial_table(fc, h)
        print(f"Ljung-Box on the DM loss differentials: {int(sc['serially_correlated_5%'].sum())} "
              f"of {len(sc)} serially correlated at 5%")
        sc.to_csv(os.path.join(output_dir, f"mean_dm_serialcorr_h{h}.csv"), index=False)
        plot_cum_loss(fc, h).savefig(os.path.join(output_dir, f"fig_mean_cumloss_h{h}.png"), dpi=150)
        plot_forecast_vs_realised(fc, h, freq).savefig(
            os.path.join(output_dir, f"fig_mean_forecast_h{h}.png"), dpi=150)
    print(f"\nSaved to ./{output_dir}/")
    return fc


if __name__ == "__main__":
    import sys
    run_all(freq=sys.argv[1] if len(sys.argv) > 1 else FREQ)