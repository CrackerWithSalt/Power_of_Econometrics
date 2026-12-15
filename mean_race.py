"""Mean race: OLS, ARMA and ARIMAX return forecasts in one table.

OLS comes from OLS_model.py and ARMA / ARIMAX from ARIMA3.py. All three use
the same data, the same forecast days and the same DM test, so this module
scores them side by side against the same two benchmarks (zero, mean).
"""
import os

import numpy as np
import pandas as pd

import ARIMA3 as am
from OLS_model import load_data, ols_forecasts, dm_test, SPECS, HORIZONS, FILE_NAME

# ============================================================================
# CONFIG
# ============================================================================
OUTPUT_DIR = "mean_output"
MODELS = ["ols", "arma", "arimax"]
BENCHMARKS = ["zero", "mean"]
ARIMA_CACHE = os.path.join(am.OUTPUT_DIR, "arima_forecasts.csv")


# ============================================================================
# FORECASTS
# ============================================================================
def build_mean_table(df, progress=None):
    """ARMA / ARIMAX table (read from its saved file if there is one) with the
    OLS forecasts added as extra columns, matched on the forecast origin."""
    if os.path.exists(ARIMA_CACHE):
        fc = pd.read_csv(ARIMA_CACHE, index_col="origin", parse_dates=["origin", "date"])
    else:
        orders = am.select_orders(df)["orders"]
        fc = am.build_forecast_table(df, orders, cache_path=ARIMA_CACHE, progress=progress)
    for h in HORIZONS:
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


def dm_table(fc, h, lags=None):
    """DM tests (positive = the model beats the one in 'vs').
    Same automatic lag rule as the volatility race."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    if lags is None:
        lags = max(h - 1, 0)
    pairs = [(m, b) for m in MODELS for b in BENCHMARKS] + [("arimax", "arma"), ("arimax", "ols")]
    rows = []
    for m, b in pairs:
        e_m = actual - d[f"{m}_h{h}"]
        e_b = actual - d[f"{b}_h{h}"]
        dm_se, p_se = dm_test((e_b ** 2).values, (e_m ** 2).values, lags)
        dm_ae, p_ae = dm_test(e_b.abs().values, e_m.abs().values, lags)
        rows.append({"model": m, "vs": b, "lags": lags,
                     "DM_SE": dm_se, "p_SE": p_se, "DM_AE": dm_ae, "p_AE": p_ae})
    return pd.DataFrame(rows)


# ============================================================================
# PLOT (returns the figure so the app can show it)
# ============================================================================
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
def run_all(file_name=FILE_NAME):
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fc = build_mean_table(load_data(file_name))
    fc.to_csv(os.path.join(OUTPUT_DIR, "mean_forecasts.csv"))
    for h in HORIZONS:
        board, dm = scoreboard(fc, h), dm_table(fc, h)
        print(f"\n=== Mean race, h = {h}, {len(fc.dropna(subset=[f'actual_h{h}']))} forecasts ===")
        print(board.round(4).to_string())
        print(dm.round(4).to_string(index=False))
        board.to_csv(os.path.join(OUTPUT_DIR, f"mean_scoreboard_h{h}.csv"))
        dm.to_csv(os.path.join(OUTPUT_DIR, f"mean_dm_h{h}.csv"), index=False)
        plot_cum_loss(fc, h).savefig(os.path.join(OUTPUT_DIR, f"fig_mean_cumloss_h{h}.png"), dpi=150)
    print(f"\nSaved to ./{OUTPUT_DIR}/")
    return fc


if __name__ == "__main__":
    run_all()