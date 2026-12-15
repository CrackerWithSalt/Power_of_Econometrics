"""GARCH volatility race: EURO STOXX Banks (SX7E).

Forecasts the conditional variance of daily bank returns with GJR-GARCH(1,1)-t
(chosen on the training sample) and plain GARCH(1,1)-normal, on an expanding
window, h = 1 and h = 5, against two naive benchmarks. Scores them with
variance RMSE and QLIKE, loss ratios and Diebold-Mariano tests.
Uses the same data loader and DM test as OLS_model.py.
"""
import os

import numpy as np
import pandas as pd
from arch import arch_model

from OLS_model import load_data, dm_test, FILE_NAME, TRAIN_END

# ============================================================================
# CONFIG                                                        
# ============================================================================
OUTPUT_DIR = "garch_output"
HORIZONS = [1, 5]
MODELS = {"gjr": (1, "t"), "garchN": (0, "normal")}   # name: (o, dist)
BENCHMARKS = ["hist", "ma20"]
MIN_TRAIN = 500                 # smallest estimation sample we allow


# ============================================================================
# FORECASTS
# ============================================================================
def garch_forecasts(r, train_end, o=1, dist="t"):
    """Expanding-window forecasts of the variance, 1 and 5 days ahead.
    The model is re-estimated at every origin on all data up to that day."""
    cut = pd.Timestamp(train_end)
    first = r.index.searchsorted(cut, side="right") - 1
    if first + 1 < MIN_TRAIN or first >= len(r) - 1:                 
        raise ValueError("Training end leaves too few training or evaluation days.")
    rows = []
    for T in range(first, len(r) - 1):
        past = r.iloc[: T + 1]
        model = arch_model(past, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=dist)
        res = model.fit(disp="off")
        f = res.forecast(horizon=5, reindex=False).variance.iloc[0]
        past_sq = past ** 2
        rows.append({
            "origin": r.index[T],
            "date": r.index[T + 1],
            "n_train": len(past),
            "garch_h1": f.iloc[0],
            "garch_h5": f.sum(),
            "hist_h1": past_sq.mean(),
            "hist_h5": 5 * past_sq.mean(),
            "ma20_h1": past_sq.iloc[-20:].mean(),
            "ma20_h5": 5 * past_sq.iloc[-20:].mean(),
        })
    out = pd.DataFrame(rows).set_index("origin")
    r_sq = r ** 2
    out["actual_h1"] = r_sq.shift(-1)
    out["actual_h5"] = r_sq.rolling(5).sum().shift(-5)
    return out


def build_forecast_table(r, train_end=TRAIN_END):                    
    """One table with both GARCH models, both benchmarks and the actuals."""
    fc = None
    for name, (o, dist) in MODELS.items():
        one = garch_forecasts(r, train_end, o=o, dist=dist)
        one = one.rename(columns={"garch_h1": f"{name}_h1", "garch_h5": f"{name}_h5"})
        if fc is None:
            fc = one
        else:
            fc[f"{name}_h1"] = one[f"{name}_h1"]
            fc[f"{name}_h5"] = one[f"{name}_h5"]
    return fc


def slice_eval(fc, n_eval):                                           
    """Keep only the last n_eval forecast origins (for the app's window slider).
    With an expanding window each forecast uses only data up to its own
    origin, so a shorter evaluation window is just the last rows of fc."""
    n_eval = int(n_eval)
    if n_eval < 1 or n_eval > len(fc):
        raise ValueError(f"Evaluation window must be between 1 and {len(fc)} days.")
    return fc.iloc[-n_eval:]


# ============================================================================
# EVALUATION
# ============================================================================
def qlike(actual, forecast):
    """QLIKE loss, ln(forecast) + actual/forecast (safe when actual = 0)."""
    return np.log(forecast) + actual / forecast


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


def nw_lags(n):
    """Newey-West rule of thumb for the number of HAC lags."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def dm_table(fc, h, lags=None):
    """DM tests (positive = model beats the one in 'vs')."""
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    if lags is None:
        lags = max(h - 1, nw_lags(len(d)))
    pairs = [("gjr", "hist"), ("gjr", "ma20"), ("garchN", "hist"),
             ("garchN", "ma20"), ("gjr", "garchN")]
    rows = []
    for m, b in pairs:
        se_m = (actual - d[f"{m}_h{h}"]) ** 2
        se_b = (actual - d[f"{b}_h{h}"]) ** 2
        ql_m = qlike(actual, d[f"{m}_h{h}"])
        ql_b = qlike(actual, d[f"{b}_h{h}"])
        dm_se, p_se = dm_test(se_b.values, se_m.values, lags)
        dm_ql, p_ql = dm_test(ql_b.values, ql_m.values, lags)
        rows.append({"model": m, "vs": b, "lags": lags,
                     "DM_SE": dm_se, "p_SE": p_se, "DM_QLIKE": dm_ql, "p_QLIKE": p_ql})
    return pd.DataFrame(rows)


# ============================================================================
# PLOTS (return the figure so the app can show it)                  
# ============================================================================
def plot_forecast_vs_realised(fc, h):
    import matplotlib.pyplot as plt
    d = fc.dropna(subset=[f"actual_h{h}"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(d["date"], np.sqrt(d[f"actual_h{h}"]), color="lightgray", linewidth=0.8,
            label="realised (sqrt of squared returns)")
    ax.plot(d["date"], np.sqrt(d[f"ma20_h{h}"]), color="tab:blue", linewidth=1.0,
            linestyle="--", label="naive: 20-day average")
    ax.plot(d["date"], np.sqrt(d[f"gjr_h{h}"]), color="tab:red", linewidth=1.2,
            label="GJR-GARCH-t forecast")
    ax.set_title(f"EURO STOXX Banks: volatility forecast vs realised, h = {h}")
    ax.set_ylabel(f"% over {h} day(s)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_cum_loss(fc, h):
    import matplotlib.pyplot as plt
    d = fc.dropna(subset=[f"actual_h{h}"])
    actual = d[f"actual_h{h}"]
    pairs = [("gjr", "hist"), ("gjr", "ma20"), ("garchN", "ma20")]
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
def run_all(file_name=FILE_NAME, train_end=TRAIN_END):
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    r = load_data(file_name)["bank_return"].dropna()
    print(f"Bank returns: {len(r)} days, training ends {pd.Timestamp(train_end).date()}")
    fc = build_forecast_table(r, train_end)
    fc.to_csv(os.path.join(OUTPUT_DIR, "garch_forecasts.csv"))
    for h in HORIZONS:
        board = scoreboard(fc, h)
        dm = dm_table(fc, h)
        print(f"\n=== Volatility race, h = {h}, {len(fc.dropna(subset=[f'actual_h{h}']))} forecasts ===")
        print(board.round(4).to_string())
        print(dm.round(4).to_string(index=False))
        board.to_csv(os.path.join(OUTPUT_DIR, f"garch_scoreboard_h{h}.csv"))
        dm.to_csv(os.path.join(OUTPUT_DIR, f"garch_dm_h{h}.csv"), index=False)
        plot_forecast_vs_realised(fc, h).savefig(os.path.join(OUTPUT_DIR, f"fig_garch_forecast_h{h}.png"), dpi=150)
        plot_cum_loss(fc, h).savefig(os.path.join(OUTPUT_DIR, f"fig_garch_cumloss_h{h}.png"), dpi=150)
    print(f"\nSaved forecasts, scoreboards, DM tables and plots to ./{OUTPUT_DIR}/")
    return fc


if __name__ == "__main__":
    run_all()