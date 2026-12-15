"""The Forecasting Horserace: EURO STOXX Banks (SX7E).

Run with:   streamlit run app.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import GARCH_model as gm
import mean_race as mr
import race_visuals as rv
from OLS_model import load_data, TRAIN_END

st.set_page_config(page_title="Forecasting Horserace: European banks", page_icon="🏇", layout="wide")
st.title("🏇 The Forecasting Horserace: European bank stocks")
st.caption("EURO STOXX Banks (SX7E), daily. Training ends 30 Dec 2022; "
           "every forecast after that uses only data known on its own day.")


# ============================================================================
# DATA (loaded once, then kept in memory)
# ============================================================================
@st.cache_data
def get_data():
    return load_data()


@st.cache_data
def get_garch_table():
    """Read the saved GARCH forecasts; build them (about 2 min) if missing."""
    path = os.path.join(gm.OUTPUT_DIR, "garch_forecasts.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col="origin", parse_dates=["origin", "date"])
    r = load_data()["bank_return"].dropna()
    fc = gm.build_forecast_table(r)
    os.makedirs(gm.OUTPUT_DIR, exist_ok=True)
    fc.to_csv(path)
    return fc


@st.cache_data
def get_mean_table():
    """OLS + ARMA + ARIMAX forecasts (ARIMA part takes about 7 min if not saved)."""
    return mr.build_mean_table(load_data())


with st.spinner("Loading data and forecasts (the very first run can take about 10 minutes)..."):
    df = get_data()
    garch_fc = get_garch_table()
    mean_fc = get_mean_table()


# ============================================================================
# SIDEBAR: the user's choices
# ============================================================================
st.sidebar.header("Forecast settings")
h = st.sidebar.radio("Horizon (trading days ahead)", [1, 5], horizontal=True)
max_eval = min(len(garch_fc), len(mean_fc))
n_eval = st.sidebar.slider("Evaluation window: last N forecast days",
                           min_value=250, max_value=max_eval,
                           value=max_eval, step=1)
lag_input = st.sidebar.number_input("DM test HAC lags (0 = automatic rule)",
                                    min_value=0, max_value=30, value=0, step=1)
lags = None if lag_input == 0 else int(lag_input)
st.sidebar.caption("Automatic rule: h - 1 lags (0 at h = 1, 4 at h = 5), as in the OLS and ARIMA code. "
                   "Every tab uses the same window, horizon and lags.")


# ============================================================================
# HELPERS
# ============================================================================
def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def verdict(ratio, p):
    """Plain-words result for a loss ratio and a DM p-value."""
    if ratio < 1 and p < 0.05:
        return "Beats the benchmark (significant at 5%)"
    if ratio < 1:
        return "Slightly better, but not significant"
    return "Loses to the benchmark"


# ============================================================================
# SCORE EVERYTHING FOR THE CHOSEN SETTINGS
# ============================================================================
try:
    vol_w = gm.slice_eval(garch_fc, n_eval)
    vol_board = gm.scoreboard(vol_w, h)
    vol_dm = gm.dm_table(vol_w, h, lags)
    mean_w = gm.slice_eval(mean_fc, n_eval)
    mean_board = mr.scoreboard(mean_w, h)
    mean_dm = mr.dm_table(mean_w, h, lags)
except ValueError as e:
    st.error(f"Can't score this choice: {e}")
    st.stop()

first_day = vol_w["date"].iloc[0].date()
last_day = vol_w["date"].iloc[-1].date()


# ============================================================================
# TABS
# ============================================================================
tab_data, tab_mean, tab_vol, tab_sum = st.tabs(
    ["📊 Overview and data", "🏁 Mean race (OLS, ARIMA)", "🌪️ Volatility race (GARCH)", "🏆 Summary"])

# ---------------------------------------------------------------- OVERVIEW
with tab_data:
    st.subheader("Can interest-rate stress and market fear predict European bank stocks?")
    st.markdown(
        "- **Target:** daily log return of the EURO STOXX Banks index (SX7E), in %.\n"
        "- **Predictors:** the daily change in the Italy-Germany 10-year spread "
        "(BTP-Bund, basis points) and the VSTOXX volatility index, both lagged one day.\n"
        "- **Mean race:** OLS, ARMA and ARIMAX forecast the return; benchmarks are "
        "a zero forecast and the historical mean.\n"
        "- **Volatility race:** GJR-GARCH-t and GARCH(1,1) forecast the variance; "
        "benchmarks are the historical average and the 20-day average of squared returns.")

    r = df["bank_return"].dropna()
    train = r.loc[:pd.Timestamp(TRAIN_END)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Sample", f"{r.index[0].date()} to {r.index[-1].date()}")
    c2.metric("Training days", f"{len(train)}")
    c3.metric("Forecast days", f"{len(r) - len(train)}")

    series = {"Bank index level (SX7E)": "SX7E",
              "Bank daily return (%)": "bank_return",
              "BTP-Bund spread (basis points)": "spread_bps",
              "VSTOXX (implied volatility)": "VSTOXX"}
    choice = st.selectbox("Series to plot", list(series))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(df.index, df[series[choice]], linewidth=0.8)
    ax.axvspan(pd.Timestamp(TRAIN_END), df.index[-1], color="orange", alpha=0.15,
               label="forecast period")
    ax.set_title(choice)
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    show_fig(fig)

    eval_part = r.loc[r.index > pd.Timestamp(TRAIN_END)]
    stats = pd.DataFrame({
        part: {"days": len(x), "mean %": x.mean(), "st. dev. %": x.std(),
               "annual vol %": x.std() * np.sqrt(252), "skewness": x.skew(),
               "kurtosis": x.kurt() + 3, "min %": x.min(), "max %": x.max()}
        for part, x in [("training", train), ("forecast period", eval_part), ("full sample", r)]})
    st.markdown("**Bank returns: descriptive statistics** (a normal distribution has "
                "skewness 0 and kurtosis 3)")
    st.dataframe(stats.round(3))

# ---------------------------------------------------------------- MEAN RACE
with tab_mean:
    st.subheader(f"Who forecasts the return best? h = {h}")
    st.write(f"Forecast days {first_day} to {last_day}; "
             f"{len(mean_w.dropna(subset=[f'actual_h{h}']))} forecasts scored.")

    best_mean = mean_board.loc[mr.MODELS, "RMSE"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Best model (lowest RMSE)", best_mean)
    c2.metric(f"{best_mean} RMSE vs historical mean",
              f"{mean_board.loc[best_mean, 'RMSE_ratio_mean']:.4f}",
              help="Below 1 = the model beats the historical-mean forecast.")
    p = mean_dm.loc[(mean_dm["model"] == best_mean) & (mean_dm["vs"] == "mean"), "p_SE"].iloc[0]
    c3.metric(f"DM p-value ({best_mean} vs mean, squared error)", f"{p:.3f}")

    st.markdown("### 🏁 Race replay: press Start")
    losses = rv.daily_losses(mean_w, h, mr.MODELS + mr.BENCHMARKS, lambda a, f: (a - f) ** 2)
    race = rv.race_figure(rv.race_positions(losses), f"Mean race, squared error, h = {h}")
    left, right = st.columns([3, 1])
    left.plotly_chart(race, theme=None, config={"displayModeBar": False})
    right.markdown("**Final standings**  \n" + rv.podium(mean_board, "RMSE"))

    st.markdown("**Scoreboard** (ratios below 1 = the model beats that benchmark)")
    st.dataframe(mean_board.round(4))
    st.markdown(f"**Diebold-Mariano tests** (positive = the model wins; "
                f"HAC lags = {mean_dm['lags'].iloc[0]})")
    st.dataframe(mean_dm.round(4), hide_index=True)
    show_fig(mr.plot_cum_loss(mean_w, h))

# ---------------------------------------------------------------- VOLATILITY RACE
with tab_vol:
    st.subheader(f"Who forecasts volatility best? h = {h}")
    st.write(f"Forecast days {first_day} to {last_day}; "
             f"{len(vol_w.dropna(subset=[f'actual_h{h}']))} forecasts scored.")

    winner = vol_board["QLIKE"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Lowest QLIKE", winner)
    c2.metric("GJR-t QLIKE vs 20-day average",
              f"{vol_board.loc['gjr', 'QLIKE_ratio_ma20']:.3f}",
              help="Below 1 = GJR-GARCH-t beats the naive benchmark.")
    p = vol_dm.loc[(vol_dm["model"] == "gjr") & (vol_dm["vs"] == "ma20"), "p_QLIKE"].iloc[0]
    c3.metric("DM p-value (GJR-t vs 20-day avg, QLIKE)", f"{p:.3f}")

    st.markdown("### 🏁 Race replay: press Start")
    losses = rv.daily_losses(vol_w, h, list(gm.MODELS) + gm.BENCHMARKS, gm.qlike)
    race = rv.race_figure(rv.race_positions(losses), f"Volatility race, QLIKE, h = {h}")
    left, right = st.columns([3, 1])
    left.plotly_chart(race, theme=None, config={"displayModeBar": False})
    right.markdown("**Final standings**  \n" + rv.podium(vol_board, "QLIKE"))

    st.markdown("**Scoreboard** (ratios below 1 = the model beats that benchmark)")
    st.dataframe(vol_board.round(4))
    st.markdown(f"**Diebold-Mariano tests** (positive = the model wins; "
                f"HAC lags = {vol_dm['lags'].iloc[0]})")
    st.dataframe(vol_dm.round(4), hide_index=True)
    show_fig(gm.plot_cum_loss(vol_w, h))
    show_fig(gm.plot_forecast_vs_realised(vol_w, h))

# ---------------------------------------------------------------- SUMMARY
with tab_sum:
    st.subheader(f"Both races at a glance: h = {h}, last {n_eval} forecast days")

    rows = []
    for race, board, dm, models, benches, loss, p_col in [
            ("Mean (return)", mean_board, mean_dm, mr.MODELS, mr.BENCHMARKS, "RMSE", "p_SE"),
            ("Volatility (variance)", vol_board, vol_dm, list(gm.MODELS), gm.BENCHMARKS, "QLIKE", "p_QLIKE")]:
        best = board.loc[models, loss].idxmin()
        bench = board.loc[benches, loss].idxmin()        # the toughest benchmark
        ratio = board.loc[best, loss] / board.loc[bench, loss]
        p = dm.loc[(dm["model"] == best) & (dm["vs"] == bench), p_col].iloc[0]
        rows.append({"race": race, "loss": loss, "best model": best,
                     "toughest benchmark": bench, "loss ratio": round(ratio, 4),
                     "DM p-value": round(p, 4), "verdict": verdict(ratio, p)})
    summary = pd.DataFrame(rows)
    st.dataframe(summary, hide_index=True)

    st.markdown(
        "**How to read this:** a loss ratio below 1 means the best model has a smaller "
        "average loss than the toughest naive benchmark; the Diebold-Mariano p-value says "
        "whether that gap is bigger than luck. Move the window and horizon in the sidebar "
        "to see how stable each result is.")