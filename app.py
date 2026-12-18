"""The Forecasting Horserace: EURO STOXX Banks (SX7E).

Run with:   streamlit run app.py

Every number, table and chart on every tab is recomputed from the race-card
settings at the top (data frequency, horizon, evaluation window, DM lags: automatic or manual):
change one and
the whole page updates.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import GARCH_model as gm
import mean_race as mr
import race_visuals as rv
from forecast_tests import verdict, dm_lags
from OLS_model import (load_data, missing_report, fit_training_sample, freq_cfg, out_dir,
                       FREQS, SPECS, TRAIN_END)

st.set_page_config(page_title="Forecasting Horserace: European banks", page_icon="🏇", layout="wide",
                   initial_sidebar_state="collapsed")

# ============================================================================
# COLOURS (cosmetic only: the app's palette; the theme itself is in
# .streamlit/config.toml). Charts saved by reproduce.py keep their own colours.
# ============================================================================
# Race-day palette: racing green, cream, gold, plus burgundy and slate silks.
BLACK, WHITE = "#000000", "#FFFFFF"
GREEN, CREAM, PAPER, RAIL = "#0B3D2E", "#F7F3E8", "#FFFDF7", "#D8CFB6"
GOLD, GOLD_LINE, BURGUNDY, SLATE, MUTED = "#C9A227", "#A8841A", "#8C1C13", "#1F3A5F", "#A8B5A2"
plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": RAIL, "axes.labelcolor": GREEN, "axes.titlecolor": GREEN,
    "text.color": GREEN, "xtick.color": GREEN, "ytick.color": GREEN,
    "legend.facecolor": PAPER, "legend.edgecolor": RAIL, "legend.labelcolor": GREEN,
    "axes.prop_cycle": plt.cycler(color=[GREEN, BURGUNDY, SLATE, BLACK, MUTED]),
})
# The plot functions in the modules use fixed default colours. In the app every
# line is mapped onto the palette instead, so that lines in the same chart are
# clearly different:
#   mean race:       OLS slate, ARMA green, ARIMAX burgundy (in every chart),
#                    historical mean black dashed
#   volatility race: GJR-GARCH-t burgundy, moving average green dashed
#   cumulative-loss charts: green, gold, slate
_RECOLOUR = {"#d62728": BURGUNDY,      # tab:red   - GJR-GARCH-t, ARIMAX
             "#1f77b4": GREEN,         # tab:blue  - ARMA, moving-average benchmark, 1st line
             "#ff7f0e": GOLD_LINE,     # tab:orange - 2nd line of the cumulative-loss charts
             "#2ca02c": SLATE,          # tab:green - OLS, 3rd line
             "#d3d3d3": MUTED,         # lightgray - realised values (kept in the background)
             "#000000": BLACK}         # black     - zero lines, historical mean


# ============================================================================
# DATA (cached per frequency: computed once, then kept in memory)
# ============================================================================
@st.cache_data
def get_data(freq):
    return load_data(freq=freq)


@st.cache_data
def get_garch_table(freq):
    """Read the saved GARCH forecasts if they match the data; otherwise build
    them (a few minutes for daily data, under a minute for weekly)."""
    cfg = freq_cfg(freq)
    path = os.path.join(out_dir(gm.OUTPUT_DIR, freq), "garch_forecasts.csv")
    r = load_data(freq=freq)["bank_return"].dropna()
    needed = [f"{m}_h{h}" for m in list(gm.MODELS) + gm.BENCHMARKS + ["actual"]
              for h in cfg["horizons"]]
    if os.path.exists(path):
        fc = pd.read_csv(path, index_col="origin", parse_dates=["origin", "date"])
        if mr.cache_matches(fc, r.index, columns=needed):
            return fc
    fc = gm.build_forecast_table(r, freq=freq)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fc.to_csv(path)
    return fc


@st.cache_data
def get_mean_table(freq):
    """OLS + ARMA + ARIMAX forecasts (ARIMA part takes a few minutes if not saved)."""
    return mr.build_mean_table(load_data(freq=freq), freq=freq)


@st.cache_data
def get_arma_orders(freq):
    """(p, q) chosen by BIC on the training sample, per model: read from the
    saved BIC table, or recomputed (training data only) if it is missing."""
    import ARIMA3 as am
    path = os.path.join(out_dir(am.OUTPUT_DIR, freq), "arima_bic.csv")
    if os.path.exists(path):
        bic = pd.read_csv(path)
        bic = bic[bic["p"] + bic["q"] >= 1]
        return {m: tuple(int(v) for v in bic[bic["model"] == m].sort_values("BIC").iloc[0][["p", "q"]])
                for m in am.MODEL_NAMES}
    return am.select_orders(load_data(freq=freq), min_train=freq_cfg(freq)["min_train"])["orders"]


@st.cache_data
def get_missing_report():
    return missing_report()


@st.cache_data
def get_insample_ols(freq, h):
    """Training-sample OLS (HAC standard errors), baseline specification."""
    return fit_training_sample(load_data(freq=freq), SPECS["baseline"], horizon=h, verbose=False)


# ============================================================================
# RACE-DAY LOOK (cosmetic only): banner, race card and card styling
# ============================================================================
st.markdown(f"""
<style>
.block-container {{padding-top: 3.6rem;}}
.race-banner {{background:{GREEN}; border-bottom:5px solid {GOLD}; border-radius:8px;
  padding:18px 26px; display:flex; justify-content:space-between; align-items:center;
  margin-bottom:0.9rem;}}
.race-banner .kicker {{color:{GOLD}; font-size:0.78rem; letter-spacing:0.14em;
  text-transform:uppercase;}}
.race-banner h1 {{color:{CREAM}; font-family:Georgia, 'Times New Roman', serif;
  font-size:2.1rem; margin:0.1rem 0 0.15rem 0; padding:0;}}
.race-banner .strap {{color:#BFD6C8; font-size:0.95rem;}}
.race-banner .rosette {{font-size:3rem; line-height:1;}}
.st-key-racecard {{background:{PAPER}; border-left:5px solid {GOLD} !important;}}
.racecard-title {{font-family:Georgia, 'Times New Roman', serif; color:{GREEN};
  font-size:1.05rem; font-weight:700; letter-spacing:0.04em;}}
[data-testid="stMetric"] {{background:{PAPER}; border:1px solid {RAIL};
  border-top:4px solid {GOLD}; border-radius:6px; padding:10px 14px;}}
[data-testid="stMetricValue"] {{font-family:Georgia, 'Times New Roman', serif;}}
.stTabs [data-baseweb="tab"] {{font-size:1rem;}}
</style>
<div class="race-banner">
  <div>
    <div class="kicker">Race day &middot; the SX7E Stakes &middot; European banks</div>
    <h1>The Forecasting Horserace</h1>
    <div class="strap">Can sovereign stress and market fear call the race? Two races:
      the return and the size of its moves.</div>
  </div>
  <div class="rosette">🏇</div>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# RACE CARD: the user's choices (everything below depends on these)
# ============================================================================
racecard = st.container(border=True, key="racecard")
racecard.markdown('<div class="racecard-title">📋 RACE CARD: forecast settings</div>',
                  unsafe_allow_html=True)
col_freq, col_h, col_win, col_lag = racecard.columns([1.1, 1.0, 2.4, 1.5], gap="large")
freq = col_freq.radio("Data frequency", list(FREQS), horizontal=True,
                      format_func=str.capitalize,
                      help="Weekly data = each week's last close (Friday), built from the "
                           "cleaned daily data. Every model is re-estimated on the weekly data.")
cfg = freq_cfg(freq)
unit, units = cfg["unit"], cfg["units"]
MA_NAME = gm.ma_label(freq)                        # e.g. "20-day average" / "13-week average"
NAMES = {"ma": MA_NAME.replace("average", "avg")}  # display names for the race visuals
# ARMA / ARIMAX shown with their BIC orders in ARIMA(p, d, q) notation (d = 0), e.g. ARMA(1,0,0)
ARIMA_LABELS = {m: f"{m.upper()}({p},0,{q})" for m, (p, q) in get_arma_orders(freq).items()}
NAMES.update(ARIMA_LABELS)

with st.spinner(f"Loading {freq} data and forecasts (the very first run can take several "
                "minutes while every model is re-estimated)..."):
    df = get_data(freq)
    garch_fc = get_garch_table(freq)
    mean_fc = get_mean_table(freq)

h = col_h.radio(f"Horizon ({units} ahead)", cfg["horizons"], horizontal=True,
                key=f"h_{freq}")
max_eval = min(len(garch_fc), len(mean_fc))
min_eval = min(cfg["min_eval"], max_eval)
n_eval = col_win.slider(f"Evaluation window: last N forecast {units}",
                        min_value=min_eval, max_value=max_eval, value=max_eval, step=1,
                        key=f"n_eval_{freq}",
                        help=f"Keeps the **last N** forecast {units} (the brief asks for at "
                             f"least {cfg['min_eval']}). The training sample (to 30 Dec 2022) "
                             "and the model choices stay fixed, and every forecast still uses "
                             "only data up to its own date, so shortening the window just "
                             "drops the earliest forecasts from the scoring.")
auto_lags = dm_lags(n_eval, h)
lag_mode = col_lag.radio("DM test HAC lags", ["Automatic", "Manual"], horizontal=True,
                         key="lag_mode",
                         help="Number of lags in the Newey-West (HAC) variance of the "
                              "Diebold-Mariano and Mincer-Zarnowitz tests.")
if lag_mode == "Manual":
    lags = int(col_lag.number_input("Number of HAC lags", min_value=0, max_value=30,
                                    value=auto_lags, step=1, key=f"lag_n_{freq}"))
    racecard.caption(f"Manual: {lags} lags in every DM and Mincer-Zarnowitz test "
                     f"(the automatic rule would use {auto_lags}). DM statistics use the "
                     "Harvey-Leybourne-Newbold small-sample correction.")
else:
    lags = None
    racecard.caption(f"Automatic rule: max(h - 1, Newey-West rule 4(n/100)^(2/9)) = "
                     f"{auto_lags} lags for the current window. DM statistics use the "
                     "Harvey-Leybourne-Newbold small-sample correction. "
                     "Every tab uses the same frequency, window, horizon and lags.")

st.caption(f"EURO STOXX Banks (SX7E), **{freq}** data. Training ends 30 Dec 2022; "
           f"every forecast after that uses only data known at its own date.")


# ============================================================================
# HELPERS
# ============================================================================
def show_fig(fig):
    """Recolour a figure to the app's palette, then show it."""
    from matplotlib.colors import to_hex

    def recolour(artist, label=""):
        label = label.lower()
        try:
            if label.startswith("arimax"):           # one colour per mean model, in every chart
                artist.set_color(BURGUNDY)
            elif label.startswith("arma"):
                artist.set_color(GREEN)
            elif label.startswith("ols"):
                artist.set_color(SLATE)
            else:
                artist.set_color(_RECOLOUR.get(to_hex(artist.get_color()), artist.get_color()))
        except (AttributeError, ValueError, TypeError):
            pass

    for ax in fig.axes:
        for line in ax.get_lines():
            recolour(line, str(line.get_label()))
        leg = ax.get_legend()
        if leg is not None:                          # legend keys are copies: recolour them too
            handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
            for handle, text in zip(handles, leg.get_texts()):
                recolour(handle, text.get_text())
                text.set_text(arima_label(text.get_text()))
    st.pyplot(fig)
    plt.close(fig)


def name(key):
    return NAMES.get(key, rv.NAMES.get(key, key))


def arima_label(text):
    """Replace a bare "arma" / "arimax" in a label with the model and its order."""
    import re
    return re.sub(r"\b(arimax|arma)\b", lambda m: ARIMA_LABELS.get(m.group(1).lower(), m.group(1)),
                  text, flags=re.IGNORECASE)


def arima_rows(df, cols=("model", "vs", "vs benchmark")):
    """Table copy with arma / arimax keys shown with their orders (index and model columns)."""
    out = df.rename(index=ARIMA_LABELS)
    for c in cols:
        if c in out.columns:
            out[c] = out[c].replace(ARIMA_LABELS)
    return out


def show_verdicts(ver, loss):
    """Verdict table; a plain warning for every model that loses to a benchmark."""
    st.markdown(f"**Verdicts** ({loss} ratio to each benchmark, DM p-value; "
                "a ratio above 1 = the model LOSES to the naive forecast)")
    st.dataframe(arima_rows(ver).round(4), hide_index=True)
    losers = ver[ver[f"{loss} ratio"] > 1]
    if len(losers):
        st.warning("**Loses to the naive benchmark:** " + "; ".join(
            f"{name(r['model'])} vs {name(r['vs benchmark'])} "
            f"(ratio {r[f'{loss} ratio']:.4f}, DM p = {r['DM p-value']:.3f})"
            for _, r in losers.iterrows()))


def describe(x):
    return {"observations": len(x), "mean %": x.mean(), "st. dev. %": x.std(),
            "annual vol %": x.std() * np.sqrt(cfg["per_year"]), "skewness": x.skew(),
            "kurtosis": x.kurt() + 3, "min %": x.min(), "max %": x.max()}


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


# ---- warning when HAC lags are set to 0 by hand --------------------------------
# Ljung-Box test on every DM loss differential of the current window (both races).
# The test results are not shown in the app (they are saved by reproduce.py in
# *_dm_serialcorr_h*.csv); they only decide whether the pop-up appears.
@st.cache_data(show_spinner=False)
def serial_corr_counts(freq, h, n_eval):
    m = mr.dm_serial_table(gm.slice_eval(get_mean_table(freq), n_eval), h)
    v = gm.dm_serial_table(gm.slice_eval(get_garch_table(freq), n_eval), h)
    return (int(m["serially_correlated_5%"].sum()), len(m),
            int(v["serially_correlated_5%"].sum()), len(v))


@st.dialog("Be careful: zero HAC lags")
def zero_lag_warning(msg):
    st.markdown(msg)
    if st.button("OK, I understand"):
        st.rerun()


zero_lags = lag_mode == "Manual" and lags == 0
if zero_lags:
    n_m, tot_m, n_v, tot_v = serial_corr_counts(freq, h, n_eval)
    if n_m + n_v > 0 and st.session_state.get("zero_lag_warned") != (freq, h):
        st.session_state["zero_lag_warned"] = (freq, h)
        overlap = (f" With h = {h} the forecast periods also overlap, which creates serial "
                   "correlation by construction." if h > 1 else "")
        zero_lag_warning(
            f"There is **serial correlation in the loss differentials** of the h = {h} "
            f"forecasts in this window (Ljung-Box test, 5%: {n_m} of {tot_m} mean-race and "
            f"{n_v} of {tot_v} volatility-race comparisons).{overlap}\n\n"
            "With 0 HAC lags the Diebold-Mariano test ignores this correlation, so its "
            "p-values (and the verdicts based on them) can be misleading. "
            f"The automatic rule would use **{auto_lags} lags**.")
else:
    st.session_state["zero_lag_warned"] = None

first_day = vol_w["date"].iloc[0]                 # first forecast target in the window
last_day = vol_w["date"].iloc[-1]
n_scored = len(vol_w.dropna(subset=[f"actual_h{h}"]))


# ============================================================================
# TABS
# ============================================================================
tab_data, tab_mean, tab_vol, tab_sum, tab_models = st.tabs(
    [":material/fence: Paddock · Overview and data", ":material/trending_up: Mean race (OLS, ARIMA)",
     ":material/airwave: Volatility race (GARCH)", ":material/emoji_events: Results board · Summary",
     ":material/menu_book: Form guide · Models explained"])

# ---------------------------------------------------------------- OVERVIEW
with tab_data:
    st.subheader("Can interest-rate stress and market fear predict European bank stocks?")
    st.markdown(
        f"- **Target:** {freq} log return of the EURO STOXX Banks index (SX7E), in %.\n"
        f"- **Predictors:** the {freq} change in the Italy-Germany 10-year spread "
        f"(BTP-Bund, basis points) and the VSTOXX volatility index, both lagged one {unit}.\n"
        "- **Mean race:** OLS, ARMA and ARIMAX forecast the return; benchmarks are "
        "a zero forecast and the historical mean.\n"
        "- **Volatility race:** GJR-GARCH-t and GARCH(1,1) forecast the variance; "
        f"benchmarks are the historical average and the {MA_NAME} of squared returns.")

    r = df["bank_return"].dropna()
    train = r.loc[:pd.Timestamp(TRAIN_END)]
    window = r.loc[first_day:last_day]
    not_scored = max_eval - n_eval
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sample", f"{r.index[0].year}-{r.index[-1].year}",
              help=f"{r.index[0].date()} to {r.index[-1].date()}")
    c2.metric(f"Training {units}", f"{len(train)}")
    c3.metric(f"Forecast {units} scored", f"{n_eval}",
              delta=f"{not_scored} earlier forecasts left out" if not_scored else None,
              delta_color="off")
    share = 100 * n_eval / len(r)
    c4.metric("Evaluation share", f"{share:.1f}%")
    st.caption(f"Evaluation window: {first_day.date()} to {last_day.date()}. "
               + ("It is longer than the usual 20-30% so that it holds almost four full years, "
                  "including the 2023 bank-stress episode and the end of the ECB hiking cycle. "
                  "The split was fixed before any forecast was scored. "
                  if share > 30 else "")
               + "Use the race-card slider to evaluate on a shorter window.")

    series = {"Bank index level (SX7E)": "SX7E",
              f"Bank {freq} return (%)": "bank_return",
              "BTP-Bund spread (basis points)": "spread_bps",
              "VSTOXX (implied volatility)": "VSTOXX"}
    choice = st.selectbox("Series to plot", list(series))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(df.index, df[series[choice]], linewidth=0.8, color=GREEN)
    if not_scored:
        ax.axvspan(pd.Timestamp(TRAIN_END), first_day, color=RAIL, alpha=0.7,
                   label="forecast, not in the evaluation window")
    ax.axvspan(first_day, df.index[-1], color=GOLD, alpha=0.22,
               label=f"evaluation window (last {n_eval} {units})")
    ax.set_title(f"{choice}, {freq}")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    show_fig(fig)

    stats = pd.DataFrame({part: describe(x) for part, x in
                          [("training", train), (f"evaluation window (last {n_eval})", window),
                           ("full sample", r)]})
    st.markdown(f"**Bank {freq} returns: descriptive statistics** (a normal distribution has "
                "skewness 0 and kurtosis 3). The evaluation column follows the slider.")
    st.dataframe(stats.round(3))

    with st.expander("Why these predictors? (economic rationale and training-sample OLS)"):
        st.markdown(
            "- **BTP-Bund spread change.** Euro-area banks hold large amounts of their own "
            "government's bonds (the *sovereign-bank nexus*). When Italian yields rise relative "
            "to German ones, those bonds lose value and bank funding gets more expensive, so "
            "bank shares should fall. Expected sign: **negative**. We use the *change* "
            "because the level of the spread is close to a unit root.\n"
            "- **VSTOXX.** Euro-area implied volatility, the market's fear gauge. High fear means "
            "investors demand a higher risk premium, which points to higher expected returns "
            "afterwards. Expected sign: **positive**. It also signals turbulent times ahead, "
            "which is why the volatility race exists.\n"
            f"- Both are dated at the forecast origin (known at that {unit}'s close), so there "
            "is no look-ahead.")
        fit = get_insample_ols(freq, h)
        st.markdown(f"Training-sample OLS, {freq} data, h = {h} (race-card horizon):")
        st.dataframe(fit["table"].round(4))
        st.caption(f"Training sample only, Newey-West (HAC) standard errors. n = {fit['n']}, "
                   f"R2 = {fit['r2']:.4f}, adj. R2 = {fit['adj_r2']:.4f}, Ljung-Box(10) p = "
                   f"{fit['ljung_box_p']:.3f}, ARCH-LM(5) p = {fit['arch_lm_p']:.4f}.")

    with st.expander("Data: source, missing values and non-trading days"):
        st.markdown(
            "**Source:** Bloomberg Terminal (SX7E, SX5E, V2X, GBTPGR10, GDBR10), downloaded "
            "20/11/2026; stored as CSV files in `data/` (see `data/SOURCES.md`).\n\n"
            "**Calendar:** the SX7E trading days are the master calendar. Days on which only "
            "the bond or VSTOXX markets traded are ignored. The 1 May exchange holidays, on "
            "which the data repeats the previous SX7E close (a fake 0% return), are removed.\n\n"
            "**Missing values:** remaining gaps in the yields and VSTOXX on SX7E trading days "
            "(mostly 24 and 31 December) are filled with the **last known value** only, never "
            "from the future.\n\n"
            "**Weekly data:** the last close of each week (Friday, or Thursday when Friday is a "
            "holiday), taken from the cleaned daily data. The final, incomplete week "
            "(the data ends on Wednesday 18 Nov 2026) is dropped.\n\n"
            "Gaps in the daily data before filling:")
        st.dataframe(get_missing_report())

# ---------------------------------------------------------------- MEAN RACE
with tab_mean:
    st.subheader(f"Who forecasts the return best? {freq.capitalize()}, h = {h}")
    st.write(f"Forecast {units} {first_day.date()} to {last_day.date()}; "
             f"{len(mean_w.dropna(subset=[f'actual_h{h}']))} forecasts scored.")

    best_mean = mean_board.loc[mr.MODELS, "RMSE"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Best model (lowest RMSE)", name(best_mean))
    c2.metric(f"{name(best_mean)} RMSE vs historical mean",
              f"{mean_board.loc[best_mean, 'RMSE_ratio_mean']:.4f}",
              help="Below 1 = the model beats the historical-mean forecast.")
    p = mean_dm.loc[(mean_dm["model"] == best_mean) & (mean_dm["vs"] == "mean"), "p_SE"].iloc[0]
    c3.metric(f"DM p-value ({name(best_mean)} vs mean, squared error)", f"{p:.3f}")

    st.markdown("### 🏁 Race replay: press *They're off!*")
    losses = rv.daily_losses(mean_w, h, mr.MODELS + mr.BENCHMARKS, lambda a, f: (a - f) ** 2)
    race = rv.race_figure(rv.race_positions(losses),
                          f"Mean race, squared error, {freq}, h = {h}", NAMES)
    left, right = st.columns([3, 1])
    left.plotly_chart(race, theme=None, config={"displayModeBar": False})
    right.markdown(rv.results_board(mean_board, "RMSE", NAMES), unsafe_allow_html=True)

    st.markdown("**Forecasts against realised returns** over the evaluation window")
    show_fig(mr.plot_forecast_vs_realised(mean_w, h, freq))

    st.markdown("**Scoreboard** (ratios below 1 = the model beats that benchmark)")
    st.dataframe(arima_rows(mean_board).round(4))
    show_verdicts(mr.verdicts(mean_board, mean_dm), "RMSE")
    st.markdown(f"**Diebold-Mariano tests** (positive = the model wins; "
                f"HAC lags = {mean_dm['lags'].iloc[0]}, HLN-corrected). Includes the mean "
                "models against each other: ARIMAX vs ARMA, ARIMAX vs OLS, ARMA vs OLS.")
    st.dataframe(arima_rows(mean_dm).round(4), hide_index=True)
    st.markdown("**Cumulative loss differentials: who is winning as time goes by**")
    show_fig(mr.plot_cum_loss(mean_w, h))
    with st.expander("Extra test: Mincer-Zarnowitz regression"):
        st.markdown("Regress the realised return on the forecast. An unbiased forecast has "
                    "a = 0 and b = 1; MZ_p is the HAC Wald test of both.")
        st.dataframe(arima_rows(mr.extra_tests(mean_w, h, lags)).round(4))

# ---------------------------------------------------------------- VOLATILITY RACE
with tab_vol:
    st.subheader(f"Who forecasts volatility best? {freq.capitalize()}, h = {h}")
    st.write(f"Forecast {units} {first_day.date()} to {last_day.date()}; "
             f"{n_scored} forecasts scored.")

    winner = vol_board["QLIKE"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Lowest QLIKE", name(winner))
    c2.metric(f"GJR-t QLIKE vs {MA_NAME}",
              f"{vol_board.loc['gjr', 'QLIKE_ratio_ma']:.3f}",
              help="Below 1 = GJR-GARCH-t beats the naive benchmark.")
    p = vol_dm.loc[(vol_dm["model"] == "gjr") & (vol_dm["vs"] == "ma"), "p_QLIKE"].iloc[0]
    c3.metric(f"DM p-value (GJR-t vs {MA_NAME}, QLIKE)", f"{p:.3f}")

    st.markdown("### 🏁 Race replay: press *They're off!*")
    losses = rv.daily_losses(vol_w, h, list(gm.MODELS) + gm.BENCHMARKS, gm.qlike)
    race = rv.race_figure(rv.race_positions(losses), f"Volatility race, QLIKE, {freq}, h = {h}",
                          NAMES)
    left, right = st.columns([3, 1])
    left.plotly_chart(race, theme=None, config={"displayModeBar": False})
    right.markdown(rv.results_board(vol_board, "QLIKE", NAMES), unsafe_allow_html=True)

    st.markdown("**Forecasts against realised volatility** over the evaluation window")
    show_fig(gm.plot_forecast_vs_realised(vol_w, h, freq))

    st.markdown("**Scoreboard** (ratios below 1 = the model beats that benchmark; `ma` = "
                f"{MA_NAME}). QLIKE = a/f - ln(a/f) - 1, which is never negative, so its "
                "ratios are meaningful.")
    st.dataframe(vol_board.round(4))
    show_verdicts(gm.verdicts(vol_board, vol_dm), "QLIKE")
    st.markdown(f"**Diebold-Mariano tests** (positive = the model wins; "
                f"HAC lags = {vol_dm['lags'].iloc[0]}, HLN-corrected)")
    st.dataframe(vol_dm.round(4), hide_index=True)
    st.markdown("**Cumulative loss differentials: who is winning as time goes by**")
    show_fig(gm.plot_cum_loss(vol_w, h))
    with st.expander("Extra test: Mincer-Zarnowitz regression of realised variance"):
        st.markdown("An unbiased variance forecast has a = 0 and b = 1; p_Wald is the HAC Wald "
                    "test of both. Squared returns are a noisy proxy, so a low R2 is normal.")
        st.dataframe(gm.mz_table(vol_w, h, lags).round(4))

# ---------------------------------------------------------------- SUMMARY
with tab_sum:
    st.subheader(f"Both races at a glance: {freq}, h = {h}, last {n_eval} forecast {units}")

    rows = []
    for race_name, board, dm, models, benches, loss, p_col in [
            ("Mean (return)", mean_board, mean_dm, mr.MODELS, mr.BENCHMARKS, "RMSE", "p_SE"),
            ("Volatility (variance)", vol_board, vol_dm, list(gm.MODELS), gm.BENCHMARKS,
             "QLIKE", "p_QLIKE")]:
        best = board.loc[models, loss].idxmin()
        bench = board.loc[benches, loss].idxmin()        # the toughest benchmark
        ratio = board.loc[best, loss] / board.loc[bench, loss]
        p = dm.loc[(dm["model"] == best) & (dm["vs"] == bench), p_col].iloc[0]
        rows.append({"race": race_name, "loss": loss, "best model": name(best),
                     "toughest benchmark": name(bench), "loss ratio": round(ratio, 4),
                     "DM p-value": round(p, 4), "verdict": verdict(ratio, p)})
    summary = pd.DataFrame(rows)
    st.dataframe(summary, hide_index=True)

    st.markdown(
        "**How to read this:** a loss ratio below 1 means the best model has a smaller "
        "average loss than the toughest naive benchmark; the Diebold-Mariano p-value says "
        "whether that gap is bigger than luck. Change the frequency, window and horizon in "
        "the race card to see how stable each result is. A ratio above 1 means the best model "
        "still **loses** to the naive forecast, which is common for returns.")

# ---------------------------------------------------------------- MODELS EXPLAINED
with tab_models:
    orders = get_arma_orders(freq)
    (p_arma, q_arma), (p_x, q_x) = orders["arma"], orders["arimax"]
    hs = " and ".join(str(x) for x in cfg["horizons"])
    st.subheader("The models in plain words")
    st.markdown(
        "Two separate races. The **mean race** tries to predict the bank index's *return* "
        "(will it go up or down, and by how much). The **volatility race** tries to predict how "
        "*big the moves* will be, whatever their direction. Every model is re-estimated at "
        f"every forecast date using only data known at that date, and predicts {hs} "
        f"{units} ahead. Specifications below are for the **{freq}** data (switch in the race card).")

    st.markdown("### 🏁 Mean race: predicting the return")
    with st.expander("OLS regression (with outside information)", expanded=True):
        st.markdown(
            "Draws the best straight-line relationship between past "
            "market conditions and the next return, then uses today's conditions to predict "
            "tomorrow. Here the conditions are the change in the Italy-Germany bond spread "
            "(a measure of euro-area stress) and the VSTOXX (a measure of market fear).")
        st.latex(r"r_{t+1} + \dots + r_{t+h} = a + b_1\,\Delta\text{spread}_t "
                 r"+ b_2\,\text{VSTOXX}_t + \varepsilon")
        st.markdown(f"- *r* = {freq} log return of the bank index in %; *h* = horizon "
                    f"({hs} {units})\n"
                    "- Estimated by ordinary least squares on all data up to the forecast date "
                    "(expanding window)")
    with st.expander(f"ARMA({p_arma},0,{q_arma}): the return's own past only"):
        st.markdown(
            "Predicts the next return from the bank index's own recent "
            "returns and its own recent forecast errors, with no outside information. If "
            "returns tend to continue or reverse a little, this model picks it up.")
        st.latex(r"r_t = c + \sum_{i=1}^{p}\phi_i r_{t-i} + \sum_{j=1}^{q}\theta_j\varepsilon_{t-j}"
                 r" + \varepsilon_t")
        st.markdown(f"- Here **p = {p_arma}** past returns and **q = {q_arma}** past errors, "
                    "chosen by the BIC criterion on the training sample only (2016-2022), "
                    "from all combinations up to 2 and 2\n"
                    "- The *I* in ARIMA (differencing) is 0, because returns are already "
                    "stationary (ADF test)\n"
                    "- The h-period forecast is the sum of the 1, 2, ..., h-step forecasts")
    with st.expander(f"ARIMAX({p_x},0,{q_x}): own past + outside information"):
        st.markdown(
            "The ARMA model plus the same two outside indicators as the "
            "OLS model. It combines both ideas: the return's own momentum and market stress.")
        st.latex(r"r_t = c + \sum_{i=1}^{p}\phi_i r_{t-i} + \sum_{j=1}^{q}\theta_j\varepsilon_{t-j}"
                 r" + b_1\,\Delta\text{spread}_{t-1} + b_2\,\text{VSTOXX}_{t-1} + \varepsilon_t")
        st.markdown(f"- Here **p = {p_x}**, **q = {q_x}** (BIC, training sample only)\n"
                    f"- The outside indicators enter with a one-{unit} delay, so only known "
                    "values are used. For forecast steps 2 to h the spread change is assumed "
                    "to be 0 and the VSTOXX to stay at its last value")
    with st.expander("Benchmarks: zero and historical mean"):
        st.markdown(
            "Two naive guesses that every model must beat to be useful.\n"
            "- **Zero:** always predicts a return of 0%.\n"
            "- **Historical mean:** always predicts the average return so far "
            "(times h for an h-period return).")

    st.markdown("### 🌪️ Volatility race: predicting the size of the moves")
    with st.expander("GARCH(1,1) with normal errors", expanded=True):
        st.markdown(
            "Markets have calm spells and stormy spells. GARCH predicts "
            "tomorrow's variance (the expected size of the squared move) from a long-run level, "
            "yesterday's surprise and yesterday's variance, so a big move today means more "
            "big moves are expected soon, slowly fading back to normal.")
        st.latex(r"\sigma^2_t = \omega + \alpha\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}, "
                 r"\qquad r_t = \mu + \varepsilon_t,\; \varepsilon_t \sim N(0, \sigma^2_t)")
        st.markdown("- Constant mean, one lag of each term (1,1), normally distributed shocks\n"
                    "- The h-period forecast is the sum of the 1, 2, ..., h-step variance forecasts")
    with st.expander("GJR-GARCH(1,1) with Student-t errors (the main model)"):
        st.markdown(
            "GARCH with two improvements. (1) *Bad news counts more:* a fall "
            "raises future volatility more than a rise of the same size (the 'leverage effect'). "
            "(2) *Fat tails:* extreme days happen more often than a normal distribution allows, "
            "so the shocks follow a Student-t distribution.")
        st.latex(r"\sigma^2_t = \omega + (\alpha + \gamma\,\mathbf{1}[\varepsilon_{t-1}<0])"
                 r"\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}, \qquad "
                 r"\varepsilon_t \sim \text{Student-}t")
        st.markdown("- Chosen from four candidates (GARCH and GJR, normal and Student-t) by "
                    "AIC, BIC and a likelihood-ratio test on the training sample only; "
                    "it wins on both the daily and the weekly training data")
    with st.expander(f"Benchmarks: historical average and {MA_NAME}"):
        st.markdown(
            "Two naive guesses of the size of the moves.\n"
            "- **Historical average:** the average squared return of the whole past.\n"
            f"- **{MA_NAME.capitalize()}:** the average squared return of the last "
            f"{cfg['ma_window']} {units}, so it follows recent calm or stormy spells.")

    st.markdown("### 🏆 How the races are scored")
    st.markdown(
        "- **RMSE / MAE** (mean race): the typical size of the forecast error; lower is better.\n"
        "- **Variance RMSE / QLIKE** (volatility race): the error in predicting the squared "
        "move. QLIKE punishes predicting too little risk more than too much, and copes "
        "better with noisy data.\n"
        "- **Loss ratio:** model loss / benchmark loss. Below 1 = the model beats the naive "
        "guess; above 1 = it loses.\n"
        "- **Diebold-Mariano test:** is the difference between two models bigger than luck? "
        "A p-value below 0.05 = yes, at the usual 5% level.\n"
        "- **Mincer-Zarnowitz regression:** checks whether forecasts are systematically too "
        "high or too low.")

