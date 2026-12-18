# The Forecasting Horserace: European bank stocks

FIN41660 Financial Econometrics group project. Group:

**Question:** can interest-rate stress (the Italy-Germany 10-year spread) and market fear
(VSTOXX) help forecast the returns and the volatility of European bank stocks
(EURO STOXX Banks, SX7E)?

## Quick start

```
pip install -r requirements.txt
python reproduce.py        # every table and figure, daily AND weekly (4-15 min)
streamlit run app.py       # the interactive app (opens in the browser)
```

Run both commands from this folder. The data is read from the CSV files in `data/`.
`python reproduce.py FE_GP_Raw_Data.xlsx` runs everything from the original workbook
instead, and gives identical results. `python reproduce.py --freq daily` (or `weekly`) runs
one frequency only.
The first time the app starts without saved forecasts it builds them (about 10 min);
after `reproduce.py` has run it starts in seconds. Saved forecasts that no longer match
the data are rebuilt automatically.

## Data

`data/*.csv`, one file per series (Date, Value), daily, 4 Jan 2016 to 18 Nov 2026.
These are the same data as the sheets of `FE_GP_Raw_Data.xlsx`:

| File | Series | Use |
|---|---|---|
| `SX7E.csv` | EURO STOXX Banks index | target: daily log return in % |
| `Italy_10Y.csv` | Italy 10-year yield (GBTPGR10) | spread = Italy - Germany, in basis points |
| `Germany_10Y.csv` | Germany 10-year yield (GDBR10) | |
| `VSTOXX.csv` | euro-area implied volatility (V2X) | predictor |
| `SX5E.csv` | EURO STOXX 50 index | robustness (OLS) |

**Source:** Bloomberg Terminal, downloaded 20/11/2026 by Sahil Arora. Full details are
in `data/SOURCES.md`.

**Non-trading days.** The SX7E trading days are the master calendar (left join), so days
on which only the bond or VSTOXX markets traded are ignored. On every 1 May exchange
holiday the data has an SX7E row that repeats the previous close (a fake 0% return) and no
VSTOXX value. These 8 rows (2017-2020, 2023-2026) are removed (`stale_days` in
`OLS_model.py`). Switch this off with `DROP_STALE_HOLIDAYS = False`.

**Missing values.** On SX7E trading days, before filling: VSTOXX 20 gaps (8 on 1 May, 12
on 24/31 December), Italy 10Y 5, Germany 10Y 3. After the holiday rows are dropped, the
remaining 12 + 3 + 1 gaps are filled with the **last known value only**, never from the
future. `ols_output/missing_values.csv` lists every gap by date.

## Why these predictors (economic rationale)

* **Change in the BTP-Bund spread** (Italy minus Germany 10-year yield, bp). Euro-area banks
  hold large amounts of their own government's debt (the *sovereign-bank nexus*). A widening
  spread cuts the value of those holdings and raises bank funding costs, so bank
  shares should fall. Expected sign: **negative**. We use the daily change because the level
  is close to a unit root.
* **VSTOXX** (euro-area implied volatility, the market's fear gauge). High fear means a high
  risk premium, so higher expected returns afterwards. Expected sign: **positive**. It also
  signals turbulence ahead, which links it to the volatility race.
* Both are dated at the forecast origin (known at its close), so there is no look-ahead.
  The training-sample OLS fit with HAC standard errors is saved to
  `ols_output/ols_insample.csv` and shown in the app.

## Daily or weekly data

Everything runs at two frequencies. Pick one in the app's sidebar; `reproduce.py` runs both.

| | Daily | Weekly |
|---|---|---|
| Observations | 2,785 returns | 566 returns (Friday closes) |
| Forecasts (from 2 Jan 2023) | 992 | 202 |
| Horizons | 1 and 5 trading days | 1 and 4 weeks |
| Volatility benchmark (moving average) | 20 days | 13 weeks |
| Minimum evaluation window in the app | 250 (brief: 250) | 100 (brief: 100) |
| Output folders | `ols_output/`, `arima_output/`, ... | `ols_output_weekly/`, `arima_output_weekly/`, ... |

Weekly data is built from the cleaned daily data (holidays removed, gaps filled forward)
by keeping each week's last close (Friday, or Thursday when Friday is a holiday). The last,
incomplete week (the data ends on Wednesday 18 Nov 2026) is dropped. Weekly returns, spread
changes and VSTOXX levels are computed from those closes. Every model is re-estimated
on the weekly data, and the ARMA orders are re-chosen by BIC on the weekly training sample.
The GARCH choice (GJR-t) is checked on the weekly training sample too: it also has the
lowest AIC and BIC there. All settings live in `FREQS` in `OLS_model.py`.

## Design

- Training sample: up to 30 Dec 2022. Forecast period: 2 Jan 2023 to 18 Nov 2026, 992 days
  (about 36% of the sample). This is longer than the usual 20-30% so that the evaluation
  covers almost four full years, including the 2023 bank-stress episode and the end of
  the ECB hiking cycle. It was fixed before any forecast was scored (`TRAIN_END` in
  `OLS_model.py`). The app's slider evaluates shorter windows.
- Expanding window: every model is re-estimated on every forecast day (week) using only
  data known that day. Horizons: 1 and 5 trading days (weekly: 1 and 4 weeks).
- Mean race: OLS (lagged spread change + VSTOXX), ARMA and ARIMAX, against a zero
  forecast and the historical mean (h x the mean of all daily returns up to the origin;
  the same definition in every module). Losses: RMSE and MAE.
- Volatility race: GJR-GARCH(1,1) with Student-t errors (chosen on the training sample by
  AIC, BIC and an LR test) and GARCH(1,1)-normal, against the historical average and the
  20-day (weekly: 13-week) average of squared returns. Losses: variance RMSE and QLIKE in its normalised
  form `a/f - ln(a/f) - 1` (never negative, so loss ratios are meaningful). Realised
  variance proxy = squared daily return (sum of 5 for h = 5), floored at 1e-4 inside QLIKE.
- Diebold-Mariano tests (`forecast_tests.py`, written by the group): Newey-West (HAC)
  long-run variance with `max(h - 1, floor(4 (n/100)^(2/9)))` lags (6 for about 1,000
  forecasts), plus the Harvey-Leybourne-Newbold small-sample correction with t(n-1)
  p-values. Pairs: every model vs every benchmark, and the mean models against each other
  (ARIMAX vs ARMA, ARIMAX vs OLS, ARMA vs OLS). The lags can be changed in the app.
- Each model gets a plain-words verdict against each benchmark ("LOSES to the benchmark"
  whenever the loss ratio is above 1).
- Extra test: Mincer-Zarnowitz regressions (HAC Wald test of a = 0, b = 1) for the mean
  and variance forecasts. The share of right directions is in the mean scoreboard.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit app: overview and data, mean race, volatility race, summary, models explained. Every tab follows the sidebar (frequency, horizon, window, DM lags: automatic or manual) |
| `reproduce.py` | Runs every module below and saves all outputs |
| `OLS_model.py` | Data loader (calendar, holidays, missing values, daily or weekly), frequency settings (`FREQS`), OLS forecasts |
| `forecast_tests.py` | DM test, HAC lags, serial-correlation test of the DM loss differentials, QLIKE, Mincer-Zarnowitz, verdicts |
| `ARIMA3.py` | ARMA / ARIMAX order selection (BIC), training-sample estimates and residual diagnostics, forecasts |
| `mean_race.py` | OLS + ARMA + ARIMAX scored together against the same benchmarks |
| `garch_insample.py` | GARCH model choice and diagnostics on the training sample |
| `GARCH_model.py` | GARCH forecasts, scoreboards, DM tests, plots |
| `race_visuals.py` | Horse-race animation and podium in the app (cosmetic) |
| `garch_build.ipynb` | Step-by-step GARCH notebook (development record) |
| `data/` | The raw data as CSV + `SOURCES.md` |
| `FE_GP_Raw_Data.xlsx` | The original Bloomberg workbook (same data) |
| `requirements.txt` | Package versions |

Outputs go to `ols_output/`, `arima_output/`, `garch_output/` and `mean_output/`
(weekly: the same names with `_weekly`).
