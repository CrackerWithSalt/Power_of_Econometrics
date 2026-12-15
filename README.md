# The Forecasting Horserace: European bank stocks

FIN41660 Financial Econometrics group project. Group: Matthew Dillon (26100009), Luka Chepikov (26108523), Sahil Arora (26100219), Rasika Ghate (26118179)

**Question:** can interest-rate stress (the Italy-Germany 10-year spread) and market fear
(VSTOXX) help forecast the returns and the volatility of European bank stocks
(EURO STOXX Banks, SX7E)?

## Quick start

```
pip install -r requirements.txt
python reproduce.py        # every table and figure in the report (10-15 min)
streamlit run app.py       # the interactive app (opens in the browser)
```

Run both commands from this folder, with `FE_GP_Raw_Data.xlsx` in the same folder.
The first time the app starts without saved forecasts it builds them (about 10 min);
after `reproduce.py` has run it starts in seconds.

## Data

`FE_GP_Raw_Data.xlsx`, one sheet per series (Date, Value), daily, 4 Jan 2016 to 18 Nov 2026:

| Sheet | Series | Use |
|---|---|---|
| EURO STOXX Banks | SX7E index | target: daily log return in % |
| GBTPGR10 Index | Italy 10-year yield | spread = Italy - Germany, in basis points |
| GDBR10 Index | Germany 10-year yield | |
| VSTOXX | euro-area implied volatility | predictor |
| EURO STOXX 50 | SX5E index | robustness (OLS) |

Source: Bloomberg Terminal (SX7E GBTPGR10, GDBR10, V2X), downloaded 20/11/2026 by Sahil Arora.
All series are put on the SX7E trading calendar (left join); gaps in the yields and
VSTOXX are filled with the last known value only (never from the future).

## Design

- Training sample: up to 30 Dec 2022. Forecast period: 2 Jan 2023 to 18 Nov 2026, 996 days.
- Expanding window: every model is re-estimated on every forecast day using only data
  known that day. Horizons: 1 and 5 trading days.
- Mean race: OLS (lagged spread change + VSTOXX), ARMA and ARIMAX, against a zero
  forecast and the historical mean. Losses: RMSE and MAE.
- Volatility race: GJR-GARCH(1,1) with Student-t errors (chosen on the training sample by
  AIC, BIC and an LR test) and GARCH(1,1)-normal, against the historical average and the
  20-day average of squared returns. Losses: variance RMSE and QLIKE; realised variance
  proxy = squared daily return (sum of 5 for h = 5).
- Diebold-Mariano tests with a Newey-West (HAC) long-run variance, written by the group
  (`dm_test` in `OLS_model.py`); lags = h - 1 by default, changeable in the app.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit app: overview, mean race, volatility race, summary |
| `reproduce.py` | Runs every module below and saves all outputs |
| `OLS_model.py` | Data loader, OLS forecasts, DM test (shared by all modules) |
| `ARIMA3.py` | ARMA / ARIMAX order selection and forecasts |
| `mean_race.py` | OLS + ARMA + ARIMAX scored together against the same benchmarks |
| `garch_insample.py` | GARCH model choice and diagnostics on the training sample |
| `GARCH_model.py` | GARCH forecasts, scoreboards, DM tests, plots |
| `race_visuals.py` | Horse-race animation and podium in the app (cosmetic) |
| `garch_build.ipynb` | Step-by-step GARCH notebook (development record) |
| `requirements.txt` | Package versions used (Python 3.12) |

Outputs go to `ols_output/`, `arima_output/`, `garch_output/` and `mean_output/`.
