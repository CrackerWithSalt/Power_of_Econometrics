# Changes made against the project requirements

Each item names the requirement it addresses (section of the brief) and the files changed.

## 1. Reproducible data (2.1)
* New folder `data/` with one CSV per series (`SX7E.csv`, `SX5E.csv`, `VSTOXX.csv`,
  `Italy_10Y.csv`, `Germany_10Y.csv`), exported from `FE_GP_Raw_Data.xlsx`. The data is
  exactly the same (checked: the loader returns identical frames from both).
* New `data/SOURCES.md`: source, tickers, units, date range, download date (20/11/2026),
  plus a table of missing values and how each one is handled.
* `OLS_model.py`: `load_data()` now reads the CSV folder by default (`FILE_NAME = "data"`)
  and still accepts the `.xlsx` (`read_series()`).
* `reproduce.py`: takes an optional data source, e.g. `python reproduce.py FE_GP_Raw_Data.xlsx`.

## 2. Non-trading days and missing values, documented and fixed (2.1)
* **Data fix:** the data contained a row for every **1 May** exchange holiday (8 days) with the
  previous SX7E close repeated, i.e. a fake 0% return. These rows are now dropped
  (`stale_days()`, switch `DROP_STALE_HOLIDAYS` in `OLS_model.py`). As a result there are
  **992 forecast days instead of 996**, and **all numbers change slightly**.
* New `missing_report()`: every gap by series and date, saved to `ols_output/missing_values.csv`
  and shown in the app.
* The README, `data/SOURCES.md` and the app's Overview tab explain the calendar and the
  forward-fill-only rule.

## 3. Economic rationale for the predictors (2.1)
* Written in the README, in comments in `OLS_model.py` (`SPECS`) and in the app's Overview tab,
  with the expected sign of each effect.
* The training-sample OLS table (HAC SEs, R², Ljung-Box, ARCH-LM) is now saved to
  `ols_output/ols_insample.csv` and shown in the app. It used to be printed only.

## 4. Diebold-Mariano test (2.4)
* New module `forecast_tests.py` holds the shared test code. `OLS_model.dm_test` still works.
* **HAC lags:** the default was `h - 1`, i.e. **0 lags at h = 1** (no HAC correction at all). Now
  `max(h - 1, floor(4 (n/100)^(2/9)))`, which is **6 lags** for about 1,000 forecasts, at both
  horizons. The same rule is used in OLS, ARIMA, the mean race, GARCH and the app.
* **Harvey-Leybourne-Newbold** small-sample correction with t(n-1) p-values (`hln=True`).
* New pair **ARMA vs OLS**, so the mean models are all compared with each other
  (ARIMAX vs ARMA, ARIMAX vs OLS, ARMA vs OLS).

## 5. QLIKE (2.4)
* The old `ln(f) + a/f` could be negative and depends on the units, so QLIKE **ratios** were not
  meaningful. Now it is the normalised `a/f - ln(a/f) - 1` (>= 0; zero only when f = a), with
  realised variance floored at 1e-4 because 0 returns would give ln(0).
* DM tests and model rankings are **unchanged** by this (the two forms differ by a term in `a`
  only). Only the QLIKE levels and ratios change.

## 6. Forecasts against realised values for the mean race (2.4, visualisation)
* New `mean_race.plot_forecast_vs_realised()` (OLS, ARMA, ARIMAX, historical mean vs realised
  return, with a zoom panel). It is shown in the app's mean tab and saved as
  `mean_output/fig_mean_forecast_h{1,5}.png`.

## 7. Plain verdicts when a model loses to the benchmark (2.4)
* New `verdict()` / `verdict_table()` in `forecast_tests.py` and `verdicts()` in `mean_race.py`
  and `GARCH_model.py`. They give every model vs every benchmark, with ratio, DM p-value and
  verdict: "BEATS (significant)", "slightly better, not significant", "LOSES (significant)",
  "LOSES (not significant)". Saved to `*_verdicts_h{h}.csv`.
* The app shows these tables in both races, plus a yellow warning listing every model that
  loses to a naive benchmark.

## 8. One definition of the historical-mean benchmark
* `OLS_model.py` used the mean of past overlapping h-day targets, while `ARIMA3.py` and
  `mean_race.py` used h × the mean of past daily returns. All three now use the latter.

## 9. Optional extra test (2.4)
* **Mincer-Zarnowitz** regression (HAC Wald test of a = 0, b = 1) for every mean model
  (`mean_race.extra_tests`) and every variance model (`GARCH_model.mz_table`). Saved to
  `mean_output/mean_mz_h{h}.csv` and `garch_output/garch_mz_h{h}.csv`, and shown in the app.
* A Pesaran-Timmermann direction test is written (`forecast_tests.pt_test`) but **switched off,
  as requested**. Nothing calls it.

## 10. Evaluation window (2.3)
* The split is unchanged (training to 30 Dec 2022, about 36% evaluation). Its justification is
  now in the README and the app. The app shows the evaluation share and explains that the
  slider keeps the last N forecasts while training and model choices stay fixed.

## 11. Robustness and housekeeping
* The app and `mean_race` check that saved forecast files still match the data and rebuild
  them if not, so stale results can't be shown.
* Added `.gitignore`. Removed `__pycache__/` and `.idea/`.
* `requirements.txt` was **not** added, as requested. The README still mentions it as before.
* All outputs were regenerated with `python reproduce.py` (3-15 min depending on the machine).

## 12. Daily / weekly switch (second round of changes)
* `OLS_model.py`: new `FREQS` table with every frequency-dependent setting (horizons,
  minimum training and evaluation sizes, moving-average window, periods per year), plus
  `freq_cfg()`, `out_dir()` and `to_weekly()`. `load_data(freq="weekly")` turns the cleaned
  daily data into weekly Friday closes and drops the final incomplete week.
* Weekly settings: horizons h = 1 and 4 weeks, 13-week moving-average volatility benchmark,
  minimum evaluation window 100 forecasts (the brief's weekly minimum). The weekly sample
  has 202 forecasts from 2 Jan 2023.
* `ARIMA3.py`, `GARCH_model.py`, `garch_insample.py`, `mean_race.py`: every `run_all()` and
  forecast builder takes `freq`; horizons and minimum sample sizes come from `FREQS`
  (the old fixed `h = 5` and `MIN_TRAIN = 500` would have broken on weekly data).
  Weekly outputs are written to `*_output_weekly/`; the daily folders keep their names.
* The volatility benchmark column `ma20` is renamed `ma` (20 days or 13 weeks). Its label
  in tables, plots and the race follows the frequency.
* `reproduce.py` runs both frequencies by default (`--freq daily|weekly|both`).
* Saved forecast files are checked for the right dates **and** columns, so a file from the
  other frequency or from older code is rebuilt instead of being used.
* Daily results are identical to the previous version; only the `ma20` name changed.

## 13. App: everything follows the inputs
* New sidebar setting **Data frequency** (Daily / Weekly). The horizon choices, slider range,
  units in every label, chart titles and benchmark names follow it.
* **Overview tab now follows the evaluation-window slider:**
  * The descriptive-statistics table has an "evaluation window (last N)" column computed from
    exactly the scored period (it used to be fixed at 2023 onwards).
  * The metrics (forecasts scored, evaluation share) and the window dates follow the slider.
  * The chart shades the evaluation window, and in grey the forecasts left out of the scoring.
  * The 20-30% explanation only shows when the share is above 30%.
* The training-sample OLS table follows the sidebar frequency and horizon (it had its own
  separate h selector).
* Annualised volatility uses 252 or 52 periods per year depending on the frequency.
* `race_visuals.py`: `race_figure()` and `podium()` take display names, so the race shows
  "20-day avg" or "13-week avg".

## 14. App look (cosmetic only, no change to any number)
* The sidebar note on how the evaluation window works is now a collapsed expander
  ("How does the evaluation window work?") instead of an always-open box.
* New colour scheme from the group's palette: white `#FFFFFF` (background), light grey
  `#E5E5E5` (sidebar, input boxes), navy `#14213D` (text, lines), orange `#FCA311`
  (selected controls, main model lines), black `#000000` (benchmark and zero lines). The
  theme lives in `.streamlit/config.toml`. So that lines in one chart are clearly
  different, the charts also use two shades of the navy: a lighter blue `#5B7DB1`
  (OLS, third line) and a muted grey-blue `#A9B0BF` for realised values.
* The app's charts and race track are recoloured to the palette. The PNG files that
  `reproduce.py` saves for the report keep their original colours, which read better on
  white paper.
* The "Sample" metric shows the years (2016-2026) so it is no longer cut off; the exact
  dates are in its tooltip.

## 15. New tab: "📖 Models explained"
* A short, plain-language explanation of every model in the report, for readers without
  an econometrics background, each with its specification (formula, inputs, how it was
  chosen): OLS, ARMA, ARIMAX and their two benchmarks (zero, historical mean), and
  GARCH(1,1)-normal, GJR-GARCH(1,1)-t and their two benchmarks (historical average,
  moving average).
* It follows the sidebar: the ARMA / ARIMAX orders shown are the ones chosen by BIC for
  the selected frequency (daily: ARMA(1,0), ARIMAX(1,0); weekly: ARMA(0,1), ARIMAX(1,0)),
  and the horizons and moving-average length change with the frequency.
* A last section explains the scoring in simple terms (RMSE/MAE, QLIKE, loss ratios,
  Diebold-Mariano, Mincer-Zarnowitz).

## 16. Estimation output and residual diagnostics for every model (report section 3)
* The report template (section 3) asks for estimation output and diagnostics (residual
  autocorrelation, ARCH effects, normality) for the final specifications. ARMA / ARIMAX had
  only the BIC table, and no model had a formal normality test.
* `ARIMA3.py`: new `insample_fit()` fits the chosen orders on the training sample only and
  saves two new files (daily and weekly folders):
  * `arima_insample.csv`: coefficient, standard error, z and p-value of every parameter.
  * `arima_diagnostics.csv`: n, logL, AIC, BIC, Ljung-Box(10) on the residuals and on the
    squared residuals, ARCH-LM(5), Jarque-Bera with skewness and kurtosis.
* `OLS_model.py`: Jarque-Bera, skewness and kurtosis of the residuals added to the printout
  and to `ols_insample.csv` (columns `JB`, `JB_p`, `resid_skew`, `resid_kurt`).
* `garch_insample.py`: Jarque-Bera and skewness of the standardised residuals added to
  `garch_insample_diagnostics.csv` (`JB_z`, `JB_z_p`, `skew_z`).
* Training-sample only: no forecast, scoreboard or test result changes.

## 17. DM lags: automatic or manual, with a serial-correlation warning
* App sidebar: **DM test HAC lags** is now a switch, *Automatic* (default: max(h - 1,
  Newey-West rule), 6 lags for the full daily window) or *Manual* (any number from 0 to 30,
  starting at the automatic value). Manual 0 lags now really means 0 lags, so the textbook
  h - 1 rule at h = 1 (Table 12 in the report) can be reproduced in the Summary tab.
  Before, 0 meant "automatic", so 0 lags could not be set.
* The lag setting is used by the Diebold-Mariano tests (and so the verdicts) and the HAC
  Wald test of Mincer-Zarnowitz; forecasts, losses, ratios and charts do not depend on it.
* New serial-correlation test for the DM loss differentials: `forecast_tests.serial_corr_test`
  (Ljung-Box, 10 lags, plus the lag-1 autocorrelation) and `serial_corr_table`;
  `mean_race.dm_serial_table` (squared and absolute error) and `GARCH_model.dm_serial_table`
  (QLIKE and squared error) test every DM comparison.
* `reproduce.py` saves the results in `mean_output/mean_dm_serialcorr_h*.csv` and
  `garch_output/garch_dm_serialcorr_h*.csv` (and the `_weekly` folders). Full daily window,
  h = 1: 9 of 18 mean-race and 8 of 10 volatility-race differentials are serially
  correlated at 5%.
* The app does not show these results. It runs the same test on the current window and,
  when someone chooses Manual with 0 lags and at least one differential is serially
  correlated, opens a pop-up: "Be careful: zero HAC lags", with the number of correlated
  comparisons and the automatic lag count (for h > 1 it also says that overlapping
  forecasts are correlated by construction). It appears once per frequency and horizon.
* No forecast, score or default-setting result changes.

## 18. OLS: ARCH-LM statistic saved (report Table 4)
* `OLS_model.py`: `fit_training_sample()` now also returns the ARCH-LM(5) statistic, and
  `ols_insample.csv` has a new column `ARCH_LM5` next to `ARCH_LM5_p`. Before, only the
  p-value was saved, so the report could not show the statistic.
* Daily training sample: ARCH-LM(5) = 131.1 at h = 1 and 959.6 at h = 5 (p < 0.001 both).
* Only a new column: every other value in `ols_insample.csv`, and all forecasts, scores
  and tests, are unchanged.

## Not changed
* `garch_build.ipynb` (development record) still uses the old QLIKE form and lag rule.
* No ARIMA-GARCH model and no model confidence set (optional in the brief).
* `TRAIN_END`, the models, orders (ARMA(1,0), ARIMAX(1,0)) and the GARCH choice (GJR-t) are
  unchanged.
