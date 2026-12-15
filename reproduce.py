"""Reproduce every table and figure in the report, from the raw Excel file.

Run with:   python reproduce.py
It takes about 10-15 minutes: ARIMA and GARCH re-estimate their models on
every one of the 996 forecast days. The app (app.py) imports the same
modules, so its numbers match these by construction.

Outputs:
    ols_output/     OLS forecasts, scoreboards and plots
    arima_output/   ARMA / ARIMAX order selection, forecasts, scoreboards
    garch_output/   GARCH in-sample tables, forecasts, scoreboards and plots
    mean_output/    OLS + ARMA + ARIMAX on one scoreboard (as in the app)
"""
import time
import warnings

import matplotlib
matplotlib.use("Agg")                 # save figures to files, never open windows

import ARIMA3
import GARCH_model
import garch_insample
import mean_race
import OLS_model

warnings.filterwarnings("ignore")     # hide routine convergence chatter

STEPS = [
    ("1/5  OLS regressions (mean race)", OLS_model.run_all),
    ("2/5  ARMA / ARIMAX (mean race)", ARIMA3.run_all),
    ("3/5  GARCH in-sample model choice (training data)", garch_insample.run_all),
    ("4/5  GARCH forecasts (volatility race)", GARCH_model.run_all),
    ("5/5  Mean race: OLS, ARMA and ARIMAX on one scoreboard", mean_race.run_all),
]


def main():
    start = time.time()
    for name, step in STEPS:
        print("\n" + "=" * 75 + f"\n{name}\n" + "=" * 75, flush=True)
        t = time.time()
        step()
        print(f"[done in {time.time() - t:.0f} s]", flush=True)
    print(f"\nEverything reproduced in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()