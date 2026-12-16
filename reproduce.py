"""Reproduce every table and figure in the report, from the raw data.

Run with:   python reproduce.py
It takes about 10-15 minutes: ARIMA and GARCH re-estimate their models on
every one of the 992 forecast days (plus 203 weekly ones). The app (app.py) imports the same
modules, so its numbers match these by construction.

Data: the CSV files in data/ (one per series, source and download date in
data/SOURCES.md). The original Bloomberg workbook FE_GP_Raw_Data.xlsx gives
identical data: python reproduce.py FE_GP_Raw_Data.xlsx
Frequency: both daily and weekly by default; python reproduce.py --freq weekly
runs only one. Weekly outputs go to the same folders with a "_weekly" suffix.

Outputs:
    ols_output/     OLS forecasts, in-sample table, missing-value report, plots
    arima_output/   ARMA / ARIMAX order selection, forecasts, scoreboards
    garch_output/   GARCH in-sample tables, forecasts, scoreboards and plots
    mean_output/    OLS + ARMA + ARIMAX on one scoreboard (as in the app)
"""
import sys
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


def main(file_name=OLS_model.FILE_NAME, freqs=("daily", "weekly")):
    print(f"Data source: {file_name}; frequencies: {', '.join(freqs)}")
    start = time.time()
    for freq in freqs:
        for name, step in STEPS:
            print("\n" + "=" * 75 + f"\n[{freq.upper()}] {name}\n" + "=" * 75, flush=True)
            t = time.time()
            step(file_name, freq=freq)
            print(f"[done in {time.time() - t:.0f} s]", flush=True)
    print(f"\nEverything reproduced in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Reproduce every table and figure.")
    ap.add_argument("data", nargs="?", default=OLS_model.FILE_NAME,
                    help="data folder of CSVs (default: data) or FE_GP_Raw_Data.xlsx")
    ap.add_argument("--freq", choices=["daily", "weekly", "both"], default="both",
                    help="which data frequency to run (default: both)")
    args = ap.parse_args()
    main(args.data, ("daily", "weekly") if args.freq == "both" else (args.freq,))
