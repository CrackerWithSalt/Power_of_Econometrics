"""GARCH in-sample work on the TRAINING sample only (report section 3).

Descriptive statistics, ARCH-LM test, four candidate models compared by
logL / AIC / BIC, an LR test for the leverage term, residual diagnostics,
persistence and half-life, and the conditional-volatility plot.
The code is the same as cells 3-12 of garch_build.ipynb, wrapped in functions.
"""
import os

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from OLS_model import load_data, FILE_NAME, TRAIN_END

OUTPUT_DIR = "garch_output"
SPECS = {"GARCH-N": (0, "normal"), "GJR-N": (1, "normal"),
         "GARCH-t": (0, "t"), "GJR-t": (1, "t")}
CHOSEN = "GJR-t"


def describe(train):
    """Descriptive statistics and the ARCH-LM(5) test on training returns."""
    lm_stat, lm_p, _, _ = het_arch(train - train.mean(), nlags=5)
    return pd.Series({"days": len(train), "mean_%": train.mean(), "sd_%": train.std(),
                      "annual_vol_%": train.std() * np.sqrt(252),
                      "skewness": train.skew(), "kurtosis": train.kurt() + 3,
                      "min_%": train.min(), "max_%": train.max(),
                      "ARCH_LM5": lm_stat, "ARCH_LM5_p": lm_p})


def fit_candidates(train):
    """Fit the four candidate models; return the fitted results by name."""
    results = {}
    for name, (o, dist) in SPECS.items():
        model = arch_model(train, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=dist)
        results[name] = model.fit(disp="off")
    return results


def comparison_table(results):
    """logL, AIC, BIC, number of parameters, then every coefficient and its p-value."""
    order = ["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"]
    table = pd.DataFrame({name: {"logL": res.loglikelihood, "AIC": res.aic,
                                 "BIC": res.bic, "k": res.num_params}
                          for name, res in results.items()}).T
    coefs = pd.DataFrame({name: res.params for name, res in results.items()}).reindex(order).T
    pvals = pd.DataFrame({name: res.pvalues for name, res in results.items()}).reindex(order).T
    return table.join(coefs).join(pvals.add_suffix("_p"))


def lr_test(results, big="GJR-t", small="GARCH-t"):
    """Likelihood-ratio test for the leverage term gamma (1 restriction)."""
    lr = 2 * (results[big].loglikelihood - results[small].loglikelihood)
    return pd.Series({"LR": lr, "p": stats.chi2.sf(lr, df=1)}, name=f"{big} vs {small}")


def diagnostics(results):
    """Standardised-residual tests, persistence, half-life, long-run volatility."""
    rows = {}
    for name, res in results.items():
        z = res.std_resid.dropna()
        lb_z = acorr_ljungbox(z, lags=[10])
        lb_z2 = acorr_ljungbox(z ** 2, lags=[10])
        lm_stat, lm_p, _, _ = het_arch(z, nlags=5)
        p = res.params
        pers = p["alpha[1]"] + p.get("gamma[1]", 0) / 2 + p["beta[1]"]
        rows[name] = {"LB10_z": lb_z["lb_stat"].iloc[0], "LB10_z_p": lb_z["lb_pvalue"].iloc[0],
                      "LB10_z2": lb_z2["lb_stat"].iloc[0], "LB10_z2_p": lb_z2["lb_pvalue"].iloc[0],
                      "LM5_z": lm_stat, "LM5_z_p": lm_p, "kurt_z": z.kurt() + 3,
                      "persistence": pers, "half_life_days": np.log(0.5) / np.log(pers),
                      "LR_vol_ann_%": np.sqrt(p["omega"] / (1 - pers) * 252)}
    return pd.DataFrame(rows).T


def plot_condvol(train, res, name=CHOSEN):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train.abs(), color="lightgray", linewidth=0.8, label="|daily return| (%)")
    ax.plot(res.conditional_volatility, color="tab:red", linewidth=1.2,
            label=f"{name} conditional volatility (%)")
    ax.set_title("EURO STOXX Banks: daily volatility, training sample 2016-2022")
    ax.set_ylabel("% per day")
    ax.legend()
    fig.tight_layout()
    return fig


def run_all(file_name=FILE_NAME, train_end=TRAIN_END):
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    r = load_data(file_name)["bank_return"].dropna()
    train = r.loc[:pd.Timestamp(train_end)]
    desc = describe(train)
    results = fit_candidates(train)
    table = comparison_table(results)
    lr = lr_test(results)
    diag = diagnostics(results)
    print("Training returns:")
    print(desc.round(4).to_string())
    print("\nCandidate models (training sample):")
    print(table[["logL", "AIC", "BIC", "k"]].round(2).to_string())
    print(table[["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"]].round(4).to_string())
    print(f"\nLR test {lr.name}: {lr['LR']:.2f}, p = {lr['p']:.2e}")
    print("\nDiagnostics:")
    print(diag.round(3).to_string())
    desc.to_csv(os.path.join(OUTPUT_DIR, "garch_insample_describe.csv"))
    table.to_csv(os.path.join(OUTPUT_DIR, "garch_insample_models.csv"))
    lr.to_csv(os.path.join(OUTPUT_DIR, "garch_insample_lr.csv"))
    diag.to_csv(os.path.join(OUTPUT_DIR, "garch_insample_diagnostics.csv"))
    plot_condvol(train, results[CHOSEN]).savefig(
        os.path.join(OUTPUT_DIR, "fig_garch_condvol_train.png"), dpi=150)
    print(f"\nSaved in-sample tables and plot to ./{OUTPUT_DIR}/")
    return table, diag


if __name__ == "__main__":
    run_all()