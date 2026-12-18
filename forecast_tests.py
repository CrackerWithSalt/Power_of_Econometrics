"""Forecast-evaluation tools shared by every race (OLS, ARIMA, GARCH).

    dm_test        Diebold-Mariano test, Newey-West (HAC) long-run variance,
                   Harvey-Leybourne-Newbold small-sample correction
    dm_lags        default number of HAC lags for the DM test
    qlike          QLIKE loss for variance forecasts (normalised, >= 0)
    mz_test        Mincer-Zarnowitz regression (forecast unbiasedness)
    serial_corr_test  Ljung-Box test for serial correlation in a DM loss
                   differential (tells whether the DM test needs HAC lags)
    pt_test        Pesaran-Timmermann test of directional accuracy
                   (kept for later; NOT used anywhere at the moment)

numpy / scipy only.
"""
from typing import Optional

import numpy as np
from scipy import stats

# Squared returns can be exactly 0, and QLIKE then needs log(0). Realised
# variance below this floor (%^2, i.e. a 0.01% move) is set to the floor.
QLIKE_FLOOR = 1e-4


# ============================================================================
# HAC helpers
# ============================================================================
def newey_west_cov(X: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """HAC (Newey-West, Bartlett weights) covariance matrix of OLS coefficients."""
    Xe = X * resid[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    return XtX_inv @ S @ XtX_inv


def nw_lags(n: int) -> int:
    """Newey-West rule of thumb: floor(4 (n/100)^(2/9)). About 6 for n = 1000."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def dm_lags(n: int, h: int) -> int:
    """Default HAC lags for the DM test: at least h - 1 (the MA(h-1) structure
    of overlapping h-step errors) and at least the Newey-West rule, because
    loss differentials are autocorrelated even at h = 1 (volatility clustering)."""
    return max(h - 1, nw_lags(n))


# ============================================================================
# Diebold-Mariano
# ============================================================================
def dm_test(loss_bench, loss_model, lags: int, h: int = 1, hln: bool = True):
    """Diebold-Mariano test of equal predictive accuracy.

    d_t = loss_bench_t - loss_model_t, so a POSITIVE statistic means the model
    beats the benchmark. The variance of mean(d) is the HAC (Bartlett /
    Newey-West) long-run variance with `lags` lags.

    hln=True applies the Harvey-Leybourne-Newbold (1997) small-sample
    correction and takes the p-value from Student t(n-1); hln=False gives the
    original DM statistic with a normal p-value.
    Returns (statistic, two-sided p-value).
    """
    d = np.asarray(loss_bench, dtype=float) - np.asarray(loss_model, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    dc = d - d.mean()
    lrv = (dc @ dc) / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        lrv += 2 * w * (dc[l:] @ dc[:-l]) / n
    if lrv <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(lrv / n)
    if not hln:
        return stat, 2 * stats.norm.sf(abs(stat))
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)


# ============================================================================
# Loss functions
# ============================================================================
def qlike(actual, forecast, floor: float = QLIKE_FLOOR):
    """QLIKE loss for a variance forecast (Patton 2011), normalised form:

        L = a/f - ln(a/f) - 1  >= 0,  zero only when f = a.

    It differs from ln(f) + a/f only by a term in `a` alone, so model rankings
    and DM tests are the same, but it is never negative and does not depend
    on the units, so loss RATIOS are meaningful. `a` is floored at `floor`.
    """
    a = np.maximum(np.asarray(actual, dtype=float), floor)
    f = np.asarray(forecast, dtype=float)
    ratio = a / f
    out = ratio - np.log(ratio) - 1
    if hasattr(actual, "index"):            # keep a pandas index if given one
        import pandas as pd
        return pd.Series(out, index=actual.index)
    return out


# ============================================================================
# Optional tests (brief section 2.4)
# ============================================================================
def mz_test(actual, forecast, lags: int):
    """Mincer-Zarnowitz regression actual = a + b * forecast + e.

    An unbiased (efficient) forecast has a = 0 and b = 1. Returns a dict with
    a, b, their HAC standard errors, R^2 and the HAC Wald test of a=0, b=1
    (chi-square, 2 df).
    """
    y = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    ok = ~np.isnan(y) & ~np.isnan(f)
    y, f = y[ok], f[ok]
    X = np.column_stack([np.ones(len(f)), f])
    if np.std(f) == 0:                      # a constant forecast (e.g. zero): b undefined
        return {"a": np.nan, "b": np.nan, "se_a": np.nan, "se_b": np.nan,
                "R2": np.nan, "Wald": np.nan, "p_Wald": np.nan}
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    V = newey_west_cov(X, resid, lags)
    diff = beta - np.array([0.0, 1.0])
    wald = float(diff @ np.linalg.solve(V, diff))
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"a": beta[0], "b": beta[1], "se_a": np.sqrt(V[0, 0]), "se_b": np.sqrt(V[1, 1]),
            "R2": r2, "Wald": wald, "p_Wald": stats.chi2.sf(wald, 2)}


def pt_test(actual, forecast):
    """Pesaran-Timmermann (1992) test of directional accuracy.

    H0: the sign of the forecast is independent of the sign of the outcome
    (no market-timing skill). A positive statistic = more right directions
    than chance. Returns (hit rate, statistic, one-sided p-value). The
    statistic is undefined (NaN) when the forecast always has the same sign.
    Note: for overlapping h > 1 forecasts the test is only approximate.
    """
    y = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    ok = ~np.isnan(y) & ~np.isnan(f)
    y, f = y[ok] > 0, f[ok] > 0
    n = len(y)
    hit = np.mean(y == f)
    py, px = y.mean(), f.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_hit = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n
              + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if v_hit - v_star <= 0:
        return hit, np.nan, np.nan
    stat = (hit - p_star) / np.sqrt(v_hit - v_star)
    return hit, stat, stats.norm.sf(stat)


def lb_lags(n: int) -> int:
    """Ljung-Box lags for a loss-differential series: 10, fewer for short samples."""
    return int(max(1, min(10, n // 5)))


def serial_corr_test(d, lags: Optional[int] = None) -> dict:
    """Is the DM loss differential d_t serially correlated?

    Ljung-Box Q = n(n+2) sum_k rho_k^2 / (n-k) over k = 1..lags, chi2(lags) under
    H0: no autocorrelation. A rejection means the DM test needs HAC lags: with
    0 lags its variance (and so its p-value) ignores the correlation.
    Returns n, lag-1 autocorrelation, lags, Q and p-value.
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if lags is None:
        lags = lb_lags(n)
    x = d - d.mean()
    denom = (x ** 2).sum()
    rho = np.array([(x[k:] * x[:-k]).sum() / denom for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, lags + 1)))
    return {"n": n, "lag1_autocorr": rho[0], "LB_lags": lags, "LB_Q": q,
            "LB_p": stats.chi2.sf(q, lags)}


def serial_corr_table(pairs_losses) -> "pd.DataFrame":
    """Ljung-Box test for every DM comparison.
    `pairs_losses`: iterable of (model, vs, loss_name, loss_bench, loss_model)."""
    import pandas as pd
    rows = []
    for m, b, loss, lb, lm in pairs_losses:
        res = serial_corr_test(np.asarray(lb) - np.asarray(lm))
        rows.append({"model": m, "vs": b, "loss": loss, **res,
                     "serially_correlated_5%": res["LB_p"] < 0.05})
    return pd.DataFrame(rows)


# ============================================================================
# Plain-words verdicts (brief: "a ratio above one ... say so plainly")
# ============================================================================
def verdict(ratio: float, p: float, alpha: float = 0.05) -> str:
    if np.isnan(ratio):
        return ""
    sig = (not np.isnan(p)) and p < alpha
    if ratio < 1:
        return "BEATS the benchmark (significant)" if sig else "slightly better, not significant"
    return "LOSES to the benchmark (significant)" if sig else "LOSES to the benchmark (not significant)"


def verdict_table(board, dm, models, benchmarks, loss_col: str, p_col: str):
    """One row per model x benchmark: loss ratio, DM p-value and a verdict.
    `board` is a scoreboard indexed by model with column `loss_col`; `dm` a DM
    table with columns model, vs and `p_col`."""
    import pandas as pd
    rows = []
    for m in models:
        for b in benchmarks:
            ratio = board.loc[m, loss_col] / board.loc[b, loss_col]
            sel = dm[(dm["model"] == m) & (dm["vs"] == b)]
            p = sel[p_col].iloc[0] if len(sel) else np.nan
            rows.append({"model": m, "vs benchmark": b, f"{loss_col} ratio": ratio,
                         "DM p-value": p, "verdict": verdict(ratio, p)})
    return pd.DataFrame(rows)
