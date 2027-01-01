"""Augmented Dickey-Fuller unit-root tests.

``adf_test`` calls ``statsmodels.tsa.stattools.adfuller`` at every lag from
zero to ``max_lags`` for three specifications: no constant, a constant, and a
constant with trend. The result is a grid of shape ``(3, max_lags + 1)``.
Each fit uses a fixed lag; no automatic lag selection is applied.
For Wald tests, see ``econometrics.estimation``.
"""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature as _signature

import numpy as np
from statsmodels.tsa.stattools import adfuller

# statsmodels 0.14 returns a tuple. Later versions support a named result.
_ADF_OPTIONS = {"result_object": True} if "result_object" in _signature(adfuller).parameters else {}
_SPECIFICATIONS = ("n", "c", "ct")  # no constant, constant, constant+trend


@dataclass
class ADFTestResult:
    specification: np.ndarray  # ("n","c","ct") labels, length 3
    lags: np.ndarray  # lag values tested, length n_lags
    tau: np.ndarray  # (3, n_lags) ADF test statistics
    p_value: np.ndarray  # (3, n_lags) MacKinnon p-values
    critical_values: np.ndarray  # (3, n_lags, 3) critical values at 1%/5%/10%


def adf_test(y: np.ndarray, max_lags: int) -> ADFTestResult:
    """Augmented Dickey-Fuller unit-root test, scanned over lag orders
    0..max_lags and all three specifications (no constant, constant,
    constant + trend).

    Uses statsmodels.tsa.stattools.adfuller -- see module docstring.
    """
    y = np.asarray(y, dtype=float).flatten()
    y = y[~np.isnan(y)]

    lags = np.arange(0, max_lags + 1)
    n_specs = len(_SPECIFICATIONS)
    n_lags = lags.shape[0]

    tau = np.full((n_specs, n_lags), np.nan)
    p_value = np.full((n_specs, n_lags), np.nan)
    critical_values = np.full((n_specs, n_lags, 3), np.nan)

    for i, spec in enumerate(_SPECIFICATIONS):
        for j, lag in enumerate(lags):
            try:
                result = adfuller(
                    y, maxlag=int(lag), regression=spec, autolag=None, **_ADF_OPTIONS
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            if hasattr(result, "critical_values"):
                stat, pval, crit = result.statistic, result.pvalue, result.critical_values
            else:
                stat, pval, _, _, crit = result
            tau[i, j] = stat
            p_value[i, j] = pval
            critical_values[i, j] = [crit["1%"], crit["5%"], crit["10%"]]

    return ADFTestResult(
        specification=np.array(_SPECIFICATIONS),
        lags=lags,
        tau=tau,
        p_value=p_value,
        critical_values=critical_values,
    )
