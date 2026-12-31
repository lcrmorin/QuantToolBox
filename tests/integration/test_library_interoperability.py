"""Independent library comparisons for the published interoperability recipes."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from statsmodels.tools.sm_exceptions import MissingDataError
from statsmodels.tsa.api import VAR

from quanttoolbox.econometrics.var import varx_estimate
from quanttoolbox.maths.simulation import compute_ewma
from quanttoolbox.stats.moments import rolling_correlation, rolling_volatility
from quanttoolbox.stats.regression.lasso import lasso_fit


def _series():
    rng = np.random.default_rng(20261221)
    y = rng.normal(size=(180, 2))
    for t in range(2, len(y)):
        y[t] += np.array([[0.4, 0.1], [-0.05, 0.3]]) @ y[t - 1]
        y[t] += 0.1 * y[t - 2] + [0.2, -0.1]
    return y


@pytest.mark.parametrize("p", [0, 1, 2, 4])
@pytest.mark.parametrize("trend", ["n", "c", "ct"])
def test_unrestricted_var_coefficients_residuals_and_covariance(p, trend):
    y = _series()
    x = None
    if trend == "c":
        x = np.ones((len(y), 1))
    elif trend == "ct":
        x = np.column_stack([np.ones(len(y)), np.arange(1, len(y) + 1)])
    local = varx_estimate(y, x, p=p, compute_cov=False)
    reference = VAR(y).fit(p, trend=trend)
    expected_phi = np.concatenate(reference.coefs, axis=1) if p else np.empty((2, 0))
    assert_allclose(local.phi, expected_phi, atol=2e-10)
    if x is None:
        assert local.beta is None
    else:
        assert_allclose(local.beta, reference.params[: x.shape[1]].T, atol=2e-10)
    assert_allclose(local.residuals[p:], reference.resid, atol=2e-10)
    assert np.isnan(local.residuals[:p]).all()
    assert_allclose(local.sigma, reference.sigma_u, atol=2e-10)
    local_ml = varx_estimate(y, x, p=p, method="ml", compute_cov=False)
    assert_allclose(local_ml.sigma, reference.sigma_u_mle, atol=2e-10)
    assert_allclose(local_ml.log_l, reference.llf, atol=2e-8)


@pytest.mark.parametrize("p", [1, 2, 4])
def test_var_drop_filters_before_lags_and_reindexes_residuals(p):
    y = _series()
    x = np.column_stack([np.ones(len(y)), np.arange(1, len(y) + 1)])
    y[[0, 17, 81], 0] = np.nan
    y[61, 1] = np.nan
    x[37, 1] = np.nan
    valid = np.isfinite(y).all(axis=1) & np.isfinite(x).all(axis=1)
    local = varx_estimate(y, x, p=p, compute_cov=False)
    reference = VAR(y[valid], exog=x[valid]).fit(p, trend="n")
    assert_allclose(local.phi, np.concatenate(reference.coefs, axis=1), atol=2e-10)
    assert_allclose(local.beta, reference.params[:2].T, atol=2e-10)
    assert_allclose(local.sigma, reference.sigma_u, atol=2e-10)
    padded = np.full_like(y, np.nan)
    padded[np.flatnonzero(valid)[p:]] = reference.resid
    assert_allclose(local.residuals, padded, atol=2e-10, equal_nan=True)
    assert local.n_obs_valid == valid.sum()
    assert local.n_obs_usable == valid.sum() - p


def test_native_var_can_reject_missing_values_instead_of_silently_compressing_time():
    y = _series()
    y[20, 0] = np.nan
    with pytest.raises(MissingDataError):
        VAR(y, missing="raise")


@pytest.mark.parametrize("n_lags", [4, 5, 12])
@pytest.mark.parametrize("method", [0, 1])
def test_rolling_volatility_pandas_window_and_initial_rows(n_lags, method):
    rng = np.random.default_rng(17)
    values = 100 * np.exp(np.cumsum(rng.normal(scale=0.01, size=(70, 2)), axis=0))
    values[[8, 24, 51], 0] = np.nan
    values[[10, 25], 1] = np.nan
    data = values[1:] / values[:-1] - 1 if method else values
    expected = (
        pd.DataFrame(data)
        .rolling(n_lags + 1, min_periods=int(np.ceil(n_lags / 2)))
        .std(ddof=1)
        .to_numpy(copy=True)
    )
    expected[:n_lags] = np.nan
    assert_allclose(
        rolling_volatility(values, n_lags, method), expected, atol=2e-10, equal_nan=True
    )


@pytest.mark.parametrize("n_lags", [4, 5, 12])
@pytest.mark.parametrize("method", [0, 1])
def test_rolling_correlation_uses_paired_missingness_and_preserves_output_shape(n_lags, method):
    rng = np.random.default_rng(31)
    x = 100 * np.exp(np.cumsum(rng.normal(scale=0.02, size=(70, 2)), axis=0))
    y = 110 * np.exp(np.cumsum(rng.normal(scale=0.02, size=(70, 2)), axis=0))
    x[[8, 24], 0] = np.nan
    y[[10, 27], 0] = np.nan
    a = x[1:] / x[:-1] - 1 if method else x
    b = y[1:] / y[:-1] - 1 if method else y
    paired = np.isfinite(a) & np.isfinite(b)
    a = pd.DataFrame(np.where(paired, a, np.nan))
    b = pd.DataFrame(np.where(paired, b, np.nan))
    minimum = int(np.ceil(n_lags / 2))
    window_a = a.rolling(n_lags + 1, min_periods=minimum)
    window_b = b.rolling(n_lags + 1, min_periods=minimum)
    references = (window_a.corr(b), window_a.std(ddof=1), window_b.std(ddof=1))
    actual = rolling_correlation(x, y, n_lags, method)
    for result, ref in zip(actual, references, strict=True):
        expected = np.full_like(x, np.nan)
        expected[: len(ref)] = ref.to_numpy()
        expected[:n_lags] = np.nan
        assert_allclose(result, expected, atol=2e-10, equal_nan=True)


def test_rolling_correlation_within_window_returns_bridge_paired_price_gaps():
    x = np.array([100.0, np.nan, 110.0, 99.0, 118.8])
    y = np.array([200.0, 210.0, np.nan, 220.0, 198.0])
    rho, sx, sy = rolling_correlation(x, y, n_lags=4, method=2)
    # The joint valid prices are rows 0, 3 and 4, so the first return spans three rows.
    assert_allclose(sx[-1, 0], np.std([-0.01, 0.2], ddof=1))
    assert_allclose(sy[-1, 0], np.std([0.1, -0.1], ddof=1))
    assert_allclose(rho[-1, 0], -1)


@pytest.mark.parametrize("dt", [1 / 260, 1 / 12])
def test_legacy_ewma_matches_seeded_pandas_mean_and_raw_second_moment(dt):
    rng = np.random.default_rng(3)
    prices = 100 * np.exp(np.cumsum(rng.normal(scale=0.02, size=(60, 2)), axis=0))
    prices[[8, 27], 0] = np.nan
    frame = pd.DataFrame(prices)
    returns = frame.pct_change(fill_method=None)
    mean_inputs = returns.fillna(0) / dt
    second_inputs = returns.fillna(0).pow(2) / dt
    second_inputs.iloc[0] = returns.var(ddof=1) / dt
    expected_mu = mean_inputs.ewm(alpha=2 * dt, adjust=False).mean().mask(frame.isna())
    expected_sigma = (
        second_inputs.ewm(alpha=3 * dt, adjust=False).mean().pow(0.5).mask(frame.isna())
    )
    mu, sigma = compute_ewma(prices, lambda_mu=2, lambda_sigma=3, dt=dt)
    assert_allclose(mu, expected_mu, atol=2e-12, equal_nan=True)
    assert_allclose(sigma, expected_sigma, atol=2e-12, equal_nan=True)


@pytest.mark.parametrize("initial_volatility", [0.0, 0.18])
def test_ewma_fixed_seed_matches_pandas_and_is_prefix_invariant(initial_volatility):
    base = 100 * np.exp(np.cumsum(np.random.default_rng(8).normal(scale=0.01, size=60)))
    changed = base.copy()
    changed[40:] *= np.exp(np.linspace(0.05, 1.0, 20))
    _, legacy_base = compute_ewma(base, lambda_mu=4)
    _, legacy_changed = compute_ewma(changed, lambda_mu=4)
    assert not np.isclose(legacy_base[0, 0], legacy_changed[0, 0])
    assert not np.allclose(legacy_base[:40], legacy_changed[:40])
    estimates = []
    for prices in (base, changed):
        returns = pd.Series(prices).pct_change(fill_method=None).fillna(0)
        second_moment = returns.pow(2) * 260
        second_moment.iloc[0] = initial_volatility**2
        expected = second_moment.ewm(alpha=4 / 260, adjust=False).mean().pow(0.5)
        _, live = compute_ewma(prices, lambda_mu=4, initial_volatility=initial_volatility)
        assert_allclose(live[:, 0], expected, atol=1e-12)
        estimates.append(live)
    assert_allclose(estimates[0][:40], estimates[1][:40])
    assert not np.allclose(estimates[0][40:], estimates[1][40:])


def test_sklearn_pipeline_parity_uses_training_only_scaler_and_centered_response():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Lasso
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(8)
    x = rng.normal(size=(90, 4)) * [1, 10, 0.2, 3] + [4, 0, 10, -5]
    y = x @ [0.5, 0.1, -2, 0] + 7 + rng.normal(scale=0.1, size=len(x))
    train, test = slice(0, 60), slice(60, None)
    pipeline = make_pipeline(StandardScaler(), Lasso(alpha=0.03, tol=1e-10, max_iter=10000))
    pipeline.fit(x[train], y[train])
    scaler, estimator = pipeline.steps[0][1], pipeline.steps[1][1]
    centered_y = y[train] - y[train].mean()
    fit = lasso_fit(centered_y, scaler.transform(x[train]), 0.03 * 60, tol=1e-10)
    assert_allclose(fit.beta, estimator.coef_, atol=1e-9)
    predictions = scaler.transform(x[test]) @ fit.beta + y[train].mean()
    assert_allclose(predictions, pipeline.predict(x[test]), atol=1e-9)
    assert_allclose(scaler.mean_, x[train].mean(axis=0))


def test_time_series_cross_validation_fits_preprocessing_inside_each_training_fold():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Lasso
    from sklearn.model_selection import TimeSeriesSplit, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(11)
    x = rng.normal(size=(90, 3)) + np.arange(90)[:, None] / 10
    y = x @ [1, -0.5, 0.1] + rng.normal(scale=0.1, size=90)
    splits = list(TimeSeriesSplit(n_splits=4, gap=2).split(x))
    pipeline = make_pipeline(StandardScaler(), Lasso(alpha=0.03, tol=1e-8, max_iter=10000))
    results = cross_validate(pipeline, x, y, cv=splits, return_estimator=True, error_score="raise")
    for (train, test), estimator in zip(splits, results["estimator"], strict=True):
        assert train.max() + 2 < test.min()
        assert_allclose(estimator.steps[0][1].mean_, x[train].mean(axis=0))


def test_interoperability_page_runs_in_documented_order(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    root = Path(__file__).resolve().parents[2]
    report = tmp_path / "recipes.json"
    run = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/check_library_interoperability.py"),
            "--report",
            str(report),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads(report.read_text())
    assert result["status"] == "passed"
    assert result["checks"]["var_max_coefficient_difference"] < 1e-10
    assert result["checks"]["var_equations_lost_at_gap"] == 2
    assert result["checks"]["ewma_live_prefix_change"] == 0
    assert result["checks"]["ewma_full_sample_prefix_change"] > 0
    assert result["checks"]["rolling_max_difference"] < 1e-10
    assert result["checks"]["ewma_max_difference"] < 1e-10
    assert result["checks"]["pipeline_prediction_difference"] < 1e-8
