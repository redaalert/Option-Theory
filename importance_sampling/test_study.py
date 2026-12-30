"""Run with:  pytest importance_sampling"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from importance_sampling import bs_call_price, naive_shift, optimal_mode_shift
from uncertainty import exact_variance_is, exact_variance_mc, variance_optimal_shift
from asian import geometric_asian_call, optimal_drift, price_asian_call

S0, r, sigma, T = 7500.0, 0.037, 0.142, 0.25


@pytest.mark.parametrize("m", [1.0, 1.2, 1.4])
def test_exact_variances_match_numerical_integration(m):
    K = S0 * m
    mu = optimal_mode_shift(S0, K, r, sigma, T)
    zK = naive_shift(S0, K, r, sigma, T)

    def Y(z):
        ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
        return np.exp(-r * T) * (ST - K)

    price = bs_call_price(S0, K, r, sigma, T)
    mc = quad(lambda z: Y(z)**2 * norm.pdf(z), zK, zK + 40, epsabs=0)[0] - price**2
    is_ = quad(lambda z: Y(z)**2 * np.exp(-mu * z + 0.5 * mu**2) * norm.pdf(z),
               zK, zK + 40, epsabs=0)[0] - price**2
    assert exact_variance_mc(S0, K, r, sigma, T) == pytest.approx(mc, rel=1e-6)
    assert exact_variance_is(S0, K, r, sigma, T, mu) == pytest.approx(is_, rel=1e-6)


def test_variance_optimal_shift_is_a_minimum():
    K = S0 * 1.2
    mu = variance_optimal_shift(S0, K, r, sigma, T)
    best = exact_variance_is(S0, K, r, sigma, T, mu)
    for d in (-0.05, 0.05):
        assert best < exact_variance_is(S0, K, r, sigma, T, mu + d)


def test_one_fixing_asian_drift_equals_european_drift():
    K = S0 * 1.2
    assert optimal_drift(S0, K, r, sigma, T, 1)[0] == pytest.approx(
        optimal_mode_shift(S0, K, r, sigma, T), rel=1e-8)


def test_asian_drift_satisfies_first_order_condition():
    K, m = S0 * 1.15, 13
    z = optimal_drift(S0, K, r, sigma, T, m)

    def F(z):
        dt = T / m
        S = S0 * np.exp(np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z))
        return np.log(S.mean() - K)

    grad = np.array([(F(z + h) - F(z - h)) / 2e-6 for h in 1e-6 * np.eye(m)])
    np.testing.assert_allclose(grad, z, rtol=1e-5)


@pytest.mark.parametrize("m", [1.0, 1.15])
def test_is_prices_geometric_asian_correctly(m):
    K = S0 * m
    res = price_asian_call(S0, K, r, sigma, T, 13, 200_000,
                           optimal_drift(S0, K, r, sigma, T, 13),
                           np.random.default_rng(1), average="geometric")
    assert abs(res.price - geometric_asian_call(S0, K, r, sigma, T, 13)) < 4 * res.stderr


def test_plain_mc_variance_estimated_from_is_draws():
    K = S0 * 1.3
    res = price_asian_call(S0, K, r, sigma, T, 1, 400_000,
                           [optimal_mode_shift(S0, K, r, sigma, T)],
                           np.random.default_rng(2))
    assert res.variance_plain_mc == pytest.approx(
        exact_variance_mc(S0, K, r, sigma, T), rel=0.02)
