"""
uncertainty.py
--------------
How trustworthy is a reported variance-reduction factor (VRF)?

For a European call under GBM both per-path variances have closed forms,
so the true VRF needs no simulation at all.

With Y(z) the discounted payoff and alpha = E[Y] the Black-Scholes price:

    Var_MC      = E[Y(Z)^2] - alpha^2
    Var_IS(mu)  = E_mu[(Y L)^2] - alpha^2
                = E[Y(Z)^2 L(Z)] - alpha^2
                = exp(mu^2) * E[Y(Z - mu)^2] - alpha^2

Y(Z - mu) is the same payoff with spot S0 * exp(-mu*sigma*sqrt(T)), so one
formula for E[Y^2] gives both.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from importance_sampling import (
    bs_call_price, mc_price_call, mc_price_call_is, naive_shift,
    optimal_mode_shift,
)


def bs_call_second_moment(S0, K, r, sigma, T) -> float:
    """E[(e^{-rT} (S_T - K)^+)^2] under the risk-neutral measure."""
    vol = sigma * np.sqrt(T)
    d2 = (np.log(S0 / K) + (r - 0.5 * sigma**2) * T) / vol
    d1 = d2 + vol
    return np.exp(-2 * r * T) * (
        S0**2 * np.exp((2 * r + sigma**2) * T) * norm.cdf(d1 + vol)
        - 2 * K * S0 * np.exp(r * T) * norm.cdf(d1)
        + K**2 * norm.cdf(d2)
    )


def exact_variance_mc(S0, K, r, sigma, T) -> float:
    return bs_call_second_moment(S0, K, r, sigma, T) - bs_call_price(S0, K, r, sigma, T) ** 2


def exact_variance_is(S0, K, r, sigma, T, mu) -> float:
    shifted_spot = S0 * np.exp(-mu * sigma * np.sqrt(T))
    second = np.exp(mu**2) * bs_call_second_moment(shifted_spot, K, r, sigma, T)
    return second - bs_call_price(S0, K, r, sigma, T) ** 2


def exact_vrf(S0, K, r, sigma, T, mu) -> float:
    return exact_variance_mc(S0, K, r, sigma, T) / exact_variance_is(S0, K, r, sigma, T, mu)


def variance_optimal_shift(S0, K, r, sigma, T) -> float:
    """The mean shift that minimises the exact IS variance."""
    centre = optimal_mode_shift(S0, K, r, sigma, T)
    res = minimize_scalar(
        lambda mu: exact_variance_is(S0, K, r, sigma, T, mu),
        bounds=(centre - 2.0, centre + 3.0), method="bounded",
        options={"xatol": 1e-8},
    )
    return float(res.x)


def bootstrap_variance_ci(payoffs, rng, n_boot=2000, level=0.95):
    """
    Percentile bootstrap CI for Var(payoff). Payoffs are mostly zero deep
    OTM, so only the non-zero values are resampled (same distribution as
    resampling all n, far cheaper).
    """
    n = payoffs.size
    nonzero = payoffs[payoffs != 0.0]
    if nonzero.size == 0:
        return 0.0, 0.0
    counts = rng.binomial(n, nonzero.size / n, size=n_boot)
    out = np.empty(n_boot)
    for b, k in enumerate(counts):
        x = rng.choice(nonzero, size=k)
        out[b] = (np.dot(x, x) - x.sum() ** 2 / n) / (n - 1)
    tail = 100 * (1 - level) / 2
    return tuple(np.percentile(out, [tail, 100 - tail]))


def replicate(S0, K, r, sigma, T, mu, n=100_000, reps=500, seed=42, n_boot=1000):
    """
    Repeat the whole experiment on `reps` independent random streams and
    summarise how the estimated VRF and the 95% intervals behave.
    """
    truth = bs_call_price(S0, K, r, sigma, T)
    true_var_mc = exact_variance_mc(S0, K, r, sigma, T)
    vr = np.full(reps, np.nan)
    hits = np.empty(reps)
    cover_mc = np.empty(reps, bool)
    cover_is = np.empty(reps, bool)
    cover_boot = np.empty(reps, bool)

    for i, child in enumerate(np.random.SeedSequence(seed).spawn(reps)):
        rng_mc, rng_is, rng_boot = (np.random.default_rng(s) for s in child.spawn(3))

        # same draws as mc_price_call, kept so we can count hits and bootstrap
        Z = rng_mc.standard_normal(n)
        ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
        payoff = np.exp(-r * T) * np.maximum(ST - K, 0.0)
        var_mc = payoff.var(ddof=1)
        se_mc = np.sqrt(var_mc / n)
        is_res = mc_price_call_is(S0, K, r, sigma, T, n, mu, rng_is)

        hits[i] = np.count_nonzero(payoff)
        if var_mc > 0:
            vr[i] = var_mc / is_res.variance_per_path
        cover_mc[i] = abs(payoff.mean() - truth) <= 1.96 * se_mc
        cover_is[i] = abs(is_res.price - truth) <= 1.96 * is_res.stderr
        lo, hi = bootstrap_variance_ci(payoff, rng_boot, n_boot)
        cover_boot[i] = lo <= true_var_mc <= hi

    q = np.nanpercentile(vr, [2.5, 50, 97.5])
    return dict(
        vrf_exact=exact_vrf(S0, K, r, sigma, T, mu),
        vrf_p2_5=q[0], vrf_median=q[1], vrf_p97_5=q[2],
        mean_hits=hits.mean(),
        zero_hit_runs=float(np.mean(hits == 0)),
        coverage_mc=cover_mc.mean(),
        coverage_is=cover_is.mean(),
        coverage_bootstrap_var=cover_boot.mean(),
    )
