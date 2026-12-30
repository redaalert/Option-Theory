"""
asian.py
--------
Importance sampling for arithmetic-average Asian calls under GBM
(Glasserman Sec. 4.6.2, "optimal path").

The average is taken over m equally spaced dates t_1..t_m = T (S0 itself
is not included). The driver is Z ~ N(0, I_m); we sample Z ~ N(mu, I_m)
and weight by exp(-mu.Z + 0.5 |mu|^2).

The drift mu solves max_z log(Sbar(z) - K) - 0.5 |z|^2. Writing
y = Sbar - K, the first-order condition is a forward recursion

    z_1     = sigma sqrt(dt) (y + K) / y
    z_{j+1} = z_j - sigma sqrt(dt) S_j / (m y)

so the m-dimensional problem reduces to a 1-D root search in y.

There is no closed form for the arithmetic Asian, so the plain-MC variance
is estimated from the IS draws themselves:

    Var_MC = E_0[Y^2] - alpha^2 = E_mu[Y^2 L] - alpha^2

which stays accurate where plain MC sees almost no payoffs.

Two optional refinements of the estimator (both leave the drift unchanged):

  control_variate  subtract b * (geometric Asian payoff - its closed form),
                   computed from the same paths (Glasserman Example 4.1.2).
  strata           split the normal draws along mu into equal-probability
                   slices and sample each one equally (Sec. 4.6.2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from importance_sampling import stratified_standard_normals


def optimal_drift(S0, K, r, sigma, T, m) -> np.ndarray:
    dt = T / m
    step = sigma * np.sqrt(dt)
    nu = (r - 0.5 * sigma**2) * dt

    def path(y):
        z = np.empty(m)
        S = np.empty(m)
        s, zj = S0, step * (y + K) / y
        for j in range(m):
            z[j] = zj
            s = s * np.exp(nu + step * zj)
            S[j] = s
            zj -= step * s / (m * y)
        return z, S

    def gap(y):  # decreasing through zero at the solution
        with np.errstate(over="ignore", invalid="ignore"):
            return path(y)[1].mean() - K - y

    grid = K * np.geomspace(1e-3, 10.0, 400)
    vals = np.array([gap(y) for y in grid])
    crossings = np.where((vals[:-1] > 0) & (vals[1:] <= 0))[0]
    if crossings.size == 0:
        raise ValueError("could not bracket the optimal path")
    candidates = []
    for i in crossings:
        y = brentq(gap, grid[i], grid[i + 1], xtol=1e-12)
        z = path(y)[0]
        candidates.append((np.log(y) - 0.5 * z @ z, z))
    return max(candidates, key=lambda c: c[0])[1]


def geometric_asian_call(S0, K, r, sigma, T, m) -> float:
    """Closed form for the discretely monitored GEOMETRIC Asian call."""
    t = T * np.arange(1, m + 1) / m
    mean = np.log(S0) + (r - 0.5 * sigma**2) * t.mean()
    var = sigma**2 * np.minimum.outer(t, t).sum() / m**2
    d = (mean - np.log(K)) / np.sqrt(var)
    return np.exp(-r * T) * (
        np.exp(mean + 0.5 * var) * norm.cdf(d + np.sqrt(var)) - K * norm.cdf(d)
    )


@dataclass
class AsianResult:
    price: float
    stderr: float
    variance_per_path: float   # of the estimator actually sampled
    variance_plain_mc: float   # what ordinary MC would have, per path
    hit_fraction: float
    payoff_probability: float = float("nan")   # under the pricing measure

    @property
    def vrf(self) -> float:
        return self.variance_plain_mc / self.variance_per_path


def price_asian_call(S0, K, r, sigma, T, m, n, mu=None, rng=None,
                     average="arithmetic", chunk=100_000,
                     control_variate=False, strata=None) -> AsianResult:
    """
    mu=None gives ordinary Monte Carlo; otherwise a length-m drift.

    control_variate=True and strata=<int> switch on the refinements described
    at the top of this file. With strata, n must be a multiple of it and the
    reported variance is the average variance within a slice (the ordinary
    std / sqrt(n) would not see the gain).
    """
    rng = np.random.default_rng() if rng is None else rng
    mu = np.zeros(m) if mu is None else np.asarray(mu, float)
    if average not in ("arithmetic", "geometric"):
        raise ValueError("average must be 'arithmetic' or 'geometric'")
    if control_variate and average != "arithmetic":
        raise ValueError("the control variate is for the arithmetic average")
    if strata is not None:
        if not mu.any():
            raise ValueError("stratification needs a non-zero drift to stratify along")
        along = stratified_standard_normals(n, strata, rng)
        u = mu / np.linalg.norm(mu)

    dt = T / m
    Y = np.empty(n)                                  # discounted payoff
    G = np.empty(n) if control_variate else None     # geometric payoff
    L = np.empty(n)                                  # likelihood ratio
    for a in range(0, n, chunk):
        size = min(chunk, n - a)
        xi = rng.standard_normal((size, m))
        if strata is not None:                       # fix the component along mu
            xi += np.outer(along[a:a + size] - xi @ u, u)
        Z = mu + xi
        logS = np.log(S0) + np.cumsum(
            (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z, axis=1)
        if average == "arithmetic":
            avg = np.exp(logS).mean(axis=1)
        else:
            avg = np.exp(logS.mean(axis=1))
        Y[a:a + size] = np.exp(-r * T) * np.maximum(avg - K, 0.0)
        if control_variate:
            G[a:a + size] = np.exp(-r * T) * np.maximum(np.exp(logS.mean(axis=1)) - K, 0.0)
        L[a:a + size] = np.exp(-Z @ mu + 0.5 * mu @ mu)

    slices = 1 if strata is None else strata
    X = (Y * L).reshape(slices, -1)
    if control_variate:
        C = (G * L).reshape(slices, -1)
        dc = C - C.mean(axis=1, keepdims=True)
        spread = (dc * dc).sum()
        slope = ((X - X.mean(axis=1, keepdims=True)) * dc).sum() / spread if spread > 0 else 0.0
        X = X - slope * (C - geometric_asian_call(S0, K, r, sigma, T, m))

    price = X.mean()
    var = X.var(axis=1, ddof=1).mean()
    plain = not mu.any() and not control_variate
    var_plain = var if plain else np.mean(Y**2 * L) - price**2
    return AsianResult(price, np.sqrt(var / n), var, var_plain, np.count_nonzero(Y) / n,
                       np.mean(L * (Y > 0)))
