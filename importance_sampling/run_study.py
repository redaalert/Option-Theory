"""
Reproduces the uncertainty study (README 4.7) and the Asian extension.

    python importance_sampling/run_study.py           # full, a few minutes
    python importance_sampling/run_study.py --quick   # smoke test
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from importance_sampling import bs_call_price, naive_shift, optimal_mode_shift
from uncertainty import exact_vrf, replicate, variance_optimal_shift
from asian import optimal_drift, price_asian_call

S0, r, sigma, T = 7500.0, 0.037, 0.142, 0.25   # same snapshot as the notebook
M = 13                                         # weekly Asian fixings
OUT = Path(__file__).resolve().parent / "outputs"


def european(n, reps, n_boot):
    rows, drifts = [], []
    for m in [1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40]:
        K = S0 * m
        mu = optimal_mode_shift(S0, K, r, sigma, T)
        rows.append(dict(moneyness=m, bs_price=bs_call_price(S0, K, r, sigma, T),
                         **replicate(S0, K, r, sigma, T, mu, n=n, reps=reps, n_boot=n_boot)))
        mus = dict(naive=naive_shift(S0, K, r, sigma, T), mode=mu,
                   best=variance_optimal_shift(S0, K, r, sigma, T))
        drifts.append(dict(moneyness=m,
                           **{f"mu_{k}": v for k, v in mus.items()},
                           **{f"vrf_{k}": exact_vrf(S0, K, r, sigma, T, v) for k, v in mus.items()}))
    return pd.DataFrame(rows), pd.DataFrame(drifts)


def asian(n, reps):
    rows = []
    for j, m in enumerate([1.00, 1.05, 1.10, 1.15, 1.20, 1.25]):
        K = S0 * m
        mu = optimal_drift(S0, K, r, sigma, T, M)
        runs = [price_asian_call(S0, K, r, sigma, T, M, n, mu, np.random.default_rng(s))
                for s in np.random.SeedSequence([7, j]).spawn(reps)]
        plain = price_asian_call(S0, K, r, sigma, T, M, n,
                                 rng=np.random.default_rng([8, j]))
        price = np.array([x.price for x in runs])
        vrf = np.array([x.vrf for x in runs])
        rows.append(dict(
            moneyness=m, price=price.mean(),
            price_se_across_seeds=price.std(ddof=1),
            price_se_reported=np.mean([x.stderr for x in runs]),
            vrf_median=np.median(vrf),
            vrf_p2_5=np.percentile(vrf, 2.5), vrf_p97_5=np.percentile(vrf, 97.5),
            plain_mc_hit_fraction=plain.hit_fraction))
    return pd.DataFrame(rows)


def plot(eu, asia):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.fill_between(eu.moneyness, eu.vrf_p2_5, eu.vrf_p97_5, alpha=0.25,
                    label="central 95% of single-run estimates")
    ax.plot(eu.moneyness, eu.vrf_median, "o-", label="median single-run estimate")
    ax.plot(eu.moneyness, eu.vrf_exact, "k--", label="exact (closed form)")
    ax.set_title("European call: one run can badly miss the true VRF")
    ax = axes[1]
    ax.fill_between(asia.moneyness, asia.vrf_p2_5, asia.vrf_p97_5, alpha=0.25,
                    color="tab:green", label="central 95% across seeds")
    ax.plot(asia.moneyness, asia.vrf_median, "o-", color="tab:green", label="median")
    ax.set_title(f"Arithmetic Asian call ({M} fixings)")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("Moneyness K/S0")
        ax.set_ylabel("Variance-reduction factor")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "vrf_uncertainty.png", dpi=140)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    q = parser.parse_args().quick
    eu, drifts = european(*((20_000, 20, 100) if q else (100_000, 500, 1000)))
    asia = asian(*((5_000, 10) if q else (100_000, 100)))
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    for name, df in [("european_uncertainty", eu), ("drift_comparison", drifts),
                     ("asian_uncertainty", asia)]:
        print(f"\n== {name} ==\n{df.to_string(index=False, float_format=lambda x: f'{x:,.5g}')}")
        if not q:
            df.to_csv(OUT / f"{name}.csv", index=False)
    if not q:
        plot(eu, asia)


if __name__ == "__main__":
    main()
