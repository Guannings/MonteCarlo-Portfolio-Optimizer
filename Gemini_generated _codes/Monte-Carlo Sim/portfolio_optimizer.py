"""
Portfolio Optimization & Monte Carlo Simulation Tool
----------------------------------------------------
Author: [PEHC]
Date: 2026-01-25
Description:
    This script downloads historical financial data, optimizes a portfolio using
    Modern Portfolio Theory (Mean-Variance Optimization), and runs a
    Monte Carlo simulation to project future wealth accumulation via DCA.

Usage:
    python portfolio_optimizer.py                # NUM_SIMULATIONS paths (about 10 GB of memory at 1,000,000)
    python portfolio_optimizer.py --sims 10000   # a quick run; the allocation is the same
"""

import argparse
import sys

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.optimize import minimize
from typing import List, Tuple

# --- CONFIGURATION ---
TICKERS = ['SPYM', 'QQQ', 'VEA', 'TLT', 'GLDM']  # SPYM = S&P 500
TARGET_VOLATILITY = 0.14  # 14% Annualized Risk Target
RISK_FREE_RATE = 0.035  # 3.5% Risk Free Rate
MONTHLY_CONTRIBUTION = 185  # USD
INITIAL_CAPITAL = 1230  # USD
SIM_YEARS = 5
NUM_SIMULATIONS = 1000000
MIN_RETURN_DAYS = 240  # refuse to optimise on less than about a year of shared history


class PlanError(ValueError):
    """The data or the optimizer gave nothing an allocation should be built on."""


def get_data(tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """Downloads adjusted close prices from Yahoo Finance.

    Stops with an error when a ticker comes back without prices: carrying on would hand the
    optimizer an empty table, and it would answer with blanks instead of failing.
    """
    print(f"Downloading data for: {tickers}...")
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    if data is None or len(data) == 0:
        raise PlanError("The price download came back empty; check the connection and run it again.")
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        prices = data['Close'] if 'Close' in data.columns else data
    missing = [t for t in tickers if t not in prices.columns or prices[t].notna().sum() == 0]
    if missing:
        raise PlanError(f"No prices came back for {', '.join(missing)}; run it again, or check the ticker.")
    # yfinance returns columns alphabetically; keep them in the declared ticker order
    prices = prices[tickers].dropna()
    if len(prices) < MIN_RETURN_DAYS + 1:
        raise PlanError(f"Only {max(len(prices) - 1, 0)} daily returns are shared by all {len(tickers)} assets "
                        f"between {start_date} and {end_date}; at least {MIN_RETURN_DAYS} are needed.")
    return prices


def optimize_portfolio(mean_returns: pd.Series, cov_matrix: pd.DataFrame) -> np.ndarray:
    """
    Calculates optimal weights to maximize return for a specific volatility target.
    Constraints: Sum of weights = 100%, Volatility <= Target.
    """
    num_assets = len(mean_returns)

    def get_portfolio_return(weights):
        return -np.sum(mean_returns * weights) * 252

    def check_volatility(weights):
        annual_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
        return TARGET_VOLATILITY - annual_vol

    cons = (
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # Sum = 1.0
        {'type': 'ineq', 'fun': check_volatility}  # Vol constraint
    )

    # Asset Bounds: Min 2%, Max 70% per asset for diversification
    bounds = tuple((0.02, 0.70) for _ in range(num_assets))

    init_guess = [1 / num_assets] * num_assets

    # Feasibility check: if TARGET_VOLATILITY is below the lowest volatility the bounds
    # allow, the max-return problem has no solution and SLSQP returns garbage.
    min_vol_result = minimize(
        lambda w: TARGET_VOLATILITY - check_volatility(w),  # = annual vol
        init_guess, method='SLSQP', bounds=bounds, constraints=cons[:1], tol=1e-10
    )
    min_vol = TARGET_VOLATILITY - check_volatility(min_vol_result.x)
    if not min_vol_result.success or not np.isfinite(min_vol):
        raise PlanError(f"The feasibility check did not converge: {min_vol_result.message}")
    if min_vol > TARGET_VOLATILITY + 1e-6:
        raise PlanError(
            f"TARGET_VOLATILITY = {TARGET_VOLATILITY:.1%} is not achievable with these bounds; "
            f"the minimum achievable volatility is {min_vol:.2%}. Raise the target or loosen the bounds."
        )

    result = minimize(
        get_portfolio_return,
        min_vol_result.x,  # feasible starting point
        method='SLSQP',
        bounds=bounds,
        constraints=cons,
        tol=1e-10
    )
    if not result.success:
        raise PlanError(f"The optimizer did not converge: {result.message}")
    return result.x


CONTRIBUTION_EVERY_N_DAYS = 21  # ~1 trading month


def run_monte_carlo(mu: float, sigma: float, years: int, n_sims: int) -> Tuple[np.ndarray, float, List[int]]:
    """Runs a Geometric Brownian Motion simulation with monthly contributions.

    Returns (paths, total_invested, contribution_days). A contribution is made every
    CONTRIBUTION_EVERY_N_DAYS trading days, except on the final day (a deposit made on
    the last day has no time to grow, and the old code added it to the path but not
    to total_invested, which skewed the return figures).
    """
    rng = np.random.default_rng(42)  # For reproducible results
    n_days = 252 * years
    dt = 1 / 252

    drift = mu - 0.5 * (sigma ** 2)
    # ONE (n_days + 1, n_sims) array, filled in place: row t first holds day t's growth factor
    # (Z -> drift*dt + sigma*sqrt(dt)*Z -> exp(...)) and is then turned into the value on day t.
    # Same numbers as keeping the growth factors in a second array, at half the memory.
    paths = np.empty((n_days + 1, n_sims))
    paths[0] = INITIAL_CAPITAL
    rng.standard_normal((n_days, n_sims), out=paths[1:])
    paths[1:] *= sigma * np.sqrt(dt)
    paths[1:] += drift * dt
    np.exp(paths[1:], out=paths[1:])

    contribution_days = [t for t in range(CONTRIBUTION_EVERY_N_DAYS, n_days, CONTRIBUTION_EVERY_N_DAYS)]
    total_invested = INITIAL_CAPITAL + MONTHLY_CONTRIBUTION * len(contribution_days)
    for t in range(1, n_days + 1):
        paths[t] *= paths[t - 1]
        if t % CONTRIBUTION_EVERY_N_DAYS == 0 and t < n_days:
            paths[t] += MONTHLY_CONTRIBUTION

    return paths, total_invested, contribution_days


def money_weighted_annual_return(ending_values: np.ndarray, years: int, contribution_days: List[int],
                                 n_iter: int = 40) -> np.ndarray:
    """Annualised money-weighted return (IRR) of each simulated DCA path.

    (ending / total_invested) ** (1/years) - 1 is NOT the annual return of a DCA plan:
    most of the money is invested for far less than `years`, so that ratio understates
    the rate the money actually compounded at. The IRR solves, per path, for the rate r with

        INITIAL*(1+r)**years + sum_k C*(1+r)**((n_days - t_k)/252) == ending

    using vectorised Newton iterations on g = 1 + r.
    """
    n_days = 252 * years
    exps = np.array([years] + [(n_days - t) / 252 for t in contribution_days])
    flows = np.array([INITIAL_CAPITAL] + [MONTHLY_CONTRIBUTION] * len(contribution_days))

    g = np.full_like(ending_values, 1.05)
    for _ in range(n_iter):
        f = -ending_values
        df = np.zeros_like(ending_values)
        for c, y in zip(flows, exps):
            gy = g ** (y - 1)
            f += c * gy * g
            df += c * y * gy
        step = f / df
        g = np.maximum(g - step, 0.05)  # keep g positive
        if np.max(np.abs(step)) < 1e-10:
            break
    return g - 1


def main(n_sims=None, show=True):
    n_sims = NUM_SIMULATIONS if n_sims is None else n_sims

    # 1. Data Ingestion
    prices = get_data(TICKERS, start_date='2020-01-01', end_date='2026-01-01')
    returns = prices.pct_change().dropna()

    # 2. Optimization
    print("\n--- Optimizing Portfolio ---")
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    weights = optimize_portfolio(mean_returns, cov_matrix)

    # Metrics (mean_returns is a Series in TICKERS order, weights a plain array in the same order)
    opt_ret = np.sum(mean_returns * weights) * 252
    opt_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
    sharpe = (opt_ret - RISK_FREE_RATE) / opt_vol

    print(f"\nTarget Volatility: {TARGET_VOLATILITY:.1%}")
    print(f"Expected Return:   {opt_ret:.1%}")
    print(f"Sharpe Ratio:      {sharpe:.2f}")
    print("-" * 30)
    print("OPTIMIZED ALLOCATION:")

    # Display Allocation
    asset_dict = dict(zip(returns.columns, weights))
    sorted_assets = sorted(asset_dict.items(), key=lambda x: x[1], reverse=True)
    for ticker, weight in sorted_assets:
        print(f"{ticker:<6} : {weight:>6.1%}")

    # 3. Simulation
    print(f"\n--- Running {n_sims} Monte Carlo Scenarios ---")
    price_paths, invested, contribution_days = run_monte_carlo(opt_ret, opt_vol, SIM_YEARS, n_sims)

    ending_values = price_paths[-1]

    # Calculate money-weighted annual return (IRR) & CI
    sim_cagrs = money_weighted_annual_return(ending_values, SIM_YEARS, contribution_days)
    mean_cagr = np.mean(sim_cagrs)
    ci_lower_ret = np.percentile(sim_cagrs, 2.5)
    ci_upper_ret = np.percentile(sim_cagrs, 97.5)

    print(f"Total Invested: ${invested:,.0f}")
    print(f"Mean Outcome:   ${np.mean(ending_values):,.0f}")
    print(f"5th Percentile: ${np.percentile(ending_values, 5):,.0f}")
    print(f"Mean money-weighted annual return (IRR): {mean_cagr:.2%}")
    print(f"95% CI of annual return: {ci_lower_ret:.2%} to {ci_upper_ret:.2%}")

    if not show:
        return

    # 4. VISUALIZATION (Professional Style)

    # --- CHART 1: SPAGHETTI PLOT ---
    plt.figure(figsize=(12, 7))
    colormap = plt.get_cmap('viridis')
    norm = plt.Normalize(vmin=np.min(ending_values), vmax=np.max(ending_values))

    # Plot a subset of paths (e.g., 200) to avoid lag, colored by final outcome
    indices = np.random.default_rng(42).choice(n_sims, min(200, n_sims), replace=False)
    for i in indices:
        plt.plot(price_paths[:, i], color=colormap(norm(ending_values[i])), alpha=0.4, linewidth=0.8)

    plt.plot(np.mean(price_paths, axis=1), color='red', linewidth=3, linestyle='--', label='Mean Path')

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=plt.gca(), label='Ending Portfolio Value ($)')

    plt.title(f'Monte Carlo: {SIM_YEARS}-Year Outlook (DCA Strategy)', fontsize=14, fontweight='bold')
    plt.xlabel('Trading Days')
    plt.ylabel('Portfolio Value ($)')
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()

    # --- CHART 2: DISTRIBUTION WITH CI LINES ---
    plt.figure(figsize=(12, 7))
    weights_hist = np.ones_like(sim_cagrs) / len(sim_cagrs)
    plt.hist(sim_cagrs, bins=70, weights=weights_hist, color='#198964', edgecolor='white', alpha=0.85)

    # Vertical Lines for Mean and CI
    plt.axvline(mean_cagr, color='red', linewidth=3, label=f'Mean Return: {mean_cagr:.1%}')
    plt.axvline(ci_lower_ret, color='blue', linestyle='--', linewidth=2.5,
                label=f'95% Lower Limit: {ci_lower_ret:.1%}')
    plt.axvline(ci_upper_ret, color='blue', linestyle='--', linewidth=2.5, label=f'95% Upper Limit: {ci_upper_ret:.1%}')

    plt.gca().xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    plt.title('Return Distribution with Risk Limits (95% CI)', fontsize=14, fontweight='bold')
    plt.xlabel('Annual Return (money-weighted, IRR)')
    plt.ylabel('Probability')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def command_line(argv=None):
    parser = argparse.ArgumentParser(description="Five-asset allocation and a five-year projection of monthly contributions.")
    parser.add_argument('--sims', type=int, default=None,
                        help=f"number of simulated paths (default {NUM_SIMULATIONS:,}; the allocation does not depend on it)")
    parser.add_argument('--no-plots', action='store_true', help="skip the two charts")
    args = parser.parse_args(argv)
    if args.sims is not None and args.sims < 1:
        parser.error("--sims must be at least 1")
    try:
        main(n_sims=args.sims, show=not args.no_plots)
    except PlanError as error:
        print(f"\nERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(command_line())