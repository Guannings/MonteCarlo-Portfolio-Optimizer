"""
Monthly allocation plan for six assets, with a five-year projection.

    python latest_code.py                 # 1,000,000 simulated paths (about 10 GB of memory)
    python latest_code.py --sims 10000    # a quick run; the weights and the plan are the same

In order: download daily prices, find the weights with the highest average historical
return whose volatility stays within TARGET_VOL and whose sizes stay within the limits
set below, project that portfolio five years ahead, and print how to split the monthly
contribution.
"""
import argparse
import os
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# --- CONFIGURATION ---
START = '2020-01-01'  # first day of price history used
END = '2026-01-01'  # the day after the last one used
TARGET_VOL = 0.20  # ceiling on the portfolio's annualised volatility
MONTHLY_CONTRIBUTION = 185  # USD per month
MIN_LINE_USD = 10  # IBKR recurring-investment minimum per security
N_SIMS = 1000000  # simulated paths: one array of 1,261 x N_SIMS numbers, about 10 GB at 1,000,000
SEED = 42  # the same random numbers on every run; pass --seed for another draw
MIN_RETURN_DAYS = 240  # refuse to optimise on less than about a year of shared history (a calendar year holds about 250 returns)
MAX_GAP_DAYS = 7  # warn when the shared price days skip more than this many calendar days


class PlanError(RuntimeError):
    """The data or the optimizer gave nothing a buy list should be built on."""


def load_prices(all_tickers, start, end):
    """Daily closes, one column per ticker in the order given, on the days every ticker has a price."""
    data = yf.download(all_tickers, start=start, end=end, auto_adjust=True, progress=False)
    if data is None or len(data) == 0:
        raise PlanError("the price download came back empty. Nothing was optimised; check the "
                        "connection and run it again.")
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        prices = data['Close'] if 'Close' in data.columns else data

    # A ticker that fails to download comes back as an empty column. Dropping the empty rows
    # would then leave no data at all, and the optimizer would be handed nothing but blanks.
    missing = [t for t in all_tickers if t not in prices.columns or prices[t].notna().sum() == 0]
    if missing:
        raise PlanError(f"no prices came back for {', '.join(missing)}. Nothing was optimised; "
                        "run it again, or check the ticker.")

    # yfinance returns columns in ALPHABETICAL order (AGG, BTC-USD, GLDM, QQQ, SPYM, VEA),
    # not in the order of all_tickers. Every bound, guardrail and label below is indexed
    # by position in all_tickers, so the columns must be re-ordered to match.
    prices = prices[all_tickers].dropna()
    if len(prices) < MIN_RETURN_DAYS + 1:
        raise PlanError(f"only {max(len(prices) - 1, 0)} daily returns are shared by all "
                        f"{len(all_tickers)} assets between {start} and {end}; at least "
                        f"{MIN_RETURN_DAYS} are needed.")
    bad = [t for t in all_tickers if not (np.isfinite(prices[t]) & (prices[t] > 0)).all()]
    if bad:
        raise PlanError(f"a price that is zero, negative or not a number came back for {', '.join(bad)}. "
                        "Nothing was optimised.")
    return prices


def percent(share):
    """0.2 -> '20%', 0.185 -> '18.5%': a setting as it was typed, without rounding it away."""
    return f"{share * 100:g}%"


def exact_figures(port_ret, port_cov, n_days, years, total_val):
    """What the simulated figures settle on as the number of paths grows, worked out directly.

    Every simulated day multiplies the value by exp(drift + sigma * Z), with Z a standard
    normal number. The log of (ending value / starting value) is therefore a sum of n_days
    independent normal numbers: normal itself, with mean n_days * drift and variance
    n_days * sigma squared. Each figure below follows from that one fact.
    """
    drift = port_ret - 0.5 * port_cov
    mean_log = n_days * drift
    sd_log = np.sqrt(n_days * port_cov)
    z = NormalDist().inv_cdf(0.975)
    lower_val = total_val * np.exp(mean_log - z * sd_log)
    upper_val = total_val * np.exp(mean_log + z * sd_log)
    return {
        'mean_cagr': np.exp(mean_log / years + 0.5 * (sd_log / years) ** 2) - 1,
        'ci_lower_val': lower_val,
        'ci_upper_val': upper_val,
        'ci_lower_ret': (lower_val / total_val) ** (1 / years) - 1,
        'ci_upper_ret': (upper_val / total_val) ** (1 / years) - 1,
        'chance_of_loss': NormalDist().cdf(-mean_log / sd_log),
    }


def run_final_super_sim(n_sims=None, seed=None, show=True, charts_dir=None):
    n_sims = N_SIMS if n_sims is None else n_sims
    seed = SEED if seed is None else seed
    if charts_dir:
        # made before anything else, so that a folder that cannot be written is found out at once
        try:
            os.makedirs(charts_dir, exist_ok=True)
        except OSError as error:
            raise PlanError(f"the folder for the charts cannot be made ({error}).")
        if not os.access(charts_dir, os.W_OK):
            raise PlanError(f"the folder for the charts cannot be written to ({charts_dir}).")
    if MONTHLY_CONTRIBUTION <= 0 or MIN_LINE_USD < 0:
        raise PlanError("MONTHLY_CONTRIBUTION has to be above zero, and MIN_LINE_USD cannot be negative.")
    print("--- Starting FINAL 'Super-Portfolio' Simulation ---")

    # 1. DEFINE THE 6 ASSETS

    core_stocks = ['SPYM', 'QQQ']
    new_stocks = ['VEA']
    bonds = ['AGG']
    gold = ['GLDM']
    crypto = ['BTC-USD']
    all_stocks = core_stocks + new_stocks
    n_stocks = len(all_stocks)
    n_bonds = len(bonds)
    n_gold = len(gold)
    n_crypto = len(crypto)
    all_tickers = all_stocks + bonds + gold + crypto
    n_assets = len(all_tickers)

    print(f"Downloading data for {n_assets} assets...")
    prices = load_prices(all_tickers, START, END)
    returns = prices.pct_change().dropna()
    print(f"Data Ready: {len(returns):,} daily returns, "
          f"{returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}.\n")
    # Two things the dates above can hide: a stretch without prices for one of the assets, and
    # an asset whose history starts late, which shortens the history used for all of them.
    warned = False
    gaps = prices.index.to_series().diff().dt.days
    for after in gaps.index[gaps > MAX_GAP_DAYS]:
        before = prices.index[prices.index.get_loc(after) - 1]
        print(f"WARNING: no shared prices between {before:%Y-%m-%d} and {after:%Y-%m-%d} "
              f"({int(gaps[after])} days). The move across that gap counts as one day's return.")
        warned = True
    late = (prices.index[0] - pd.Timestamp(START, tz=prices.index.tz)).days
    if late > MAX_GAP_DAYS:
        print(f"WARNING: the first day on which all {n_assets} assets have a price is "
              f"{prices.index[0]:%Y-%m-%d}, {late} days after START ({START}).")
        warned = True
    if warned:
        print()

    # 2. OPTIMIZATION (Target Vol 20% + Diversity)
    print(f"Optimizing: Target Volatility {percent(TARGET_VOL)} with Broad Diversification...")

    # Monthly plan parameters (USD) are set at the top of the file. The ETFs are bought
    # through IBKR's Recurring Investment feature, which needs at least USD 10 per line, so
    # every ETF weight must be at least MIN_LINE_USD / MONTHLY_CONTRIBUTION. BTC is not
    # eligible for that feature and is bought separately each month.
    min_line_weight = MIN_LINE_USD / MONTHLY_CONTRIBUTION  # ~5.4% at 185
    # Bonds and gold stay pinned (the original design), but at the line floor if that is higher than 2%.
    hedge_pin = max(0.02, min_line_weight)

    cov_matrix = returns.cov()
    mean_returns = returns.mean().to_numpy()
    rf_rate = 0.035

    # Objective: Maximize Return
    def get_return(weights):
        return -np.sum(mean_returns * weights) * 252

    # Constraint: Volatility <= TARGET_VOL
    def check_volatility(weights):
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
        return TARGET_VOL - port_vol

    cons = [
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
        {'type': 'ineq', 'fun': check_volatility},
        # Macro Guardrails
        {'type': 'ineq', 'fun': lambda x: np.sum(x[:n_stocks]) - 0.50},  # Stocks Min 50%
        {'type': 'ineq', 'fun': lambda x: 0.96 - np.sum(x[:n_stocks])},  # Stocks Max 96%
        {'type': 'ineq', 'fun': lambda x: np.sum(x[n_stocks:n_stocks + n_bonds]) - hedge_pin},  # Bonds Min
        {'type': 'ineq', 'fun': lambda x: np.sum(x[n_stocks + n_bonds:n_stocks + n_bonds + n_gold]) - hedge_pin},  # Gold Min
        {'type': 'ineq', 'fun': lambda x: np.sum(x[-n_crypto:]) - 0.03},  # Crypto Min 3%
        {'type': 'ineq', 'fun': lambda x: 0.08 - np.sum(x[-n_crypto:])}  # Crypto Max 8%
    ]

    # BOUNDS: every ETF must be buyable as a recurring line, so its minimum weight is the
    # larger of the design minimum (3% equities, 2% bonds/gold) and the USD 10 line floor.
    stock_min = max(0.03, min_line_weight)
    bounds = []
    for i in range(n_assets):
        if i < n_stocks:
            # It is a Stock: at least stock_min
            bounds.append((stock_min, 0.96))
        elif i < n_stocks + n_bonds:
            # It is a Bond: pinned at exactly hedge_pin (lower == upper bound)
            bounds.append((hedge_pin, hedge_pin))
        elif i < n_stocks + n_bonds + n_gold:
            # It is Gold: pinned at exactly hedge_pin (lower == upper bound)
            bounds.append((hedge_pin, hedge_pin))
        else:
            # It is Crypto: 3% to 8%
            bounds.append((0.03, 0.08))
    bounds = tuple(bounds)

    # With a small monthly amount the USD 10 lines alone can ask for more than there is.
    lowest_total = sum(low for low, high in bounds)
    if lowest_total > 1 + 1e-9:
        raise PlanError(f"the minimum sizes add up to {lowest_total:.1%} of the portfolio. With "
                        f"{MONTHLY_CONTRIBUTION:,.2f} USD a month there is no room for five lines of at "
                        f"least {MIN_LINE_USD} USD each next to Bitcoin's 3% minimum.")

    # Feasibility check first: the guardrails force most of the portfolio into equities (81-86%
    # at USD 185 a month) + 3-8% into crypto, so there is a floor on how low the portfolio volatility can go. If TARGET_VOL is below
    # that floor the max-return problem has no solution and SLSQP silently returns a
    # non-converged (and mislabelled as "final") allocation.
    def get_volatility(weights):
        return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)

    init_guess = [1 / n_assets] * n_assets
    min_vol_res = minimize(get_volatility, init_guess, method='SLSQP', bounds=bounds,
                           constraints=cons[:1] + cons[2:], tol=1e-10)
    min_vol = get_volatility(min_vol_res.x)
    if not min_vol_res.success or not np.isfinite(min_vol):
        raise PlanError(f"the feasibility check did not converge ({min_vol_res.message}). "
                        "The limits may contradict each other, or the prices may be faulty. No plan is printed.")
    if min_vol > TARGET_VOL + 1e-6:
        raise PlanError(f"TARGET_VOL = {TARGET_VOL:.1%} is not achievable under the current guardrails.\n"
                        f"       The lowest volatility these constraints allow is {min_vol:.2%}.\n"
                        "       Raise TARGET_VOL or loosen the equity / crypto minimums, then re-run.")

    # Start the return maximisation from the min-vol portfolio, which is guaranteed feasible.
    res = minimize(get_return, min_vol_res.x, method='SLSQP', bounds=bounds, constraints=cons, tol=1e-10)
    if not res.success:
        # SLSQP sometimes reports failure while standing on the answer: the last step it wants is smaller
        # than its tolerance can resolve. One more start from where it stopped, with the tolerance a notch
        # looser, settles those cases. The answer is checked against the rules below either way.
        res = minimize(get_return, res.x, method='SLSQP', bounds=bounds, constraints=cons, tol=1e-9)
    if not res.success:
        raise PlanError(f"the optimizer did not converge ({res.message}). No plan is printed.")
    final_weights = res.x

    # SLSQP is allowed to step outside the rules while it searches, so the answer itself is
    # checked before anything is printed from it.
    broken = []
    if not np.all(np.isfinite(final_weights)):
        broken.append("a weight is not a number")
    else:
        if abs(np.sum(final_weights) - 1) > 1e-6:
            broken.append("the weights do not add up to 100%")
        if any(w < low - 1e-6 or w > high + 1e-6 for w, (low, high) in zip(final_weights, bounds)):
            broken.append("a weight is outside its limits")
        if any(c['fun'](final_weights) < -1e-6 for c in cons if c['type'] == 'ineq'):
            broken.append("a guardrail or the volatility ceiling is not met")
    if broken:
        raise PlanError(f"the optimizer's answer breaks the rules ({'; '.join(broken)}). "
                        "No plan is printed.")

    # Which limits the answer rests on. A weight sitting on a limit was set by that limit.
    # (The two rules on the stocks as a group are left out: whatever the monthly amount, the other
    # limits keep the stocks between 55% and 93% of the portfolio, so neither 50% nor 96% can be reached.)
    at_limit = []
    for t, w, (low, high) in zip(all_tickers, final_weights, bounds):
        if high - low < 1e-12:
            at_limit.append(f"{t} (pinned)")
        elif w - low < 1e-6:
            at_limit.append(f"{t} (minimum)")
        elif high - w < 1e-6:
            at_limit.append(f"{t} (maximum)")
    final_vol = get_volatility(final_weights)
    vol_at_ceiling = TARGET_VOL - final_vol < 1e-6

    # 3. PRINT WEIGHTS
    portfolio_weights = dict(zip(all_tickers, final_weights))
    print("\n" + "=" * 55)
    print(f"{'FINAL SUPER-PORTFOLIO WEIGHTS':^55}")
    print("=" * 55)
    print(f"{'Ticker':<10} {'Asset Type':<15} {'Weight (%)':<12} {'Value ($100k)'}")
    print("-" * 55)

    total_val = 100000
    for t in all_tickers:
        if t in core_stocks:
            a_type = "Core Stock"
        elif t in new_stocks:
            a_type = "New Recruit"
        elif t in bonds:
            a_type = "Bond"
        elif t in gold:
            a_type = "Gold"
        elif t in crypto:
            a_type = "Crypto"

        w = portfolio_weights[t]
        if w > 0.00000000000000000001:
            print(f"{t:<10} {a_type:<15} {w:>10.2%}      ${total_val * w:,.0f}")

    print("=" * 55)
    print(f"At a limit: {', '.join(at_limit) if at_limit else 'none'}.")
    print(f"Volatility: {final_vol:.2%}, ceiling {percent(TARGET_VOL)}{' (reached)' if vol_at_ceiling else ''}. "
          f"Lowest these limits allow: {min_vol:.2%}.")

    # 4. MONTE CARLO SIMULATION
    n_days = 252 * 5
    print(f"\nRunning {n_sims:,} Simulations...")

    port_ret = np.dot(final_weights, mean_returns)
    port_cov = np.dot(final_weights.T, np.dot(cov_matrix, final_weights))
    port_std = np.sqrt(port_cov)

    drift = port_ret - 0.5 * port_cov

    # GBM paths built in ONE (n_days + 1, n_sims) array, step by step in place:
    # Z -> drift + sigma*Z -> exp(...) -> cumprod -> * starting value.
    # Same math as before, but a single ~10 GB buffer at n_sims = 1,000,000
    # instead of three (Z, daily_growth, price_paths) and no Python loop.
    rng = np.random.default_rng(seed)
    price_paths = np.empty((n_days + 1, n_sims))
    price_paths[0] = total_val
    rng.standard_normal((n_days, n_sims), out=price_paths[1:])
    lowest_shock = price_paths[1:].min()  # the most extreme bad day among all the simulated ones
    price_paths[1:] *= port_std
    price_paths[1:] += drift
    np.exp(price_paths[1:], out=price_paths[1:])
    np.cumprod(price_paths[1:], axis=0, out=price_paths[1:])
    price_paths[1:] *= total_val

    ending_values = price_paths[-1]

    # Metrics
    sim_cagrs = (ending_values / total_val) ** (1 / 5) - 1
    mean_cagr = np.mean(sim_cagrs)
    sharpe = (mean_cagr - rf_rate) / (port_std * np.sqrt(252))
    chance_of_loss = np.mean(ending_values < total_val)

    # 95% Confidence Intervals
    ci_lower_val = np.percentile(ending_values, 2.5)
    ci_upper_val = np.percentile(ending_values, 97.5)
    ci_lower_ret = np.percentile(sim_cagrs, 2.5)
    ci_upper_ret = np.percentile(sim_cagrs, 97.5)

    print("\n" + "=" * 50)
    print(f"{'PROJECTED PERFORMANCE (5 Years)':^50}")
    print("=" * 50)
    print(f"Mean Annual Return:   {mean_cagr:.2%}")
    print(f"Annual Volatility:    {port_std * np.sqrt(252):.2%}")
    print(f"Sharpe Ratio:         {sharpe:.2f}")
    print("-" * 50)
    print(f"95% CI Lower (2.5th percentile):   ${ci_lower_val:,.0f} (CAGR: {ci_lower_ret:.2%})")
    print(f"95% CI Upper (97.5th percentile):  ${ci_upper_val:,.0f} (CAGR: {ci_upper_ret:.2%})")
    print(f"Paths ending below ${total_val:,}:      {chance_of_loss:.2%}")
    print("=" * 50)
    # What the projection rests on, and the one thing in the history it cannot reproduce.
    history = returns.to_numpy() @ final_weights  # this mix, held at these weights, day by day
    worst_at = int(np.argmin(history))
    worst_day = {'day': returns.index[worst_at], 'return': history[worst_at],
                 'in_volatilities': abs(history[worst_at]) / port_std}
    print("Assumes daily returns over the next 5 years come from a bell curve with the")
    print(f"average and the volatility of {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}.")
    worst_simulated_day = np.exp(drift + port_std * lowest_shock) - 1
    print(f"Worst day of this mix in that history: {worst_day['return']:.2%} on {worst_day['day']:%Y-%m-%d} "
          f"({worst_day['in_volatilities']:.1f} times its daily volatility).")
    print(f"Worst of the {n_days * n_sims:,} simulated days: {worst_simulated_day:.2%}.")

    # The same figures without simulating. They are what the numbers above settle on as
    # n_sims grows, so the two blocks should agree to within the simulation's own noise.
    exact = exact_figures(port_ret, port_cov, n_days, 5, total_val)
    print("\n" + "-" * 50)
    print(f"{'CHECK: THE SAME FIGURES BY FORMULA':^50}")
    print("-" * 50)
    print(f"Mean Annual Return:   {exact['mean_cagr']:.2%}")
    print(f"95% CI Lower:         ${exact['ci_lower_val']:,.0f} (CAGR: {exact['ci_lower_ret']:.2%})")
    print(f"95% CI Upper:         ${exact['ci_upper_val']:,.0f} (CAGR: {exact['ci_upper_ret']:.2%})")
    print(f"Ending below ${total_val:,}: {exact['chance_of_loss']:.2%}")
    print("-" * 50)

    # 5. VISUALIZATION
    if show or charts_dir:
        # --- CHART 1: SPAGHETTI PLOT ---
        plt.figure(figsize=(12, 7))
        colormap = plt.get_cmap('viridis')
        norm = plt.Normalize(vmin=np.min(ending_values), vmax=np.max(ending_values))
        indices = rng.choice(n_sims, min(200, n_sims), replace=False)
        for i in indices:
            plt.plot(price_paths[:, i], color=colormap(norm(ending_values[i])), alpha=0.4, linewidth=0.8)
        plt.plot(np.mean(price_paths, axis=1), color='red', linewidth=3, linestyle='--', label='Mean Path')
        sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=plt.gca(), label='Ending Portfolio Value ($)')
        plt.title('Monte Carlo: 5-Year Outlook (Super-Portfolio)', fontsize=14, fontweight='bold')
        plt.xlabel('Trading Days')
        plt.ylabel('Portfolio Value ($)')
        plt.legend()
        plt.grid(True, alpha=0.2)
        if charts_dir:
            plt.savefig(os.path.join(charts_dir, 'spaghetti.png'), dpi=110)
            plt.close()
        else:
            plt.savefig('final_spaghetti.png', dpi=300)
            plt.show()

        # --- CHART 2: DISTRIBUTION WITH CI LINES ---
        plt.figure(figsize=(12, 7))
        weights = np.ones_like(sim_cagrs) / len(sim_cagrs)
        plt.hist(sim_cagrs, bins=70, weights=weights, color='#198964', edgecolor='white', alpha=0.85)

        # Vertical Lines for Mean and CI
        plt.axvline(mean_cagr, color='red', linewidth=3, label=f'Mean Return: {mean_cagr:.1%}')
        plt.axvline(ci_lower_ret, color='blue', linestyle='--', linewidth=2.5,
                    label=f'95% Lower Limit: {ci_lower_ret:.1%}')
        plt.axvline(ci_upper_ret, color='blue', linestyle='--', linewidth=2.5, label=f'95% Upper Limit: {ci_upper_ret:.1%}')

        plt.gca().xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

        plt.title('Return Distribution with Risk Limits (95% CI)', fontsize=14, fontweight='bold')
        plt.xlabel('Annual Return (CAGR)')
        plt.ylabel('Probability')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        if charts_dir:
            plt.savefig(os.path.join(charts_dir, 'distribution.png'), dpi=110)
            plt.close()
        else:
            plt.show()

    # 6. MONTHLY INVESTMENT BREAKDOWN (USD)
    # ETFs -> IBKR Recurring Investment lines (min USD 10 each, enforced by the bounds above).
    # BTC  -> bought outside IBKR each month; the model's BTC amount is the target, and any
    #         crypto bought beyond it is not counted as part of this portfolio.
    print("\n" + "=" * 70)
    print(f"{'MONTHLY INVESTMENT PLAN (USD)':^70}")
    print(f"(Based on a total of {MONTHLY_CONTRIBUTION:,.2f} USD per month)")
    print("=" * 70)
    print(f"{'Ticker':<10} {'Asset Type':<15} {'Weight (%)':<12} {'Amount (USD)':<14} {'Channel'}")
    print("-" * 70)

    etf_total = 0.0
    plan = {}
    for t in all_tickers:
        if t in core_stocks:
            a_type = "Core Stock"
        elif t in new_stocks:
            a_type = "New Recruit"
        elif t in bonds:
            a_type = "Bond"
        elif t in gold:
            a_type = "Gold"
        elif t in crypto:
            a_type = "Crypto"

        w = portfolio_weights[t]
        investment_per_asset = MONTHLY_CONTRIBUTION * w
        plan[t] = investment_per_asset
        if t in crypto:
            channel = "manual (outside IBKR)"
        else:
            channel = "IBKR recurring"
            etf_total += investment_per_asset
            if investment_per_asset < MIN_LINE_USD - 1e-6:
                channel += f"  <-- BELOW USD {MIN_LINE_USD} MINIMUM"
        print(f"{t:<10} {a_type:<15} {w:>10.2%}      {investment_per_asset:>9.2f}      {channel}")

    print("-" * 70)
    print(f"{'IBKR recurring lines total':<40} {etf_total:>9.2f} USD")
    print(f"{'Manual crypto buy':<40} {MONTHLY_CONTRIBUTION - etf_total:>9.2f} USD")
    print("=" * 70)

    return {
        'weights': portfolio_weights,
        'bounds': dict(zip(all_tickers, bounds)),
        'at_limit': at_limit,
        'min_vol': min_vol,
        'volatility': final_vol,
        'expected_return': -get_return(final_weights),
        'first_day': returns.index[0],
        'last_day': returns.index[-1],
        'return_days': len(returns),
        'simulated': {
            'mean_cagr': mean_cagr,
            'sharpe': sharpe,
            'ci_lower_val': ci_lower_val,
            'ci_upper_val': ci_upper_val,
            'ci_lower_ret': ci_lower_ret,
            'ci_upper_ret': ci_upper_ret,
            'chance_of_loss': chance_of_loss,
        },
        'exact': exact,
        'worst_day': worst_day,
        'worst_simulated_day': worst_simulated_day,
        'plan': plan,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Six-asset allocation, a five-year projection and a monthly buy list.")
    parser.add_argument('--sims', type=int, default=None,
                        help=f"number of simulated paths (default {N_SIMS:,}; the weights and the "
                             "plan do not depend on it)")
    parser.add_argument('--seed', type=int, default=None,
                        help=f"seed for the random numbers (default {SEED})")
    charts = parser.add_mutually_exclusive_group()
    charts.add_argument('--no-plots', action='store_true', help="skip the two charts")
    charts.add_argument('--charts', metavar='FOLDER', default=None,
                        help="save the two charts in FOLDER instead of opening them")
    args = parser.parse_args(argv)
    if args.sims is not None and args.sims < 1:
        parser.error("--sims must be at least 1")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed cannot be negative")
    if args.charts is not None and not args.charts.strip():
        parser.error("--charts needs the name of a folder")
    try:
        run_final_super_sim(n_sims=args.sims, seed=args.seed, show=not args.no_plots,
                            charts_dir=args.charts)
    except PlanError as error:
        print(f"\nERROR: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
