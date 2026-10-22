import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


def run_final_super_sim():
    print("--- Starting FINAL 'Super-Portfolio' Simulation ---")

    # 1. DEFINE THE 5 ASSETS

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
    data = yf.download(all_tickers, start='2020-01-01', end='2026-01-01', auto_adjust=True, progress=False)

    try:
        if isinstance(data.columns, pd.MultiIndex):
            prices = data['Close']
        else:
            prices = data['Close'] if 'Close' in data.columns else data
    except:
        prices = data
    prices = prices.dropna()
    # yfinance returns columns in ALPHABETICAL order (AGG, BTC-USD, GLDM, QQQ, SPYM, VEA),
    # not in the order of all_tickers. Every bound, guardrail and label below is indexed
    # by position in all_tickers, so the columns must be re-ordered to match.
    prices = prices[all_tickers]
    returns = prices.pct_change().dropna()
    print("Data Ready.\n")

    # 2. OPTIMIZATION (Target Vol 20% + Diversity)
    TARGET_VOL = 0.20
    print(f"Optimizing: Target Volatility {TARGET_VOL:.0%} with Broad Diversification...")

    # Monthly plan parameters (USD). The ETFs are bought through IBKR's Recurring Investment
    # feature, which needs at least USD 10 per line, so every ETF weight must be at least
    # MIN_LINE_USD / MONTHLY_CONTRIBUTION. BTC is not eligible for that feature and is
    # bought separately each month.
    MONTHLY_CONTRIBUTION = 185  # USD per month
    MIN_LINE_USD = 10  # IBKR recurring-investment minimum per security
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

    # Feasibility check first: the guardrails force 88-93% into equities + 3-8% into crypto,
    # so there is a floor on how low the portfolio volatility can go. If TARGET_VOL is below
    # that floor the max-return problem has no solution and SLSQP silently returns a
    # non-converged (and mislabelled as "final") allocation.
    def get_volatility(weights):
        return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)

    init_guess = [1 / n_assets] * n_assets
    min_vol_res = minimize(get_volatility, init_guess, method='SLSQP', bounds=bounds,
                           constraints=cons[:1] + cons[2:], tol=1e-10)
    min_vol = get_volatility(min_vol_res.x)
    if min_vol > TARGET_VOL + 1e-6:
        print(f"\nERROR: TARGET_VOL = {TARGET_VOL:.1%} is not achievable under the current guardrails.")
        print(f"       The lowest volatility these constraints allow is {min_vol:.2%}.")
        print("       Raise TARGET_VOL or loosen the equity / crypto minimums, then re-run.")
        return

    # Start the return maximisation from the min-vol portfolio, which is guaranteed feasible.
    res = minimize(get_return, min_vol_res.x, method='SLSQP', bounds=bounds, constraints=cons, tol=1e-10)
    if not res.success:
        print(f"WARNING: optimizer did not converge: {res.message}")
    final_weights = res.x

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

    # 4. MONTE CARLO SIMULATION
    n_sims = 1000000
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
    rng = np.random.default_rng()
    price_paths = np.empty((n_days + 1, n_sims))
    price_paths[0] = total_val
    rng.standard_normal((n_days, n_sims), out=price_paths[1:])
    price_paths[1:] *= port_std
    price_paths[1:] += drift
    np.exp(price_paths[1:], out=price_paths[1:])
    np.cumprod(price_paths[1:], axis=0, out=price_paths[1:])
    price_paths[1:] *= total_val

    ending_values = price_paths[-1]

    # Metrics
    sim_cagrs = (ending_values / total_val) ** (1 / 5) - 1
    mean_cagr = np.mean(sim_cagrs)
    sharpe = (mean_cagr - 0.035) / (port_std * np.sqrt(252))

    # 95% Confidence Intervals
    ci_lower_val = np.percentile(ending_values, 2.5)
    ci_upper_val = np.percentile(ending_values, 97.5)
    ci_lower_ret = np.percentile(sim_cagrs, 2.5)
    ci_upper_ret = np.percentile(sim_cagrs, 97.5)

    print("\n" + "=" * 50)
    print(f"{'PREDICTED PERFORMANCE (5 Years)':^50}")
    print("=" * 50)
    print(f"Mean Annual Return:   {mean_cagr:.2%}")
    print(f"Annual Volatility:    {port_std * np.sqrt(252):.2%}")
    print(f"Sharpe Ratio:         {sharpe:.2f}")
    print("-" * 50)
    print(f"95% CI Lower (Worst Case):  ${ci_lower_val:,.0f} (CAGR: {ci_lower_ret:.2%})")
    print(f"95% CI Upper (Best Case):   ${ci_upper_val:,.0f} (CAGR: {ci_upper_ret:.2%})")
    print("=" * 50)

    # 5. VISUALIZATION

    # --- CHART 1: SPAGHETTI PLOT ---
    plt.figure(figsize=(12, 7))
    colormap = plt.get_cmap('viridis')
    norm = plt.Normalize(vmin=np.min(ending_values), vmax=np.max(ending_values))
    indices = np.random.choice(n_sims, 200, replace=False)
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


if __name__ == "__main__":
    run_final_super_sim()