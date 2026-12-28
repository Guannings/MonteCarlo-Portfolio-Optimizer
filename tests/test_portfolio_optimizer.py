"""
portfolio_optimizer.py (the five-asset variant with monthly contributions) on a
made-up market: the allocation, the contribution bookkeeping, the yearly rate it
works out for each simulated path, what it prints, and its command line.

As in test_latest_code.py, the script's settings are set here to the values the
tests were written for, so changing an amount in the script does not fail them.
"""
import contextlib
import io
import math
import runpy
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conftest import SCRIPTS, load, made_up_download

TICKERS = ['SPYM', 'QQQ', 'VEA', 'TLT', 'GLDM']
SETTINGS = {'TICKERS': TICKERS, 'TARGET_VOLATILITY': 0.14, 'RISK_FREE_RATE': 0.035, 'MONTHLY_CONTRIBUTION': 185,
            'INITIAL_CAPITAL': 1230, 'SIM_YEARS': 5, 'NUM_SIMULATIONS': 1_000_000, 'CONTRIBUTION_EVERY_N_DAYS': 21,
            'MIN_RETURN_DAYS': 240}

# What the file as published (commit d0d057e) answers on the made-up market, from a run of that file.
PUBLISHED_WEIGHTS = [0.2886951196, 0.2151738693, 0.02, 0.02, 0.4561310112]
PUBLISHED_MU, PUBLISHED_SIGMA = 0.13192229448837214, 0.14000000000000007
PUBLISHED_3000_PATHS = {'ending_mean': 17952.282273996472, 'irr_mean': 0.1363710070747393,
                        'sum_of_all_values': 32735367434.50937}


@pytest.fixture
def script(monkeypatch):
    module = load("portfolio_optimizer.py")
    for name, value in SETTINGS.items():
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(module.yf, "download", lambda tickers, **k: made_up_download(tickers=tickers))
    return module


def quiet(function, *arguments, **settings):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        result = function(*arguments, **settings)
    return result, printed.getvalue()


def moments(module):
    prices, _ = quiet(module.get_data, module.TICKERS, '2020-01-01', '2026-01-01')
    returns = prices.pct_change().dropna()
    return returns.mean(), returns.cov()


# ------------------------------------------------------------------- the data

def test_prices_are_the_closes_in_the_order_asked_for(script):
    prices, printed = quiet(script.get_data, ['GLDM', 'SPYM', 'TLT'], '2020-01-01', '2026-01-01')
    assert list(prices.columns) == ['GLDM', 'SPYM', 'TLT']
    assert not prices.isna().any().any() and len(prices) == 642
    assert prices.equals(made_up_download(tickers=['GLDM', 'SPYM', 'TLT'])['Close'][['GLDM', 'SPYM', 'TLT']].dropna())
    assert "Downloading data for: ['GLDM', 'SPYM', 'TLT']..." in printed


def test_a_ticker_without_prices_stops_the_run(script, monkeypatch):
    monkeypatch.setattr(script.yf, "download",
                        lambda tickers, **k: made_up_download(tickers=tickers, empty=['TLT'], drop=['QQQ']))
    with pytest.raises(script.PlanError, match="No prices came back for QQQ, TLT"):
        quiet(script.get_data, TICKERS, '2020-01-01', '2026-01-01')
    with pytest.raises(script.PlanError, match="No prices came back for QQQ, TLT"):
        quiet(script.main, n_sims=200, show=False)
    monkeypatch.setattr(script.yf, "download", lambda tickers, **k: pd.DataFrame())
    with pytest.raises(script.PlanError, match="came back empty"):
        quiet(script.get_data, TICKERS, '2020-01-01', '2026-01-01')
    assert issubclass(script.PlanError, ValueError)  # what the script raised before, for anyone catching it


def test_too_little_shared_history_stops_the_run(script, monkeypatch):
    """240 returns are needed. 337 calendar days from 1 January 2021 hold 241 weekdays, 336 hold 240."""
    assert (pd.date_range("2021-01-01", periods=337).day_of_week < 5).sum() == 241
    assert (pd.date_range("2021-01-01", periods=336).day_of_week < 5).sum() == 240
    monkeypatch.setattr(script.yf, "download", lambda tickers, **k: made_up_download(tickers=tickers, days=336))
    with pytest.raises(script.PlanError, match="Only 239 daily returns are shared by all 5 assets"):
        quiet(script.get_data, TICKERS, '2020-01-01', '2026-01-01')
    monkeypatch.setattr(script.yf, "download", lambda tickers, **k: made_up_download(tickers=tickers, days=337))
    prices, _ = quiet(script.get_data, TICKERS, '2020-01-01', '2026-01-01')
    assert len(prices) == 241


# ------------------------------------------------------------- the allocation

def test_the_allocation_is_the_published_one_and_keeps_its_limits(script):
    mean, cov = moments(script)
    weights = script.optimize_portfolio(mean, cov)
    assert weights == pytest.approx(PUBLISHED_WEIGHTS, abs=1e-6)
    assert weights.sum() == pytest.approx(1, abs=1e-9)
    assert (weights >= 0.02 - 1e-9).all() and (weights <= 0.70 + 1e-9).all()
    volatility = math.sqrt(weights @ cov.to_numpy() @ weights * 252)
    assert volatility == pytest.approx(0.14, abs=1e-7)  # the ceiling is reached on this market
    assert float(np.sum(mean * weights) * 252) == pytest.approx(PUBLISHED_MU, abs=1e-7)


def test_with_a_target_out_of_reach_the_answer_can_be_worked_out_by_hand(script, monkeypatch):
    """Nothing in the way but the 2% and 70% limits: the best asset takes 70%, the next best what is left."""
    mean, cov = moments(script)
    ranked = list(mean.sort_values(ascending=False).index)
    assert ranked[:2] == ['QQQ', 'SPYM']  # the two highest average returns on the made-up market
    monkeypatch.setattr(script, "TARGET_VOLATILITY", 0.60)
    weights = script.optimize_portfolio(mean, cov)
    assert dict(zip(TICKERS, weights)) == pytest.approx(
        {'SPYM': 0.24, 'QQQ': 0.70, 'VEA': 0.02, 'TLT': 0.02, 'GLDM': 0.02}, abs=1e-7)


def test_no_allowed_mix_has_a_higher_average_return(script):
    mean, cov = moments(script)
    best = float(np.sum(mean * script.optimize_portfolio(mean, cov)) * 252)
    rng = np.random.default_rng(0)
    mixes = 0.02 + rng.dirichlet([1] * 5, 400_000) * (1 - 5 * 0.02)
    allowed = (mixes.max(axis=1) <= 0.70) & (
        np.sqrt(np.einsum("ij,jk,ik->i", mixes, cov.to_numpy() * 252, mixes)) <= 0.14)
    assert allowed.sum() > 10_000
    found = (mixes[allowed] @ mean.to_numpy()).max() * 252
    assert best - 0.005 < found <= best + 1e-9


def test_a_target_below_what_the_limits_allow_is_refused(script, monkeypatch):
    mean, cov = moments(script)
    monkeypatch.setattr(script, "TARGET_VOLATILITY", 0.05)
    with pytest.raises(script.PlanError, match=r"TARGET_VOLATILITY = 5.0% is not achievable with these bounds"):
        script.optimize_portfolio(mean, cov)


def test_a_target_a_hair_below_the_lowest_volatility_is_refused_and_one_a_hair_above_is_not(script, monkeypatch):
    mean, cov = moments(script)
    # the lowest volatility any allowed mix has, found apart from the script
    rng = np.random.default_rng(1)
    mixes = 0.02 + rng.dirichlet([1] * 5, 400_000) * (1 - 5 * 0.02)
    mixes = mixes[mixes.max(axis=1) <= 0.70]
    lowest_found = np.sqrt(np.einsum("ij,jk,ik->i", mixes, cov.to_numpy() * 252, mixes)).min()
    monkeypatch.setattr(script, "TARGET_VOLATILITY", lowest_found - 0.003)
    with pytest.raises(script.PlanError, match="is not achievable with these bounds"):
        script.optimize_portfolio(mean, cov)
    monkeypatch.setattr(script, "TARGET_VOLATILITY", lowest_found + 0.0005)
    weights = script.optimize_portfolio(mean, cov)
    assert math.sqrt(weights @ cov.to_numpy() @ weights * 252) <= lowest_found + 0.0005 + 1e-6


@pytest.mark.parametrize("failing_call, complaint", [(1, "The feasibility check did not converge: made-up"),
                                                     (2, "The optimizer did not converge: made-up")])
def test_an_optimizer_that_did_not_converge_is_not_used(script, monkeypatch, failing_call, complaint):
    mean, cov = moments(script)
    real, calls = script.minimize, []

    def minimize(*a, **k):
        result = real(*a, **k)
        calls.append(1)
        if len(calls) == failing_call:
            result.success, result.message = False, "made-up"
        return result

    monkeypatch.setattr(script, "minimize", minimize)
    with pytest.raises(script.PlanError, match=complaint):
        script.optimize_portfolio(mean, cov)


# -------------------------------------------------- the monthly contributions

def test_the_contributions_by_hand_when_nothing_is_random(script):
    """No volatility and 8% a year: every path is the same, and the total is a geometric series."""
    paths, invested, days = script.run_monte_carlo(math.log(1.08), 0.0, 5, 4)
    growth = 1.08 ** (1 / 252)
    assert days == list(range(21, 1260, 21)) and len(days) == 59 and days[-1] == 1239
    assert invested == 1230 + 185 * 59 == 12_145
    # 59 deposits, the k-th from the end growing for k "months" of 21 days, next to the starting 1,230 grown for 5 years
    monthly = 1.08 ** (1 / 12)
    in_closed_form = 1230 * 1.08 ** 5 + 185 * monthly * (monthly ** 59 - 1) / (monthly - 1)
    assert round(1230 * 1.08 ** 5, 2) == 1807.27 and round(in_closed_form, 2) == 15117.03
    assert paths.shape == (1261, 4)
    assert paths[-1] == pytest.approx([in_closed_form] * 4, rel=1e-12)
    assert paths[0] == pytest.approx([1230] * 4)
    assert paths[20, 0] == pytest.approx(1230 * growth ** 20, rel=1e-12)
    assert paths[21, 0] == pytest.approx(1230 * growth ** 21 + 185, rel=1e-12)  # the first deposit
    assert paths[1260, 0] == pytest.approx(paths[1259, 0] * growth, rel=1e-12)  # none on the last day


def test_the_average_ending_value_is_what_the_average_growth_gives(script):
    """With randomness: every dollar grows on average by e to the (yearly rate x years held). 20,000 paths."""
    mu, sigma = 0.10, 0.18
    paths, _, days = script.run_monte_carlo(mu, sigma, 5, 20_000)
    expected = 1230 * math.exp(mu * 5) + sum(185 * math.exp(mu * (1260 - day) / 252) for day in days)
    endings = paths[-1]
    standard_error = endings.std() / math.sqrt(len(endings))
    assert abs(endings.mean() - expected) < 4 * standard_error
    assert standard_error < 0.01 * expected  # so that the comparison is a tight one
    assert endings.std() > 0.2 * expected  # and the paths really do differ


def test_the_yearly_rate_of_a_steady_path_is_the_rate_it_grew_at(script):
    """A plan that compounds at a steady rate has that rate as its money-weighted return."""
    for yearly in (0.08, 0.0, -0.05, 0.25):
        paths, _, days = script.run_monte_carlo(math.log(1 + yearly), 0.0, 5, 3)
        rates = script.money_weighted_annual_return(paths[-1], 5, days)
        assert rates == pytest.approx([yearly] * 3, abs=1e-9)


def test_each_yearly_rate_reproduces_its_ending_value(script):
    """Put every path's rate back into the definition: the deposits grown at that rate give the ending value."""
    paths, _, days = script.run_monte_carlo(0.10, 0.18, 5, 500)
    endings = paths[-1]
    rates = script.money_weighted_annual_return(endings, 5, days)
    rebuilt = 1230 * (1 + rates) ** 5 + sum(185 * (1 + rates) ** ((1260 - day) / 252) for day in days)
    assert rebuilt == pytest.approx(endings, rel=1e-9)
    order = np.argsort(endings)
    assert (np.diff(rates[order]) >= 0).all()  # a larger ending value always means a higher rate
    assert rates.min() < 0 < rates.max()


def test_the_paths_are_the_published_ones(script):
    """The simulation was rewritten to use one array instead of two; the numbers must not have moved."""
    paths, invested, days = script.run_monte_carlo(PUBLISHED_MU, PUBLISHED_SIGMA, 5, 3000)
    rates = script.money_weighted_annual_return(paths[-1], 5, days)
    assert paths[-1].mean() == pytest.approx(PUBLISHED_3000_PATHS['ending_mean'], rel=1e-9)
    assert rates.mean() == pytest.approx(PUBLISHED_3000_PATHS['irr_mean'], rel=1e-9)
    assert paths.sum() == pytest.approx(PUBLISHED_3000_PATHS['sum_of_all_values'], rel=1e-9)
    again, _, _ = script.run_monte_carlo(PUBLISHED_MU, PUBLISHED_SIGMA, 5, 3000)
    assert np.array_equal(paths, again)  # the seed is fixed inside


# -------------------------------------------------------------- the whole run

def test_a_whole_run_prints_the_allocation_and_the_outcome(script):
    _, printed = quiet(script.main, n_sims=3000, show=False)
    for line in ("Target Volatility: 14.0%", "Expected Return:   13.2%", "Sharpe Ratio:      0.69",
                 "GLDM   :  45.6%", "SPYM   :  28.9%", "QQQ    :  21.5%", "VEA    :   2.0%", "TLT    :   2.0%",
                 "--- Running 3000 Monte Carlo Scenarios ---", "Total Invested: $12,145"):
        assert line in printed, line
    allocation = printed.split("OPTIMIZED ALLOCATION:")[1].split("--- Running")[0].split()
    assert allocation[0::3] == ['GLDM', 'SPYM', 'QQQ', 'VEA', 'TLT']  # largest first
    assert (PUBLISHED_MU - 0.035) / PUBLISHED_SIGMA == pytest.approx(0.69, abs=0.005)  # the Sharpe ratio printed

    # the outcome lines, worked out here from the same paths
    paths, _, days = script.run_monte_carlo(PUBLISHED_MU, PUBLISHED_SIGMA, 5, 3000)
    endings = paths[-1]
    rates = script.money_weighted_annual_return(endings, 5, days)
    assert f"Mean Outcome:   ${endings.mean():,.0f}" in printed
    assert f"5th Percentile: ${np.percentile(endings, 5):,.0f}" in printed
    assert f"Mean money-weighted annual return (IRR): {rates.mean():.2%}" in printed
    assert f"95% CI of annual return: {np.percentile(rates, 2.5):.2%} to {np.percentile(rates, 97.5):.2%}" in printed
    assert np.percentile(endings, 5) < np.median(endings) < endings.mean() < np.percentile(endings, 95)


def test_the_default_number_of_paths_is_the_setting_at_the_top(script, monkeypatch):
    monkeypatch.setattr(script, "NUM_SIMULATIONS", 250)
    _, printed = quiet(script.main, show=False)
    assert "--- Running 250 Monte Carlo Scenarios ---" in printed
    assert plt.get_fignums() == []  # show=False draws nothing


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_the_charts_are_drawn_even_with_fewer_than_200_paths(script):
    _, printed = quiet(script.main, n_sims=120)
    assert "95% CI of annual return" in printed
    paths_chart, rates_chart = [plt.figure(number) for number in plt.get_fignums()]
    lines = paths_chart.axes[0].get_lines()
    assert len([line for line in lines if line.get_label() != 'Mean Path']) == 120
    assert len([line for line in lines if line.get_label() == 'Mean Path']) == 1
    assert all(line.get_ydata()[0] == 1230 for line in lines)
    assert sum(bar.get_height() for bar in rates_chart.axes[0].patches) == pytest.approx(1)
    assert rates_chart.axes[0].get_xlabel() == 'Annual Return (money-weighted, IRR)'


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_the_charts_show_a_random_200_paths_and_the_yearly_rates(script):
    quiet(script.main, n_sims=260)
    paths, _, days = script.run_monte_carlo(PUBLISHED_MU, PUBLISHED_SIGMA, 5, 260)
    endings = paths[-1]
    rates = script.money_weighted_annual_return(endings, 5, days)
    paths_chart, rates_chart = [plt.figure(number) for number in plt.get_fignums()]

    lines = paths_chart.axes[0].get_lines()
    drawn = np.array([line.get_ydata()[-1] for line in lines if line.get_label() != 'Mean Path'])
    assert len(drawn) == 200
    for value in drawn:  # each drawn path is one of the 260 ...
        assert np.isclose(endings, value, rtol=1e-6).any()
    first_200 = endings[:200]
    assert not all(np.isclose(first_200, value, rtol=1e-6).any() for value in drawn)  # ... and not simply the first 200
    mean_path = next(line for line in lines if line.get_label() == 'Mean Path')
    assert mean_path.get_ydata()[-1] == pytest.approx(endings.mean(), rel=1e-6)

    axis = rates_chart.axes[0]
    bars = axis.patches
    assert bars[0].get_x() == pytest.approx(rates.min(), abs=1e-6)  # the yearly rates, not the ending values
    assert bars[-1].get_x() + bars[-1].get_width() == pytest.approx(rates.max(), abs=1e-6)
    marks = {line.get_label(): line.get_xdata()[0] for line in axis.get_lines()}
    lower, upper = np.percentile(rates, 2.5), np.percentile(rates, 97.5)
    assert marks == pytest.approx({f"Mean Return: {rates.mean():.1%}": rates.mean(),
                                   f"95% Lower Limit: {lower:.1%}": lower,
                                   f"95% Upper Limit: {upper:.1%}": upper}, abs=1e-6)


# ------------------------------------------------------------ the command line

@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_the_command_line_options(script, monkeypatch):
    seen = []
    monkeypatch.setattr(script, "main", lambda **settings: seen.append(settings))
    assert script.command_line(["--sims", "321", "--no-plots"]) == 0
    assert script.command_line([]) == 0
    assert seen == [{'n_sims': 321, 'show': False}, {'n_sims': None, 'show': True}]
    for refused in (["--sims", "0"], ["--sims", "-2"]):
        with pytest.raises(SystemExit) as stopped:
            with contextlib.redirect_stderr(io.StringIO()):
                script.command_line(refused)
        assert stopped.value.code == 2
    assert len(seen) == 2


def test_the_command_line_reports_a_failed_run_and_says_so_in_its_exit_code(script, monkeypatch):
    code, printed = quiet(script.command_line, ["--sims", "200", "--no-plots"])
    assert code == 0 and "ERROR" not in printed and plt.get_fignums() == []
    monkeypatch.setattr(script.yf, "download", lambda tickers, **k: made_up_download(tickers=tickers, empty=['VEA']))
    code, printed = quiet(script.command_line, ["--sims", "200", "--no-plots"])
    assert code == 1 and "\nERROR: No prices came back for VEA" in printed
    assert "OPTIMIZED ALLOCATION" not in printed


@pytest.mark.parametrize("empty, code", [((), 0), (('TLT',), 1)])
def test_run_as_a_program_the_script_ends_with_the_exit_code_of_the_run(monkeypatch, empty, code):
    """The last line of the file: 0 after a run, 1 after an error."""
    import yfinance
    monkeypatch.setattr(yfinance, "download", lambda tickers, **k: made_up_download(tickers=tickers, empty=empty))
    monkeypatch.setattr(sys, "argv", ["portfolio_optimizer.py", "--sims", "150", "--no-plots"])
    with pytest.raises(SystemExit) as ended:
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(SCRIPTS / "portfolio_optimizer.py"), run_name="__main__")
    assert ended.value.code == code


def test_a_mistake_that_is_not_about_the_data_is_not_swallowed(script, monkeypatch):
    """Only the script's own stops are turned into a one-line error; anything else keeps its traceback."""
    def broken(**settings):
        raise ValueError("something else")

    monkeypatch.setattr(script, "main", broken)
    with pytest.raises(ValueError, match="something else"):
        quiet(script.command_line, ["--no-plots"])
