"""
latest_code.py on a made-up market: the weights, the checks that stop a bad run,
the projection against its own formulas, the charts, and the monthly plan.

The settings at the top of the script are set here to the values the tests were
written for (see SETTINGS), so changing the monthly amount or the ceiling in the
script does not turn these tests red. tests/test_readme.py is where the page is
compared with the script's real settings.
"""
import contextlib
import io
import math
import os
import runpy
import sys
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import conftest
from conftest import SCRIPTS, TICKERS, load, made_up_download

# START is the made-up market's first day, so that its history does not count as starting late
SETTINGS = {'START': '2021-01-01', 'END': '2023-07-01', 'TARGET_VOL': 0.20, 'MONTHLY_CONTRIBUTION': 185,
            'MIN_LINE_USD': 10, 'N_SIMS': 1_000_000, 'SEED': 42, 'MIN_RETURN_DAYS': 240, 'MAX_GAP_DAYS': 7}
FLOOR = 10 / 185  # the USD 10 line minimum as a share of the USD 185 monthly contribution
TYPES = {'SPYM': "Core Stock", 'QQQ': "Core Stock", 'VEA': "New Recruit", 'AGG': "Bond", 'GLDM': "Gold",
         'BTC-USD': "Crypto"}

# What the script published before these tests existed (commit d0d057e) answers on the made-up
# market, taken from a run of that file as it was. The edits since must not move the weights.
PUBLISHED_WEIGHTS = {
    'SPYM': 0.4570459866, 'QQQ': 0.3007918513, 'VEA': 0.0540540541,
    'AGG': 0.0540540541, 'GLDM': 0.0540540541, 'BTC-USD': 0.08,
}
PUBLISHED_RETURN = 0.16718360
PUBLISHED_LOWEST_VOLATILITY = 0.156181


@pytest.fixture
def script(monkeypatch, tmp_path):
    module = load("latest_code.py")
    for name, value in SETTINGS.items():
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(module.yf, "download", lambda *a, **k: made_up_download())
    monkeypatch.chdir(tmp_path)  # the default run saves a chart where it is started
    return module


def run(module, **settings):
    """Run the script quietly; give back what it returns and what it printed."""
    settings.setdefault("n_sims", 300)
    settings.setdefault("show", False)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        result = module.run_final_super_sim(**settings)
    return result, printed.getvalue()


def run_main(module, *arguments):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = module.main(list(arguments))
    return code, printed.getvalue()


def made_up_returns(**changes):
    prices = made_up_download(**changes)['Close'][TICKERS].dropna()
    return prices.pct_change().dropna()


def made_up_moments(**changes):
    """Yearly average returns and covariances of the made-up market, worked out apart from the script."""
    returns = made_up_returns(**changes)
    return returns.mean().to_numpy() * 252, returns.cov().to_numpy() * 252


def volatility_of(mix, **changes):
    _, cov = made_up_moments(**changes)
    return math.sqrt(np.array(mix) @ cov @ np.array(mix))


def recording(module, alter=None):
    """The real optimizer, keeping a note of every call; `alter(call number, result)` may change an answer."""
    real, calls = module.minimize, []

    def minimize(function, start, **options):
        result = real(function, start, **options)
        calls.append({'start': np.array(start, dtype=float), 'options': options, 'answer': np.array(result.x)})
        if alter:
            alter(len(calls), result)
        return result

    return minimize, calls


# ---------------------------------------------------------------- the weights

def test_the_weights_are_the_published_ones(script):
    result, _ = run(script)
    assert result['weights'] == pytest.approx(PUBLISHED_WEIGHTS, abs=1e-6)
    assert list(result['weights']) == TICKERS
    assert result['expected_return'] == pytest.approx(PUBLISHED_RETURN, abs=1e-6)
    assert result['min_vol'] == pytest.approx(PUBLISHED_LOWEST_VOLATILITY, abs=1e-6)
    assert result['volatility'] == pytest.approx(0.20, abs=1e-6)


def test_the_two_searches_are_set_up_as_published(script, monkeypatch):
    """The weights above are compared to six decimals; this pins the things that would move them further down."""
    minimize, calls = recording(script)
    monkeypatch.setattr(script, "minimize", minimize)
    run(script)
    assert len(calls) == 2
    lowest, best = calls
    assert lowest['start'] == pytest.approx([1 / 6] * 6, abs=1e-15)  # the feasibility search starts from equal weights
    assert np.array_equal(best['start'], lowest['answer'])  # the return search starts from its answer
    for call in calls:
        assert call['options']['method'] == 'SLSQP' and call['options']['tol'] == 1e-10
        assert call['options']['bounds'] == ((FLOOR, 0.96),) * 3 + ((FLOOR, FLOOR),) * 2 + ((0.03, 0.08),)
    assert len(lowest['options']['constraints']) == 7 and len(best['options']['constraints']) == 8
    kinds = [c['type'] for c in best['options']['constraints']]
    assert kinds == ['eq'] + ['ineq'] * 7
    # the one the feasibility search leaves out is the volatility ceiling
    left_out = [c for c in best['options']['constraints'] if c not in lowest['options']['constraints']]
    assert len(left_out) == 1
    at_ceiling = np.array([PUBLISHED_WEIGHTS[t] for t in TICKERS])
    assert left_out[0]['fun'](at_ceiling) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("order", [
    sorted(TICKERS, reverse=True),
    TICKERS,
    ['GLDM', 'SPYM', 'BTC-USD', 'VEA', 'AGG', 'QQQ'],
])
def test_a_weight_belongs_to_its_ticker_whatever_order_the_columns_come_in(script, monkeypatch, order):
    """The download's columns are alphabetical; the limits are written by position in the script's own order."""
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(order=order))
    result, _ = run(script)
    assert result['weights'] == pytest.approx(PUBLISHED_WEIGHTS, abs=1e-6)


def test_load_prices_returns_the_closing_prices_in_the_order_asked_for(script):
    wanted = ['VEA', 'BTC-USD', 'AGG']
    prices = script.load_prices(wanted, '2021-01-01', '2024-01-01')
    assert list(prices.columns) == wanted
    assert not prices.isna().any().any()
    assert (prices.index.day_of_week < 5).all()  # only days on which every one of them has a price
    closes = made_up_download()['Close']
    assert prices.equals(closes[wanted].dropna())  # the closes, not the opens, highs or lows
    assert not prices.equals(made_up_download()['Open'][wanted].dropna())


def test_the_weights_keep_every_limit(script):
    result, _ = run(script)
    w = result['weights']
    assert sum(w.values()) == pytest.approx(1, abs=1e-9)
    for ticker in ('SPYM', 'QQQ', 'VEA'):
        assert FLOOR - 1e-9 <= w[ticker] <= 0.96
    assert w['AGG'] == pytest.approx(FLOOR, abs=1e-9) and w['GLDM'] == pytest.approx(FLOOR, abs=1e-9)
    assert 0.03 - 1e-9 <= w['BTC-USD'] <= 0.08 + 1e-9
    assert 0.50 <= w['SPYM'] + w['QQQ'] + w['VEA'] <= 0.96
    mean, cov = made_up_moments()
    weights = np.array([w[t] for t in TICKERS])
    assert math.sqrt(weights @ cov @ weights) == pytest.approx(result['volatility'], abs=1e-12)
    assert weights @ mean == pytest.approx(result['expected_return'], abs=1e-12)
    assert result['volatility'] <= 0.20 + 1e-6
    assert result['bounds']['AGG'] == (FLOOR, FLOOR) and result['bounds']['BTC-USD'] == (0.03, 0.08)
    assert result['bounds']['QQQ'] == (FLOOR, 0.96)


def test_no_allowed_mix_has_a_higher_average_return(script):
    """A check that does not go through the optimizer: try 400,000 mixes that keep every limit."""
    result, _ = run(script)
    mean, cov = made_up_moments()
    rng = np.random.default_rng(0)
    n = 400_000
    btc = rng.uniform(0.03, 0.08, n)
    stocks_total = 1 - 2 * FLOOR - btc
    stocks = FLOOR + rng.dirichlet([1, 1, 1], n) * (stocks_total - 3 * FLOOR)[:, None]
    mixes = np.column_stack([stocks, np.full(n, FLOOR), np.full(n, FLOOR), btc])
    volatility = np.sqrt(np.einsum("ij,jk,ik->i", mixes, cov, mixes))
    allowed = (volatility <= 0.20) & (stocks.sum(axis=1) >= 0.50) & (stocks.sum(axis=1) <= 0.96)
    assert allowed.sum() > 10_000
    best_found = (mixes[allowed] @ mean).max()
    assert best_found <= result['expected_return'] + 1e-9
    assert best_found > result['expected_return'] - 0.0005  # and the search came close, so the comparison says something


def test_with_a_ceiling_out_of_reach_the_answer_can_be_worked_out_by_hand(script, monkeypatch):
    """With no volatility limit in the way, the highest-return asset in each group takes all it is allowed."""
    monkeypatch.setattr(script, "TARGET_VOL", 0.60)
    result, printed = run(script)
    by_hand = {'SPYM': FLOOR, 'QQQ': 1 - 4 * FLOOR - 0.08, 'VEA': FLOOR, 'AGG': FLOOR, 'GLDM': FLOOR, 'BTC-USD': 0.08}
    assert result['weights'] == pytest.approx(by_hand, abs=1e-7)
    assert result['at_limit'] == ['SPYM (minimum)', 'VEA (minimum)', 'AGG (pinned)', 'GLDM (pinned)', 'BTC-USD (maximum)']
    assert "ceiling 60%." in printed and "(reached)" not in printed
    assert result['volatility'] == pytest.approx(volatility_of(list(by_hand.values())), abs=1e-7)
    assert 0.25 < result['volatility'] < 0.26  # the QQQ-heavy mix, well above the usual 20% ceiling


def test_a_larger_contribution_brings_back_the_design_minimums(script, monkeypatch):
    """At USD 1,000 a month the USD 10 line is 1%, below the 3% and 2% the design asks for."""
    monkeypatch.setattr(script, "MONTHLY_CONTRIBUTION", 1000)
    monkeypatch.setattr(script, "TARGET_VOL", 0.60)
    result, printed = run(script)
    by_hand = {'SPYM': 0.03, 'QQQ': 0.82, 'VEA': 0.03, 'AGG': 0.02, 'GLDM': 0.02, 'BTC-USD': 0.08}
    assert result['weights'] == pytest.approx(by_hand, abs=1e-7)
    assert result['plan'] == pytest.approx({t: 1000 * w for t, w in by_hand.items()}, abs=1e-4)
    assert "(Based on a total of 1,000.00 USD per month)" in printed


def test_with_no_minimum_per_line_the_design_minimums_apply(script, monkeypatch):
    """MIN_LINE_USD = 0 is a setting like any other: 3% for each stock fund, 2% for bonds and for gold."""
    monkeypatch.setattr(script, "MIN_LINE_USD", 0)
    monkeypatch.setattr(script, "TARGET_VOL", 0.60)
    result, _ = run(script)
    by_hand = {'SPYM': 0.03, 'QQQ': 0.82, 'VEA': 0.03, 'AGG': 0.02, 'GLDM': 0.02, 'BTC-USD': 0.08}
    assert result['weights'] == pytest.approx(by_hand, abs=1e-7)


def test_when_bitcoin_has_the_lowest_return_it_is_held_at_its_minimum(script, monkeypatch):
    """The other end of the Bitcoin range, and the most the stocks can ever hold: 93%, inside their 96% limit."""
    falling = {'BTC-USD': -0.0005}
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(means=falling))
    monkeypatch.setattr(script, "MONTHLY_CONTRIBUTION", 1000)
    monkeypatch.setattr(script, "TARGET_VOL", 0.60)
    mean, _ = made_up_moments(means=falling)
    assert mean[5] == mean.min() and mean[1] == mean[:3].max()  # Bitcoin lowest of all, QQQ highest of the stocks
    result, _ = run(script)
    by_hand = {'SPYM': 0.03, 'QQQ': 0.87, 'VEA': 0.03, 'AGG': 0.02, 'GLDM': 0.02, 'BTC-USD': 0.03}
    assert result['weights'] == pytest.approx(by_hand, abs=1e-7)
    assert result['at_limit'] == ['SPYM (minimum)', 'VEA (minimum)', 'AGG (pinned)', 'GLDM (pinned)', 'BTC-USD (minimum)']


def test_the_limits_reported_are_the_ones_the_weights_sit_on(script):
    result, printed = run(script)
    assert result['at_limit'] == ['VEA (minimum)', 'AGG (pinned)', 'GLDM (pinned)', 'BTC-USD (maximum)']
    assert "At a limit: VEA (minimum), AGG (pinned), GLDM (pinned), BTC-USD (maximum)." in printed
    assert "Volatility: 20.00%, ceiling 20% (reached). Lowest these limits allow: 15.62%." in printed
    assert "Optimizing: Target Volatility 20% with Broad Diversification..." in printed


def test_a_ceiling_with_a_fraction_is_printed_as_it_was_set(script, monkeypatch):
    monkeypatch.setattr(script, "TARGET_VOL", 0.185)
    _, printed = run(script)
    assert "Optimizing: Target Volatility 18.5% with Broad Diversification..." in printed
    assert "Volatility: 18.50%, ceiling 18.5% (reached)." in printed
    assert script.percent(0.2) == "20%" and script.percent(0.14) == "14%" and script.percent(0.185) == "18.5%"


@pytest.mark.parametrize("contribution, share", [(40, "128.0%"), (51, "101.0%"), (52, None)])
def test_a_contribution_too_small_for_the_minimum_sizes_stops_the_run(script, monkeypatch, contribution, share):
    """Five funds at USD 10 each out of USD 40 are 125%, plus 3% Bitcoin. At USD 52 they are 96.2% plus 3%."""
    monkeypatch.setattr(script, "MONTHLY_CONTRIBUTION", contribution)
    monkeypatch.setattr(script, "TARGET_VOL", 0.60)
    if share:
        with pytest.raises(script.PlanError) as stopped:
            run(script)
        assert f"the minimum sizes add up to {share} of the portfolio" in str(stopped.value)
        assert (f"With {contribution:,.2f} USD a month there is no room for five lines of at least 10 USD each "
                "next to Bitcoin's 3% minimum.") in str(stopped.value)
    else:
        result, _ = run(script)
        assert sum(result['weights'].values()) == pytest.approx(1, abs=1e-9)
        assert result['weights']['VEA'] == pytest.approx(10 / 52, abs=1e-7)
        assert result['plan']['AGG'] == pytest.approx(10, abs=1e-5)


@pytest.mark.parametrize("contribution, line", [(0, 10), (-5, 10), (185, -1)])
def test_a_contribution_of_nothing_is_refused_in_words(script, monkeypatch, contribution, line):
    asked = []
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: asked.append(1) or made_up_download())
    monkeypatch.setattr(script, "MONTHLY_CONTRIBUTION", contribution)
    monkeypatch.setattr(script, "MIN_LINE_USD", line)
    with pytest.raises(script.PlanError, match="MONTHLY_CONTRIBUTION has to be above zero"):
        run(script)
    assert asked == []  # found out before anything is downloaded


def test_the_stocks_as_a_group_stay_inside_their_own_limits_whatever_the_contribution(script, monkeypatch):
    """Why the two group rules are never reported: the other limits keep the stocks between 55% and 93%."""
    shares = {}
    for contribution in (52, 60, 100, 185, 400, 5000):
        monkeypatch.setattr(script, "MONTHLY_CONTRIBUTION", contribution)
        monkeypatch.setattr(script, "TARGET_VOL", 0.60)
        result, _ = run(script)
        shares[contribution] = sum(result['weights'][t] for t in ('SPYM', 'QQQ', 'VEA'))
        assert 0.55 < shares[contribution] <= 0.93
    assert shares[60] == pytest.approx(1 - 20 / 60 - 0.08, abs=1e-7)  # two pinned lines of a sixth each, Bitcoin at 8%
    assert shares[5000] == pytest.approx(0.88, abs=1e-7)


# ------------------------------------------------- runs that must stop instead

def test_a_ticker_that_failed_to_download_stops_the_run(script, monkeypatch):
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(empty=['GLDM']))
    with pytest.raises(script.PlanError, match="no prices came back for GLDM"):
        run(script)
    code, printed = run_main(script, "--sims", "300", "--no-plots")
    assert code == 1
    assert "ERROR: no prices came back for GLDM" in printed
    assert "MONTHLY INVESTMENT PLAN" not in printed and "WEIGHTS" not in printed


def test_every_missing_ticker_is_named(script, monkeypatch):
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(empty=['QQQ'], drop=['VEA']))
    with pytest.raises(script.PlanError, match="no prices came back for QQQ, VEA"):
        run(script)


def test_an_empty_download_stops_the_run(script, monkeypatch):
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(script.PlanError, match="came back empty"):
        run(script)
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: None)
    with pytest.raises(script.PlanError, match="came back empty"):
        run(script)


def calendar_days_holding(weekdays):
    """How many calendar days from 1 January 2021 it takes to hold that many weekdays."""
    days = weekdays
    while (pd.date_range("2021-01-01", periods=days, freq="D").day_of_week < 5).sum() < weekdays:
        days += 1
    return days


def test_too_little_shared_history_stops_the_run(script, monkeypatch):
    """240 daily returns are needed, which takes 241 days with a price."""
    monkeypatch.setattr(script, "TARGET_VOL", 0.60)  # so that only the length of the history decides
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(days=calendar_days_holding(240)))
    with pytest.raises(script.PlanError, match="only 239 daily returns are shared by all 6 assets"):
        run(script)
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(days=calendar_days_holding(241)))
    result, _ = run(script)
    assert result['return_days'] == 240


def test_a_whole_calendar_year_is_enough(script, monkeypatch):
    """Real calendar years hold 249 to 251 returns once holidays are out; 2021's 261 weekdays less 12 is such a year."""
    assert script.MIN_RETURN_DAYS <= 249
    monkeypatch.setattr(script, "TARGET_VOL", 0.60)
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(days=calendar_days_holding(250)))
    result, _ = run(script)
    assert result['return_days'] == 249


@pytest.mark.parametrize("ticker, value", [('VEA', 0.0), ('BTC-USD', 0.0), ('SPYM', -3.5), ('GLDM', float("inf"))])
def test_a_price_that_cannot_be_a_price_stops_the_run(script, monkeypatch, ticker, value):
    faulty = made_up_download(bad_price=(ticker, 403, value))
    assert faulty.index[403].day_of_week < 5 and faulty['Close'][ticker].iloc[403] == value  # a weekday, so the row is kept
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: faulty)
    with pytest.raises(script.PlanError) as stopped:
        run(script)
    assert f"a price that is zero, negative or not a number came back for {ticker}." in str(stopped.value)


INDEX = pd.date_range("2021-01-01", periods=900, freq="D")
WEEKDAYS = INDEX[INDEX.day_of_week < 5]


def around(first_row, last_row):
    """The last shared day before a hole over those rows and the first one after it."""
    return WEEKDAYS[WEEKDAYS < INDEX[first_row]][-1], WEEKDAYS[WEEKDAYS > INDEX[last_row]][0]


def warning_for(before, after):
    return (f"WARNING: no shared prices between {before:%Y-%m-%d} and {after:%Y-%m-%d} "
            f"({(after - before).days} days). The move across that gap counts as one day's return.")


def test_every_hole_in_the_prices_is_pointed_out(script, monkeypatch):
    """Two funds each miss a stretch: the run goes on, and says for each between which two days nothing is shared."""
    holes = [('QQQ', 300, 320), ('AGG', 600, 611)]
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(holes=holes))
    result, printed = run(script)
    for _, first, last in holes:
        before, after = around(first, last)
        assert (after - before).days > last - first + 1
        assert warning_for(before, after) in printed
    assert printed.count("WARNING") == 2 and "MONTHLY INVESTMENT PLAN" in printed
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download())
    _, usual = run(script)
    assert "WARNING" not in usual  # weekends are not holes, and the history starts on START


def test_a_week_without_prices_is_let_pass_and_eight_days_are_not(script, monkeypatch):
    monday = next(row for row in range(100, 120) if INDEX[row].day_of_week == 0)
    # nothing from Tuesday to Friday: the next shared day is the Monday after, 7 days on
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(holes=[('VEA', monday + 1, monday + 4)]))
    assert (around(monday + 1, monday + 4)[1] - INDEX[monday]).days == 7
    _, printed = run(script)
    assert "WARNING" not in printed
    # nothing until the Tuesday after: 8 days
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(holes=[('VEA', monday + 1, monday + 7)]))
    before, after = around(monday + 1, monday + 7)
    assert before == INDEX[monday] and (after - before).days == 8
    _, printed = run(script)
    assert warning_for(before, after) in printed and printed.count("WARNING") == 1


def test_a_hole_right_after_the_first_day_is_seen_too(script, monkeypatch):
    """The first price day is Friday 1 January 2021; nothing is shared again until the 19th."""
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: made_up_download(holes=[('GLDM', 1, 17)]))
    _, printed = run(script)
    assert "WARNING: no shared prices between 2021-01-01 and 2021-01-19 (18 days)." in printed


def test_a_history_that_starts_late_is_pointed_out(script, monkeypatch):
    """START asks for prices from June 2020; the made-up funds only exist from 1 January 2021, 214 days later."""
    monkeypatch.setattr(script, "START", '2020-06-01')
    _, printed = run(script)
    assert ("WARNING: the first day on which all 6 assets have a price is 2021-01-01, 214 days after START "
            "(2020-06-01).") in printed
    assert (pd.Timestamp("2021-01-01") - pd.Timestamp("2020-06-01")).days == 214
    monkeypatch.setattr(script, "START", '2020-12-25')  # a week before: holidays do that
    _, printed = run(script)
    assert "WARNING" not in printed


def test_a_ceiling_below_what_the_limits_allow_stops_the_run(script, monkeypatch):
    monkeypatch.setattr(script, "TARGET_VOL", 0.14)
    with pytest.raises(script.PlanError) as stopped:
        run(script)
    message = str(stopped.value)
    assert "TARGET_VOL = 14.0% is not achievable under the current guardrails." in message
    assert "The lowest volatility these constraints allow is 15.62%." in message
    code, printed = run_main(script, "--sims", "300", "--no-plots")
    assert code == 1 and "\nERROR: TARGET_VOL = 14.0% is not achievable" in printed
    assert "MONTHLY INVESTMENT PLAN" not in printed


def test_a_ceiling_a_hair_below_the_lowest_volatility_is_refused_and_one_a_hair_above_runs(script, monkeypatch):
    """The lowest volatility the limits allow on this market is 15.6181%."""
    monkeypatch.setattr(script, "TARGET_VOL", PUBLISHED_LOWEST_VOLATILITY - 0.0001)
    with pytest.raises(script.PlanError, match="is not achievable under the current guardrails"):
        run(script)
    monkeypatch.setattr(script, "TARGET_VOL", PUBLISHED_LOWEST_VOLATILITY + 0.0001)
    result, _ = run(script)
    assert result['volatility'] <= PUBLISHED_LOWEST_VOLATILITY + 0.0001 + 1e-6


def failing(*call_numbers):
    def alter(number, result):
        if number in call_numbers:
            result.success, result.message = False, "made-up failure"
    return alter


def test_an_optimizer_that_did_not_converge_stops_the_run(script, monkeypatch):
    minimize, calls = recording(script, failing(2, 3))
    monkeypatch.setattr(script, "minimize", minimize)
    with pytest.raises(script.PlanError, match=r"the optimizer did not converge \(made-up failure\)"):
        run(script)
    assert len(calls) == 3  # the return search was tried twice

    minimize, calls = recording(script, failing(1))
    monkeypatch.setattr(script, "minimize", minimize)
    with pytest.raises(script.PlanError, match=r"the feasibility check did not converge \(made-up failure\)"):
        run(script)
    assert len(calls) == 1


def test_a_lowest_volatility_that_is_not_a_number_stops_the_run(script, monkeypatch):
    def blank(number, result):
        if number == 1:
            result.x = np.full(6, np.nan)

    minimize, calls = recording(script, blank)
    monkeypatch.setattr(script, "minimize", minimize)
    with pytest.raises(script.PlanError, match="the feasibility check did not converge"):
        run(script)
    assert len(calls) == 1


def test_a_search_that_gave_up_once_is_started_again_from_where_it_stopped(script, monkeypatch):
    minimize, calls = recording(script, failing(2))
    monkeypatch.setattr(script, "minimize", minimize)
    result, _ = run(script)
    assert len(calls) == 3
    assert np.array_equal(calls[2]['start'], calls[1]['answer'])
    assert calls[1]['options']['tol'] == 1e-10 and calls[2]['options']['tol'] == 1e-9  # a notch looser
    assert {k: v for k, v in calls[2]['options'].items() if k != 'tol'} == \
           {k: v for k, v in calls[1]['options'].items() if k != 'tol'}
    assert result['weights'] == pytest.approx(PUBLISHED_WEIGHTS, abs=1e-6)


# A made-up market on which SLSQP, at the tolerance the script asks for, reports failure while standing
# on the answer (found by an independent reviewer among 2,500 random markets; SciPy 1.17 on a Mac).
STALLING_MARKET = {
    'SPYM': (0.0004104124779924545, 0.02801324029644527, 0.011694556074443873),
    'QQQ': (-0.00048180448022493134, 0.007921321212944908, -0.0034977585890297058),
    'VEA': (0.0012350463993912692, 0.032246218842713545, 0.0025408824021471766),
    'AGG': (0.0009363576863807937, 0.03259858540788561, 0.014501896704260024),
    'GLDM': (0.00020912006612138937, 0.012929023245853037, 0.0006109577783786393),
    'BTC-USD': (0.0009719572751573617, 0.009706166815418329, 0.0008792729902148069),
    'TLT': (7.264293231368622e-06, 0.003975478798126832, -0.00022050392394062346),
}


def test_a_market_on_which_the_search_gives_up_by_itself_still_gets_its_plan(script, monkeypatch):
    """Whether the first attempt gives up here depends on the machine's arithmetic, so both outcomes are
    accepted; what must hold is that a plan comes out, and that a second attempt did not move the answer."""
    monkeypatch.setattr(conftest, "MARKET", STALLING_MARKET)
    stalling = made_up_download(seed=1102, days=500)
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: stalling)
    minimize, calls = recording(script)
    monkeypatch.setattr(script, "minimize", minimize)
    result, printed = run(script)
    assert "MONTHLY INVESTMENT PLAN" in printed
    weights = np.array(list(result['weights'].values()))
    assert weights.sum() == pytest.approx(1, abs=1e-9) and result['volatility'] <= 0.20 + 1e-6
    assert len(calls) in (2, 3)
    if len(calls) == 3:
        assert calls[2]['options']['tol'] == 1e-9
        assert calls[2]['answer'] == pytest.approx(calls[1]['answer'], abs=1e-8)


BEST = [PUBLISHED_WEIGHTS[t] for t in TICKERS]
BROKEN_ANSWERS = {
    # a sixth in Bitcoin is over its 8% bound and over the 8% guardrail, so both are named
    'every weight a sixth': ([1 / 6] * 6, ["a weight is outside its limits",
                                           "a guardrail or the volatility ceiling is not met"]),
    'one fund under its minimum': ([0.50, 1 - 0.50 - 0.03 - 2 * FLOOR - 0.08, 0.03, FLOOR, FLOOR, 0.08],
                                   ["a weight is outside its limits"]),
    'bitcoin over its maximum': ([1 - 4 * FLOOR - 0.10, FLOOR, FLOOR, FLOOR, FLOOR, 0.10],
                                 ["a weight is outside its limits", "a guardrail or the volatility ceiling is not met"]),
    'too much volatility': ([FLOOR, 1 - 4 * FLOOR - 0.08, FLOOR, FLOOR, FLOOR, 0.08],
                            ["a guardrail or the volatility ceiling is not met"]),
    'more than 100%': ([BEST[0] + 0.001] + BEST[1:],
                       ["the weights do not add up to 100%", "a guardrail or the volatility ceiling is not met"]),
    'less than 100%': ([BEST[0] - 0.001] + BEST[1:], ["the weights do not add up to 100%"]),
    'not a number': ([0.45, float("nan"), FLOOR, FLOOR, FLOOR, 0.08], ["a weight is not a number"]),
}


@pytest.mark.parametrize("case", sorted(BROKEN_ANSWERS))
def test_an_answer_that_breaks_a_rule_stops_the_run(script, monkeypatch, case):
    """The optimizer says it succeeded but hands back a mix that is not allowed."""
    answer, complaints = BROKEN_ANSWERS[case]

    def replace(number, result):
        if number == 2:
            result.x = np.array(answer)

    minimize, _ = recording(script, replace)
    monkeypatch.setattr(script, "minimize", minimize)
    with pytest.raises(script.PlanError) as stopped:
        run(script)
    assert f"the optimizer's answer breaks the rules ({'; '.join(complaints)})." in str(stopped.value)


def test_the_broken_answers_break_what_they_are_said_to_break():
    """Worked out apart from the script, so that each case above really isolates the rule it names."""
    low = BROKEN_ANSWERS['one fund under its minimum'][0]
    assert sum(low) == pytest.approx(1) and volatility_of(low) < 0.20 and low[2] < FLOOR < low[1] < 0.96
    high = BROKEN_ANSWERS['bitcoin over its maximum'][0]
    assert sum(high) == pytest.approx(1) and volatility_of(high) < 0.20 and high[5] > 0.08  # the 8% rule is also a guardrail
    loud = BROKEN_ANSWERS['too much volatility'][0]
    assert sum(loud) == pytest.approx(1) and volatility_of(loud) > 0.25
    assert all(FLOOR - 1e-12 <= x <= 0.96 for x in loud[:3]) and loud[5] == 0.08
    assert volatility_of(BROKEN_ANSWERS['less than 100%'][0]) < 0.20 < volatility_of(BROKEN_ANSWERS['more than 100%'][0])


def test_an_allowed_answer_passes_the_same_check(script, monkeypatch):
    """The check above must not stop a mix that keeps every rule, even one that is not the best."""
    allowed = [0.50, 0.25, 1 - 0.75 - 2 * FLOOR - 0.05, FLOOR, FLOOR, 0.05]

    def replace(number, result):
        if number == 2:
            result.x = np.array(allowed)

    minimize, _ = recording(script, replace)
    monkeypatch.setattr(script, "minimize", minimize)
    result, _ = run(script)
    assert result['weights'] == pytest.approx(dict(zip(TICKERS, allowed)))
    assert result['volatility'] < 0.20
    assert result['at_limit'] == ['AGG (pinned)', 'GLDM (pinned)']


def test_a_weight_close_to_a_limit_is_not_reported_as_on_it(script, monkeypatch):
    """Half a point above its minimum and half a point below its maximum."""
    near = [0.50, 1 - 0.50 - (FLOOR + 0.005) - 2 * FLOOR - 0.075, FLOOR + 0.005, FLOOR, FLOOR, 0.075]
    assert sum(near) == pytest.approx(1) and volatility_of(near) < 0.20

    def replace(number, result):
        if number == 2:
            result.x = np.array(near)

    minimize, _ = recording(script, replace)
    monkeypatch.setattr(script, "minimize", minimize)
    result, _ = run(script)
    assert result['at_limit'] == ['AGG (pinned)', 'GLDM (pinned)']


# ------------------------------------------------------------- the projection

def test_the_formulas_by_hand_when_nothing_is_random():
    """With no volatility every path is the same: 1,260 days at 0.04% a day."""
    module = load("latest_code.py")
    exact = module.exact_figures(port_ret=0.0004, port_cov=1e-20, n_days=1260, years=5, total_val=100000)
    assert exact['mean_cagr'] == pytest.approx(math.exp(0.504 / 5) - 1, abs=1e-9)  # 10.61% a year
    assert exact['ci_lower_val'] == pytest.approx(100000 * math.exp(0.504), rel=1e-6)  # 165,533
    assert exact['ci_upper_val'] == pytest.approx(exact['ci_lower_val'], rel=1e-6)
    assert exact['chance_of_loss'] == 0


def test_the_formulas_by_hand_when_the_drift_is_nil():
    """Average return equal to half the variance: half the paths end below the start, and the range is symmetric in logs."""
    module = load("latest_code.py")
    variance = 0.0002
    exact = module.exact_figures(port_ret=variance / 2, port_cov=variance, n_days=1260, years=5, total_val=100000)
    assert exact['chance_of_loss'] == pytest.approx(0.5, abs=1e-12)
    assert exact['ci_lower_val'] * exact['ci_upper_val'] == pytest.approx(100000 ** 2, rel=1e-9)
    spread = 1.959964 * math.sqrt(1260 * variance)  # 0.9839 in logs
    assert exact['ci_upper_val'] == pytest.approx(100000 * math.exp(spread), rel=1e-6)
    assert exact['ci_upper_ret'] == pytest.approx(math.exp(spread / 5) - 1, rel=1e-6)
    assert exact['ci_lower_ret'] == pytest.approx(math.exp(-spread / 5) - 1, rel=1e-6)
    # the average of the yearly rates is above nil although the middle path goes nowhere
    assert exact['mean_cagr'] == pytest.approx(math.exp(0.5 * 1260 * variance / 25) - 1, rel=1e-9)


def daily_moments_of(result):
    mean, cov = made_up_moments()
    weights = np.array([result['weights'][t] for t in TICKERS])
    return weights @ mean / 252, weights @ cov @ weights / 252


def test_the_simulation_is_1260_days_of_compounding_from_100000(script):
    """The same random numbers put through the textbook recipe, written out the long way, give the same figures."""
    result, _ = run(script, n_sims=400, seed=3)
    average, variance = daily_moments_of(result)
    shocks = np.random.default_rng(3).standard_normal((1260, 400))
    endings = 100000 * np.exp(average - variance / 2 + math.sqrt(variance) * shocks).prod(axis=0)
    rates = (endings / 100000) ** (1 / 5) - 1
    simulated = result['simulated']
    assert simulated['mean_cagr'] == pytest.approx(rates.mean(), rel=1e-9)
    assert simulated['ci_lower_val'] == pytest.approx(np.percentile(endings, 2.5), rel=1e-9)
    assert simulated['ci_upper_val'] == pytest.approx(np.percentile(endings, 97.5), rel=1e-9)
    assert simulated['ci_lower_ret'] == pytest.approx(np.percentile(rates, 2.5), rel=1e-9)
    assert simulated['ci_upper_ret'] == pytest.approx(np.percentile(rates, 97.5), rel=1e-9)
    assert simulated['chance_of_loss'] == (endings < 100000).mean()
    assert 0 < simulated['chance_of_loss'] < 0.5
    # the worst of the 504,000 simulated days is the day with the lowest shock
    worst = math.exp(average - variance / 2 + math.sqrt(variance) * shocks.min()) - 1
    assert result['worst_simulated_day'] == pytest.approx(worst, rel=1e-9)
    assert -0.10 < worst < -0.04 and shocks.min() < -4
    # the Sharpe ratio as the script defines it: average yearly rate over 3.5%, per unit of yearly volatility
    assert simulated['sharpe'] == pytest.approx((rates.mean() - 0.035) / math.sqrt(variance * 252), rel=1e-9)


def test_the_formula_figures_are_for_1260_days_and_five_years(script):
    result, _ = run(script)
    average, variance = daily_moments_of(result)
    mean_log, sd_log = 1260 * (average - variance / 2), math.sqrt(1260 * variance)
    exact = result['exact']
    assert exact['mean_cagr'] == pytest.approx(math.exp(mean_log / 5 + sd_log ** 2 / 50) - 1, rel=1e-9)
    assert exact['ci_lower_val'] == pytest.approx(100000 * math.exp(mean_log - 1.959963984540054 * sd_log), rel=1e-9)
    assert exact['ci_upper_val'] == pytest.approx(100000 * math.exp(mean_log + 1.959963984540054 * sd_log), rel=1e-9)
    assert exact['ci_lower_ret'] == pytest.approx(math.exp((mean_log - 1.959963984540054 * sd_log) / 5) - 1, rel=1e-9)
    assert exact['ci_upper_ret'] == pytest.approx(math.exp((mean_log + 1.959963984540054 * sd_log) / 5) - 1, rel=1e-9)
    assert exact['chance_of_loss'] == pytest.approx(NormalDist().cdf(-mean_log / sd_log), abs=1e-12)


def test_the_simulation_agrees_with_the_formulas(script):
    """50,000 paths against the exact figures, each within about four times its sampling error."""
    result, _ = run(script, n_sims=50_000)
    simulated, exact = result['simulated'], result['exact']
    assert simulated['mean_cagr'] == pytest.approx(exact['mean_cagr'], abs=0.002)
    assert simulated['ci_lower_val'] == pytest.approx(exact['ci_lower_val'], rel=0.025)
    assert simulated['ci_upper_val'] == pytest.approx(exact['ci_upper_val'], rel=0.025)
    assert simulated['ci_lower_ret'] == pytest.approx(exact['ci_lower_ret'], abs=0.005)
    assert simulated['ci_upper_ret'] == pytest.approx(exact['ci_upper_ret'], abs=0.005)
    assert simulated['chance_of_loss'] == pytest.approx(exact['chance_of_loss'], abs=0.006)
    assert 0.02 < exact['chance_of_loss'] < 0.5 and exact['mean_cagr'] > 0.05  # a case where a wrong formula would show


def test_the_worst_day_reported_is_the_worst_day_of_the_mix(script):
    result, printed = run(script)
    returns = made_up_returns()
    mix = returns.to_numpy() @ np.array([result['weights'][t] for t in TICKERS])
    _, variance = daily_moments_of(result)
    worst = result['worst_day']
    assert worst['return'] == pytest.approx(mix.min(), abs=1e-12) and worst['return'] < 0
    assert worst['day'] == returns.index[mix.argmin()]
    assert worst['in_volatilities'] == pytest.approx(-mix.min() / math.sqrt(variance), rel=1e-9)
    assert (f"Worst day of this mix in that history: {mix.min():.2%} on {returns.index[mix.argmin()]:%Y-%m-%d} "
            f"({worst['in_volatilities']:.1f} times its daily volatility).") in printed
    assert f"Worst of the 378,000 simulated days: {result['worst_simulated_day']:.2%}." in printed  # 1,260 x 300
    assert 2 < worst['in_volatilities'] < 6  # the made-up market is itself a bell curve, so nothing extreme here
    assert result['worst_simulated_day'] < 0


def test_the_printed_figures_are_the_returned_ones(script):
    result, printed = run(script, n_sims=2_000)
    simulated, exact = result['simulated'], result['exact']
    assert "PROJECTED PERFORMANCE (5 Years)" in printed
    assert f"Mean Annual Return:   {simulated['mean_cagr']:.2%}" in printed
    assert f"Annual Volatility:    {result['volatility']:.2%}" in printed
    assert f"Sharpe Ratio:         {simulated['sharpe']:.2f}" in printed
    assert (f"95% CI Lower (2.5th percentile):   ${simulated['ci_lower_val']:,.0f} "
            f"(CAGR: {simulated['ci_lower_ret']:.2%})") in printed
    assert (f"95% CI Upper (97.5th percentile):  ${simulated['ci_upper_val']:,.0f} "
            f"(CAGR: {simulated['ci_upper_ret']:.2%})") in printed
    assert f"Paths ending below $100,000:      {simulated['chance_of_loss']:.2%}" in printed
    assert f"Mean Annual Return:   {exact['mean_cagr']:.2%}" in printed
    assert f"95% CI Lower:         ${exact['ci_lower_val']:,.0f} (CAGR: {exact['ci_lower_ret']:.2%})" in printed
    assert f"95% CI Upper:         ${exact['ci_upper_val']:,.0f} (CAGR: {exact['ci_upper_ret']:.2%})" in printed
    assert f"Ending below $100,000: {exact['chance_of_loss']:.2%}" in printed
    assert "Running 2,000 Simulations..." in printed
    # 900 calendar days from Friday 1 January 2021: the first return is Monday the 4th, the last Monday 19 June 2023
    assert "Data Ready: 641 daily returns, 2021-01-04 to 2023-06-19." in printed
    assert "Assumes daily returns over the next 5 years come from a bell curve with the" in printed
    assert "average and the volatility of 2021-01-04 to 2023-06-19." in printed
    assert str(result['first_day'].date()) == "2021-01-04" and str(result['last_day'].date()) == "2023-06-19"
    assert result['return_days'] == 641


def test_the_same_seed_gives_the_same_run_and_another_seed_another(script):
    first, text = run(script, n_sims=2_000)
    again, same_text = run(script, n_sims=2_000)
    other, _ = run(script, n_sims=2_000, seed=1)
    assert first['simulated'] == again['simulated'] and text == same_text
    assert other['simulated']['mean_cagr'] != first['simulated']['mean_cagr']
    assert other['weights'] == first['weights'] and other['exact'] == first['exact']  # neither depends on the draw
    explicit, _ = run(script, n_sims=2_000, seed=42)
    assert explicit['simulated'] == first['simulated']  # 42 is the seed when none is given


def test_the_number_of_paths_does_not_move_the_weights_or_the_plan(script):
    small, _ = run(script, n_sims=250)
    large, _ = run(script, n_sims=5_000)
    assert small['weights'] == large['weights'] and small['plan'] == large['plan']
    assert small['exact'] == large['exact']


# ------------------------------------------------------------ the monthly plan

def test_the_plan_splits_the_whole_contribution_and_keeps_the_line_minimum(script):
    result, printed = run(script)
    plan = result['plan']
    assert sum(plan.values()) == pytest.approx(185, abs=1e-9)
    assert plan == pytest.approx({t: 185 * w for t, w in result['weights'].items()}, abs=1e-12)
    for ticker in ('SPYM', 'QQQ', 'VEA', 'AGG', 'GLDM'):
        assert plan[ticker] >= 10 - 1e-6
    assert plan['VEA'] == pytest.approx(10, abs=1e-6) and plan['BTC-USD'] == pytest.approx(14.80, abs=1e-6)
    assert f"{'IBKR recurring lines total':<40} {170.20:>9.2f} USD" in printed
    assert f"{'Manual crypto buy':<40} {14.80:>9.2f} USD" in printed
    assert "BELOW USD" not in printed


def test_each_line_of_the_two_tables_names_its_asset_its_weight_and_its_channel(script):
    result, printed = run(script)
    weights_table = printed.split("FINAL SUPER-PORTFOLIO WEIGHTS")[1].split("At a limit")[0]
    plan_table = printed.split("MONTHLY INVESTMENT PLAN (USD)")[1]
    rows = [line.split()[0] for line in weights_table.splitlines() if line.split() and line.split()[0] in TICKERS]
    assert rows == TICKERS
    for ticker in TICKERS:
        weight, kind = result['weights'][ticker], TYPES[ticker]
        assert f"{ticker:<10} {kind:<15} {weight:>10.2%}      ${100000 * weight:,.0f}" in weights_table
        channel = "manual (outside IBKR)" if ticker == 'BTC-USD' else "IBKR recurring"
        assert f"{ticker:<10} {kind:<15} {weight:>10.2%}      {185 * weight:>9.2f}      {channel}" in plan_table
    assert "SPYM       Core Stock          45.70%      $45,705" in weights_table
    assert "BTC-USD    Crypto               8.00%          14.80      manual (outside IBKR)" in plan_table


# ------------------------------------------------------------------ the charts

@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_the_two_charts_show_the_paths_and_the_yearly_rates(script):
    result, _ = run(script, n_sims=150, show=True)
    paths_chart, rates_chart = [plt.figure(number) for number in plt.get_fignums()]

    lines = paths_chart.axes[0].get_lines()
    paths = [line for line in lines if line.get_label() != 'Mean Path']
    mean_path = [line for line in lines if line.get_label() == 'Mean Path']
    assert len(paths) == 150 and len(mean_path) == 1  # every path is drawn when there are fewer than 200
    values = np.array([line.get_ydata() for line in paths])
    assert values.shape == (150, 1261) and (values[:, 0] == 100000).all()
    assert mean_path[0].get_ydata() == pytest.approx(values.mean(axis=0))
    rates = (values[:, -1] / 100000) ** (1 / 5) - 1
    assert rates.mean() == pytest.approx(result['simulated']['mean_cagr'])
    assert paths_chart.axes[0].get_title() == 'Monte Carlo: 5-Year Outlook (Super-Portfolio)'

    axis = rates_chart.axes[0]
    bars = axis.patches
    assert len(bars) == 70 and sum(bar.get_height() for bar in bars) == pytest.approx(1)  # shares of the paths
    assert bars[0].get_x() == pytest.approx(rates.min()) and bars[-1].get_x() + bars[-1].get_width() == pytest.approx(rates.max())
    marks = {line.get_label(): line.get_xdata()[0] for line in axis.get_lines()}
    simulated = result['simulated']
    assert marks == pytest.approx({
        f"Mean Return: {simulated['mean_cagr']:.1%}": simulated['mean_cagr'],
        f"95% Lower Limit: {simulated['ci_lower_ret']:.1%}": simulated['ci_lower_ret'],
        f"95% Upper Limit: {simulated['ci_upper_ret']:.1%}": simulated['ci_upper_ret'],
    })
    assert axis.get_xlabel() == 'Annual Return (CAGR)' and axis.get_ylabel() == 'Probability'


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_with_more_than_200_paths_only_200_are_drawn(script):
    # A run that opens its charts leaves them open, so they can be looked at here. (Without a
    # screen matplotlib warns that it cannot show them on a Mac and says nothing on Linux.)
    run(script, n_sims=260, show=True)
    lines = plt.figure(plt.get_fignums()[0]).axes[0].get_lines()
    assert len([line for line in lines if line.get_label() != 'Mean Path']) == 200


def test_charts_go_to_the_folder_named_and_nowhere_else(script, tmp_path):
    code, _ = run_main(script, "--sims", "150", "--charts", str(tmp_path / "charts" / "run"))
    assert code == 0
    for name in ("spaghetti.png", "distribution.png"):
        picture = (tmp_path / "charts" / "run" / name).read_bytes()
        assert picture[:8] == b"\x89PNG\r\n\x1a\n" and len(picture) > 10_000
    assert not (tmp_path / "final_spaghetti.png").exists()
    assert plt.get_fignums() == []  # saved charts are closed, not left open


def test_charts_can_be_saved_over_those_of_an_earlier_run(script, tmp_path):
    for _ in range(2):
        code, _ = run_main(script, "--sims", "150", "--charts", str(tmp_path / "charts"))
        assert code == 0
    assert sorted(p.name for p in (tmp_path / "charts").iterdir()) == ["distribution.png", "spaghetti.png"]


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a folder the user cannot write to")
def test_a_folder_that_cannot_be_written_is_found_out_before_anything_is_downloaded(script, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: asked.append(1) or made_up_download())
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        code, printed = run_main(script, "--sims", "150", "--charts", str(locked))
    finally:
        locked.chmod(0o755)
    assert code == 1 and "ERROR: the folder for the charts cannot be written to" in printed
    assert asked == [] and "Downloading" not in printed


def test_a_folder_that_cannot_be_made_is_found_out_before_anything_is_downloaded(script, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(script.yf, "download", lambda *a, **k: asked.append(1) or made_up_download())
    (tmp_path / "a_file").write_text("not a folder")
    code, printed = run_main(script, "--sims", "150", "--charts", str(tmp_path / "a_file" / "charts"))
    assert code == 1 and "ERROR: the folder for the charts cannot be made" in printed
    assert asked == [] and "Downloading" not in printed


def test_no_plots_means_no_files(script, tmp_path):
    code, printed = run_main(script, "--sims", "150", "--no-plots")
    assert code == 0 and "MONTHLY INVESTMENT PLAN" in printed
    assert list(tmp_path.iterdir()) == [] and plt.get_fignums() == []


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_a_plain_run_still_saves_the_path_chart_where_it_was_started(script, tmp_path):
    code, _ = run_main(script, "--sims", "150")
    assert code == 0
    assert [p.name for p in tmp_path.iterdir()] == ["final_spaghetti.png"]
    assert len(plt.get_fignums()) == 2


# ----------------------------------------------------------------- the options

@pytest.mark.parametrize("download, code", [(made_up_download, 0), (lambda: made_up_download(empty=['QQQ']), 1)])
def test_run_as_a_program_the_script_ends_with_the_exit_code_of_the_run(monkeypatch, tmp_path, download, code):
    """The last line of the file: 0 after a plan, 1 after an error, for whoever calls it from a shell script."""
    import yfinance
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: download())
    monkeypatch.setattr(sys, "argv", ["latest_code.py", "--sims", "150", "--no-plots"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as ended:
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(SCRIPTS / "latest_code.py"), run_name="__main__")
    assert ended.value.code == code


def test_the_options_reach_the_run(script, monkeypatch):
    seen = {}
    monkeypatch.setattr(script, "run_final_super_sim", lambda **settings: seen.update(settings))
    assert script.main(["--sims", "1234", "--seed", "9", "--no-plots"]) == 0
    assert seen == {'n_sims': 1234, 'seed': 9, 'show': False, 'charts_dir': None}
    seen.clear()
    assert script.main(["--charts", "somewhere", "--seed", "0"]) == 0
    assert seen == {'n_sims': None, 'seed': 0, 'show': True, 'charts_dir': "somewhere"}
    seen.clear()
    assert script.main([]) == 0
    assert seen == {'n_sims': None, 'seed': None, 'show': True, 'charts_dir': None}


@pytest.mark.parametrize("arguments", [
    ["--sims", "0"], ["--sims", "-3"], ["--seed", "-1"], ["--charts", ""], ["--charts", "  "],
    ["--charts", "somewhere", "--no-plots"],
])
def test_options_that_make_no_sense_are_refused_before_anything_runs(script, monkeypatch, arguments):
    ran = []
    monkeypatch.setattr(script, "run_final_super_sim", lambda **settings: ran.append(settings))
    with pytest.raises(SystemExit) as refused:
        with contextlib.redirect_stderr(io.StringIO()):
            script.main(arguments)
    assert refused.value.code == 2 and ran == []


def test_the_defaults_are_the_settings_at_the_top(script, monkeypatch):
    """Leaving the options out must mean N_SIMS paths and SEED, read when the run starts."""
    seeds = []
    real = np.random.default_rng

    def recording_rng(seed=None):
        seeds.append(seed)
        return real(seed)

    monkeypatch.setattr(script, "N_SIMS", 400)
    monkeypatch.setattr(script, "SEED", 5)
    monkeypatch.setattr(np.random, "default_rng", recording_rng)
    _, printed = run(script, n_sims=None)
    assert "Running 400 Simulations..." in printed
    assert seeds == [7, 1007, 5]  # the made-up market draws with 7 and 1007 first; the script's own draw uses SEED


def test_the_download_is_asked_for_the_window_at_the_top(script, monkeypatch):
    asked = {}

    def download(tickers, **options):
        asked.update(options, tickers=list(tickers))
        return made_up_download()

    monkeypatch.setattr(script, "START", '2019-05-01')
    monkeypatch.setattr(script, "END", '2024-02-03')
    monkeypatch.setattr(script.yf, "download", download)
    run(script)
    assert asked['tickers'] == TICKERS
    assert (asked['start'], asked['end'], asked['auto_adjust']) == ('2019-05-01', '2024-02-03', True)
