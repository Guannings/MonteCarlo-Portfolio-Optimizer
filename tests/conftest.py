"""
What the tests share: a made-up market and a way to load the two scripts.

Nothing here touches the network. The made-up market has the shape of what
yfinance hands back for the six tickers: one row per calendar day, a ('Close',
ticker) column per ticker in ALPHABETICAL order next to the other price fields,
and no price for the five funds on Saturdays and Sundays (Bitcoin trades every
day).
"""
import importlib.util
import pathlib

import matplotlib

matplotlib.use("Agg")  # no windows; must come before pyplot is imported anywhere

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "Gemini_generated _codes" / "Monte-Carlo Sim"

TICKERS = ['SPYM', 'QQQ', 'VEA', 'AGG', 'GLDM', 'BTC-USD']  # the order latest_code.py uses

# per day: average return, own volatility, and how strongly each follows the shared market factor
MARKET = {
    'SPYM': (0.00040, 0.0060, 0.0090),
    'QQQ': (0.00055, 0.0080, 0.0150),
    'VEA': (0.00025, 0.0070, 0.0070),
    'AGG': (0.00008, 0.0035, 0.0005),
    'GLDM': (0.00030, 0.0085, 0.0010),
    'BTC-USD': (0.00120, 0.0330, 0.0120),
    'TLT': (0.00005, 0.0080, -0.0010),  # only portfolio_optimizer.py asks for this one
}


def load(name):
    """Import one of the scripts from its folder (the folder names have spaces in them)."""
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), SCRIPTS / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_download(tickers=TICKERS, days=900, seed=7, order=None, empty=(), drop=(), means=None,
                     holes=(), bad_price=None):
    """A frame like yfinance's answer for `tickers`.

    order: the column order (alphabetical when left out, as yfinance gives it)
    empty: tickers whose column is there but holds no price (a failed download)
    drop:  tickers whose column is missing altogether
    means: average daily moves to use for some tickers in place of the ones in MARKET
    holes: (ticker, first row, last row) for each stretch of rows on which a ticker has no price
    bad_price: (ticker, row, value): that ticker's price on that row is replaced by the value
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2021-01-01", periods=days, freq="D")
    weekend = index.day_of_week >= 5

    def noise():
        # centred, so each ticker's average daily move is the one written in MARKET, not that plus a draw
        draw = rng.standard_normal(days)
        return draw - draw.mean()

    market = noise()
    closes = {}
    for ticker in MARKET:  # always drawn for every ticker, in this order, so one ticker's prices never depend on which others were asked for
        mean, own, shared = MARKET[ticker]
        mean = (means or {}).get(ticker, mean)
        daily = mean + own * noise() + shared * market
        price = 100 * np.cumprod(1 + daily)
        if ticker != 'BTC-USD':
            price = np.where(weekend, np.nan, price)
        closes[ticker] = price
    for ticker, first, last in holes:
        closes[ticker][first:last + 1] = np.nan
    if bad_price:
        closes[bad_price[0]][bad_price[1]] = bad_price[2]

    # The other price fields wobble around the close by up to a few percent, each in its own way, so
    # that a script reading the wrong field gets different returns. They come from a generator of
    # their own: the closes above do not depend on them.
    other = np.random.default_rng(seed + 1000)
    columns = [t for t in (order or sorted(tickers)) if t not in drop]
    frame = {}
    for field in ("Close", "High", "Low", "Open", "Volume"):
        for ticker in columns:
            close = closes.get(ticker, np.full(days, np.nan))
            if ticker in empty:
                values = np.full(days, np.nan)
            elif field == "Close":
                values = close
            elif field == "Volume":
                values = np.where(np.isnan(close), np.nan, other.integers(1_000_000, 9_000_000, days))
            else:
                values = close * (1 + 0.02 * other.standard_normal(days))
            frame[(field, ticker)] = values
    return pd.DataFrame(frame, index=index)


@pytest.fixture(autouse=True)
def close_the_charts():
    yield
    plt.close("all")
