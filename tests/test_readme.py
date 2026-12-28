"""
The README against the code and against the saved run.

What is kept from drifting apart:
  - every "Formula N" heading links to lines of latest_code.py, and the code shown
    under it has to be what stands on those lines;
  - the sentences and table rows listed in sentences() are rebuilt here from
    results/ and from the two scripts, and each has to be on the page word for word;
  - the block of output shown is the saved output;
  - the settings the page describes are the ones in the script.

Not everything on the page is covered: the explanations and worked examples are
prose, and nobody but a reader can check those.
"""
import datetime
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
FOLDER = ROOT / "Gemini_generated _codes" / "Monte-Carlo Sim"
SCRIPT = FOLDER / "latest_code.py"
CODE = SCRIPT.read_text(encoding="utf-8").splitlines()
SECOND = (FOLDER / "portfolio_optimizer.py").read_text(encoding="utf-8")
RESULTS = ROOT / "results"
RUN = json.loads((RESULTS / "run.json").read_text())
FILE_URL = ("https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/"
            "Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py")
TICKERS = ['SPYM', 'QQQ', 'VEA', 'AGG', 'GLDM', 'BTC-USD']
IN_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}


def setting(name, text="\n".join(CODE)):
    """The value a setting has in a script, as it is typed there."""
    return re.search(rf"^{name} = ([^#\n]+?)\s*(#.*)?$", text, re.M).group(1).strip("'\" ")


def figures(name):
    """The numbers in one saved output file, as the strings the script printed."""
    text = (RESULTS / name).read_text(encoding="utf-8")

    def one(pattern, which=0):
        found = re.findall(pattern, text, re.M)
        assert len(found) > which, pattern
        return found[which]

    table = text.split("FINAL SUPER-PORTFOLIO WEIGHTS")[1].split("At a limit")[0]
    weights = {t: re.search(rf"^{re.escape(t)}\s.*?(\d+\.\d\d)%", table, re.M).group(1) for t in TICKERS}
    return {
        'text': text,
        'weights': weights,
        'days': one(r"Data Ready: ([\d,]+) daily returns"),
        'first_day': one(r"daily returns, (\d{4}-\d\d-\d\d) to"),
        'last_day': one(r"daily returns, \d{4}-\d\d-\d\d to (\d{4}-\d\d-\d\d)\."),
        'at_limit': one(r"^At a limit: (.*)\.$"),
        'volatility_line': one(r"^(Volatility: .*)$"),
        'lowest_volatility': one(r"Lowest these limits allow: (\d+\.\d\d)%"),
        'paths': one(r"Running ([\d,]+) Simulations"),
        'mean': one(r"Mean Annual Return:\s+(-?\d+\.\d\d)%", 0),
        'lower': one(r"95% CI Lower \(2\.5th percentile\):\s+\$([\d,]+)"),
        'upper': one(r"95% CI Upper \(97\.5th percentile\):\s+\$([\d,]+)"),
        'below': one(r"Paths ending below \$100,000:\s+(\d+\.\d\d)%"),
        'formula_mean': one(r"Mean Annual Return:\s+(-?\d+\.\d\d)%", 1),
        'formula_lower': one(r"95% CI Lower:\s+\$([\d,]+)"),
        'formula_upper': one(r"95% CI Upper:\s+\$([\d,]+)"),
        'formula_below': one(r"Ending below \$100,000: (\d+\.\d\d)%"),
        'worst_fall': one(r"Worst day of this mix in that history: -(\d+\.\d\d)% on"),
        'worst_date': one(r"Worst day of this mix in that history: -\d+\.\d\d% on (\d{4}-\d\d-\d\d) \("),
        'worst_times': one(r"\((\d+\.\d) times its daily volatility\)\.$"),
        'simulated_days': one(r"^Worst of the ([\d,]+) simulated days: -\d+\.\d\d%\.$"),
        'worst_simulated': one(r"^Worst of the [\d,]+ simulated days: -(\d+\.\d\d)%\.$"),
    }


FULL = figures("output.txt")
QUICK = figures("output_10000_paths.txt")


def dollars(text):
    return int(text.replace(",", ""))


def sentences():
    """The sentences and table rows of the README that are rebuilt from results/ and from the scripts."""
    runs = RUN['runs']
    default, quick, charts, second = (runs['latest_code_default'], runs['latest_code_quick'],
                                      runs['latest_code_quick_with_charts'], runs['portfolio_optimizer_default'])
    w = FULL['weights']
    in_stocks = float(w['SPYM']) + float(w['QQQ']) + float(w['VEA'])
    on_a_limit = len(FULL['at_limit'].split(", "))
    day = datetime.date.fromisoformat(RUN['date'])
    line_minimum, monthly = setting("MIN_LINE_USD"), setting("MONTHLY_CONTRIBUTION")
    second_tickers = ", ".join(re.findall("'([A-Z]+)'", setting("TICKERS", SECOND)))
    return {
        'memory': f"Measured on {RUN['machine']}, it peaked at {default['peak_memory_gb']:.1f} GB and took "
                  f"{default['seconds']:.0f} seconds",
        'quick': f"10,000 paths took under two seconds and {quick['peak_memory_gb']:.1f} GB with `--no-plots` "
                 f"({charts['peak_memory_gb']:.1f} GB with the charts)",
        'seed': f"The default seed is {setting('SEED')}, so two runs on the same downloaded prices print the same figures",
        'below_start': f"In the saved run, {FULL['below']}% of the simulated paths end the five years below "
                       "where they started",
        'days': f"with {FULL['days']} days the two differ by one part in {FULL['days']}",
        'window': f"over the price history used ({FULL['first_day']} to {FULL['last_day']})",
        'worst_day': f"The worst day of this mix in the price history was a fall of {FULL['worst_fall']}% on "
                     f"{FULL['worst_date']}, about {float(FULL['worst_times']):.0f} times its daily volatility. The "
                     f"worst of the {int(FULL['simulated_days'].replace(',', '')) / 1e9:.2f} billion simulated days "
                     f"was a fall of {FULL['worst_simulated']}%",
        'gap': f"At a million paths they differ by "
               f"{abs(float(FULL['mean']) - float(FULL['formula_mean'])):.2f} percentage points on the mean "
               "annual return and by about a tenth of a percent on the two dollar figures",
        'row_mean': f"| Mean annual return | {FULL['mean']}% | {QUICK['mean']}% | {FULL['formula_mean']}% |",
        'row_lower': f"| 95% range, lower end (2.5th percentile) | \\${FULL['lower']} | \\${QUICK['lower']} | "
                     f"\\${FULL['formula_lower']} |",
        'row_upper': f"| 95% range, upper end (97.5th percentile) | \\${FULL['upper']} | \\${QUICK['upper']} | "
                     f"\\${FULL['formula_upper']} |",
        'row_below': f"| Paths ending below the starting \\$100,000 | {FULL['below']}% | {QUICK['below']}% | "
                     f"{FULL['formula_below']}% |",
        'ten_thousand': f"10,000 paths give a mean of {QUICK['mean']}% where a million give {FULL['mean']}%",
        'date': f"on prices downloaded on {day.day} {day:%B %Y}",
        'weight_spym': f"| SPYM | {w['SPYM']}% | the {setting('TARGET_VOL').removeprefix('0.')}% volatility ceiling |",
        'weight_qqq': f"| QQQ | {w['QQQ']}% | the {setting('TARGET_VOL').removeprefix('0.')}% volatility ceiling |",
        'weight_vea': f"| VEA | {w['VEA']}% | its minimum ({line_minimum} USD a month) |",
        'weight_agg': f"| AGG | {w['AGG']}% | fixed at the minimum ({line_minimum} USD a month) |",
        'weight_gldm': f"| GLDM | {w['GLDM']}% | fixed at the minimum ({line_minimum} USD a month) |",
        'weight_btc': f"| BTC-USD | {w['BTC-USD']}% | its maximum |",
        'on_a_limit': f"{IN_WORDS[on_a_limit]} of the six weights sit on a limit",
        'split': f"which fixes how the remaining {float(w['SPYM']) + float(w['QQQ']):.1f}% is split between SPYM and QQQ",
        'in_stocks': f"so {in_stocks:.1f}% of the portfolio goes to the three stock funds",
        'outcome': f"starting from \\$100,000, the simulation's average annual return is {FULL['mean']}%, and 95% "
                   f"of its paths end between \\${FULL['lower']} and \\${FULL['upper']}; {FULL['below']}% end "
                   "below \\$100,000",
        'floor': f"it drops to roughly {float(FULL['lowest_volatility']):.1f}%",
        'measured_now': f"Measured now: {default['peak_memory_gb']:.1f} GB.",
        'seconds': f"the run takes {default['seconds']:.0f} seconds on a laptop",
        'second_script': f"the default 1,000,000 paths peaked at {second['peak_memory_gb']:.1f} GB",
        'second_settings': f"It uses five assets ({second_tickers}), "
                           f"each between 2% and 70% of the portfolio, with a "
                           f"{setting('TARGET_VOLATILITY', SECOND).removeprefix('0.')}% volatility target",
        'second_deposits': f"every {setting('CONTRIBUTION_EVERY_N_DAYS', SECOND)} trading days",
        'history_needed': f"when the assets share fewer than {setting('MIN_RETURN_DAYS')} daily returns",
        'too_small': f"which happens below {5 * int(line_minimum) / 0.97:.2f} USD a month",
        'budget': f"If your monthly budget is {monthly} USD",
    }


@pytest.mark.parametrize("name", sorted(sentences()))
def test_each_listed_sentence_is_on_the_page_as_rebuilt_from_the_saved_run(name):
    assert sentences()[name] in README, sentences()[name]


def test_what_the_sentences_take_for_granted():
    """The words around the figures say things too; these are the facts behind them."""
    runs = RUN['runs']
    default, quick = runs['latest_code_default'], runs['latest_code_quick']
    assert default['paths'] == 1_000_000 and FULL['paths'] == "1,000,000"
    assert quick['paths'] == 10_000 and QUICK['paths'] == "10,000" and quick['seconds'] < 2
    assert "--no-plots" in quick['command'] and "--charts" in runs['latest_code_quick_with_charts']['command']
    assert runs['latest_code_quick_with_charts']['seconds'] < 2
    assert 9.5 < default['peak_memory_gb'] < 10.5  # "about 10 GB of free memory"
    assert 9.5 < runs['portfolio_optimizer_default']['peak_memory_gb'] < 10.5
    assert "bounds = tuple((0.02, 0.70) for _ in range(num_assets))" in SECOND  # "between 2% and 70%"
    # the two runs are the same but for the number of paths: same prices, same weights, same formula figures
    for key in ('weights', 'days', 'first_day', 'last_day', 'at_limit', 'volatility_line', 'worst_fall',
                'worst_date', 'worst_times', 'formula_mean', 'formula_lower', 'formula_upper', 'formula_below'):
        assert FULL[key] == QUICK[key], key
    # "(VEA at its minimum, bonds and gold fixed, Bitcoin at its maximum), and the volatility ceiling is reached"
    assert FULL['at_limit'] == "VEA (minimum), AGG (pinned), GLDM (pinned), BTC-USD (maximum)"
    assert "ceiling 20% (reached)" in FULL['volatility_line']
    assert FULL['weights']['VEA'] == FULL['weights']['AGG'] == FULL['weights']['GLDM'] == "5.41"  # 10 / 185
    assert FULL['weights']['BTC-USD'] == "8.00"
    assert sum(float(x) for x in FULL['weights'].values()) == pytest.approx(100, abs=0.03)
    # "by about a tenth of a percent on the two dollar figures"
    for simulated, formula in ((FULL['lower'], FULL['formula_lower']), (FULL['upper'], FULL['formula_upper'])):
        assert 0.0005 < abs(dollars(simulated) / dollars(formula) - 1) < 0.0015
    # "the 1.26 billion simulated days": 1,260 days on each of a million paths, and 100 times fewer in the quick run
    assert FULL['simulated_days'] == "1,260,000,000" and QUICK['simulated_days'] == "12,600,000"
    assert float(FULL['worst_simulated']) < float(FULL['worst_fall'])  # what the two sentences are there to show
    # the window named on the page is the one in the script, and the run used all of it
    assert (setting("START"), setting("END")) == ("2020-01-01", "2026-01-01")
    assert "2020-01-01 to 2025-12-31" in README
    assert (FULL['first_day'], FULL['last_day']) == ("2020-01-03", "2025-12-31")
    assert "Yahoo's adjusted prices can differ in the seventh digit" in README  # measured by hand; not in results/


def test_the_page_describes_the_settings_the_script_has():
    """If this fails after a setting was changed on purpose: rerun the script, save its output in results/
    and bring the page up to date. The other tests do not depend on these settings."""
    described = {"TARGET_VOL": "0.20", "MONTHLY_CONTRIBUTION": "185", "MIN_LINE_USD": "10", "N_SIMS": "1000000",
                 "SEED": "42", "START": "2020-01-01", "END": "2026-01-01",
                 "MAX_GAP_DAYS": "7"}  # "a warning when those dates have a hole of more than a week"
    assert "a warning when those dates have a hole of more than a week" in README
    for name, value in described.items():
        assert setting(name) == value, f"the page was written for {name} = {value}"
    assert "(Based on a total of 185.00 USD per month)" in FULL['text']
    assert "ceiling 20%" in FULL['text']
    # the second script: "the default 1,000,000 paths", measured at that number
    assert setting("NUM_SIMULATIONS", SECOND) == "1000000", "the page was written for NUM_SIMULATIONS = 1000000"
    assert RUN['runs']['portfolio_optimizer_default']['paths'] == 1_000_000


def test_the_output_shown_is_the_saved_output():
    shown = README.split("The full output of that run:\n\n```text\n")[1].split("```")[0]
    # compared line by line without the spaces at the ends of lines, which editors tend to strip
    assert [line.rstrip() for line in shown.splitlines()] == [line.rstrip() for line in FULL['text'].splitlines()]


def test_the_charts_shown_are_the_saved_ones_in_their_places():
    pictures = re.findall(r"!\[([^\]]*)\]\((results/[^)]+)\)", README)
    assert pictures == [("200 of the simulated five-year paths", "results/spaghetti.png"),
                        ("Distribution of the simulated annual returns", "results/distribution.png")]
    for _, name in pictures:
        assert (ROOT / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
    assert RUN['runs']['latest_code_default']['charts'] == ["spaghetti.png", "distribution.png"]
    assert README.index("results/spaghetti.png") < README.index("# ⚠️ HARDWARE WARNING") < README.index("results/distribution.png")


def formula_sections():
    """(number, first line, last line, the code shown) for each "Formula N" heading."""
    heading = re.compile(r"^\*\*Formula (\d+): [^*]+\*\* \(\[lines? [\d–]+\]\((\S+?)#L(\d+)(?:-L(\d+))?\)\)$", re.M)
    found = list(heading.finditer(README))
    for match, following in zip(found, found[1:] + [None]):
        body = README[match.end():following.start() if following else len(README)]
        shown = re.search(r"```python\n(.*?)```", body, re.S).group(1)
        first = int(match.group(3))
        yield int(match.group(1)), match.group(2), first, int(match.group(4) or first), shown


def test_there_are_nineteen_formulas_and_each_links_to_the_current_file():
    sections = list(formula_sections())
    assert [number for number, *_ in sections] == list(range(1, 20))
    assert all(url == FILE_URL for _, url, *_ in sections)
    assert len(re.findall(r"\*\*Formula \d+:", README)) == 19  # none slipped past the pattern above
    assert not re.search(r"blob/[0-9a-f]{7,40}/", README)  # no link frozen on an old version of the file


@pytest.mark.parametrize("number, url, first, last, shown", list(formula_sections()),
                         ids=lambda value: str(value) if isinstance(value, int) else "")
def test_the_code_shown_under_a_formula_stands_on_the_lines_it_links_to(number, url, first, last, shown):
    linked = [line.strip() for line in CODE[first - 1:last]]
    excerpt = [line.strip() for line in shown.splitlines() if line.strip()]
    assert excerpt, number
    # every line shown is on the linked lines (some excerpts are the working part of a longer line) ...
    for line in excerpt:
        assert any(line in code_line for code_line in linked), (number, line, linked)
    # ... and every linked line has something of it shown, so the link does not cover more than the excerpt
    for code_line in linked:
        assert any(line in code_line for line in excerpt), (number, code_line)


def test_the_label_in_a_link_matches_its_line_numbers():
    labelled = re.findall(r"\[(lines? [\d–]+)\]\(\S+?#L(\d+)(?:-L(\d+))?\)", README)
    assert len(labelled) == 19
    for label, first, last in labelled:
        assert label == (f"lines {first}–{last}" if last else f"line {first}")


def test_the_links_inside_the_page_lead_somewhere():
    headings = {re.sub(r"[^a-z0-9 -]", "", title.lower()).strip().replace(" ", "-")
                for title in re.findall(r"^#{1,6} (.+)$", README, re.M)}
    targets = set(re.findall(r"\]\(#([^)]+)\)", README))
    assert targets == {"corrections-december-2026", "what-the-simulation-adds"}
    assert targets <= headings
    for path in set(re.findall(r"\]\(((?:results|Gemini_generated)[^)#]*)\)", README)):
        assert (ROOT / path.replace("%20", " ")).exists(), path


def test_the_options_named_on_the_page_exist():
    code = "\n".join(CODE)
    for option in ("--sims", "--seed", "--no-plots", "--charts"):
        assert f"`{option}" in README and f"'{option}'" in code
    for option in ("--sims", "--no-plots"):  # "It takes `--sims` and `--no-plots`", of the second script
        assert f"'{option}'" in SECOND
    assert "'--seed'" not in SECOND and "'--charts'" not in SECOND
    assert "It takes `--sims` and `--no-plots`" in README
    assert "pip install -r requirements.txt" in README
    wanted = (ROOT / "requirements.txt").read_text().split()
    locked = {line.split("==")[0] for line in (ROOT / "requirements-lock.txt").read_text().splitlines()
              if line and not line.startswith("#")}
    assert sorted(wanted) == ['matplotlib', 'numpy', 'pandas', 'scipy', 'yfinance'] and set(wanted) < locked
    for package, version in RUN['packages'].items():
        assert f"{package}=={version}" in (ROOT / "requirements-lock.txt").read_text()


def test_the_tests_are_said_to_be_run_from_the_right_folder():
    """Step 4 leaves the reader in the script's folder; from there pytest finds nothing."""
    step = README.split("**5. Run the Tests (Optional)**")[1].split("====")[0]
    assert step.index("cd ../..") < step.index("python -m pytest")
    assert (FOLDER / ".." / ".." / "tests" / "conftest.py").resolve().exists()


def test_the_legacy_folder_holds_what_the_page_says():
    legacy = FOLDER / "legacy"
    scripts = sorted(p.name for p in legacy.glob("*.py"))
    assert len(scripts) == 27 and (legacy / "project-case-study").exists()
    assert "27 earlier scripts and an earlier case study" in README
    for renamed in ("dca_10_year_projection.py", "defensive_replica.py", "separate_charts.py"):
        assert renamed in scripts
    current = sorted(p.name for p in FOLDER.glob("*.py"))
    assert current == ["latest_code.py", "portfolio_optimizer.py"]
    for path in FOLDER.rglob("*"):
        assert "?" not in path.name, path  # a character Windows does not allow in a file name
