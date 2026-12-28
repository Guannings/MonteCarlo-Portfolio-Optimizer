# MonteCarlo-Portfolio-Optimizer

A Python script that turns six assets (five ETFs and Bitcoin) into a monthly buy list. It looks for the mix with the highest average historical return among those that keep a set of hand-set limits and a 20% ceiling on volatility (how much the portfolio's value swings in a year), projects that mix five years ahead with a Monte Carlo simulation, and prints how to split a monthly contribution.

![200 of the simulated five-year paths](results/spaghetti.png)

The script was checked and corrected in December 2026; the changes are listed under [Corrections, December 2026](#corrections-december-2026). The results shown on this page are those of the run saved in [`results/`](results/).

====================================================================================

# ⚠️ HARDWARE WARNING:
  **HIGH COMPUTATIONAL LOAD**

**PLEASE READ BEFORE RUNNING:**

This script is currently configured to run **1,000,000 (1 Million)** Monte Carlo simulations.

* **System Requirements:** About **10 GB of free memory**. The run holds one array of 1,261 × 1,000,000 numbers. Measured on a laptop with 24 GB of memory, it peaked at 10.2 GB and took 20 seconds.
* **Risk:** On a machine without that much free memory, the system may slow the run down or stop it.

**Recommendation for Standard Users:**

If you were to run the script after carefully reading and agreed with the "⚠️ Disclaimer and Terms of Use" below, run it with fewer paths:

```bash
python latest_code.py --sims 10000
```

The weights and the monthly plan do not depend on the number of paths. On the same machine, 10,000 paths took under two seconds and 0.3 GB with `--no-plots` (0.4 GB with the charts). The projected figures of both runs are in the table under [What the simulation adds](#what-the-simulation-adds). To change the default for good, set `N_SIMS` at the top of `latest_code.py`.

====================================================================================

# ⚠️ Disclaimer and Terms of Use
**1. Educational Purpose Only**

This software is for educational and research purposes only. It is not intended to be a source of financial advice, and the authors are not registered financial advisors. The algorithms, simulations, and optimization techniques implemented herein are demonstrations of theoretical concepts (Modern Portfolio Theory, Geometric Brownian Motion) and should not be construed as a recommendation to buy, sell, or hold any specific security or asset class.

**2. No Financial Advice**

Nothing in this repository constitutes professional financial, legal, or tax advice. Investment decisions should be made based on your own research and consultation with a qualified financial professional. The strategies modeled in this software may not be suitable for your specific financial situation, risk tolerance, or investment goals.

**3. Risk of Loss**

All investments involve risk, including the possible loss of principal.

Past Performance: Historical returns and volatility data used in these simulations are not indicative of future results.

Simulation Limitations: Monte Carlo simulations are probabilistic models based on assumptions that may not reflect real-world market conditions, black swan events, or liquidity crises.

Market Data: Data fetched from third-party APIs (e.g., Yahoo Finance) may be delayed, inaccurate, or incomplete.

**4. "AS-IS" SOFTWARE WARRANTY**

**THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.**

**BY USING THIS SOFTWARE, YOU AGREE TO ASSUME ALL RISKS ASSOCIATED WITH YOUR INVESTMENT DECISIONS AND RELEASE THE AUTHOR FROM ANY LIABILITY REGARDING YOUR FINANCIAL OUTCOMES.**

====================================================================================

# Getting Started

**1. Clone the Repository**

```bash
git clone https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer.git
cd MonteCarlo-Portfolio-Optimizer
```

**2. Create a Virtual Environment (Recommended)**

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

**3. Install Dependencies**

```bash
pip install -r requirements.txt
```

`requirements-lock.txt` lists the versions of these packages that the saved results were produced with.

**4. Run the Simulation**

```bash
cd "Gemini_generated _codes/Monte-Carlo Sim"
python latest_code.py
```

> **Reminder:** The script defaults to **1,000,000** simulations, which need about 10 GB of free memory. For a quick run use `python latest_code.py --sims 10000`.

Other options: `--no-plots` skips the two charts, `--charts FOLDER` saves them in a folder instead of opening them, and `--seed N` starts the random-number generator from another number. The default seed is 42, so two runs on the same downloaded prices print the same figures. Yahoo's adjusted prices can differ in the seventh digit from one download to the next, so the last digit of a printed figure can change between downloads.

**5. Run the Tests (Optional)**

From the top folder of the repository, two levels above the script:

```bash
cd ../..
pip install pytest
python -m pytest
```

The tests use a made-up market, so they download nothing and take a few seconds.

====================================================================================

# Project Case Study: Quantitative Portfolio Optimization Engine
**1. Executive Summary**

This project is a quantitative analysis tool designed to construct a mathematically optimal investment portfolio. Unlike traditional "rule of thumb" investing (e.g., the 60/40 split), this model utilizes Modern Portfolio Theory (MPT) and Convex Optimization to solve for the highest possible return within a defined risk budget. "Optimal" here means optimal for the price history used and for the limits set in the script; it is not a forecast.

The system targets a specific volatility profile (20% annualized risk) and projects the result by simulating 1,000,000 potential market futures over a 5-year horizon using Geometric Brownian Motion (GBM), on the assumption that daily returns over those five years have the average and the volatility of the price history used.

**2. The Problem Statement**

The author wanted to apply dynamic, data-driven modeling to personal asset management to answer three key questions:

a. Efficiency: Can we mathematically beat the standard market index by optimizing asset weights?

b. Risk Management: What is the statistical probability of loss over a 5-year period?

c. Scenario Planning: How does a lump-sum growth strategy perform under a million different simulated market conditions?

What the script answers: (b) and (c), inside the model described in section 6. In the saved run, 2.30% of the simulated paths end the five years below where they started. It does not answer (a): nothing in it compares the portfolio with an index, and no prices are held back to test the weights on.

**3. Methodology & Asset Selection**

The model constructs a portfolio using six assets across four categories, each playing a specific role in the risk/reward ecosystem.

a. The Equity Growth Engine (Risk-On)

* SPYM (SPDR Portfolio S&P 500 ETF): Acts as the core anchor, providing broad exposure to the 500 largest US-listed companies.

* QQQ (Invesco QQQ Trust): Targets high-growth technology and innovation sectors to capture market-leading momentum.

* VEA (Vanguard FTSE Developed Markets ETF): Serves as a diversifier to mitigate single-country risk by providing exposure to established markets outside the US, such as Europe and Japan.

b. The Stability Layer (Risk-Off)

* AGG (iShares Core U.S. Aggregate Bond ETF): Provides a safety anchor and income through high-quality US investment-grade bonds, stabilizing the portfolio during equity volatility.

* GLDM (SPDR Gold MiniShares Trust): Functions as a classic inflation hedge and "store of value" during periods of currency devaluation or geopolitical uncertainty.

c. The Digital Frontier (High-Alpha Speculation)

* BTC-USD (Bitcoin): Introduced as a digital store of value and speculative growth asset.

Risk Guardrail: To maintain professional risk standards, this model implements a strict **8% maximum cap** on cryptocurrency allocation to prevent excessive exposure to digital asset volatility.

**4. The Optimization Engine (The "Brain")**

The core of the project is a Python-based optimization algorithm (`scipy.optimize.minimize` with the SLSQP method). Instead of guessing weights, the model solves a mathematical problem:

*"Find the exact combination of these 6 assets that maximizes return, subject to the constraint that total Portfolio Volatility cannot exceed 20%."*

The optimizer iterates through possible weight combinations and converges on the allocation that delivers the highest expected annual return while staying within the volatility ceiling. "Expected" here means the average over the price history used.

**4a. How SLSQP Works Under the Hood**

SLSQP stands for **Sequential Least Squares Quadratic Programming**. That name is a mouthful, so let's break down what it actually does in plain language, and then walk through every formula the code uses.

**The Big Idea (No Math Yet)**

Imagine you have 6 dials — one for each asset. Each dial controls what percentage of your money goes into that asset. Your goal: twist the dials until you get the highest possible return, BUT you are not allowed to twist them into a combination that makes the portfolio too risky (volatile). You also can't set any dial below its minimum or above its maximum, and all six dials must add up to exactly 100%.

You could try random combinations for hours, but SLSQP is the algorithm that does this systematically. It starts with an initial guess, evaluates how good that guess is, figures out which direction to nudge the dials, nudges them, checks again, and repeats — getting closer to the best answer each time. It stops when the improvement becomes negligibly small (less than `0.0000000001`, the tolerance set in the code).

**Every Math Formula in This Code, Explained From Scratch**

Below is every formula the code uses. The first 18 are listed in the order the script uses them; the 19th, added in December 2026, is a check on the simulation. No prior math knowledge is assumed. If you know what addition and multiplication are, you can follow this.

---

**Formula 1: Daily Return** ([line 134](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L134))

$$r_t = \frac{P_t - P_{t-1}}{P_{t-1}}$$

This measures how much an asset's price moved in one day, expressed as a fraction. If a stock was \$100 yesterday and \$102 today, the daily return is `(102 - 100) / 100 = 0.02`, which is 2%. If it dropped to \$97, the return is `(97 - 100) / 100 = -0.03`, or -3%.

The code computes this for every single day in the dataset, for all 6 assets at once. The result is a big table: each row is a date, each column is an asset, and every cell is that asset's return on that day.

```python
returns = prices.pct_change().dropna()
```

`pct_change()` is just a shortcut that does the subtraction and division for you. `.dropna()` removes the first row (which has no "yesterday" to compare to).

---

**Formula 2: Mean Daily Return** ([line 166](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L166))

$$\mu = \frac{1}{N}\sum_{i=1}^{N} r_i$$

This is just the ordinary average you learned in school. Add up all the daily returns for one asset, divide by how many days there are. It tells you: "On a typical day, this asset goes up (or down) by roughly this much."

For example, if SPYM had returns of +1%, -0.5%, +0.8% over 3 days, the mean daily return is `(1% + (-0.5%) + 0.8%) / 3 = 0.43%`.

The code does this for all 6 assets in one line:

```python
mean_returns = returns.mean().to_numpy()
```

`.to_numpy()` only turns the six averages into a plain list of numbers.

---

**Formula 3: Covariance Matrix** ([line 165](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L165))

$$\text{Cov}(A, B) = \frac{1}{N-1}\sum_{i=1}^{N}(r_i^A - \mu^A)(r_i^B - \mu^B)$$

This one needs a bit more explanation. **Covariance** measures whether two assets tend to move in the same direction or opposite directions.

- On a given day, if Asset A is *above* its average AND Asset B is also *above* its average, the product of those two deviations is *positive*.
- If Asset A is *above* average but Asset B is *below* average, the product is *negative*.
- Average all those products across every day in the dataset. If the result is positive, the two assets tend to move together. If negative, they tend to move in opposite directions. (The code divides by N − 1 rather than N, the usual adjustment when the averages come from the same data; with 1,507 days the two differ by one part in 1,507.)

The **covariance matrix** is a table that computes this for *every possible pair* of assets. With 6 assets, it's a 6×6 table. The diagonal cells (e.g., SPYM vs. SPYM) are just the **variance** — how much that asset swings on its own. The off-diagonal cells tell you how each pair interacts.

Why does this matter? Because if you combine two assets that move in opposite directions, their swings partially cancel out. This is the math behind the idea of diversification — and it's the reason the optimizer can find combinations that have *less* total risk than any single asset alone.

```python
cov_matrix = returns.cov()
```

---

**Formula 4: Expected Portfolio Return (Objective Function)** ([lines 170–171](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L170-L171))

$$R_p = \left(\sum_{i=1}^{6} w_i \cdot \mu_i\right) \times 252$$

What each symbol means:
- $w_1, w_2, \ldots, w_6$ = the weight (percentage) allocated to each of the 6 assets. For example, if SPYM gets 60% of your money, then $w_1 = 0.60$.
- $\mu_1, \mu_2, \ldots, \mu_6$ = the mean daily return of each asset (from Formula 2).
- $\times 252$ = there are roughly 252 trading days in a year. Multiplying by 252 scales the tiny daily number up to an annual return that is easier to understand.

This formula is really just a **weighted average**. If you put 60% into something that returns 12% a year and 40% into something that returns 5% a year, your blended return is `(0.60 × 12%) + (0.40 × 5%) = 9.2%`.

In the code:
```python
def get_return(weights):
    return -np.sum(mean_returns * weights) * 252
```

**Why the minus sign?** Because `scipy.optimize.minimize` can only *minimize* things. If we want to *maximize* return, we flip it: minimizing `-return` is the same as maximizing `return`. Think of it like this: minimizing your *losses* is the same as maximizing your *gains*.

---

**Formula 5: Portfolio Volatility (Risk Constraint)** ([lines 174–176](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L174-L176))

$$\sigma_p = \sqrt{\mathbf{w}^\top \Sigma \mathbf{w}}  \times \sqrt{252}$$

This looks scary, so let's break it down piece by piece:

- $\mathbf{w}$ = the list of 6 weights, written as a vertical column of numbers.
- $\mathbf{w}^\top$ = the same list, but flipped sideways into a horizontal row. (The $\top$ just means "transpose" — flip the column into a row.)
- $\Sigma$ (Sigma) = the covariance matrix from Formula 3.

**What the multiplication $\mathbf{w}^\top \Sigma \mathbf{w}$ actually does:** It takes every pair of assets, multiplies their covariance by both of their weights, and adds it all up. The result is a single number that captures the total risk of the *combined* portfolio — accounting for both how much each asset swings individually AND how much they cancel each other out (or reinforce each other).

**Concrete analogy:** Imagine you are mixing paints. Each paint (asset) has its own "intensity" (volatility). But when you mix them, the result is not just the average intensity — it depends on whether the colors *reinforce* each other (positive covariance, like mixing two reds → even redder) or *cancel* each other out (negative covariance, like mixing red + green → muted brown). The covariance matrix is the lookup table that tells you how every pair interacts.

- `√(...)` = square root. The multiplication above gives us **variance** (risk squared). Taking the square root converts it back to **standard deviation** — a percentage that makes intuitive sense.
- `× √252` = just like returns, we scale from daily to annual. But for volatility, the scaling factor is the **square root** of 252 (≈ 15.87), not 252 itself. Why? Because risk grows with the *square root* of time, not linearly. This is a fundamental property of random processes — if you flip a coin twice as many times, you don't get twice as much deviation from 50/50, you get about 1.41× as much (√2 ≈ 1.41).

In the code:
```python
def check_volatility(weights):
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
    return TARGET_VOL - port_vol
```

The constraint then checks: `20% - port_vol ≥ 0`. In plain English: "the portfolio's volatility must stay at or below 20%."

---

**Formula 6: Sum-to-One Constraint** ([line 179](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L179))

$$\sum_{i=1}^{6} w_i = 1$$

This one is simple: all your money must go somewhere. If you put 60% in stocks, 2% in bonds, 2% in gold, and 8% in crypto, the remaining 28% must also be allocated to other stocks. You can't invest 110% of your money, and you can't leave 10% under the mattress (in this model).

```python
{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
```

The `'eq'` means "equality constraint." The function `np.sum(x) - 1` must equal zero — i.e., the sum must be exactly 1.

---

**Formula 7: Portfolio Daily Return (for Monte Carlo)** ([line 310](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L310))

$$R_{p,\text{daily}} = \sum_{i=1}^{6} w_i \cdot \mu_i$$

This is the same weighted average as Formula 4, but **without** the `× 252`. Here we need the daily return as-is because the Monte Carlo simulation steps through the portfolio day by day. The code calls this `port_ret`.

```python
port_ret = np.dot(final_weights, mean_returns)
```

`np.dot` is just a compact way to multiply each weight by its corresponding return and add them all up.

---

**Formula 8: Portfolio Variance** ([line 311](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L311))

$$\sigma_p^2 = \mathbf{w}^\top \Sigma \mathbf{w}$$

This is the same matrix multiplication as inside Formula 5, but **without** the square root and **without** the `× √252`. It gives us the raw daily variance of the portfolio — a number we need as an ingredient for the next two formulas.

```python
port_cov = np.dot(final_weights.T, np.dot(cov_matrix, final_weights))
```

---

**Formula 9: Portfolio Standard Deviation** ([line 312](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L312))

$$\sigma_p = \sqrt{\sigma_p^2}$$

Square root of Formula 8. This is the daily standard deviation — how much the portfolio typically swings per day, measured in the same units as returns (a decimal fraction).

```python
port_std = np.sqrt(port_cov)
```

---

**Formula 10: GBM Drift** ([line 314](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L314))

$$\text{drift} = \mu_p - \tfrac{1}{2}\sigma_p^2$$

This is where the simulation's core math begins. **Geometric Brownian Motion (GBM)** is the standard mathematical model for how stock prices move. It assumes prices take a "random walk" that trends upward (or downward) over time.

The **drift** is the *average direction* the portfolio tends to move each day. But why subtract `0.5 × variance`? This is called the **Itô correction** (named after mathematician Kiyosi Itô), and it's the single most unintuitive part of the entire codebase. Here's the plain-English reason:

Imagine a stock that goes +10% one day and -10% the next day. You might think you're back to even, but you're not:
- Start with \$100. Go up 10% → \$110.
- Go down 10% → \$99. You **lost** \$1.

This asymmetry exists because percentage gains and losses are not symmetric — a 10% loss requires an 11.1% gain to recover. The bigger the swings (variance), the worse this "volatility drag" gets. The `- 0.5 × variance` term corrects for this drag so that the simulation accurately represents how compounding works in real markets. Without it, the simulation would systematically overestimate returns.

```python
drift = port_ret - 0.5 * port_cov
```

---

**Formula 11: Random Shocks (Z-scores)** ([line 323](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L323))

$$Z \sim \mathcal{N}(0, 1)$$

A **Normal Distribution** (also called a "bell curve") is the classic shape where most values cluster near the middle and extreme values are rare. Think of it like human heights: most people are near average, a few are very tall or very short, and almost nobody is 8 feet tall.

Here, each random number represents **one day's "surprise"** — the unpredictable part of the market. A Z of 0 means "average day, nothing surprising." A Z of +2 means "a really good day" (roughly 2.3% chance). A Z of -3 means "a terrible day" (roughly 0.1% chance).

The code generates a massive grid: 1,260 days (252 × 5 years) by 1,000,000 simulations. That's over **1.2 billion** random numbers.

```python
rng.standard_normal((n_days, n_sims), out=price_paths[1:])
```

The numbers are written straight into the array that will hold the paths, so no second array of that size is needed. `rng` is a random-number generator that starts from a fixed number (the seed, 42), so every run draws the same numbers; `--seed` picks another start.

---

**Formula 12: Daily Growth Factor (GBM Core)** ([lines 325–327](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L325-L327))

$$G_t = e^{\text{drift} + \sigma_p \cdot Z_t}$$

This is the heart of the simulation — the formula that converts yesterday's randomness into today's price movement.

- $e$ = Euler's number ($\approx 2.71828$), a mathematical constant. Using $e^{(\cdot)}$ ensures that prices can never go negative (since $e^x > 0$ for all $x$), which is how real stock prices work.
- $\text{drift}$ = the average daily tendency from Formula 10.
- $\sigma_p \cdot Z$ = the random "shock" from Formula 11, scaled by how volatile the portfolio is. A more volatile portfolio has bigger shocks.

**Example:** If drift = 0.0004 and $\sigma_p$ = 0.01, then:
- On a boring day ($Z = 0$): growth = $e^{0.0004} \approx 1.0004$, meaning the portfolio goes up 0.04%.
- On a great day ($Z = +2$): growth = $e^{0.0204} \approx 1.0206$, meaning the portfolio goes up about 2%.
- On a crash day ($Z = -3$): growth = $e^{-0.0296} \approx 0.9708$, meaning the portfolio drops about 3%.

```python
price_paths[1:] *= port_std
price_paths[1:] += drift
np.exp(price_paths[1:], out=price_paths[1:])
```

The same formula in three steps, each overwriting the array it works on: multiply the shocks by the volatility, add the drift, and raise $e$ to that power.

---

**Formula 13: Path Simulation (Compounding)** ([lines 328–329](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L328-L329))

$$S_t = S_{t-1} \times G_t$$

This is how compound growth works. Each day, you take what you had yesterday and multiply it by that day's growth factor (from Formula 12). Do this 1,260 times in a row and you get one complete 5-year price path.

The code does this for all 1,000,000 simulations simultaneously:

```python
np.cumprod(price_paths[1:], axis=0, out=price_paths[1:])
price_paths[1:] *= total_val
```

`cumprod` is a running product: after it, day $t$ holds the product of the first $t$ growth factors, and multiplying by the starting \$100,000 turns that into a portfolio value. After this step, each of the 1,000,000 columns is a different "alternate universe" — one possible version of what the portfolio's value could look like over 5 years.

---

**Formula 14: CAGR (Compound Annual Growth Rate)** ([line 334](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L334))

$$\text{CAGR} = \left(\frac{S_T}{S_0}\right)^{1/T} - 1$$

CAGR answers: **"If the portfolio grew at a perfectly steady rate each year, what would that rate be?"** It smooths out all the daily ups and downs into a single annual number.

- $S_T / S_0$ = how much your money multiplied. If you started with \$100,000 and ended with \$200,000, this ratio is 2.0 (your money doubled).
- Raising to the power $1/5$ = the "fifth root" (since this is a 5-year simulation). This finds the per-year multiplier. The fifth root of 2.0 is about 1.149.
- $- 1$ = converts the multiplier into a percentage. $1.149 - 1 = 0.149$, or 14.9% per year.

**Example:** \$100,000 grows to \$180,000 over 5 years.

CAGR = $(1.8)^{0.2} - 1 \approx 0.125$ — about 12.5% per year.

```python
sim_cagrs = (ending_values / total_val) ** (1 / 5) - 1
```

This is computed for each of the 1,000,000 simulations, producing 1,000,000 different CAGRs — one for each "alternate universe."

---

**Formula 15: Sharpe Ratio** ([line 336](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L336))

$$S = \frac{\bar{R}_p - R_f}{\sigma_p \cdot \sqrt{252}}$$

This answers: **"How much extra return am I getting for each unit of risk I'm taking?"**

- $\bar{R}_p$ = the mean CAGR across all 1,000,000 simulations.
- $R_f$ = the risk-free rate — what you would earn with zero risk (e.g., a government savings account). The code uses 3.5% (0.035).
- $\sigma_p \cdot \sqrt{252}$ = the daily standard deviation (Formula 9) scaled up to annual.

**Example:** If mean CAGR = 15%, risk-free rate = 3.5%, and annual volatility = 18%, then $S = \frac{0.15 - 0.035}{0.18} = 0.64$. A higher Sharpe means you are being better compensated for the risk. A Sharpe below 0 means you would be better off in a savings account.

```python
sharpe = (mean_cagr - rf_rate) / (port_std * np.sqrt(252))
```

---

**Formula 16: Annualized Volatility** ([line 349](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L349))

$$\sigma_{\text{annual}} = \sigma_{\text{daily}} \times \sqrt{252}$$

This converts the daily standard deviation (a tiny number like 0.01) into an annual percentage (like 15.87%). Same `× √252` scaling explained in Formula 5.

```python
port_std * np.sqrt(252)
```

---

**Formula 17: 95% Confidence Interval (Percentiles)** ([lines 340–343](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L340-L343))

```math
\text{CI}_{95\%} = \big[ P_{2.5}, \quad P_{97.5} \big]
```

Imagine sorting all 1,000,000 ending values from smallest to largest. The **2.5th percentile** is the value at position 25,000 (2.5% of the way through the list) — only 2.5% of simulations did worse than this. The **97.5th percentile** is at position 975,000 — only 2.5% did better.

Together, these two values capture the middle 95% of all outcomes, giving you a range: "In 95 out of 100 simulated futures, the portfolio ends up somewhere between \$X and \$Y."

```python
ci_lower_val = np.percentile(ending_values, 2.5)
ci_upper_val = np.percentile(ending_values, 97.5)
ci_lower_ret = np.percentile(sim_cagrs, 2.5)
ci_upper_ret = np.percentile(sim_cagrs, 97.5)
```

The code computes this for both the raw dollar values and the CAGRs.

---

**Formula 18: Monthly Allocation** ([line 456](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L456))

$$A_i = B \times w_i$$

The simplest formula in the codebase. If your monthly budget is 185 USD and SPYM's optimized weight is 55%, then you put `185 × 0.55 ≈ 102 USD` into SPYM that month.

The budget also feeds back into the bounds: the Recurring Investment feature of Interactive Brokers (IBKR) needs at least 10 USD per security, so no ETF can have a weight below `10 / 185 ≈ 5.4%`. The script computes that floor from `MONTHLY_CONTRIBUTION` and `MIN_LINE_USD` and raises the equity minimum and the bond/gold pin to it when it is higher than the design minimums.

```python
investment_per_asset = MONTHLY_CONTRIBUTION * w
```

---

**Formula 19: The Same Figures Without Simulating** ([lines 86–88](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/blob/main/Gemini_generated%20_codes/Monte-Carlo%20Sim/latest_code.py#L86-L88))

$$\ln\frac{S_n}{S_0} \sim \mathcal{N}(n \cdot \text{drift}, n \cdot \sigma_p^2)$$

Formula 13 multiplies 1,260 daily growth factors together. Taking the logarithm turns that product into a sum: the log of (ending value ÷ starting value) is the sum of 1,260 independent numbers, each `drift + σ_p × Z`. A sum of independent bell-curve numbers is itself a bell curve, with a mean 1,260 times the daily drift and a variance 1,260 times the daily variance. ($n$ is the number of days, 1,260.)

```python
drift = port_ret - 0.5 * port_cov
mean_log = n_days * drift
sd_log = np.sqrt(n_days * port_cov)
```

That one fact gives the simulated figures directly, with no random numbers:

- The two ends of the 95% range are `starting value × e^(mean_log ∓ 1.96 × sd_log)`.
- The share of paths ending below the starting value is the share of that bell curve lying below zero.
- The average of the yearly rates (Formula 14) is `e^(mean_log / 5 + sd_log² / 50) − 1`.

The script prints these under the simulated figures, as a check on the simulation. (Added in December 2026; in the code it sits in its own function, `exact_figures`.)

---

**How SLSQP Uses Formulas 4, 5, and 6**

Now that we know what each formula calculates, here is what SLSQP does with Formulas 4 (return), 5 (volatility), and 6 (sum-to-one) to find the optimal weights:

1. **Start:** Begin from a mix that is known to satisfy every rule (the lowest-volatility mix from the feasibility check described below).
2. **Evaluate:** Plug the weights into Formula 4 (return) and Formula 5 (volatility). Check if all rules are satisfied (weights sum to 1, volatility ≤ 20%, each weight within its min/max bounds).
3. **Approximate:** Build a simplified "curved surface" (quadratic approximation) of the return formula near the current weights. This surface is easier to do math on than the real thing.
4. **Solve the sub-problem:** On this simplified surface, find the direction that improves the return the most while keeping all constraints satisfied. This gives a set of tiny adjustments: "increase SPYM by 0.3%, decrease AGG by 0.1%," etc.
5. **Step:** Apply those adjustments to the weights.
6. **Repeat:** Go back to step 2 with the new weights. Each loop gets closer to the optimum.
7. **Stop:** When the improvement from one loop to the next is smaller than `0.0000000001` (the tolerance), declare the current weights as the optimal solution.

Before any of this, the script runs a quick feasibility check: it minimizes Formula 5 (volatility) under the same bounds and guardrails to find the lowest volatility the constraints allow. If that floor is above the target, the return-maximization problem has no solution and the script stops with the floor printed, instead of reporting a non-converged allocation. (On 2020–2025 data, with bonds and gold pinned at 2%, that floor is roughly 18.9%; with the 10 USD line floor raising the pins to about 5.4%, it drops to roughly 17.8%.) The min-volatility portfolio is also used as the starting point for the return maximization, since it is guaranteed to satisfy every constraint.

The script also stops, without printing a plan, when a price series fails to download or holds a price that cannot be one (zero, negative, not a number), when the assets share fewer than 240 daily returns (about a year), when the minimum sizes add up to more than 100% of the portfolio (which happens below 51.55 USD a month), or when the optimizer does not settle on an answer (the search for the best mix is given a second attempt first).

The key advantage of SLSQP over simpler methods: the rules (constraints) are part of the problem it solves at every step, not a penalty added afterwards. Its intermediate guesses may still step outside a rule, so the script checks the final answer itself (the weights add up to 100%, every limit is met, the volatility is at or under 20%) and stops if any of that fails.

**Why SLSQP and not other solvers?** Portfolio optimization is a *constrained* problem: the weights must sum to exactly 1.0, each weight must stay within its bounds, and the portfolio volatility must stay under a ceiling. Many popular optimizers (e.g., gradient descent, Adam) are designed for *unconstrained* problems and would require penalty terms or workarounds to handle these rules. SLSQP handles equality constraints (weights sum to 1), inequality constraints (volatility ≤ 20%, stock allocation ≥ 50%), and box bounds (each weight between its min and max) natively in a single unified framework. This makes it both simpler to set up and more numerically reliable for this class of problem.

Constraints Applied: The model enforces layered "guardrails" to shape a realistic allocation:

a. **Equities (SPYM, QQQ, VEA):** Each stock must hold at least 3%, or the 10 USD line floor (~5.4% at a 185 USD budget) if that is higher. Combined equity allocation is bounded between 50% and 96%.

b. **Bonds (AGG):** Pinned at exactly 2%, or the 10 USD line floor if that is higher, to guarantee a baseline stability layer.

c. **Gold (GLDM):** Pinned at exactly 2%, or the 10 USD line floor if that is higher, to guarantee a baseline inflation hedge.

d. **Crypto (BTC-USD):** Bounded between 3% and 8%, allowing speculative upside while capping tail risk.

e. **The sum of all weights must strictly equal 100%.**

Because bonds and gold are pinned at their minimums (~5.4% each at the 185 USD budget) and crypto is capped at 8%, the optimizer funnels the vast majority of the remaining weight (~81%) into the three equity ETFs. This is by design: the guardrails ensure that hedges are always present, but the optimizer is free to aggressively pursue returns within the equity bucket.

**5. How Weights Are Output**

After optimization, the script prints a detailed allocation table showing each asset's ticker, category (Core Stock, New Recruit, Bond, Gold, or Crypto), its optimized weight as a percentage, and the dollar value that weight represents on a \$100,000 portfolio. Assets are grouped by their role so the user can immediately see the equity-heavy tilt vs. the hedge and crypto layers. Under the table the script lists the weights that sit on one of their limits and says whether the volatility ceiling was reached. A weight on a limit was set by that limit.

The script also produces a **Monthly Investment Breakdown** at the end. Given `MONTHLY_CONTRIBUTION` (185 USD by default), it multiplies each asset's optimized weight by the monthly budget to show exactly how much to allocate per asset each month, and tags each line with its channel: the five ETFs are set up as IBKR Recurring Investment lines (minimum 10 USD each, which the bounds guarantee), while BTC is not eligible for that feature and is bought by hand each month. The BTC line is the amount this portfolio counts; any crypto bought beyond it is outside the plan.

**6. Monte Carlo Simulation (The Five-Year Projection)**

Historical data is limited—it only shows us one version of the past. To understand the range of possible futures, the author implemented a Monte Carlo Simulation.

This engine generates **1,000,000** theoretical future market paths over 5 years. Each path uses Geometric Brownian Motion (GBM), starting from a \$100,000 lump-sum investment and growing it daily based on the portfolio's statistical properties. The math behind the simulation is fully explained in Section 4a:

- **Formulas 7–9** compute the portfolio's daily return, variance, and standard deviation from the optimized weights.
- **Formula 10 (Drift)** adjusts the expected return downward to account for volatility drag (the Itô correction).
- **Formula 11 (Random Shocks)** generates 1.26 billion random numbers representing daily market surprises.
- **Formula 12 (GBM Core)** combines drift and randomness into a daily growth factor.
- **Formula 13 (Compounding)** chains 1,260 days together to produce each complete 5-year price path.
- **Formula 14 (CAGR)** converts each path's final value into a single annualized return.
- **Formulas 15–16 (Sharpe, Annualized Volatility)** summarize the risk-adjusted performance.
- **Formula 17 (95% CI)** identifies the 2.5th and 97.5th percentile outcomes.

Two visualizations are produced:

a. **Spaghetti Plot:** 200 randomly sampled paths are plotted, color-coded by final portfolio value (using a viridis colormap), with the mean path overlaid in red.

b. **Return Distribution Histogram:** A histogram of all simulated CAGRs with vertical lines marking the mean return and the 95% confidence bounds.

### What the simulation adds

Every path is drawn from the same two numbers: the portfolio's average daily return and its daily volatility over the price history used (2020-01-03 to 2025-12-31). Those are also the numbers the weights were chosen on. The simulation therefore shows how wide the outcomes are *if daily returns over the next five years have that average and that volatility*; it does not test whether they will.

Three things the simulated paths leave out:

- **Days like the worst ones in the price history.** Daily moves in the simulation follow a bell curve. The worst day of this mix in the price history was a fall of 11.27% on 2020-03-12, about 9 times its daily volatility. The worst of the 1.26 billion simulated days was a fall of 7.26%.
- **The way the plan is run.** The simulation keeps the mix at its target weights every day, at no cost. The plan itself only adds money once a month.
- **Monthly contributions.** Each path starts from \$100,000 and nothing is added. (`portfolio_optimizer.py`, described below, does simulate contributions.)

Every path is built from those two numbers alone, so the figures can also be worked out by formula, without drawing a single random number (Formula 19). The script prints both. At a million paths they differ by 0.02 percentage points on the mean annual return and by about a tenth of a percent on the two dollar figures.

| | 1,000,000 paths | 10,000 paths | By formula |
|---|---|---|---|
| Mean annual return | 20.01% | 20.02% | 19.99% |
| 95% range, lower end (2.5th percentile) | \$101,574 | \$102,494 | \$101,481 |
| 95% range, upper end (97.5th percentile) | \$586,448 | \$585,277 | \$585,764 |
| Paths ending below the starting \$100,000 | 2.30% | 2.10% | 2.31% |

10,000 paths give a mean of 20.02% where a million give 20.01%.

**7. Technology Stack & AI Integration**

This project utilizes a modern, AI-assisted workflow:

a. Language: Python (NumPy for matrix math, Pandas for data handling).

b. Data Source: Yahoo Finance (daily adjusted close prices for a fixed window, 2020-01-01 to 2025-12-31, set at the top of the script).

c. AI Implementation: Large Language Models (LLMs) were utilized to accelerate syntax generation and debug complex optimization constraints, allowing focus to remain on financial logic and architectural design rather than boilerplate coding.

**8. Key Findings**

The figures below are from the run saved in [`results/output.txt`](results/output.txt), on prices downloaded on 28 December 2026. Yahoo's prices are not kept in the repository, so a new run can differ from it in the last digit.

a. Optimal Allocation:

| Asset | Weight | What it rests on |
|---|---|---|
| SPYM | 55.47% | the 20% volatility ceiling |
| QQQ | 20.31% | the 20% volatility ceiling |
| VEA | 5.41% | its minimum (10 USD a month) |
| AGG | 5.41% | fixed at the minimum (10 USD a month) |
| GLDM | 5.41% | fixed at the minimum (10 USD a month) |
| BTC-USD | 8.00% | its maximum |

Four of the six weights sit on a limit (VEA at its minimum, bonds and gold fixed, Bitcoin at its maximum), and the volatility ceiling is reached, which fixes how the remaining 75.8% is split between SPYM and QQQ. The limits hold bonds and gold at fixed sizes and cap Bitcoin at 8%, so 81.2% of the portfolio goes to the three stock funds. The result is a growth-tilted portfolio with minimal but guaranteed hedge exposure.

b. Projected Outcome: starting from \$100,000, the simulation's average annual return is 20.01%, and 95% of its paths end between \$101,574 and \$586,448; 2.30% end below \$100,000. These figures carry the average return and the volatility of the price history forward unchanged (see [What the simulation adds](#what-the-simulation-adds)); they are not a forecast.

![Distribution of the simulated annual returns](results/distribution.png)

The full output of that run:

```text
--- Starting FINAL 'Super-Portfolio' Simulation ---
Downloading data for 6 assets...
Data Ready: 1,507 daily returns, 2020-01-03 to 2025-12-31.

Optimizing: Target Volatility 20% with Broad Diversification...

=======================================================
             FINAL SUPER-PORTFOLIO WEIGHTS             
=======================================================
Ticker     Asset Type      Weight (%)   Value ($100k)
-------------------------------------------------------
SPYM       Core Stock          55.47%      $55,475
QQQ        Core Stock          20.31%      $20,309
VEA        New Recruit          5.41%      $5,405
AGG        Bond                 5.41%      $5,405
GLDM       Gold                 5.41%      $5,405
BTC-USD    Crypto               8.00%      $8,000
=======================================================
At a limit: VEA (minimum), AGG (pinned), GLDM (pinned), BTC-USD (maximum).
Volatility: 20.00%, ceiling 20% (reached). Lowest these limits allow: 17.83%.

Running 1,000,000 Simulations...

==================================================
         PROJECTED PERFORMANCE (5 Years)          
==================================================
Mean Annual Return:   20.01%
Annual Volatility:    20.00%
Sharpe Ratio:         0.83
--------------------------------------------------
95% CI Lower (2.5th percentile):   $101,574 (CAGR: 0.31%)
95% CI Upper (97.5th percentile):  $586,448 (CAGR: 42.44%)
Paths ending below $100,000:      2.30%
==================================================
Assumes daily returns over the next 5 years come from a bell curve with the
average and the volatility of 2020-01-03 to 2025-12-31.
Worst day of this mix in that history: -11.27% on 2020-03-12 (8.9 times its daily volatility).
Worst of the 1,260,000,000 simulated days: -7.26%.

--------------------------------------------------
        CHECK: THE SAME FIGURES BY FORMULA        
--------------------------------------------------
Mean Annual Return:   19.99%
95% CI Lower:         $101,481 (CAGR: 0.29%)
95% CI Upper:         $585,764 (CAGR: 42.41%)
Ending below $100,000: 2.31%
--------------------------------------------------

======================================================================
                    MONTHLY INVESTMENT PLAN (USD)                     
(Based on a total of 185.00 USD per month)
======================================================================
Ticker     Asset Type      Weight (%)   Amount (USD)   Channel
----------------------------------------------------------------------
SPYM       Core Stock          55.47%         102.63      IBKR recurring
QQQ        Core Stock          20.31%          37.57      IBKR recurring
VEA        New Recruit          5.41%          10.00      IBKR recurring
AGG        Bond                 5.41%          10.00      IBKR recurring
GLDM       Gold                 5.41%          10.00      IBKR recurring
BTC-USD    Crypto               8.00%          14.80      manual (outside IBKR)
----------------------------------------------------------------------
IBKR recurring lines total                  170.20 USD
Manual crypto buy                            14.80 USD
======================================================================
```

====================================================================================

# The Second Script: `portfolio_optimizer.py`

An earlier variant kept next to the main script. It uses five assets (SPYM, QQQ, VEA, TLT, GLDM), each between 2% and 70% of the portfolio, with a 14% volatility target. Its simulation adds a fixed contribution every 21 trading days to a starting amount, and reports for each path the yearly rate the deposits would have had to earn to reach its ending value (the money-weighted return, or IRR). It takes `--sims` and `--no-plots`. On the machine above, the default 1,000,000 paths peaked at 10.3 GB.

====================================================================================

# Corrections, December 2026

The allocation rule was not changed. Checked on the same downloaded prices, the script gives the same weights as before, to the last digit.

**In the script**

- It now stops, without printing a plan, when a price series fails to download or holds a price that cannot be one, when the assets share fewer than 240 daily returns, when the minimum sizes add up to more than 100% of the portfolio, when the optimizer does not settle on an answer (the search for the best mix is given a second attempt first), or when its answer does not keep the rules. Before, a ticker that failed to download left the script printing weights computed from no prices (16.67% for each of the three stock funds, 68.8% in all) and a projection of `nan`, and it then failed while drawing a chart.
- The random numbers start from a fixed seed, so a run on the same prices can be repeated. `--sims`, `--seed`, `--no-plots` and `--charts` were added. The settings changed most often (the dates, the volatility ceiling, the monthly amount, the minimum per fund, the number of paths and the seed) are now at the top of the file.
- New lines in the output: the dates of the price history used, a warning when those dates have a hole of more than a week or start later than asked for, the weights that sit on a limit, the volatility reached next to the lowest the limits allow, the share of paths ending below the starting value, what the projection assumes, the worst day of the mix in the price history next to the worst simulated day, and the same figures worked out by formula.
- The two ends of the 95% range are labelled as the 2.5th and 97.5th percentiles. They were labelled "Worst Case" and "Best Case"; 2.5% of the paths end lower and 2.5% end higher. The title of that block says "PROJECTED" where it said "PREDICTED". The labels inside the two charts were left as they were.
- `portfolio_optimizer.py` stops on a failed download, too little price history or a failed optimization as well, and its simulation fills one array instead of two, which halves its memory and leaves its numbers unchanged.

**On this page**

- "Minimum 32GB RAM" described an earlier version of the script. Measured now: 10.2 GB. The processor requirement was dropped: the run takes 20 seconds on a laptop.
- The 18 "line N" links pointed at a version of the file from March 2026, before the labelling fix of October 2026, and the code shown under five of the formulas was no longer in the script. Both now follow the current file, and a test fails if they drift.
- "Real-time" prices: the script uses a fixed window of daily prices.
- "Validates the strategy" and "Stress Test": the simulation carries the historical average and volatility forward (see [What the simulation adds](#what-the-simulation-adds)); it does not test the weights.
- "It never proposes a solution where ... volatility exceeds 20%": SLSQP may step outside the rules while it searches. The script now checks the answer itself.
- "Mathematically optimal" now says for what: the price history used and the limits set.
- The search was described as starting from equal weights. Since October 2026 it starts from the lowest-volatility mix.
- The covariance formula divides by N − 1, as the code does.
- Key Findings now gives the figures of a saved run. Formula 19 and the section "What the simulation adds" are new.

**In the repository**

- 27 earlier scripts and an earlier case study moved to [`legacy/`](Gemini_generated%20_codes/Monte-Carlo%20Sim/legacy/). Three files whose names were question marks were renamed, because Windows does not allow that character in a file name.
- Tests on a made-up market, a GitHub workflow that runs them on every pull request and every push to `main`, `requirements.txt`, and `requirements-lock.txt` with the package versions behind the saved run.

====================================================================================

# Appendix: Full Mathematical Derivations

The complete first-principles derivation of every formula used in the code — daily returns, covariance, portfolio volatility (**wᵀΣw**), Geometric Brownian Motion and the Itô correction, CAGR, the Sharpe ratio, the √T volatility rule, and percentile confidence intervals — lives in the project Wiki:

📐 **[Full Mathematical Derivations →](https://github.com/Guannings/MonteCarlo-Portfolio-Optimizer/wiki/Mathematical-Derivations)**

====================================================================================

# Acknowledgments & Methodology
**The conceptual architecture, financial strategy, asset selection, and risk constraints were designed by the author.**

This project was developed using an AI-Assisted Workflow.

The underlying Python syntax and library implementation were generated via Large Language Models (Gemini), demonstrating a modern approach to rapid prototyping and financial modeling where technical execution is accelerated by AI.

**This approach focuses on leveraging AI as a force multiplier for rapid prototyping and complex quantitative modeling.**

The December 2026 corrections and the tests were written with Claude Code.

====================================================================================
