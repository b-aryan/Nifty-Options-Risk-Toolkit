# Black-Scholes Risk & Pricing Toolkit

## Overview

A Python toolkit for pricing options, recovering implied volatility surfaces from live
market data, and measuring portfolio risk under multiple methodologies.

Rather than a theoretical calculator, this is an empirical market-risk engine. It fetches
live option chain data from the National Stock Exchange of India (NSE), calibrates the
Black-Scholes-Merton (BSM) model against observed prices, and stress-tests portfolios
using four different Value at Risk (VaR) and Expected Shortfall (ES) methodologies.

The toolkit was built with a deliberate focus on identifying and quantifying **where the
foundational model breaks down** against real market data — and on separating model
failure from data failure, which are different problems with different fixes.

All figures below are from a single NIFTY chain: spot 24,334.30, expiry 11-Aug-2026,
22 days to expiry, 62 contracts surviving the liquidity filters.

---

## Core Modules & Architecture

| Module | Responsibility |
|---|---|
| `pricing.py` | Fully vectorised BSM pricer with analytic Greeks; handles zero-volatility and expiry edge cases |
| `data.py` | Fetches, cleans, and caches live NSE chains via the `option-chain-v3` API using TLS impersonation |
| `implied_vol.py` | Brent inversion with no-arbitrage bounds and a vega floor; smile construction and diagnostics |
| `forward.py` | Recovers the implied forward from put-call parity; two calibration methods with a liquidity sweep |
| `risk.py` | Scenario grids, named historical stress tests, four VaR/ES methods, and Kupiec backtesting |

**Pricing engine.** Every input broadcasts, so a single call prices a 2D grid of spot
against volatility — the shape the scenario analysis needs. Greeks are quoted in trader
units: vega per volatility point, theta per calendar day, rho per percentage point of the
rate. Verified by 14 tests including put-call parity across 1,000 random parameter sets,
finite-difference agreement for all five Greeks on both calls and puts, and Hull's
textbook values.

**Data pipeline.** NSE runs a WAF that fingerprints the TLS handshake, so Python's
`requests` receives a stealth 404 regardless of headers; `curl_cffi` impersonating Chrome
gets through. Separately, the legacy `option-chain-indices` endpoint has been retired in
favour of a two-stage flow through `option-chain-contract-info` and `option-chain-v3`.
Both obstacles are real and independent — verified by probing the old endpoint *with*
TLS impersonation (still 404) against the new one (200). Raw payloads are cached per
expiry so the entire downstream pipeline runs offline.

**Implied volatility.** Brent's method is used rather than Newton-Raphson. Newton
converges faster but divides by vega, which collapses toward zero for deep in- and
out-of-the-money contracts and short tenors — precisely the contracts in the wings of the
smile, where robustness matters most. Brent is bracketed and derivative-free, so it cannot
diverge once a sign change is established.

**Forward calibration.** The BSM inputs `r` and `q` are not directly observable, and
assuming textbook values biases implied volatility in opposite directions for calls and
puts. The toolkit measures the forward from put-call parity instead of assuming it.

**Risk engine.** Four VaR methodologies are computed side by side, because they disagree
and the pattern of disagreement is itself the finding.

---

## Key Empirical Findings & Model Weaknesses

A primary objective of this project is to quantify the divergence between theoretical
assumptions and observed market behaviour.

### 1. Volatility skew contradicts the constant-volatility assumption

Black-Scholes assumes a single volatility across all strikes, which would produce a flat
implied volatility curve. The live NIFTY chain gives a pronounced negative skew:

| Measure | Value |
|---|---|
| Skew slope (least squares, \|log K/S\| < 0.05) | −0.54 |
| ATM implied volatility | 13.6% |
| Put wing (log-moneyness −0.078) | 18.7% |
| Call wing (log-moneyness +0.072) | 13.9% |
| Wing spread | 4.7 volatility points |

The curve is not flat, so a single volatility parameter cannot reprice the chain. What the
skew shows directly is that **the market's risk-neutral density is left-skewed relative to
lognormal** — downside strikes are priced as though large falls are more likely, or more
costly, than the model allows.

It is worth being careful about the interpretation. Implied volatility is a risk-neutral
quantity, and a negative skew is consistent with at least two distinct mechanisms: genuine
crash risk in the physical distribution, and a variance risk premium, whereby investors pay
above actuarially fair value for downside protection. The smile alone cannot separate them.
The conclusion that survives either way is the one that matters here: the constant-volatility
assumption is empirically false, and any risk system relying on a single volatility number
will misprice the wings.

### 2. Divergence of VaR methodologies

Risk metrics behave very differently depending on the sign of the portfolio's gamma.
All figures are one-day VaR and ES in rupees, on a NIFTY lot size of 75.

**Short strangle (gamma −0.0490):**

| Method | VaR 95% | ES 95% | VaR 99% | ES 99% |
|---|---|---|---|---|
| Historical (full repricing) | 3,588 | 17,965 | 25,609 | 50,619 |
| Parametric delta-normal | 359 | 450 | **507** | 581 |
| Parametric delta-gamma | 3,157 | 3,958 | 6,104 | 6,993 |
| Monte Carlo | 3,288 | 5,084 | 6,238 | 8,064 |

**Long straddle (gamma +0.0728):**

| Method | VaR 99% | ES 99% |
|---|---|---|
| Historical | 1,293 | 1,294 |
| Parametric delta-normal | 2,759 | 3,161 |
| Parametric delta-gamma | 229 | 262 |
| Monte Carlo | 1,294 | 1,294 |

**The delta-normal error is sign-dependent, and follows the sign of gamma.** On the short
strangle it reports ₹507 against a historical ₹25,609 — roughly 2% of the actual risk, an
understatement by a factor of fifty. On the long straddle it reports ₹2,759 against ₹1,293,
overstating by 113%. Short gamma means P&L is concave in spot, so losses accelerate as the
underlying moves; long gamma means the opposite. A linear model cannot represent either.

**Expected Shortfall diverges from VaR precisely where it matters.** On the short strangle
at 99%, VaR is ₹25,609 but ES is ₹50,619 — nearly double. VaR reports the threshold; ES
reports the average loss beyond it, which for a short-gamma book is far worse. VaR is also
not subadditive: the VaR of a combined book can exceed the sum of its parts, which makes it
incoherent as a risk measure. ES is subadditive, and is what Basel III adopted under FRTB.

### 3. Backtesting and fat tails

A Kupiec proportion-of-failures test was applied to rolling one-day historical VaR at 99%
confidence, estimated on a trailing 250-day window with no look-ahead, and compared against
realised revaluation P&L over 250 test days.

```
breaches 7 vs 2.5 expected (2.80% vs 1%)
Kupiec LR = 5.50, p = 0.0190  ->  REJECT model
```

The model is rejected. A 250-day lookback underestimates tail risk for a short-gamma book,
because the window may contain no jump at the moment a jump arrives. This is an independent
numerical demonstration of the reasoning behind the regulatory shift from VaR to ES.

The return series used here is synthetic and deliberately fat-tailed (see Limitations), so
this result demonstrates the mechanism rather than measuring NIFTY's actual tail behaviour.

### 4. Put-call parity as a diagnostic for data quality

Put-call parity is model-free: it holds by arbitrage whether or not Black-Scholes is true.
At any strike, a call and a put must therefore imply the *same* volatility. Any gap is a
measurement problem, not a property of the volatility surface — which makes the gap a clean,
falsifiable test of both the forward assumption and the quote quality.

**Calibrating the forward.** Regressing `C − P` on `K` recovers the discount factor and the
forward from market prices alone, with no assumed rate or dividend yield. Two methods were
compared:

| Method | Forward | Implied r | Mean parity gap |
|---|---|---|---|
| Assumed r = 6.5%, q = 1.2% | — | — | 1.764 pts |
| Free-fit both D and F | 24,376.50 | 20.42% | 0.780 pts |
| Pinned rate, solve for F | 24,374.23 | 6.50% | 0.757 pts |

Both methods agree on the forward to within 0.01% — implied basis of about +40 index points,
or +0.16% over 22 days, which is economically sensible. Calibrating cuts the parity gap by
57%.

The free-fit annualised rate of 20.4%, however, is not credible. The cause is not sampling
noise: simulation with symmetric bid-ask noise across the same strike geometry recovers the
true rate accurately (5.80% against a true 5.8%, standard deviation 0.12 percentage points).
The cause is **asymmetric** bias. In every call/put pair one leg is in-the-money and thinly
quoted; its stale mid is biased in a consistent direction, tilting `C − P` against `K`, and
that tilt is absorbed almost entirely by the regression slope, which is `−D`. Simulation
confirms the mechanism: a systematic ₹3 bias on ITM legs drags the implied rate from 5.8% to
0.26%, while the forward stays accurate throughout. Pinning `D` and solving only for `F`
sidesteps this, because the forward uses `C − P` level-wise rather than through the slope.

**Isolating stale quotes.** Sweeping a minimum-volume filter over the calibration set
separates two distinct problems:

| Min volume | Pairs | Forward | F std dev | Gap (all strikes) | Gap (filtered strikes) |
|---|---|---|---|---|---|
| 0 | 23 | 24,374.23 | 20.73 | 0.757 | 0.757 |
| 25 | 12 | 24,374.16 | 6.09 | 0.758 | 0.204 |
| 50 | 11 | 24,374.13 | 4.79 | 0.758 | 0.155 |
| 100 | 9 | 24,374.09 | 5.02 | 0.759 | 0.133 |
| 250 | 5 | 24,373.35 | 0.75 | 0.778 | 0.033 |

The gap over filtered strikes falls monotonically from 0.757 to 0.033 volatility points — a
23-fold improvement — while the gap over *all* strikes stays flat at roughly 0.76. **The
forward was mis-specified, and separately some quotes are stale.** Calibration fixes the
first; no forward can fix the second.

The residual violations trace directly to liquidity:

```
 strike  call_iv  put_iv  gap_pts  log_moneyness  min_leg_volume
  23600   17.751  14.288    3.463         -0.032               7
  23700   12.271  15.077   -2.806         -0.028              21
  23650   13.165  15.773   -2.608         -0.030               2
  23750   16.903  15.136    1.767         -0.026               4
  23500   16.981  15.546    1.435         -0.036               6

  Median contract volume across the chain: 118
```

A 3.46 volatility point disagreement at strike 23600, on a leg that traded seven contracts
against a chain median of 118. Since parity is model-free, this is quote staleness, full stop.

**Production setting.** The sweep's optimum by dispersion is min_volume = 250, but that
leaves only 5 pairs, and an F standard deviation of 0.75 on 5 points partly reflects having
too few observations to disagree rather than better data. The toolkit therefore uses
min_volume = 50 (11 pairs, gap 0.155), with the 250 result retained as a sensitivity check.

### 5. Identifiability: when a valid answer is still unusable

Inverting Black-Scholes can return a mathematically valid root that carries no information.
A deep in-the-money call with five paise of time value has a well-defined implied volatility
— the solver returns 57.5% — but vega there is 0.013, so a one-tick change in the quote moves
implied volatility by tens of points. The root exists; the quantity is **not identifiable
from the data**.

The toolkit rejects these explicitly via a vega floor rather than by tightening the bracket,
and records a reason for every rejection. Failure reasons are reported as a breakdown
("rejected at intrinsic", "vega below threshold") rather than a bare count, because the
distribution of failures is a diagnostic in its own right: a well-behaved chain should fail
only in the wings.

---

## Known Limitations

* **Single expiry.** The toolkit analyses one expiration at a time and does not model the
  term structure of volatility. `fetch_surface()` exists to loop over expiries but the smile
  and risk analysis has not been extended across tenors.
* **Synthetic return history.** The VaR and backtesting results use a synthetic return series
  with deliberately injected jumps, chosen to guarantee tail events within the sample. The
  methodology comparison is therefore valid; the specific breach count is not a measurement
  of NIFTY's tail behaviour.
* **Pinned risk-free rate.** `r` is fixed at 6.5% rather than measured, for the reason set out
  in Finding 4: asymmetric quote bias on illiquid ITM legs corrupts the regression slope that
  identifies the discount factor.
* **Delta-gamma captures spot convexity and nothing else.** It models neither theta nor vega.
  This is why the long straddle's delta-gamma VaR of ₹229 sits well below the historical ₹1,293
  — the latter includes a day of time decay — and why delta-gamma completely misses the
  vol-crush scenario that is the straddle's only losing case out of thirteen.
* **Chain imbalance.** The chain analysed here had 9 OTM calls against 30 OTM puts, truncating
  the upside of the smile. Whether this is a persistent feature of NIFTY monthlies or specific
  to this snapshot has not been tested.
* **Discrete dividends.** A continuous dividend yield is assumed. Index options make this
  reasonable; single-stock options with known ex-dates would need discrete treatment.
* **European exercise only.** NIFTY options are European, so this is not a constraint here,
  but the pricer cannot handle American exercise.

---

## Next Steps

* Extend the smile to a full surface across expiries and examine the term structure of ATM
  volatility and skew.
* Replace the synthetic return series with actual NIFTY history and re-run the backtest, to
  measure rather than demonstrate.
* Add a delta-hedging simulation: hedge at implied volatility, let realised volatility differ,
  and show the P&L that leaks through as a function of rebalancing frequency and transaction
  costs.
* Compare the recovered forward against the quoted NIFTY futures price as an external check on
  the calibration.

---

## Tech Stack

* **Language:** Python 3.11+
* **Numerics:** NumPy, SciPy (`scipy.stats.norm`, `scipy.optimize.brentq`, `scipy.stats.chi2`)
* **Data:** pandas
* **Market data:** `curl_cffi` for NSE TLS impersonation
* **Testing:** pytest — put-call parity, finite-difference Greeks, broadcasting, no-arbitrage
  bounds, zero-volatility limits
* **Visualisation:** Plotly
* **UI (pending):** Streamlit

---

## Getting Started

```bash
git clone <repo-url>
cd bs_toolkit
pip install -r requirements.txt
```

Run the modules in dependency order:

```bash
# 1. Verify the pricing engine
PYTHONPATH=. pytest tests/test_pricing.py -v

# 2. Fetch and clean a live NSE chain (caches to cache/)
python data.py

# 3. Invert implied volatilities and plot the smile -> smile.html
python implied_vol.py

# 4. Calibrate the forward and compare methods -> smile_calibrated.html
python forward.py

# 5. Portfolio risk: stress scenarios, VaR comparison, backtest
python risk.py
```

Cached payloads mean steps 3–5 run without network access once step 2 has succeeded.
If NSE is unreachable, `make_fixture.py` generates a self-consistent synthetic chain by
pricing under a known smile, so inversion can be round-trip tested offline.

**Note on rate limiting.** NSE throttles aggressive polling. The session is reused across
requests and `fetch_surface()` pauses between expiries; avoid removing those.