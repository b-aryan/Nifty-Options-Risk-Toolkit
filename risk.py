"""
Market risk: scenario analysis, stress testing, and Value at Risk.

The module prices a portfolio of options under shocks and computes VaR/ES by
four different methods. The point of computing four is that they disagree,
and the pattern of disagreement is diagnostic:

  Delta-normal   assumes P&L is linear in the underlying. For an option book
                 this is wrong in a direction that depends on the sign of
                 gamma: it UNDERSTATES risk for short-gamma positions (losses
                 accelerate as spot moves) and OVERSTATES it for long-gamma.
  Delta-gamma    adds the second-order term and corrects most of that, but
                 still misses vega and the fat tails of real returns.
  Historical     full revaluation under actual past returns. No distributional
                 assumption, so it captures fat tails, but it is limited to
                 scenarios that have already happened.
  Monte Carlo    full revaluation under simulated returns. Flexible, but the
                 answer is only as good as the assumed distribution.

Expected Shortfall is reported alongside VaR throughout. VaR is not
subadditive -- the VaR of a combined book can exceed the sum of its parts,
which makes it incoherent as a risk measure. ES averages the losses beyond
the quantile, is subadditive, and is what Basel III moved to under FRTB.
"""

import numpy as np
import pandas as pd

from pricing import black_scholes_engine, bs_price

TRADING_DAYS = 252


# ----------------------------------------------------------------------
# Position and portfolio
# ----------------------------------------------------------------------

class Position:
    """
    A single option position.

    quantity is signed: positive is long, negative is short. lot_size scales
    to contract terms (NIFTY options trade in lots of 75).
    """

    def __init__(self, strike, expiry_T, option_type, quantity, iv,
                 entry_price=None, lot_size=75, label=None):
        self.strike = float(strike)
        self.T = float(expiry_T)
        self.type = option_type.lower()
        self.quantity = float(quantity)
        self.iv = float(iv)
        self.entry_price = entry_price
        self.lot_size = lot_size
        self.label = label or (f"{'+' if quantity > 0 else ''}{quantity:.0f} "
                               f"{strike:.0f} {self.type[0].upper()}")

    def value(self, S, r, q, vol_shift=0.0, time_decay=0.0):
        """Mark-to-market value. vol_shift in vol POINTS (0.05 = +5 points)."""
        T = max(self.T - time_decay, 1e-8)
        iv = max(self.iv + vol_shift, 1e-6)
        px = bs_price(S, self.strike, T, r, iv, q, self.type)
        return px * self.quantity * self.lot_size

    def greeks(self, S, r, q):
        g = black_scholes_engine(S, self.strike, self.T, r, self.iv, q, self.type)
        scale = self.quantity * self.lot_size
        return {k: v * scale for k, v in g.items() if k != "price"}

    def __repr__(self):
        return f"Position({self.label}, iv={self.iv:.2%}, T={self.T:.4f})"


class Portfolio:
    """A book of option positions valued off a common spot."""

    def __init__(self, positions, spot, r=0.065, q=0.012, name="portfolio"):
        self.positions = list(positions)
        self.spot = float(spot)
        self.r = float(r)
        self.q = float(q)
        self.name = name

    def value(self, S=None, vol_shift=0.0, time_decay=0.0):
        S = self.spot if S is None else S
        return sum(p.value(S, self.r, self.q, vol_shift, time_decay)
                   for p in self.positions)

    def greeks(self, S=None):
        S = self.spot if S is None else S
        total = {"delta": 0.0, "gamma": 0.0, "vega": 0.0,
                 "theta": 0.0, "rho": 0.0}
        for p in self.positions:
            for k, v in p.greeks(S, self.r, self.q).items():
                total[k] += v
        return total

    def entry_cost(self):
        """Net premium paid (positive) or received (negative)."""
        cost = 0.0
        for p in self.positions:
            px = p.entry_price if p.entry_price is not None else \
                bs_price(self.spot, p.strike, p.T, self.r, p.iv, self.q, p.type)
            cost += px * p.quantity * p.lot_size
        return cost

    def summary(self):
        g = self.greeks()
        return pd.Series({
            "spot": self.spot,
            "value": self.value(),
            "entry_cost": self.entry_cost(),
            "delta": g["delta"],
            "gamma": g["gamma"],
            "vega": g["vega"],
            "theta": g["theta"],
            "delta_notional": g["delta"] * self.spot,
        })

    def __repr__(self):
        legs = ", ".join(p.label for p in self.positions)
        return f"Portfolio({self.name}: {legs})"


# ----------------------------------------------------------------------
# Scenario grid
# ----------------------------------------------------------------------

def scenario_grid(portfolio, spot_shocks=None, vol_shocks=None,
                  time_decay=0.0, relative_to_entry=True):
    """
    P&L across a grid of spot and volatility shocks.

    spot_shocks are fractional (-0.10 = spot down 10%).
    vol_shocks are in volatility POINTS as decimals (0.05 = +5 vol points).

    A uniform grid like this is the standard "what if" surface. It is useful
    but it is not a stress test: every cell is equally likely by construction,
    which is not how markets behave. See stress_scenarios() for shocks with
    an empirical basis.
    """
    if spot_shocks is None:
        spot_shocks = np.linspace(-0.20, 0.20, 9)
    if vol_shocks is None:
        vol_shocks = np.linspace(-0.10, 0.10, 9)

    base = portfolio.entry_cost() if relative_to_entry else portfolio.value()

    grid = np.zeros((len(vol_shocks), len(spot_shocks)))
    for i, dv in enumerate(vol_shocks):
        for j, ds in enumerate(spot_shocks):
            S = portfolio.spot * (1 + ds)
            grid[i, j] = portfolio.value(S, dv, time_decay) - base

    return pd.DataFrame(
        grid,
        index=[f"{v*100:+.0f}" for v in vol_shocks],
        columns=[f"{s*100:+.0f}%" for s in spot_shocks],
    ).rename_axis(index="vol pts", columns="spot")


# ----------------------------------------------------------------------
# Named stress scenarios
# ----------------------------------------------------------------------

# Historical episodes, expressed as (spot move, vol point move, days elapsed).
# Equity crashes are accompanied by a volatility spike -- the two are not
# independent, which is exactly what a uniform grid fails to capture.
STRESS_SCENARIOS = {
    "Black Monday 1987":      (-0.22, 0.60, 1),
    "Lehman Sep 2008":        (-0.09, 0.30, 1),
    "GFC one month 2008":     (-0.30, 0.40, 21),
    "Flash Crash 2010":       (-0.06, 0.20, 1),
    "Taper Tantrum 2013":     (-0.06, 0.10, 5),
    "Volmageddon Feb 2018":   (-0.04, 0.25, 1),
    "COVID crash Mar 2020":   (-0.34, 0.55, 21),
    "COVID single day":       (-0.13, 0.40, 1),
    "Demonetisation 2016":    (-0.06, 0.12, 1),
    "Election day 2024":      (-0.06, 0.15, 1),
    "Melt-up (+10%)":          (0.10, -0.05, 21),
    "Vol crush (post-event)":  (0.00, -0.15, 1),
    "Grind higher":            (0.05, -0.03, 21),
}


def stress_scenarios(portfolio, scenarios=None, relative_to_entry=True):
    """
    Revalue the book under named historical episodes.

    Each scenario moves spot and volatility TOGETHER and advances time. The
    joint move is the point: in a crash, a long put gains on delta and gains
    again on vega, while a short put loses twice over. A grid that varies
    spot and vol independently hides that correlation.
    """
    scenarios = scenarios or STRESS_SCENARIOS
    base = portfolio.entry_cost() if relative_to_entry else portfolio.value()

    rows = []
    for name, (ds, dv, days) in scenarios.items():
        S = portfolio.spot * (1 + ds)
        val = portfolio.value(S, dv, days / 365.0)
        rows.append({
            "scenario": name,
            "spot_move_pct": ds * 100,
            "vol_move_pts": dv * 100,
            "days": days,
            "new_spot": S,
            "value": val,
            "pnl": val - base,
            "pnl_pct_of_premium": (val - base) / abs(base) * 100 if base else np.nan,
        })

    df = (pd.DataFrame(rows)
          .sort_values("pnl")
          .reset_index(drop=True))

    # Flag scenarios where the loss has hit the structural floor. A debit
    # spread or long option cannot lose more than the premium paid, so
    # several scenarios tie at exactly that figure. That is the position
    # working as designed, not a defect in the calculation.
    max_loss = -abs(base) if base > 0 else -np.inf
    df["at_max_loss"] = np.isclose(df["pnl"], max_loss, rtol=1e-9)

    return df


def worst_scenarios(portfolio, n=5, scenarios=None):
    """
    The n largest LOSSES, or fewer if the book has fewer losing scenarios.

    Taking head(n) of the sorted table is misleading for a long-premium book:
    most scenarios are gains, so the head fills with profits under a "worst
    case" heading. Filter to losses first.
    """
    df = stress_scenarios(portfolio, scenarios)
    losses = df[df["pnl"] < 0]
    if losses.empty:
        return df.head(n).assign(note="no losing scenario in the set")
    return losses.head(n)


# ----------------------------------------------------------------------
# Value at Risk
# ----------------------------------------------------------------------

def _var_es(pnl, confidences=(0.95, 0.99)):
    """VaR and ES from a P&L sample. Both reported as positive loss numbers."""
    out = {}
    for c in confidences:
        var = -np.percentile(pnl, (1 - c) * 100)
        tail = pnl[pnl <= -var]
        es = -tail.mean() if len(tail) else var
        out[f"VaR_{c:.0%}"] = var
        out[f"ES_{c:.0%}"] = es
    return out


def historical_var(portfolio, returns, horizon_days=1, confidences=(0.95, 0.99),
                   full_reprice=True):
    """
    Historical simulation: apply past returns as shocks, revalue fully.

    Full revaluation is essential for options. Approximating with delta
    defeats the purpose -- the whole reason an option book needs its own risk
    treatment is that its P&L is not linear in the underlying.

    returns should be simple daily returns of the underlying.
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    if horizon_days > 1:
        # Overlapping horizon-day returns
        cum = np.array([np.prod(1 + returns[i:i + horizon_days]) - 1
                        for i in range(len(returns) - horizon_days + 1)])
        returns = cum

    base = portfolio.value()
    decay = horizon_days / 365.0

    if full_reprice:
        pnl = np.array([portfolio.value(portfolio.spot * (1 + rt),
                                        0.0, decay) - base
                        for rt in returns])
    else:
        d = portfolio.greeks()["delta"]
        pnl = d * portfolio.spot * returns

    res = _var_es(pnl, confidences)
    res.update({"method": "historical", "n_scenarios": len(returns),
                "horizon_days": horizon_days})
    return res, pnl


def parametric_var(portfolio, daily_vol, horizon_days=1,
                   confidences=(0.95, 0.99), order="delta"):
    """
    Parametric VaR under a normal return assumption.

    order='delta'       : linear approximation. P&L = delta * S * return.
    order='delta_gamma' : adds 0.5 * gamma * (S*return)^2.

    The delta-normal number is what a naive risk system reports. For a book
    with meaningful gamma it is wrong, and the SIGN of the error follows the
    sign of gamma: short gamma means convex losses that a linear model cannot
    see, so risk is understated.
    """
    from scipy.stats import norm

    g = portfolio.greeks()
    S = portfolio.spot
    sigma_h = daily_vol * np.sqrt(horizon_days)

    out = {}
    for c in confidences:
        z = norm.ppf(c)
        move = z * sigma_h * S

        if order == "delta":
            loss = abs(g["delta"]) * move
        else:
            # Quadratic P&L: dV = delta*dS + 0.5*gamma*dS^2.
            # Evaluating only the two endpoints is wrong. For a long-gamma
            # book the parabola opens upward and both endpoints may show
            # gains, which would give a negative VaR; the worst case sits at
            # the vertex, dS = -delta/gamma, when that falls inside the range.
            # Scan the interval instead, and floor at zero.
            dS = np.linspace(-move, move, 401)
            pnl = g["delta"] * dS + 0.5 * g["gamma"] * dS ** 2
            loss = max(-pnl.min(), 0.0)

        out[f"VaR_{c:.0%}"] = loss
        # Normal ES has a closed form: sigma * phi(z) / (1 - c)
        es_mult = norm.pdf(z) / (1 - c)
        out[f"ES_{c:.0%}"] = loss / z * es_mult if z else loss

    out.update({"method": f"parametric_{order}", "horizon_days": horizon_days})
    return out


def monte_carlo_var(portfolio, daily_vol, horizon_days=1, n_sims=50_000,
                    confidences=(0.95, 0.99), vol_of_vol=0.0, seed=42):
    """
    Monte Carlo VaR with full revaluation.

    vol_of_vol > 0 shocks implied volatility alongside spot, with a negative
    correlation to the spot move. That correlation is the empirical leverage
    effect: equity markets fall and implied vol rises together. Ignoring it
    understates the risk of short-vega positions.
    """
    rng = np.random.default_rng(seed)
    S = portfolio.spot
    h = horizon_days / TRADING_DAYS * TRADING_DAYS  # keep in days
    sigma_h = daily_vol * np.sqrt(horizon_days)

    z = rng.standard_normal(n_sims)
    returns = np.exp(-0.5 * sigma_h ** 2 + sigma_h * z) - 1

    if vol_of_vol > 0:
        # leverage effect: spot down -> vol up
        vol_shocks = -0.7 * z * vol_of_vol + \
            rng.standard_normal(n_sims) * vol_of_vol * np.sqrt(1 - 0.49)
    else:
        vol_shocks = np.zeros(n_sims)

    base = portfolio.value()
    decay = horizon_days / 365.0
    pnl = np.array([portfolio.value(S * (1 + rt), dv, decay) - base
                    for rt, dv in zip(returns, vol_shocks)])

    res = _var_es(pnl, confidences)
    res.update({"method": "monte_carlo", "n_scenarios": n_sims,
                "horizon_days": horizon_days})
    return res, pnl


def var_comparison(portfolio, returns=None, daily_vol=None, horizon_days=1,
                   confidences=(0.95, 0.99), n_sims=20_000, verbose=True):
    """
    Run all four methodologies side by side.

    The table is the deliverable. Reporting one VaR number invites the
    question "which method?"; reporting four and explaining the spread
    demonstrates that the limitations are understood.
    """
    if daily_vol is None:
        if returns is None:
            raise ValueError("need either returns or daily_vol")
        daily_vol = float(np.std(returns))

    rows = []

    if returns is not None:
        hist, _ = historical_var(portfolio, returns, horizon_days, confidences)
        rows.append(hist)

    rows.append(parametric_var(portfolio, daily_vol, horizon_days,
                               confidences, order="delta"))
    rows.append(parametric_var(portfolio, daily_vol, horizon_days,
                               confidences, order="delta_gamma"))

    mc, _ = monte_carlo_var(portfolio, daily_vol, horizon_days,
                            n_sims, confidences)
    rows.append(mc)

    tbl = pd.DataFrame(rows)
    cols = ["method"] + [c for c in tbl.columns if c.startswith(("VaR", "ES"))]
    tbl = tbl[cols]

    if verbose:
        g = portfolio.greeks()
        print(f"\n{portfolio.name}: delta {g['delta']:,.1f}  "
              f"gamma {g['gamma']:.4f}  vega {g['vega']:,.1f}  "
              f"theta {g['theta']:,.1f}")
        print(f"{horizon_days}-day VaR / ES (positive = loss):")
        print(tbl.to_string(index=False, float_format=lambda x: f"{x:,.0f}"))

        if len(tbl) >= 2:
            dn = tbl[tbl["method"] == "parametric_delta"]
            hs = tbl[tbl["method"] == "historical"]
            if len(dn) and len(hs):
                a = dn["VaR_99%"].iloc[0]
                b = hs["VaR_99%"].iloc[0]
                direction = "UNDERSTATES" if a < b else "OVERSTATES"
                sign = "short" if g["gamma"] < 0 else "long"
                print(f"\n  Delta-normal {direction} the historical 99% VaR "
                      f"by {abs(a-b)/b*100:.0f}%.")
                print(f"  The book is {sign} gamma ({g['gamma']:+.4f}), so its "
                      f"P&L is {'concave' if g['gamma'] < 0 else 'convex'} in "
                      f"spot -- a linear model cannot see that curvature.")

    return tbl


def kupiec_pof_test(breaches, n_obs, confidence=0.99):
    """
    Kupiec proportion-of-failures test for VaR backtesting.

    A 99% VaR should be breached on about 1% of days. Too many breaches means
    the model understates risk; far too few means it is wasting capital. The
    test statistic is asymptotically chi-squared with one degree of freedom,
    so the 5% critical value is 3.84.
    """
    from scipy.stats import chi2

    p = 1 - confidence
    x = breaches
    n = n_obs
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    else:
        lr = -2 * (np.log((1 - p) ** (n - x) * p ** x)
                   - np.log((1 - x / n) ** (n - x) * (x / n) ** x))
    p_value = 1 - chi2.cdf(lr, df=1)
    return {
        "breaches": x,
        "expected": n * p,
        "n_obs": n,
        "breach_rate": x / n,
        "LR_stat": lr,
        "p_value": p_value,
        "reject_model": p_value < 0.05,
    }


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------

def backtest_var(portfolio, returns, window=250, confidence=0.99,
                 method="historical", verbose=True):
    """
    Rolling one-day VaR against realised P&L.

    At each step, VaR is estimated from the preceding `window` returns only
    -- no look-ahead -- and compared with the next day's actual revaluation
    P&L. A breach is a day where the loss exceeded the forecast.

    This is the part most projects skip, and it is what a market-risk team
    does every morning. A model that has never been backtested is an
    assertion, not a measurement.
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    if len(returns) <= window:
        raise ValueError(f"need more than {window} returns, got {len(returns)}")

    base = portfolio.value()
    rows = []

    for t in range(window, len(returns)):
        past = returns[t - window:t]

        if method == "historical":
            pnl_dist = np.array([portfolio.value(portfolio.spot * (1 + rt),
                                                 0.0, 1 / 365) - base
                                 for rt in past])
            var = -np.percentile(pnl_dist, (1 - confidence) * 100)
        else:
            res = parametric_var(portfolio, float(np.std(past)), 1,
                                 (confidence,), order=method)
            var = res[f"VaR_{confidence:.0%}"]

        actual = portfolio.value(portfolio.spot * (1 + returns[t]),
                                 0.0, 1 / 365) - base
        rows.append({"t": t, "return": returns[t], "var": var,
                     "pnl": actual, "breach": actual < -var})

    bt = pd.DataFrame(rows)
    test = kupiec_pof_test(int(bt["breach"].sum()), len(bt), confidence)

    if verbose:
        print(f"\nVaR backtest ({method}, {confidence:.0%}, "
              f"{window}-day window, {len(bt)} test days):")
        print(f"  breaches {test['breaches']} vs {test['expected']:.1f} expected "
              f"({test['breach_rate']*100:.2f}% vs {(1-confidence)*100:.0f}%)")
        print(f"  Kupiec LR = {test['LR_stat']:.2f}, p = {test['p_value']:.4f} "
              f"-> {'REJECT model' if test['reject_model'] else 'model accepted'}")

    return bt, test


def demo_portfolios(spot, T, atm_iv):
    """Three books with deliberately different gamma signs."""
    k = round(spot / 50) * 50
    return {
        "long_straddle": Portfolio([
            Position(k, T, "call", 1, atm_iv, label="+1 ATM C"),
            Position(k, T, "put", 1, atm_iv, label="+1 ATM P"),
        ], spot, name="long straddle (long gamma)"),

        "short_strangle": Portfolio([
            Position(k * 1.03, T, "call", -1, atm_iv * 0.95, label="-1 3% OTM C"),
            Position(k * 0.97, T, "put", -1, atm_iv * 1.15, label="-1 3% OTM P"),
        ], spot, name="short strangle (short gamma)"),

        "put_spread": Portfolio([
            Position(k * 0.98, T, "put", 1, atm_iv * 1.05, label="+1 2% OTM P"),
            Position(k * 0.94, T, "put", -1, atm_iv * 1.20, label="-1 6% OTM P"),
        ], spot, name="put debit spread"),
    }


if __name__ == "__main__":
    SPOT, T, ATM_IV = 24334.3, 0.0628, 0.134
    DAILY_VOL = ATM_IV / np.sqrt(TRADING_DAYS)

    # Synthetic return history with fat tails, standing in for NIFTY dailies
    rng = np.random.default_rng(7)
    normal = rng.standard_normal(480) * DAILY_VOL
    jumps = rng.standard_normal(20) * DAILY_VOL * 4
    hist_returns = np.concatenate([normal, jumps])
    rng.shuffle(hist_returns)

    books = demo_portfolios(SPOT, T, ATM_IV)

    for key, pf in books.items():
        print("=" * 72)
        print(pf)
        print(pf.summary().to_string(float_format=lambda x: f"{x:,.2f}"))

        st = worst_scenarios(pf, n=5)
        n_loss = (stress_scenarios(pf)["pnl"] < 0).sum()
        print(f"\nWorst scenarios ({n_loss} of {len(STRESS_SCENARIOS)} "
              f"are losses):")
        cols = ["scenario", "spot_move_pct", "vol_move_pts", "pnl"]
        if "at_max_loss" in st.columns and st["at_max_loss"].any():
            cols.append("at_max_loss")
        print(st[cols].to_string(index=False,
                                 float_format=lambda x: f"{x:,.1f}"))
        if "at_max_loss" in st.columns and st["at_max_loss"].any():
            print("    at_max_loss: premium fully lost; the structure caps "
                  "downside there.")

        var_comparison(pf, returns=hist_returns, daily_vol=DAILY_VOL)

        if key == "short_strangle":
            backtest_var(pf, hist_returns, window=250, confidence=0.99)
        print()

    print("=" * 72)
    print("Scenario grid, short strangle (rows = vol points, cols = spot):")
    print(scenario_grid(books["short_strangle"],
                        spot_shocks=np.linspace(-0.10, 0.10, 7),
                        vol_shocks=np.linspace(-0.05, 0.10, 4))
          .to_string(float_format=lambda x: f"{x:,.0f}"))