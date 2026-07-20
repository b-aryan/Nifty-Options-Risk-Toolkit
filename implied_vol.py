"""
Implied Volatility Solver using Brent's Root-Finding Method.

Black-Scholes maps volatility to price. Volatility is the only input that
cannot be observed, so it is recovered by inverting the pricing formula
numerically against the market price.

Brent's method is used rather than Newton-Raphson: Newton converges faster
but divides by vega, which collapses toward zero for deep ITM/OTM contracts
and short tenors -- precisely the contracts in the wings of the smile. Brent
is bracketed and derivative-free, so it cannot diverge once a sign change
is established.

Two rejection criteria are applied before and after the solve:

  1. No-arbitrage bounds. A price outside them admits arbitrage and has no
     implied volatility.
  2. A vega floor. A root can exist yet be meaningless: where vega is near
     zero the price barely responds to volatility, so a one-tick change in
     the quote swings implied vol by tens of points. The number is not
     identifiable from the data and is rejected rather than published.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from pricing import bs_price, black_scholes_engine

VOL_LO = 1e-5         # 0.001% vol
VOL_HI = 5.0          # 500% vol; nothing legitimate sits above this
XTOL = 1e-8           # Brent converges superlinearly, so precision is cheap

# Vega below this (price change per 1 vol point, matching pricing.py's
# convention) means implied vol is dominated by tick noise.
MIN_VEGA = 0.10


def check_arbitrage_bounds(S, K, T, r, q, market_price, option_type):
    """
    Validate a market price against fundamental no-arbitrage constraints.

        call:  max(S e^-qT - K e^-rT, 0)  <  C  <  S e^-qT
        put:   max(K e^-rT - S e^-qT, 0)  <  P  <  K e^-rT

    The lower bound is the discounted forward intrinsic, not spot intrinsic.
    Bounds are strict: a price exactly at intrinsic has no time value, so
    there is nothing to imply volatility from and Brent would simply return
    the lower edge of the bracket.

    Returns (is_valid, reason).
    """
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)

    if option_type == "call":
        lower_bound = max(S * disc_q - K * disc_r, 0.0)
        upper_bound = S * disc_q
    else:
        lower_bound = max(K * disc_r - S * disc_q, 0.0)
        upper_bound = K * disc_r

    if market_price <= lower_bound:
        return False, "at/below intrinsic"
    if market_price >= upper_bound:
        return False, "above upper bound"
    return True, "ok"


def invert_iv_brent(S, K, T, r, q, market_price, option_type,
                    lo=VOL_LO, hi=VOL_HI, xtol=XTOL,
                    min_vega=MIN_VEGA, return_reason=False):
    """
    Implied volatility for a single contract.

    Returns np.nan (never raises) when no usable solution exists, so a whole
    chain can be processed and the failures counted. With return_reason=True
    returns (iv, reason); the reason breakdown is diagnostic in its own right,
    since a well-behaved chain should fail only in the wings.
    """
    # 1. Invalid or missing quotes
    if not np.isfinite(market_price) or market_price <= 0:
        return (np.nan, "non-positive price") if return_reason else np.nan
    if not np.isfinite(T) or T <= 0:
        return (np.nan, "expired") if return_reason else np.nan

    # 2. No-arbitrage boundaries
    valid, reason = check_arbitrage_bounds(S, K, T, r, q,
                                           market_price, option_type)
    if not valid:
        return (np.nan, reason) if return_reason else np.nan

    # 3. Objective: BSM price(sigma) - market price = 0.
    #    Price is monotonically increasing in sigma, so a sign change over
    #    [lo, hi] guarantees a unique root.
    def objective_func(sigma):
        return bs_price(S, K, T, r, sigma, q, option_type) - market_price

    try:
        f_lo, f_hi = objective_func(lo), objective_func(hi)
    except Exception:
        return (np.nan, "pricing error") if return_reason else np.nan

    if f_lo > 0:
        return (np.nan, "below zero-vol price") if return_reason else np.nan
    if f_hi < 0:
        return (np.nan, f"needs vol > {hi:.0%}") if return_reason else np.nan

    # 4. Bounded root-finding
    try:
        iv = brentq(objective_func, a=lo, b=hi, xtol=xtol, maxiter=200)
    except (ValueError, RuntimeError) as e:
        return (np.nan, f"brentq failed: {type(e).__name__}") if return_reason else np.nan

    # 5. Identifiability: reject roots the data cannot pin down
    if min_vega is not None:
        vega = black_scholes_engine(S, K, T, r, iv, q, option_type)["vega"]
        if vega < min_vega:
            reason = f"vega {vega:.4f} below {min_vega}"
            return (np.nan, reason) if return_reason else np.nan

    return (iv, "ok") if return_reason else iv


def compute_chain_iv(df, price_col="midPrice", min_vega=MIN_VEGA,
                     drop_failed=False, verbose=True):
    """
    Add inverted implied volatility to a cleaned option chain.

    Adds columns:
        iv           implied volatility as a decimal (0.145 = 14.5%)
        computed_iv  the same in percent, matching NSE's convention
        iv_reason    'ok', or why inversion failed
        iv_error     computed_iv - nse_iv, the validation column

    Failed rows are retained with NaN by default. Keeping them preserves the
    information about which strikes failed and why; filter at plot time.

    NSE publishes its own impliedVolatility per contract. Recovering it to
    within roughly the bid-ask half-width is the check that this solver is
    correct.
    """
    df = df.copy()

    results = [
        invert_iv_brent(row["spot"], row["strike"], row["T"], row["r"],
                        row["q"], row[price_col], row["type"],
                        min_vega=min_vega, return_reason=True)
        for _, row in df.iterrows()
    ]

    df["iv"] = [r[0] for r in results]
    df["iv_reason"] = [r[1] for r in results]
    df["computed_iv"] = df["iv"] * 100.0

    if "nse_iv" in df.columns:
        # NSE reports 0 where it could not invert; treat that as missing.
        df["iv_error"] = df["computed_iv"] - df["nse_iv"].replace(0.0, np.nan)

    if verbose:
        n_ok = df["iv"].notna().sum()
        print(f"compute_chain_iv: inverted {n_ok}/{len(df)} contracts")
        failed = df.loc[df["iv"].isna(), "iv_reason"]
        if len(failed):
            print("  failures by reason:")
            for reason, count in failed.value_counts().items():
                print(f"      {count:4d}  {reason}")
        if "iv_error" in df.columns:
            err = df["iv_error"].dropna()
            if len(err):
                print(f"  vs NSE published IV over {len(err)} contracts: "
                      f"mean abs {err.abs().mean():.3f}, "
                      f"median abs {err.abs().median():.3f}, "
                      f"max abs {err.abs().max():.3f} vol points")

    if drop_failed:
        df = df.dropna(subset=["iv"]).reset_index(drop=True)
    return df


def otm_only(df):
    """
    Keep out-of-the-money contracts: puts below spot, calls above.

    On an index chain the ITM side is thinly quoted, and its stale prices
    produce a spiky, unusable smile. Standard practice is to build the smile
    from OTM options on both wings, which are the liquid ones.
    """
    spot = df["spot"].iloc[0]
    return df[((df["type"] == "put") & (df["strike"] < spot))
              | ((df["type"] == "call") & (df["strike"] >= spot))].copy()


def build_smile(df, min_volume=0, min_oi=0, max_spread_ratio=None):
    """Reduce a chain to a clean OTM smile with successful inversions only."""
    s = otm_only(df)
    s = s[s["iv"].notna()]
    if min_volume:
        s = s[s["volume"] >= min_volume]
    if min_oi:
        s = s[s["openInterest"] >= min_oi]
    if max_spread_ratio is not None:
        s = s[s["spread_ratio"].isna() | (s["spread_ratio"] <= max_spread_ratio)]
    return s.sort_values("strike").reset_index(drop=True)


def smile_stats(smile):
    """
    Summarise smile shape: ATM level, skew slope, and wing IVs.

    Skew is the least-squares slope of IV in log-moneyness over
    |log(K/S)| < 0.05. For equity indices it is reliably negative --
    downside puts imply higher volatility than upside calls. Black-Scholes
    assumes a single constant volatility across all strikes, which would
    imply a flat line; the observed slope is the direct empirical
    contradiction of that assumption.
    """
    if len(smile) < 3:
        return {}

    m = smile["log_moneyness"].values
    iv = smile["iv"].values

    atm_idx = int(np.argmin(np.abs(m)))
    near = np.abs(m) < 0.05
    slope = float(np.polyfit(m[near], iv[near], 1)[0]) if near.sum() >= 3 else np.nan

    stats = {
        "n_contracts": len(smile),
        "T_years": round(float(smile["T"].iloc[0]), 5),
        "days_to_expiry": round(float(smile["T"].iloc[0]) * 365, 1),
        "atm_strike": float(smile["strike"].iloc[atm_idx]),
        "atm_iv_pct": round(float(iv[atm_idx] * 100), 3),
        "skew_slope": round(slope, 4),
        "put_wing_iv_pct": round(float(iv[m.argmin()] * 100), 3),
        "call_wing_iv_pct": round(float(iv[m.argmax()] * 100), 3),
        "moneyness_range": (round(float(m.min()), 4), round(float(m.max()), 4)),
    }
    stats["wing_spread_pts"] = round(
        stats["put_wing_iv_pct"] - stats["call_wing_iv_pct"], 3)
    return stats


def plot_smile(smile, title=None):
    """Plotly figure: implied volatility against log-moneyness, calls vs puts."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for opt_type, colour in (("put", "#d62728"), ("call", "#1f77b4")):
        sub = smile[smile["type"] == opt_type]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["log_moneyness"], y=sub["computed_iv"],
            mode="markers+lines", name=f"OTM {opt_type}s",
            marker=dict(size=7, color=colour),
            customdata=np.stack([sub["strike"], sub["midPrice"],
                                 sub["volume"], sub["openInterest"]], axis=-1),
            hovertemplate=("K=%{customdata[0]:.0f}<br>IV=%{y:.2f}%<br>"
                           "mid=%{customdata[1]:.2f}<br>"
                           "vol=%{customdata[2]:,.0f}  OI=%{customdata[3]:,.0f}"
                           "<extra></extra>"),
        ))

    ref = smile[smile.get("nse_iv", pd.Series(dtype=float)) > 0] \
        if "nse_iv" in smile.columns else pd.DataFrame()
    if not ref.empty:
        fig.add_trace(go.Scatter(
            x=ref["log_moneyness"], y=ref["nse_iv"],
            mode="markers", name="NSE published IV",
            marker=dict(size=5, symbol="x", color="#888"),
        ))

    fig.add_vline(x=0, line_dash="dot", line_color="#aaa",
                  annotation_text="ATM")

    T = smile["T"].iloc[0]
    fig.update_layout(
        title=title or f"NIFTY volatility smile — {T*365:.0f} days to expiry",
        xaxis_title="log-moneyness  log(K/S)",
        yaxis_title="implied volatility (%)",
        hovermode="closest", template="plotly_white", height=520,
    )
    return fig


def add_greeks(df):
    """Attach Greeks evaluated at each contract's own implied volatility."""
    df = df.copy()
    keys = ("delta", "gamma", "vega", "theta", "rho")
    out = {k: [] for k in keys}
    for _, row in df.iterrows():
        if not np.isfinite(row["iv"]):
            for k in keys:
                out[k].append(np.nan)
            continue
        g = black_scholes_engine(row["spot"], row["strike"], row["T"],
                                 row["r"], row["iv"], row["q"], row["type"])
        for k in keys:
            out[k].append(g[k])
    for k, v in out.items():
        df[k] = v
    return df


if __name__ == "__main__":
    from data import load_clean_chain, pick_expiry

    expiry = pick_expiry("NIFTY", min_days=21)
    df, spot = load_clean_chain("NIFTY", expiry=expiry,
                                moneyness_cap=0.15, max_spread_ratio=0.8)

    print(f"\nSpot {spot}, expiry {expiry}, {len(df)} contracts\n")
    df = compute_chain_iv(df)

    smile = build_smile(df)
    print(f"\nSmile built from {len(smile)} OTM contracts")

    stats = smile_stats(smile)
    print("\nSmile shape:")
    for k, v in stats.items():
        print(f"    {k:20} {v}")

    if isinstance(stats.get("skew_slope"), float) and stats["skew_slope"] < 0:
        print("\n  Negative skew: downside puts imply higher volatility than")
        print("  upside calls. Black-Scholes assumes one constant volatility")
        print("  across all strikes, which would give a flat line.")

    cols = ["strike", "type", "midPrice", "computed_iv", "nse_iv",
            "iv_error", "volume", "log_moneyness"]
    print(f"\n{smile[cols].to_string(index=False)}")

    try:
        plot_smile(smile).write_html("smile.html")
        print("\nWrote smile.html")
    except ImportError:
        print("\n(plotly not installed; skipping chart)")