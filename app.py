"""
Streamlit front end for the Black-Scholes risk and pricing toolkit.

Run with:   streamlit run app.py

Four tabs:
    Pricer   - single-contract price and Greeks, with sensitivity curves
    Smile    - live NSE chain, IV inversion, smile against NSE's published IV
    Forward  - put-call parity calibration and the liquidity sweep
    Risk     - portfolio builder, scenario grid, stress tests, VaR comparison

Network calls are cached with a five-minute TTL. Without that, every slider
move re-hits NSE and the WAF starts refusing requests.
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from pricing import black_scholes_engine, bs_price
from data import load_clean_chain, fetch_expiries, pick_expiry
from implied_vol import (compute_chain_iv, build_smile, smile_stats,
                         plot_smile, invert_iv_brent, add_greeks)
from forward import (calibrate_forward, calibrate_forward_fixed_rate,
                     apply_forward, parity_diagnostics, compare_calibrations,
                     volume_filter_sweep, best_volume_threshold)
from risk import (Portfolio, Position, scenario_grid, stress_scenarios,
                  worst_scenarios, var_comparison, backtest_var,
                  STRESS_SCENARIOS, TRADING_DAYS)

st.set_page_config(page_title="BS Risk Toolkit", layout="wide")

GREEK_HELP = {
    "delta": "Price change per 1 unit move in spot",
    "gamma": "Delta change per 1 unit move in spot",
    "vega": "Price change per 1 volatility POINT (20% -> 21%)",
    "theta": "Price change per CALENDAR DAY",
    "rho": "Price change per 1 PERCENTAGE POINT of the rate",
}


# ----------------------------------------------------------------------
# Cached data access
# ----------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def cached_expiries(symbol):
    return fetch_expiries(symbol)


@st.cache_data(ttl=300, show_spinner=False)
def cached_chain(symbol, expiry, moneyness_cap, max_spread_ratio):
    df, spot = load_clean_chain(symbol, expiry=expiry,
                                moneyness_cap=moneyness_cap,
                                max_spread_ratio=max_spread_ratio)
    return df, spot


@st.cache_data(ttl=300, show_spinner=False)
def cached_priced_chain(symbol, expiry, moneyness_cap, max_spread_ratio,
                        min_vol_calib, use_calibration):
    """Fetch, calibrate the forward, and invert implied vols."""
    df, spot = cached_chain(symbol, expiry, moneyness_cap, max_spread_ratio)
    cal = None
    if use_calibration:
        cal = calibrate_forward_fixed_rate(df, r_assumed=0.065,
                                           min_volume=min_vol_calib,
                                           verbose=False)
        if cal.get("ok"):
            df = apply_forward(df, cal)
    priced = compute_chain_iv(df, verbose=False)
    return priced, spot, cal


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------

st.sidebar.title("Market data")
symbol = st.sidebar.selectbox("Symbol", ["NIFTY", "BANKNIFTY", "FINNIFTY"])

try:
    expiries = cached_expiries(symbol)
except Exception as e:
    st.sidebar.error(f"Could not load expiries: {e}")
    expiries = []

if expiries:
    default_idx = next((i for i, e in enumerate(expiries)
                        if (pd.to_datetime(e, dayfirst=True)
                            - pd.Timestamp.now()).days >= 21), 0)
    expiry = st.sidebar.selectbox("Expiry", expiries, index=default_idx,
                                  help="Nearest weekly expiries are mostly "
                                       "intrinsic; IV inversion is "
                                       "ill-conditioned there.")
else:
    expiry = None

st.sidebar.markdown("---")
st.sidebar.subheader("Chain filters")
moneyness_cap = st.sidebar.slider("Moneyness cap  |log(K/S)|", 0.05, 0.30, 0.15, 0.01)
max_spread = st.sidebar.slider("Max relative spread", 0.1, 1.5, 0.8, 0.05,
                               help="(ask - bid) / mid. Wider quotes are "
                                    "stale and distort the smile.")

st.sidebar.markdown("---")
st.sidebar.subheader("Forward calibration")
use_calibration = st.sidebar.checkbox("Calibrate forward from parity", value=True,
                                      help="Recover F from C - P = D(F - K) "
                                           "instead of assuming r and q.")
min_vol_calib = st.sidebar.number_input("Min volume for calibration pairs",
                                        0, 5000, 50, 25)

st.title("Black-Scholes Risk & Pricing Toolkit")

tab_pricer, tab_smile, tab_forward, tab_risk = st.tabs(
    ["Pricer", "Smile", "Forward", "Risk"])


# ----------------------------------------------------------------------
# Tab 1 - Pricer
# ----------------------------------------------------------------------

with tab_pricer:
    st.subheader("Single contract")

    c1, c2, c3 = st.columns(3)
    with c1:
        S = st.number_input("Spot  S", value=24334.30, step=50.0)
        K = st.number_input("Strike  K", value=24350.0, step=50.0)
    with c2:
        days = st.number_input("Days to expiry", value=22.0, step=1.0, min_value=0.0)
        sigma = st.number_input("Volatility  σ (%)", value=13.4, step=0.5) / 100
    with c3:
        r_in = st.number_input("Rate  r (%)", value=6.5, step=0.25) / 100
        q_in = st.number_input("Dividend yield  q (%)", value=1.2, step=0.1) / 100

    T = max(days / 365.0, 1e-8)

    call = black_scholes_engine(S, K, T, r_in, sigma, q_in, "call")
    put = black_scholes_engine(S, K, T, r_in, sigma, q_in, "put")

    m1, m2 = st.columns(2)
    m1.metric("Call price", f"{call['price']:,.2f}")
    m2.metric("Put price", f"{put['price']:,.2f}")

    greeks = pd.DataFrame({
        "call": {k: call[k] for k in GREEK_HELP},
        "put": {k: put[k] for k in GREEK_HELP},
        "meaning": GREEK_HELP,
    })
    st.dataframe(greeks, width="stretch")

    parity_lhs = call["price"] - put["price"]
    parity_rhs = S * np.exp(-q_in * T) - K * np.exp(-r_in * T)
    st.caption(f"Put-call parity check:  C − P = {parity_lhs:,.4f}   "
               f"S·e^(−qT) − K·e^(−rT) = {parity_rhs:,.4f}   "
               f"(difference {abs(parity_lhs - parity_rhs):.2e})")

    st.markdown("---")
    st.subheader("Sensitivity")

    which = st.radio("Vary", ["Spot", "Volatility", "Time"], horizontal=True)
    opt_type = st.radio("Option", ["call", "put"], horizontal=True)

    if which == "Spot":
        xs = np.linspace(S * 0.85, S * 1.15, 120)
        prices = bs_price(xs, K, T, r_in, sigma, q_in, opt_type)
        g = black_scholes_engine(xs, K, T, r_in, sigma, q_in, opt_type)
        xlab = "spot"
    elif which == "Volatility":
        xs = np.linspace(0.02, 0.80, 120)
        prices = bs_price(S, K, T, r_in, xs, q_in, opt_type)
        g = black_scholes_engine(S, K, T, r_in, xs, q_in, opt_type)
        xlab = "volatility"
    else:
        xs = np.linspace(1e-4, max(T * 3, 0.5), 120)
        prices = bs_price(S, K, xs, r_in, sigma, q_in, opt_type)
        g = black_scholes_engine(S, K, xs, r_in, sigma, q_in, opt_type)
        xlab = "years to expiry"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=prices, name="price", line=dict(width=2.5)))
    fig.add_trace(go.Scatter(x=xs, y=g["delta"], name="delta", yaxis="y2",
                             line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=xs, y=g["vega"], name="vega", yaxis="y2",
                             line=dict(dash="dash")))
    fig.update_layout(
        xaxis_title=xlab, yaxis_title="price",
        yaxis2=dict(title="delta / vega", overlaying="y", side="right"),
        template="plotly_white", height=420, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------
# Tab 2 - Smile
# ----------------------------------------------------------------------

with tab_smile:
    if not expiry:
        st.warning("No expiry available. Check the connection to NSE.")
    else:
        try:
            priced, spot, cal = cached_priced_chain(
                symbol, expiry, moneyness_cap, max_spread,
                min_vol_calib, use_calibration)
        except Exception as e:
            st.error(f"Could not load chain: {e}")
            priced = None

        if priced is not None and len(priced):
            smile = build_smile(priced)
            stats = smile_stats(smile)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Spot", f"{spot:,.2f}")
            k2.metric("ATM IV", f"{stats.get('atm_iv_pct', float('nan')):.2f}%")
            k3.metric("Skew slope", f"{stats.get('skew_slope', float('nan')):.3f}")
            k4.metric("Wing spread", f"{stats.get('wing_spread_pts', float('nan')):.2f} pts")

            st.plotly_chart(plot_smile(smile), width="stretch")

            if stats.get("skew_slope", 0) < 0:
                st.info(
                    f"**Negative skew ({stats['skew_slope']:.3f}).** Downside puts "
                    f"imply {stats['put_wing_iv_pct']:.1f}% against "
                    f"{stats['call_wing_iv_pct']:.1f}% for upside calls. "
                    "Black-Scholes assumes one volatility across all strikes, which "
                    "would give a flat line. The market's risk-neutral density is "
                    "left-skewed relative to lognormal.")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Inversion quality**")
                n_ok = priced["iv"].notna().sum()
                st.write(f"Inverted {n_ok} of {len(priced)} contracts")
                fails = priced.loc[priced["iv"].isna(), "iv_reason"].value_counts()
                if len(fails):
                    st.dataframe(fails.rename("count"), width="stretch")
                else:
                    st.caption("No rejections.")
            with c2:
                st.markdown("**Against NSE's published IV**")
                if "iv_error" in priced.columns:
                    err = priced["iv_error"].dropna()
                    if len(err):
                        st.write(f"Mean absolute error: **{err.abs().mean():.3f}** "
                                 f"vol points over {len(err)} contracts")
                        st.write(f"Median: {err.abs().median():.3f}, "
                                 f"max: {err.abs().max():.3f}")
                        h = go.Figure(go.Histogram(x=err, nbinsx=30))
                        h.update_layout(template="plotly_white", height=240,
                                        xaxis_title="our IV − NSE IV (vol pts)",
                                        margin=dict(t=10, b=10))
                        st.plotly_chart(h, width="stretch")

            with st.expander("Smile data"):
                cols = ["strike", "type", "midPrice", "computed_iv", "nse_iv",
                        "iv_error", "volume", "openInterest", "log_moneyness"]
                st.dataframe(smile[[c for c in cols if c in smile.columns]],
                             width="stretch")


# ----------------------------------------------------------------------
# Tab 3 - Forward
# ----------------------------------------------------------------------

with tab_forward:
    st.subheader("Implied forward from put-call parity")
    st.caption("C(K) − P(K) = D·(F − K).  Parity is model-free, so the forward "
               "extracted here is not contaminated by the model being fitted.")

    if not expiry:
        st.warning("No expiry available.")
    else:
        try:
            raw_df, spot = cached_chain(symbol, expiry, moneyness_cap, max_spread)
        except Exception as e:
            st.error(f"Could not load chain: {e}")
            raw_df = None

        if raw_df is not None and len(raw_df):
            with st.spinner("Comparing calibration methods..."):
                tbl, free, fixed = compare_calibrations(
                    raw_df, r_assumed=0.065,
                    iv_fn=compute_chain_iv, verbose=False)

            st.markdown("**Method comparison** — lower parity gap is better")
            st.dataframe(tbl, width="stretch")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Free-fit D and F**")
                if free.get("ok"):
                    st.write(f"Forward: **{free['F']:,.2f}** "
                             f"(basis {free['basis']:+.2f}, {free['basis_pct']:+.3f}%)")
                    st.write(f"Implied rate: **{free['r_implied']*100:.2f}%**")
                    st.write(f"Per-strike spread: std {free['F_std']:.2f}")
                    if free["r_implied"] > 0.15 or free["r_implied"] < 0.0:
                        st.warning(
                            "The implied rate is not credible. In every call/put "
                            "pair one leg is ITM and thinly quoted; its stale mid "
                            "biases (C − P) against K, and that tilt is absorbed "
                            "by the regression slope, which is −D. The forward "
                            "itself remains accurate.")
            with c2:
                st.markdown("**Pinned rate, solve for F**")
                if fixed.get("ok"):
                    st.write(f"Forward: **{fixed['F']:,.2f}** "
                             f"(basis {fixed['basis']:+.2f}, {fixed['basis_pct']:+.3f}%)")
                    st.write(f"Rate pinned at {fixed['r_implied']*100:.2f}%")
                    st.write(f"Per-strike spread: std {fixed['F_std']:.2f}")
                    st.write(f"Implied carry q: {fixed['q_implied']*100:.2f}%")

            st.markdown("---")
            st.markdown("**Liquidity sweep** — does excluding thin strikes help?")
            with st.spinner("Sweeping volume thresholds..."):
                sweep = volume_filter_sweep(raw_df, iv_fn=compute_chain_iv,
                                            verbose=False)
            st.dataframe(sweep, width="stretch")

            valid = sweep[(~sweep["reverted"]) & sweep["gap_liquid"].notna()]
            if len(valid) > 1:
                a = valid["gap_liquid"].iloc[0]
                b = valid["gap_liquid"].min()
                st.success(
                    f"Parity gap over the strikes actually used falls from "
                    f"**{a:.3f}** to **{b:.3f}** vol points as thin pairs are "
                    f"excluded, while the gap over *all* strikes stays flat. "
                    f"Two separate problems: the forward was mis-specified, and "
                    f"independently some quotes are stale. Calibration fixes the "
                    f"first; nothing fixes the second.")

            cal_use = fixed if fixed.get("ok") else free
            if cal_use.get("ok"):
                final = compute_chain_iv(apply_forward(raw_df, cal_use),
                                         verbose=False)
                diag = parity_diagnostics(final, cal_use)
                if not diag.empty:
                    st.markdown("**Worst call/put disagreements**")
                    worst = diag.reindex(
                        diag["gap_pts"].abs().sort_values(ascending=False).index
                    ).head(8).copy()
                    vols = final.groupby("strike")["volume"].min().rename("min_leg_volume")
                    worst = worst.merge(vols, left_on="strike",
                                        right_index=True, how="left")
                    st.dataframe(worst, width="stretch")
                    st.caption(
                        f"Median contract volume across the chain: "
                        f"{final['volume'].median():,.0f}. Parity requires calls and "
                        f"puts at a strike to imply the same volatility, so any gap "
                        f"measures quote staleness rather than market structure.")


# ----------------------------------------------------------------------
# Tab 4 - Risk
# ----------------------------------------------------------------------

with tab_risk:
    st.subheader("Portfolio risk")

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        pf_spot = st.number_input("Spot", value=24334.30, step=50.0, key="rspot")
        pf_days = st.number_input("Days to expiry", value=22.0, step=1.0,
                                  min_value=0.5, key="rdays")
    with rc2:
        pf_iv = st.number_input("ATM IV (%)", value=13.4, step=0.5, key="riv") / 100
        lot = st.number_input("Lot size", value=75, step=25)
    with rc3:
        preset = st.selectbox("Preset book",
                              ["Long straddle", "Short strangle",
                               "Put debit spread", "Custom"])

    pf_T = pf_days / 365.0
    atm = round(pf_spot / 50) * 50

    if preset == "Long straddle":
        legs = [(atm, "call", 1, pf_iv), (atm, "put", 1, pf_iv)]
    elif preset == "Short strangle":
        legs = [(atm * 1.03, "call", -1, pf_iv * 0.95),
                (atm * 0.97, "put", -1, pf_iv * 1.15)]
    elif preset == "Put debit spread":
        legs = [(atm * 0.98, "put", 1, pf_iv * 1.05),
                (atm * 0.94, "put", -1, pf_iv * 1.20)]
    else:
        legs = []

    st.markdown("**Legs**")
    default_legs = pd.DataFrame(
        [{"strike": k, "type": t, "quantity": qn, "iv_pct": iv * 100}
         for k, t, qn, iv in legs]
        or [{"strike": float(atm), "type": "call", "quantity": 1.0,
             "iv_pct": pf_iv * 100}])

    edited = st.data_editor(
        default_legs, num_rows="dynamic", width="stretch",
        column_config={
            "type": st.column_config.SelectboxColumn(options=["call", "put"]),
            "quantity": st.column_config.NumberColumn(
                help="Signed: positive long, negative short"),
        })

    positions = []
    for _, row in edited.iterrows():
        if pd.isna(row["strike"]) or pd.isna(row["quantity"]):
            continue
        positions.append(Position(float(row["strike"]), pf_T, str(row["type"]),
                                  float(row["quantity"]),
                                  float(row["iv_pct"]) / 100, lot_size=int(lot)))

    if not positions:
        st.info("Add at least one leg.")
    else:
        pf = Portfolio(positions, pf_spot, name=preset)
        g = pf.greeks()

        m = st.columns(5)
        m[0].metric("Value", f"{pf.value():,.0f}")
        m[1].metric("Delta", f"{g['delta']:,.1f}")
        m[2].metric("Gamma", f"{g['gamma']:.4f}")
        m[3].metric("Vega", f"{g['vega']:,.0f}")
        m[4].metric("Theta", f"{g['theta']:,.0f}")

        st.markdown("---")
        st.markdown("**Scenario grid** — P&L against entry")

        sc1, sc2 = st.columns(2)
        spot_range = sc1.slider("Spot shock range (%)", 5, 40, 10, 5)
        vol_range = sc2.slider("Vol shock range (points)", 5, 30, 10, 5)

        grid = scenario_grid(
            pf,
            spot_shocks=np.linspace(-spot_range / 100, spot_range / 100, 9),
            vol_shocks=np.linspace(-vol_range / 100, vol_range / 100, 7))

        heat = go.Figure(go.Heatmap(
            z=grid.values, x=list(grid.columns), y=list(grid.index),
            colorscale="RdYlGn", zmid=0,
            hovertemplate="spot %{x}<br>vol %{y} pts<br>P&L %{z:,.0f}<extra></extra>"))
        heat.update_layout(xaxis_title="spot shock", yaxis_title="vol shock (pts)",
                           template="plotly_white", height=400)
        st.plotly_chart(heat, width="stretch")

        st.markdown("---")
        st.markdown("**Named stress scenarios**")
        st.caption("Each moves spot and volatility together. In an equity crash "
                   "the two are not independent, which a uniform grid cannot show.")

        full_stress = stress_scenarios(pf)
        n_loss = (full_stress["pnl"] < 0).sum()
        st.write(f"{n_loss} of {len(STRESS_SCENARIOS)} scenarios are losses.")
        st.dataframe(
            full_stress[["scenario", "spot_move_pct", "vol_move_pts", "days",
                         "pnl", "at_max_loss"]],
            width="stretch")

        st.markdown("---")
        st.markdown("**Value at Risk**")

        vc1, vc2 = st.columns(2)
        horizon = vc1.selectbox("Horizon (days)", [1, 5, 10], index=0)
        n_sims = vc2.select_slider("Monte Carlo paths",
                                   [5_000, 10_000, 20_000, 50_000], 20_000)

        daily_vol = pf_iv / np.sqrt(TRADING_DAYS)
        rng = np.random.default_rng(7)
        returns = np.concatenate([rng.standard_normal(480) * daily_vol,
                                  rng.standard_normal(20) * daily_vol * 4])
        rng.shuffle(returns)

        with st.spinner("Computing VaR..."):
            var_tbl = var_comparison(pf, returns=returns, daily_vol=daily_vol,
                                     horizon_days=horizon, n_sims=n_sims,
                                     verbose=False)
        st.dataframe(var_tbl, width="stretch")

        hist = var_tbl[var_tbl["method"] == "historical"]
        dn = var_tbl[var_tbl["method"] == "parametric_delta"]
        if len(hist) and len(dn):
            h99 = hist["VaR_99%"].iloc[0]
            d99 = dn["VaR_99%"].iloc[0]
            if h99 > 0:
                ratio = d99 / h99
                verb = "understates" if ratio < 1 else "overstates"
                sign = "short" if g["gamma"] < 0 else "long"
                shape = "concave" if g["gamma"] < 0 else "convex"
                st.warning(
                    f"Delta-normal {verb} the historical 99% VaR: "
                    f"**{d99:,.0f}** against **{h99:,.0f}** "
                    f"({ratio*100:.0f}% of it). The book is {sign} gamma "
                    f"({g['gamma']:+.4f}), so its P&L is {shape} in spot — "
                    f"a linear model cannot represent that curvature.")

        es99 = hist["ES_99%"].iloc[0] if len(hist) else None
        if es99 and h99:
            st.info(
                f"Expected Shortfall at 99% is **{es99:,.0f}** against a VaR of "
                f"**{h99:,.0f}** ({es99/h99:.1f}×). VaR reports the threshold; ES "
                f"reports the average loss beyond it. VaR is also not subadditive, "
                f"which is why Basel III moved to ES under FRTB.")

        st.markdown("---")
        if st.checkbox("Run VaR backtest (slow)"):
            with st.spinner("Backtesting..."):
                bt, test = backtest_var(pf, returns, window=250,
                                        confidence=0.99, verbose=False)
            b1, b2, b3 = st.columns(3)
            b1.metric("Breaches", f"{test['breaches']}",
                      f"{test['expected']:.1f} expected")
            b2.metric("Breach rate", f"{test['breach_rate']*100:.2f}%", "1% target")
            b3.metric("Kupiec p-value", f"{test['p_value']:.4f}",
                      "REJECT" if test["reject_model"] else "accept",
                      delta_color="inverse" if test["reject_model"] else "normal")

            bfig = go.Figure()
            bfig.add_trace(go.Scatter(x=bt["t"], y=bt["pnl"], name="realised P&L",
                                      mode="lines", line=dict(width=1)))
            bfig.add_trace(go.Scatter(x=bt["t"], y=-bt["var"], name="−VaR 99%",
                                      mode="lines", line=dict(dash="dash", color="red")))
            br = bt[bt["breach"]]
            bfig.add_trace(go.Scatter(x=br["t"], y=br["pnl"], name="breach",
                                      mode="markers",
                                      marker=dict(size=8, color="red", symbol="x")))
            bfig.update_layout(template="plotly_white", height=340,
                               xaxis_title="test day", yaxis_title="P&L")
            st.plotly_chart(bfig, width="stretch")

            st.caption(
                "The return series is synthetic with injected jumps, so this "
                "demonstrates the mechanism rather than measuring NIFTY's tail "
                "behaviour. A 250-day lookback underestimates tail risk for a "
                "short-gamma book because the window may contain no jump at the "
                "moment one arrives.")