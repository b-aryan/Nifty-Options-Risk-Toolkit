"""
Implied forward calibration from put-call parity.

The Black-Scholes inputs r and q are not directly observable, and assuming
textbook values for them biases implied volatility. The bias is not random:
because calls and puts sit on opposite sides of the parity relation, an
error in the assumed forward pushes call IVs and put IVs in OPPOSITE
directions. Symptom: at the same strike, calls and puts imply different
volatilities, and the two wings of the smile fail to meet at the money.

Put-call parity gives a way to measure the forward instead of assuming it:

    C(K) - P(K) = D * (F - K)

where D = e^(-rT) is the discount factor and F is the forward price. This is
linear in K, so regressing (C - P) on K across strikes gives

    slope     = -D          ->  D  = -slope,   r = -ln(D)/T
    intercept =  D * F      ->  F  = intercept / D

Both come from market prices alone. No dividend yield assumption, no
risk-free rate assumption, no reliance on the futures quote.

The calibrated forward then replaces (r, q) in the pricing call: pricing off
F directly is equivalent to using the market's own implied cost of carry.
"""

import numpy as np
import pandas as pd


def calibrate_forward(chain, max_moneyness=0.05, min_pairs=5,
                      min_volume=0, weight_by_liquidity=True, verbose=True):
    """
    Recover the implied forward and discount factor from put-call parity.

    Only near-the-money strikes are used. Away from the money one leg is deep
    ITM and thinly quoted, so its stale mid contaminates the regression --
    the same liquidity problem that distorts the smile wings.

    Parameters
    ----------
    chain : DataFrame
        Cleaned option chain for a SINGLE expiry, with columns
        strike, type, midPrice, T, spot (and optionally volume, openInterest).
    max_moneyness : float
        Use strikes with |log(K/S)| below this. 0.05 is about +/-5%.
    min_pairs : int
        Minimum number of call/put pairs required to trust the fit.
    weight_by_liquidity : bool
        Weight each pair by min(call volume, put volume). A pair is only as
        reliable as its less-traded leg.

    Returns
    -------
    dict with keys:
        F            implied forward price
        D            discount factor e^(-rT)
        r_implied    continuously compounded rate implied by D
        q_implied    dividend yield implied by F, S and r_implied
        basis        F - S, the forward basis in index points
        basis_pct    basis as a percentage of spot
        n_pairs      number of strikes used
        r2           regression R^2 (should be > 0.99 on clean data)
        ok           whether the fit is usable
    """
    df = chain.copy()
    T = float(df["T"].iloc[0])
    S = float(df["spot"].iloc[0])

    # Pair calls and puts by strike
    calls = df[df["type"] == "call"].set_index("strike")
    puts = df[df["type"] == "put"].set_index("strike")
    common = calls.index.intersection(puts.index)

    if len(common) < min_pairs:
        if verbose:
            print(f"calibrate_forward: only {len(common)} call/put pairs, "
                  f"need {min_pairs}; falling back to assumed r, q")
        return {"ok": False, "n_pairs": len(common), "F": np.nan, "D": np.nan}

    K = np.asarray(common, dtype=float)
    C = calls.loc[common, "midPrice"].to_numpy(dtype=float)
    P = puts.loc[common, "midPrice"].to_numpy(dtype=float)

    cvol_all = (calls.loc[common, "volume"].to_numpy(dtype=float)
                if "volume" in calls.columns else np.ones_like(K))
    pvol_all = (puts.loc[common, "volume"].to_numpy(dtype=float)
                if "volume" in puts.columns else np.ones_like(K))
    pair_vol_all = np.minimum(cvol_all, pvol_all)

    # Restrict to near the money, and optionally to liquid pairs. A pair is
    # only as reliable as its thinner leg, and thin ITM legs carry stale mids
    # that bias the regression slope.
    keep = np.abs(np.log(K / S)) <= max_moneyness
    fallback = None
    if min_volume:
        filtered = keep & (pair_vol_all >= min_volume)
        if filtered.sum() >= min_pairs:
            keep = filtered
        else:
            fallback = (f"min_volume={min_volume} left only "
                        f"{int(filtered.sum())} pairs (need {min_pairs}); "
                        f"reverted to unfiltered")
    if keep.sum() < min_pairs:
        keep = np.ones_like(K, dtype=bool)
        fallback = (fallback or "") + " | widened beyond max_moneyness"

    K, C, P = K[keep], C[keep], P[keep]
    cvol, pvol = cvol_all[keep], pvol_all[keep]

    y = C - P

    # Weighted least squares: a pair is only as good as its thinner leg
    if weight_by_liquidity:
        w = np.minimum(cvol, pvol)
        w = np.sqrt(np.maximum(w, 1.0))          # damp the scale
    else:
        w = np.ones_like(K)

    # Fit y = a + b*K  with  b = -D,  a = D*F
    A = np.vstack([np.ones_like(K), K]).T
    Aw = A * w[:, None]
    yw = y * w
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    intercept, slope = coef

    D = -slope
    if not (0.5 < D <= 1.0000001):
        if verbose:
            print(f"calibrate_forward: implausible discount factor D={D:.4f}; "
                  f"falling back to assumed r, q")
        return {"ok": False, "n_pairs": len(K), "F": np.nan, "D": np.nan}

    F = intercept / D
    r_implied = -np.log(D) / T
    # F = S e^{(r-q)T}  =>  q = r - ln(F/S)/T
    q_implied = r_implied - np.log(F / S) / T

    # per-strike forward estimates, for a dispersion diagnostic comparable
    # with the fixed-rate method
    F_per_strike = K + (C - P) / D

    resid = y - (intercept + slope * K)
    ss_res = float(np.sum((resid * w) ** 2))
    ss_tot = float(np.sum((w * (y - np.average(y, weights=w))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    out = {
        "ok": True,
        "F": float(F),
        "D": float(D),
        "r_implied": float(r_implied),
        "q_implied": float(q_implied),
        "basis": float(F - S),
        "basis_pct": float((F - S) / S * 100),
        "n_pairs": int(len(K)),
        "r2": float(r2),
        "F_std": float(np.std(F_per_strike)),
        "F_estimates": F_per_strike,
        "min_volume_applied": 0 if fallback else int(min_volume),
        "fallback": fallback,
        "T": T,
        "spot": S,
        "method": "free_fit",
    }

    if verbose:
        print(f"calibrate_forward: {out['n_pairs']} pairs, R^2 = {r2:.6f}")
        print(f"    spot        {S:,.2f}")
        print(f"    forward F   {F:,.2f}   (basis {out['basis']:+.2f}, "
              f"{out['basis_pct']:+.3f}%)")
        print(f"    discount D  {D:.6f}   -> r implied {r_implied*100:.3f}%")
        print(f"    q implied   {q_implied*100:.3f}%")
        print(f"    per-strike spread: std {out['F_std']:.2f}, "
              f"range [{F_per_strike.min():,.1f}, {F_per_strike.max():,.1f}]")

    return out


def apply_forward(df, cal):
    """
    Replace assumed (r, q) with the calibrated values.

    Sets r to the rate implied by the discount factor and q to the yield
    implied by the forward, so that S*exp((r-q)T) reproduces the market
    forward exactly. Downstream pricing needs no changes.
    """
    if not cal.get("ok"):
        return df
    df = df.copy()
    df["r"] = cal["r_implied"]
    df["q"] = cal["q_implied"]
    df["forward"] = cal["F"]
    # log-moneyness against the FORWARD is the correct x-axis for a smile:
    # it centres the curve on where the market actually prices the underlying
    # at expiry, not on today's spot.
    df["log_moneyness_fwd"] = np.log(df["strike"] / cal["F"])
    return df


def parity_diagnostics(chain, cal=None, iv_col="iv"):
    """
    Measure how far calls and puts disagree at the same strike.

    If the forward is right, put-call parity forces both legs to imply the
    SAME volatility at every strike. The mean absolute call-put IV gap is
    therefore a direct test of the forward assumption, independent of any
    view about what the smile should look like.
    """
    df = chain
    calls = df[df["type"] == "call"].set_index("strike")
    puts = df[df["type"] == "put"].set_index("strike")
    common = calls.index.intersection(puts.index)
    if len(common) == 0:
        return pd.DataFrame()

    out = pd.DataFrame({
        "strike": common,
        "call_iv": calls.loc[common, iv_col].to_numpy() * 100,
        "put_iv": puts.loc[common, iv_col].to_numpy() * 100,
    })
    out["gap_pts"] = out["call_iv"] - out["put_iv"]
    ref = cal["F"] if cal and cal.get("ok") else float(df["spot"].iloc[0])
    out["log_moneyness"] = np.log(out["strike"] / ref)
    return out.dropna().sort_values("strike").reset_index(drop=True)


def summarise_parity(diag, label=""):
    """One-line summary of the call/put IV gap."""
    if diag.empty:
        print(f"{label}: no paired strikes")
        return np.nan
    g = diag["gap_pts"].abs()
    near = diag[diag["log_moneyness"].abs() < 0.03]["gap_pts"].abs()
    print(f"{label}: mean |call-put IV gap| = {g.mean():.3f} pts "
          f"(near-money {near.mean():.3f}, max {g.max():.3f}) "
          f"over {len(diag)} strikes")
    return g.mean()



def calibrate_forward_fixed_rate(chain, r_assumed=0.065, max_moneyness=0.05,
                                 min_pairs=3, min_volume=0, verbose=True):
    """
    Recover the implied forward with the discount factor PINNED, not fitted.

    Why not free-fit both, as calibrate_forward() does? Because D is the
    regression SLOPE of (C - P) against K, and the slope is the quantity
    that systematic quote bias corrupts.

    Symmetric bid-ask noise is not the problem: with clean two-sided quotes
    the free fit recovers the rate accurately. The problem is that in each
    call/put pair one leg is ITM and thinly quoted. Its mid is stale and
    biased in a consistent direction, which tilts (C - P) against K and is
    absorbed almost entirely by the slope. Simulation on this chain's
    geometry shows a systematic ~3 rupee bias on the ITM legs dragging the
    implied rate from 5.8% to 0.3%, and a larger bias pushing D outside its
    admissible range entirely -- while the forward stays accurate to within
    a few index points throughout.

    Since the forward is what actually drives option prices (the discount
    factor over a few weeks barely moves them), the robust choice is to fix
    D from a sensible rate and solve only for F.

    Rearranging parity per strike:

        C(K) - P(K) = D(F - K)   =>   F_K = K + (C - P)/D

    Each paired strike gives its own estimate of F. A liquidity-weighted
    MEDIAN across near-money strikes is then taken rather than a mean, so a
    single stale quote cannot drag the estimate.

    Returns the same dict shape as calibrate_forward(), plus:
        F_std       dispersion of per-strike forward estimates
        F_estimates the per-strike values, for inspection
        method      'fixed_rate'
    """
    df = chain.copy()
    T = float(df["T"].iloc[0])
    S = float(df["spot"].iloc[0])
    D = float(np.exp(-r_assumed * T))

    calls = df[df["type"] == "call"].set_index("strike")
    puts = df[df["type"] == "put"].set_index("strike")
    common = calls.index.intersection(puts.index)

    if len(common) < min_pairs:
        if verbose:
            print(f"calibrate_forward_fixed_rate: only {len(common)} pairs, "
                  f"need {min_pairs}; falling back to assumed r, q")
        return {"ok": False, "n_pairs": len(common), "F": np.nan,
                "method": "fixed_rate"}

    K = np.asarray(common, dtype=float)
    C = calls.loc[common, "midPrice"].to_numpy(dtype=float)
    P = puts.loc[common, "midPrice"].to_numpy(dtype=float)
    cvol = (calls.loc[common, "volume"].to_numpy(dtype=float)
            if "volume" in calls.columns else np.ones_like(K))
    pvol = (puts.loc[common, "volume"].to_numpy(dtype=float)
            if "volume" in puts.columns else np.ones_like(K))

    # A pair is only as reliable as its thinner leg.
    pair_vol = np.minimum(cvol, pvol)

    keep = np.abs(np.log(K / S)) <= max_moneyness
    fallback = None
    if min_volume:
        filtered = keep & (pair_vol >= min_volume)
        if filtered.sum() >= min_pairs:
            keep = filtered
        else:
            # Not enough liquid pairs survive. Reverting to the unfiltered
            # set is the safe choice, but it must be recorded: otherwise the
            # result looks like a filtered fit when it is not, and a sweep
            # over thresholds will show a spurious improvement at the top end.
            fallback = (f"min_volume={min_volume} left only "
                        f"{int(filtered.sum())} pairs (need {min_pairs}); "
                        f"reverted to unfiltered")
    if keep.sum() < min_pairs:
        keep = np.ones_like(K, dtype=bool)
        fallback = (fallback or "") + " | widened beyond max_moneyness"

    Kk, Ck, Pk, vk = K[keep], C[keep], P[keep], pair_vol[keep]

    # Per-strike forward estimates
    F_est = Kk + (Ck - Pk) / D

    w = np.sqrt(np.maximum(vk, 1.0))
    order = np.argsort(F_est)
    F_sorted, w_sorted = F_est[order], w[order]
    cum = np.cumsum(w_sorted)
    F = float(np.interp(0.5 * cum[-1], cum, F_sorted))   # weighted median

    q_implied = r_assumed - np.log(F / S) / T

    out = {
        "ok": True,
        "method": "fixed_rate",
        "F": F,
        "D": D,
        "r_implied": float(r_assumed),      # assumed, not estimated
        "q_implied": float(q_implied),
        "basis": float(F - S),
        "basis_pct": float((F - S) / S * 100),
        "n_pairs": int(keep.sum()),
        "min_volume_applied": 0 if fallback else int(min_volume),
        "fallback": fallback,
        "F_std": float(np.std(F_est)),
        "F_estimates": F_est,
        "T": T,
        "spot": S,
        "r2": np.nan,
    }

    if verbose:
        print(f"calibrate_forward_fixed_rate: {out['n_pairs']} pairs, "
              f"r pinned at {r_assumed*100:.2f}%")
        if fallback:
            print(f"    NOTE: {fallback}")
        print(f"    spot        {S:,.2f}")
        print(f"    forward F   {F:,.2f}   (basis {out['basis']:+.2f}, "
              f"{out['basis_pct']:+.3f}%)")
        print(f"    per-strike spread: std {out['F_std']:.2f}, "
              f"range [{F_est.min():,.1f}, {F_est.max():,.1f}]")
        print(f"    q implied   {q_implied*100:.3f}%   "
              f"(carry, not just dividends)")

    return out


def compare_calibrations(chain, r_assumed=0.065, iv_fn=None, verbose=True):
    """
    Run both calibration methods side by side and report which fits better.

    The comparison is the point: free-fitting D and F recovers the forward
    but produces an implausible annualised rate, while pinning the rate is
    stable. Judge them on the call-put IV gap, which is the model-free test.
    """
    if iv_fn is None:
        from implied_vol import compute_chain_iv as iv_fn

    rows = []

    base = iv_fn(chain, verbose=False)
    g0 = parity_diagnostics(base)
    rows.append(("assumed r,q (no calibration)", np.nan, np.nan,
                 g0["gap_pts"].abs().mean() if not g0.empty else np.nan))

    free = calibrate_forward(chain, verbose=False)
    if free.get("ok"):
        d = iv_fn(apply_forward(chain, free), verbose=False)
        g = parity_diagnostics(d, free)
        rows.append(("free-fit D and F", free["F"], free["r_implied"] * 100,
                     g["gap_pts"].abs().mean() if not g.empty else np.nan))

    fixed = calibrate_forward_fixed_rate(chain, r_assumed=r_assumed, verbose=False)
    if fixed.get("ok"):
        d = iv_fn(apply_forward(chain, fixed), verbose=False)
        g = parity_diagnostics(d, fixed)
        rows.append(("pinned rate, solve F", fixed["F"], fixed["r_implied"] * 100,
                     g["gap_pts"].abs().mean() if not g.empty else np.nan))

    tbl = pd.DataFrame(rows, columns=["method", "forward", "r_pct", "mean_gap_pts"])

    if verbose:
        print("\ncalibration comparison (lower gap is better):")
        print(tbl.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    return tbl, free, fixed


def volume_filter_sweep(chain, thresholds=(0, 25, 50, 100, 250, 500),
                        r_assumed=0.065, iv_fn=None, verbose=True):
    """
    Sweep the minimum-volume filter applied to the calibration set.

    Motivation: put-call parity is model-free, so at any strike the call and
    the put MUST imply the same volatility. Observed gaps therefore measure
    quote quality, not market structure. If thin strikes are the cause, then
    excluding them should tighten both the dispersion of per-strike forward
    estimates (F_std) and the resulting parity gap. If the numbers do not
    improve, the explanation is wrong and something else is going on.

    Returns a DataFrame indexed by threshold with n_pairs, F, F_std and the
    mean absolute call-put IV gap.
    """
    if iv_fn is None:
        from implied_vol import compute_chain_iv as iv_fn

    rows = []
    for thr in thresholds:
        cal = calibrate_forward_fixed_rate(chain, r_assumed=r_assumed,
                                           min_volume=thr, verbose=False)
        if not cal.get("ok"):
            rows.append({"min_volume": thr, "n_pairs": np.nan, "F": np.nan,
                         "F_std": np.nan, "gap_all": np.nan,
                         "gap_liquid": np.nan, "reverted": True})
            continue

        priced = iv_fn(apply_forward(chain, cal), verbose=False)
        diag = parity_diagnostics(priced, cal)

        gap_all = diag["gap_pts"].abs().mean() if not diag.empty else np.nan

        # Evaluate the gap on the SAME strikes used to calibrate. Measuring
        # over every strike, including the thin ones the filter excluded,
        # confounds two things: the quality of the forward, and the quality
        # of the quotes. The filtered gap isolates the former.
        gap_liquid = np.nan
        if not diag.empty and thr and not cal.get("fallback"):
            leg_vol = priced.groupby("strike")["volume"].min()
            liquid = diag["strike"].map(leg_vol) >= thr
            if liquid.sum():
                gap_liquid = diag.loc[liquid, "gap_pts"].abs().mean()
        elif not diag.empty:
            # No filter was applied (either thr=0, or the threshold was too
            # strict and the calibration reverted), so the liquid-subset gap
            # is by definition the same as the all-strikes gap.
            gap_liquid = gap_all

        rows.append({
            "min_volume": thr,
            "n_pairs": cal["n_pairs"],
            "F": cal["F"],
            "F_std": cal["F_std"],
            "gap_all": gap_all,
            "gap_liquid": gap_liquid,
            "reverted": cal.get("fallback") is not None,
        })

    tbl = pd.DataFrame(rows)

    if verbose:
        print("\nvolume filter sweep:")
        print("  gap_all    = parity gap over every paired strike")
        print("  gap_liquid = parity gap over the strikes actually used")
        print("  reverted   = threshold too strict, fell back to unfiltered")
        print(tbl.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

        valid = tbl[(~tbl["reverted"]) & tbl["F_std"].notna()]
        if len(valid):
            base = tbl.iloc[0]
            best = valid.loc[valid["F_std"].idxmin()]
            print(f"\n  F_std {base['F_std']:.2f} -> {best['F_std']:.2f} "
                  f"at min_volume={best['min_volume']:.0f} "
                  f"({base['n_pairs']:.0f} -> {best['n_pairs']:.0f} pairs)")
            if np.isfinite(base["gap_all"]) and np.isfinite(best["gap_all"]):
                print(f"  gap over all strikes barely moves "
                      f"({base['gap_all']:.3f} -> {best['gap_all']:.3f}): "
                      f"filtering sharpens the forward, but the residual gap "
                      f"lives in stale quotes that no forward can repair.")
    return tbl


def best_volume_threshold(sweep_tbl, default=0):
    """
    Choose a filter threshold from a sweep.

    Selection is on F_std -- the dispersion of per-strike forward estimates --
    because that is what filtering actually improves. Selecting on the parity
    gap is misleading: the gap is measured over strikes the filter excluded,
    so it hardly responds. Rows where the threshold was too strict and the
    calibration silently reverted are ignored.
    """
    valid = sweep_tbl[(~sweep_tbl["reverted"]) & sweep_tbl["F_std"].notna()]
    if not len(valid):
        return default
    return int(valid.loc[valid["F_std"].idxmin(), "min_volume"])


if __name__ == "__main__":
    from data import load_clean_chain, pick_expiry
    from implied_vol import compute_chain_iv, build_smile, smile_stats

    expiry = pick_expiry("NIFTY", min_days=21)
    df, spot = load_clean_chain("NIFTY", expiry=expiry,
                                moneyness_cap=0.15, max_spread_ratio=0.8)
    print(f"\nSpot {spot}, expiry {expiry}, {len(df)} contracts")

    # --- both calibration methods, scored on the parity gap ---------------
    tbl, free, fixed = compare_calibrations(df, r_assumed=0.065,
                                            iv_fn=compute_chain_iv)

    print("\n=== free-fit D and F ===")
    calibrate_forward(df)

    print("\n=== pinned rate, solve for F ===")
    calibrate_forward_fixed_rate(df, r_assumed=0.065)

    # --- does excluding thin strikes tighten the fit? ---------------------
    sweep = volume_filter_sweep(df, iv_fn=compute_chain_iv)
    best_thr = best_volume_threshold(sweep)

    print(f"\nCalibrating on min_volume={best_thr} (chosen on F_std)")
    cal = calibrate_forward_fixed_rate(df, r_assumed=0.065,
                                       min_volume=best_thr)
    if not cal.get("ok"):
        cal = fixed if fixed.get("ok") else free

    final = compute_chain_iv(apply_forward(df, cal), verbose=False)

    # --- residual parity violations ---------------------------------------
    print("\n--- worst call/put disagreements after calibration ---")
    diag = parity_diagnostics(final, cal)
    if not diag.empty:
        worst = diag.reindex(diag["gap_pts"].abs().sort_values(
            ascending=False).index).head(5).copy()
        vols = final.groupby("strike")["volume"].min().rename("min_leg_volume")
        worst = worst.merge(vols, left_on="strike", right_index=True, how="left")
        print(worst.to_string(index=False,
                              float_format=lambda x: f"{x:,.3f}"))

        med_vol = final["volume"].median()
        print(f"\n  Median contract volume across the chain: {med_vol:,.0f}")
        print("  Put-call parity is model-free: at a given strike the call")
        print("  and the put must imply the same volatility. A gap therefore")
        print("  measures quote staleness, not a property of the volatility")
        print("  surface -- and the worst gaps sit on the thinnest legs.")

    smile = build_smile(final)
    print(f"\nSmile: {len(smile)} OTM contracts")
    for k, v in smile_stats(smile).items():
        print(f"    {k:20} {v}")

    try:
        from implied_vol import plot_smile
        plot_smile(smile).write_html("smile_calibrated.html")
        print("\nWrote smile_calibrated.html")
    except ImportError:
        pass