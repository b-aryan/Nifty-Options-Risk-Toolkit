"""
Black-Scholes-Merton pricing engine with analytic Greeks.

Fully vectorised: any input may be a scalar or an array; all inputs are
broadcast to a common shape.

Greek conventions (trader units):
    vega  : price change per 1 volatility POINT (i.e. sigma 0.20 -> 0.21)
    theta : price change per CALENDAR DAY
    rho   : price change per 1 PERCENTAGE POINT of the rate
    delta, gamma : raw (per unit of spot)
"""

import numpy as np
from scipy.stats import norm

EPS = 1e-8


def calculate_d1_d2(S, K, T, r, sigma, q):
    """d1 and d2. Assumes T > 0 and sigma > 0 (caller masks edge cases)."""
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    return d1, d2


def black_scholes_engine(S, K, T, r, sigma, q=0.0, option_type='call'):
    """
    Black-Scholes-Merton price and Greeks for European options.

    Parameters
    ----------
    S : spot price
    K : strike
    T : time to expiry in years
    r : continuously compounded risk-free rate (0.05 = 5%)
    sigma : volatility (0.20 = 20%)
    q : continuous dividend yield (0.02 = 2%)
    option_type : 'call' or 'put'

    Returns
    -------
    dict with keys: price, delta, gamma, vega, theta, rho.
    Values are floats if all inputs were scalar, else arrays.
    """
    option_type = option_type.lower()
    if option_type not in ('call', 'put'):
        raise ValueError("option_type must be 'call' or 'put'")

    # --- broadcast every input to a common shape -------------------------
    scalar_input = all(np.ndim(x) == 0 for x in (S, K, T, r, sigma, q))
    S, K, T, r, sigma, q = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q)]
    )
    shape = S.shape

    price = np.zeros(shape)
    delta = np.zeros(shape)
    gamma = np.zeros(shape)
    vega = np.zeros(shape)
    theta = np.zeros(shape)
    rho = np.zeros(shape)

    edge = (T <= EPS) | (sigma <= EPS)
    std = ~edge

    # --- edge cases: expiry reached, or zero volatility -------------------
    # At sigma = 0 the spot drifts deterministically to its forward
    # F = S*exp((r-q)T), so value = exp(-rT) * max(F - K, 0) for a call.
    # At T = 0 this collapses to the usual intrinsic max(S - K, 0).
    if np.any(edge):
        Se, Ke, Te, re, qe = S[edge], K[edge], T[edge], r[edge], q[edge]
        fwd = Se * np.exp((re - qe) * Te)
        disc = np.exp(-re * Te)

        if option_type == 'call':
            price[edge] = disc * np.maximum(fwd - Ke, 0.0)
            in_money = fwd > Ke
            delta[edge] = np.where(in_money, np.exp(-qe * Te), 0.0)
            rho[edge] = np.where(in_money, Ke * Te * disc, 0.0) / 100.0
        else:
            price[edge] = disc * np.maximum(Ke - fwd, 0.0)
            in_money = fwd < Ke
            delta[edge] = np.where(in_money, -np.exp(-qe * Te), 0.0)
            rho[edge] = np.where(in_money, -Ke * Te * disc, 0.0) / 100.0

        # gamma, vega, theta are zero (or undefined) in these degenerate cases
        gamma[edge] = 0.0
        vega[edge] = 0.0
        theta[edge] = 0.0

    # --- standard Black-Scholes ------------------------------------------
    if np.any(std):
        Sm, Km, Tm = S[std], K[std], T[std]
        rm, sm, qm = r[std], sigma[std], q[std]

        d1, d2 = calculate_d1_d2(Sm, Km, Tm, rm, sm, qm)

        pdf_d1 = norm.pdf(d1)
        disc_r = np.exp(-rm * Tm)
        disc_q = np.exp(-qm * Tm)
        sqrtT = np.sqrt(Tm)

        # gamma and vega are identical for calls and puts
        gamma[std] = (disc_q * pdf_d1) / (Sm * sm * sqrtT)
        vega[std] = (Sm * disc_q * pdf_d1 * sqrtT) / 100.0

        # theta term shared by calls and puts
        theta_decay = -(Sm * disc_q * pdf_d1 * sm) / (2.0 * sqrtT)

        if option_type == 'call':
            N_d1, N_d2 = norm.cdf(d1), norm.cdf(d2)
            price[std] = Sm * disc_q * N_d1 - Km * disc_r * N_d2
            delta[std] = disc_q * N_d1
            theta[std] = (theta_decay
                          - rm * Km * disc_r * N_d2
                          + qm * Sm * disc_q * N_d1) / 365.0
            rho[std] = (Km * Tm * disc_r * N_d2) / 100.0
        else:
            N_md1, N_md2 = norm.cdf(-d1), norm.cdf(-d2)
            price[std] = Km * disc_r * N_md2 - Sm * disc_q * N_md1
            delta[std] = -disc_q * N_md1
            theta[std] = (theta_decay
                          + rm * Km * disc_r * N_md2
                          - qm * Sm * disc_q * N_md1) / 365.0
            rho[std] = (-Km * Tm * disc_r * N_md2) / 100.0

    out = {'price': price, 'delta': delta, 'gamma': gamma,
           'vega': vega, 'theta': theta, 'rho': rho}

    if scalar_input:
        out = {k: v.item() for k, v in out.items()}
    return out


def bs_price(S, K, T, r, sigma, q=0.0, option_type='call'):
    """Convenience wrapper returning price only."""
    return black_scholes_engine(S, K, T, r, sigma, q, option_type)['price']


if __name__ == "__main__":
    res = black_scholes_engine(S=100, K=100, T=1, r=0.05,
                               sigma=0.2, q=0.02, option_type='call')
    print("Call, S=100 K=100 T=1 r=5% sigma=20% q=2%")
    for k, v in res.items():
        print(f"  {k:<6} {v: .4f}")