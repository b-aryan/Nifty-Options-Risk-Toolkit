"""Test suite for pricing.py. Run with: pytest test_pricing.py -v"""
import numpy as np
import pytest
from pricing import black_scholes_engine as bs, bs_price

rng = np.random.default_rng(42)

def test_put_call_parity_vectorized():
    """C - P = S*exp(-qT) - K*exp(-rT) using fully broadcasted arrays."""
    n = 1000
    S = rng.uniform(50, 150, n)
    K = rng.uniform(50, 150, n)
    T = rng.uniform(0.05, 2, n)
    r = rng.uniform(0, 0.10, n)
    sig = rng.uniform(0.05, 0.80, n)
    q = rng.uniform(0, 0.05, n)
    c = bs_price(S, K, T, r, sig, q, 'call')
    p = bs_price(S, K, T, r, sig, q, 'put')
    lhs = c - p
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)

@pytest.mark.parametrize("opt", ["call", "put"])
def test_greeks_vs_finite_difference(opt):
    S, K, T, r, sig, q = 100., 100., 1.0, 0.05, 0.20, 0.02
    g = bs(S, K, T, r, sig, q, opt)
    P = lambda **kw: bs_price(**{**dict(S=S,K=K,T=T,r=r,sigma=sig,q=q,option_type=opt), **kw})
    h = 1e-4
    assert abs(g['delta'] - (P(S=S+h) - P(S=S-h))/(2*h)) < 1e-6
    # h=1e-3 balances truncation error (grows as h^2 for a second difference)
    # against cancellation error in the h^2 denominator (bites below ~1e-4).
    h_gamma = 1e-3
    assert abs(g['gamma'] - (P(S=S+h_gamma) - 2*P() + P(S=S-h_gamma))/h_gamma**2) < 1e-4
    hv = 1e-5
    assert abs(g['vega'] - (P(sigma=sig+hv) - P(sigma=sig-hv))/(2*hv)/100) < 1e-8
    ht = 1e-6
    assert abs(g['theta'] + (P(T=T+ht) - P(T=T-ht))/(2*ht)/365) < 1e-8
    hr = 1e-6
    assert abs(g['rho'] - (P(r=r+hr) - P(r=r-hr))/(2*hr)/100) < 1e-8

def test_hull_known_values():
    assert abs(bs_price(42, 40, 0.5, 0.10, 0.20, 0.0, 'call') - 4.759) < 0.001
    assert abs(bs_price(42, 40, 0.5, 0.10, 0.20, 0.0, 'put') - 0.808) < 0.001

def test_broadcasting_any_argument():
    n = 5
    base = dict(S=100., K=100., T=1., r=0.05, sigma=0.2, q=0.02, option_type='call')
    for key, arr in [('S', np.linspace(80, 120, n)),
                     ('K', np.linspace(80, 120, n)),
                     ('T', np.linspace(0.1, 2, n)),
                     ('sigma', np.linspace(0.1, 0.5, n)),
                     ('r', np.linspace(0.0, 0.1, n)),
                     ('q', np.linspace(0.0, 0.05, n))]:
        out = bs(**{**base, key: arr})
        assert out['price'].shape == (n,), f"{key} failed to broadcast"
        assert np.all(np.isfinite(out['price'])), f"{key} produced non-finite"

def test_2d_grid():
    S = np.linspace(80, 120, 9).reshape(-1, 1)
    sig = np.linspace(0.1, 0.5, 7).reshape(1, -1)
    out = bs(S, 100., 1.0, 0.05, sig, 0.02, 'call')
    assert out['price'].shape == (9, 7)
    assert np.all(np.diff(out['price'], axis=0) > 0)
    assert np.all(np.diff(out['price'], axis=1) > 0)

def test_scalar_returns_float():
    out = bs(100, 100, 1, 0.05, 0.2, 0.02, 'call')
    assert all(isinstance(v, float) for v in out.values())

def test_expiry_intrinsic():
    assert bs_price(110, 100, 0, 0.05, 0.2, 0.02, 'call') == pytest.approx(10.0)
    assert bs_price(90, 100, 0, 0.05, 0.2, 0.02, 'call') == pytest.approx(0.0)
    assert bs_price(90, 100, 0, 0.05, 0.2, 0.02, 'put') == pytest.approx(10.0)

def test_zero_vol_is_discounted_forward_intrinsic():
    S, K, T, r, q = 100., 100., 1.0, 0.05, 0.02
    fwd = S*np.exp((r-q)*T)
    expected = np.exp(-r*T)*max(fwd-K, 0)
    assert bs_price(S, K, T, r, 0.0, q, 'call') == pytest.approx(expected)
    assert expected > 0    # non-zero whenever r > q

def test_zero_vol_limit_matches():
    args = (100., 100., 1.0, 0.05)
    for opt in ('call', 'put'):
        assert bs_price(*args, 0.0, 0.02, opt) == pytest.approx(
               bs_price(*args, 1e-7, 0.02, opt), abs=1e-5)

def test_deep_itm_otm_delta():
    assert bs(1000, 100, 1, .05, .2, .02, 'call')['delta'] == pytest.approx(np.exp(-.02))
    assert bs(10, 100, 1, .05, .2, .02, 'call')['delta'] == pytest.approx(0.0, abs=1e-10)
    assert bs(10, 100, 1, .05, .2, .02, 'put')['delta'] == pytest.approx(-np.exp(-.02))

def test_monotonicity():
    p = lambda **kw: bs_price(**{**dict(S=100.,K=100.,T=1.,r=.05,sigma=.2,q=.02,option_type='call'), **kw})
    assert p(S=110) > p(S=100) > p(S=90)
    assert p(sigma=0.4) > p(sigma=0.2) > p(sigma=0.1)
    assert p(K=90) > p(K=100) > p(K=110)

def test_no_arbitrage_bounds():
    n = 200
    S = rng.uniform(50, 150, n); K = rng.uniform(50, 150, n)
    T = rng.uniform(0.05, 2, n); r = rng.uniform(0, 0.1, n)
    sig = rng.uniform(0.05, 0.8, n); q = rng.uniform(0, 0.05, n)
    c = bs_price(S, K, T, r, sig, q, 'call')
    lower_bound = np.maximum(S * np.exp(-q * T) - K * np.exp(-r * T), 0)
    upper_bound = S * np.exp(-q * T)
    assert np.all(c >= lower_bound - 1e-10)
    assert np.all(c <= upper_bound + 1e-10)

def test_invalid_option_type():
    with pytest.raises(ValueError):
        bs(100, 100, 1, 0.05, 0.2, 0.02, 'straddle')
