"""Pure-Python and NumPy reference implementations (for validation and the speed comparison)."""
import math
import random

import numpy as np


def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs_call(S0, K, r, sigma, T):
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def european_call_numpy(S0, K, r, sigma, T, paths, seed=42, chunk=1_000_000):
    """Vectorised NumPy Monte Carlo, processed in chunks to bound memory."""
    rng = np.random.default_rng(seed)
    df, drift, vol = math.exp(-r * T), (r - 0.5 * sigma ** 2) * T, sigma * math.sqrt(T)
    s = s2 = 0.0
    done = 0
    while done < paths:
        n = min(chunk, paths - done)
        pay = df * np.maximum(S0 * np.exp(drift + vol * rng.standard_normal(n)) - K, 0.0)
        s += pay.sum(); s2 += (pay * pay).sum(); done += n
    mean = s / paths
    return mean, math.sqrt(max(0.0, s2 / paths - mean ** 2) / (paths - 1))


def european_call_python(S0, K, r, sigma, T, paths, seed=42):
    """Plain Python loop: the baseline a quant prototype often starts from."""
    rnd = random.Random(seed)
    df, drift, vol = math.exp(-r * T), (r - 0.5 * sigma ** 2) * T, sigma * math.sqrt(T)
    s = s2 = 0.0
    for _ in range(paths):
        pay = df * max(S0 * math.exp(drift + vol * rnd.gauss(0.0, 1.0)) - K, 0.0)
        s += pay; s2 += pay * pay
    mean = s / paths
    return mean, math.sqrt(max(0.0, s2 / paths - mean ** 2) / (paths - 1))


def nelson_siegel(t, b0=0.045, b1=-0.010, b2=0.020, tau=2.0):
    """Smooth, humped zero-rate curve used as the 'true' curve in the interpolation test (illustrative parameters)."""
    t = np.asarray(t, dtype=float)
    x = t / tau
    f = (1 - np.exp(-x)) / x
    return b0 + b1 * f + b2 * (f - np.exp(-x))
