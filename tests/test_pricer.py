import math, os, subprocess, sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "python")]
import mcpricer as mc  # noqa: E402
import reference as ref  # noqa: E402

P = dict(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0)


def test_black_scholes_matches_python_and_put_call_parity():
    c, p = mc.bs_price(**P), mc.bs_price(**P, call=False)
    assert c == pytest.approx(ref.bs_call(**P), abs=1e-12)
    assert c == pytest.approx(10.450583572185565, abs=1e-9)
    assert c - p == pytest.approx(P["S0"] - P["K"] * math.exp(-P["r"] * P["T"]), abs=1e-10)


@pytest.mark.parametrize("fast", [True, False])
def test_normal_sampler_moments(fast):
    z = np.array(mc.normal_samples(1_000_000, seed=5, fast_rng=fast))
    assert abs(z.mean()) < 0.005 and abs(z.var() - 1) < 0.01
    assert abs(((z - z.mean()) ** 4).mean() / z.var() ** 2 - 3) < 0.05
    assert abs((np.abs(z) > 3).mean() - 0.0027) < 0.0005


@pytest.mark.parametrize("vr", [0, 1, 2, 3])
@pytest.mark.parametrize("call", [True, False])
def test_european_within_confidence_interval(vr, call):
    e = mc.european(**P, call=call, paths=400_000, vr=vr, threads=2, seed=3)
    assert abs(e["price"] - mc.bs_price(**P, call=call)) < 4 * e["std_error"]


def test_variance_reduction_and_pathwise_delta():
    plain = mc.european(**P, paths=400_000, vr=0, threads=2, seed=4)
    both = mc.european(**P, paths=400_000, vr=3, threads=2, seed=4)
    assert both["std_error"] < plain["std_error"] / 3
    assert abs(plain["delta"] - mc.bs_greeks(**P)["delta"]) < 4 * plain["delta_se"]


def test_reproducible_for_same_seed_and_threads():
    a = mc.european(**P, paths=100_000, threads=3, seed=9)
    b = mc.european(**P, paths=100_000, threads=3, seed=9)
    c = mc.european(**P, paths=100_000, threads=3, seed=10)
    assert a["price"] == b["price"] and a["price"] != c["price"]


def test_asian_control_variate():
    plain = mc.asian_call(**P, steps=52, paths=50_000, control=False, threads=2, seed=2)
    cv = mc.asian_call(**P, steps=52, paths=50_000, control=True, threads=2, seed=2)
    assert cv["std_error"] < plain["std_error"] / 10
    assert abs(cv["price"] - plain["price"]) < 4 * plain["std_error"]
    assert cv["price"] > mc.geometric_asian_call(**P, steps=52)      # arithmetic mean >= geometric mean


def test_american_put():
    tree = mc.american_put_binomial(**P, steps=2000)
    assert tree > mc.bs_price(**P, call=False)                        # early-exercise premium
    assert abs(tree - mc.american_put_binomial(**P, steps=1000)) < 5e-3
    lsm = mc.american_put_lsm(**P, steps=50, paths=100_000, degree=3, seed=1)
    assert abs(lsm["price"] - tree) < 4 * lsm["std_error"] + 0.03     # LSM is slightly low-biased


def test_delta_hedging_error_shrinks():
    h = [mc.delta_hedge(**P, rebalances=k, paths=10_000, threads=2, seed=8) for k in (4, 52, 252)]
    assert h[0]["std_pnl"] > h[1]["std_pnl"] > h[2]["std_pnl"]
    assert abs(h[2]["mean_pnl"]) < 4 * h[2]["std_pnl"] / math.sqrt(10_000)


def test_cubic_spline():
    x = [0.0, 1.0, 2.0, 4.0, 7.0]
    s = mc.CubicSpline(x, [2 * v + 1 for v in x])                      # reproduces straight lines exactly
    assert s.eval([0.5, 3.3, 6.9]) == pytest.approx([2.0, 7.6, 14.8])
    xs = np.linspace(0, np.pi, 9)
    s = mc.CubicSpline(xs.tolist(), np.sin(xs).tolist())
    grid = np.linspace(0, np.pi, 200)
    assert np.max(np.abs(np.array(s.eval(grid.tolist())) - np.sin(grid))) < 2e-3
    assert s(float(xs[3])) == pytest.approx(np.sin(xs[3]))
    with pytest.raises(ValueError):
        mc.CubicSpline([0.0, 2.0, 1.0], [0.0, 1.0, 2.0])


def test_experiments_end_to_end(tmp_path):
    out = str(tmp_path / "res")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "run_all.py"), "--quick", "--out", out], check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "report.py"), out], check=True)
    assert os.path.exists(os.path.join(out, "REPORT.md"))
