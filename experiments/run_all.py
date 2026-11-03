"""All experiments -> results/results.json.   python experiments/run_all.py [--quick] [--out results]"""
import argparse, json, math, os, platform, sys, time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "python")]
import mcpricer as mc  # noqa: E402
import reference as ref  # noqa: E402

BASE = dict(S0=100.0, K=100.0, r=0.05, sigma=0.20, T=1.0)   # textbook at-the-money case


def best_of(fn, repeats=3):
    best, out = float("inf"), None
    for _ in range(repeats):
        t = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t)
    return best, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="small sizes, for tests")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    q = a.quick
    hw = mc.hardware_threads()
    bs = mc.bs_price(**BASE)
    R = {"setup": {"params": BASE, "bs_call": bs, "bs_put": mc.bs_price(**BASE, call=False), "hardware_threads": hw,
                   "machine": f"{platform.system()} {platform.machine()}", "processor": platform.processor(), "quick": q}}

    # 1) convergence of the plain estimator vs Black-Scholes
    sizes = [1_000, 10_000, 100_000] if q else [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]
    R["convergence"] = []
    for n in sizes:
        e = mc.european(**BASE, paths=n, vr=0, threads=hw, seed=7)
        R["convergence"].append({"paths": n, "price": e["price"], "abs_error": abs(e["price"] - bs), "std_error": e["std_error"]})
    print("convergence done", flush=True)

    # 2) are the 95% confidence intervals honest? independent seeds
    n_seeds, n_paths = (50, 2_000) if q else (1_000, 10_000)
    hits = 0
    for s in range(n_seeds):
        e = mc.european(**BASE, paths=n_paths, vr=0, threads=1, seed=10_000 + s)
        hits += abs(e["price"] - bs) <= 1.96 * e["std_error"]
    R["ci_coverage"] = {"seeds": n_seeds, "paths_each": n_paths, "coverage": hits / n_seeds}
    print("coverage", R["ci_coverage"], flush=True)

    # 3) variance reduction at a fixed path budget
    n = 100_000 if q else 1_000_000
    names = {0: "plain", 1: "antithetic", 2: "control variate", 3: "antithetic + control"}
    rows = []
    for vr, name in names.items():
        t, e = best_of(lambda: mc.european(**BASE, paths=n, vr=vr, threads=hw, seed=11))
        rows.append({"method": name, "price": e["price"], "std_error": e["std_error"], "seconds": t, "error_vs_bs": e["price"] - bs})
    for r in rows:
        r["variance_reduction"] = (rows[0]["std_error"] / r["std_error"]) ** 2
        r["efficiency_gain"] = r["variance_reduction"] * rows[0]["seconds"] / r["seconds"]
    R["variance_reduction"] = {"paths": n, "rows": rows}

    # 4) Asian (path-dependent, no closed form): geometric-Asian control variate
    n_as = 20_000 if q else 200_000
    plain = mc.asian_call(**BASE, steps=252, paths=n_as, control=False, threads=hw, seed=21)
    cv = mc.asian_call(**BASE, steps=252, paths=n_as, control=True, threads=hw, seed=21)
    R["asian"] = {"steps": 252, "paths": n_as, "geometric_closed_form": mc.geometric_asian_call(**BASE, steps=252),
                  "plain": plain, "control": cv, "variance_reduction": (plain["std_error"] / cv["std_error"]) ** 2}
    print("asian done", flush=True)

    # 5) American put: Longstaff-Schwartz vs binomial tree, across spot prices
    n_am = 20_000 if q else 200_000
    R["american"] = []
    for S0 in ([90, 100, 110] if q else [80, 90, 100, 110, 120]):
        p = dict(BASE, S0=float(S0))
        lsm = mc.american_put_lsm(**p, steps=50, paths=n_am, degree=3, seed=31)
        tree = mc.american_put_binomial(**p, steps=500 if q else 5000)
        euro = mc.bs_price(**p, call=False)
        R["american"].append({"S0": S0, "lsm": lsm["price"], "lsm_se": lsm["std_error"], "binomial": tree, "european_put": euro,
                              "early_exercise_premium": tree - euro, "lsm_minus_binomial": lsm["price"] - tree,
                              "lsm_seconds": lsm["seconds"]})
    print("american done", flush=True)

    # 6) Greeks: bump-and-revalue with common random numbers + pathwise delta, vs closed form
    n_g, h = (200_000 if q else 2_000_000), 1.0
    P = lambda **kw: mc.european(**dict(BASE, **kw), paths=n_g, vr=1, threads=hw, seed=41)["price"]
    p0, up, dn = P(), P(S0=BASE["S0"] + h), P(S0=BASE["S0"] - h)
    vu, vd = P(sigma=BASE["sigma"] + 0.01), P(sigma=BASE["sigma"] - 0.01)
    pw = mc.european(**BASE, paths=n_g, vr=1, threads=hw, seed=41)
    exact = mc.bs_greeks(**BASE)
    R["greeks"] = {"paths": n_g, "exact": exact,
                   "bump_crn": {"delta": (up - dn) / (2 * h), "gamma": (up - 2 * p0 + dn) / h ** 2, "vega": (vu - vd) / 0.02},
                   "pathwise_delta": pw["delta"], "pathwise_delta_se": pw["delta_se"]}

    # 7) discrete delta hedging of a short call: hedge error vs rebalancing frequency
    n_h = 5_000 if q else 50_000
    R["hedging"] = [mc.delta_hedge(**BASE, rebalances=k, paths=n_h, threads=hw, seed=51) for k in ([4, 52] if q else [4, 12, 52, 252, 1000])]
    ks = np.log([x["rebalances"] for x in R["hedging"]]); sd = np.log([x["std_pnl"] for x in R["hedging"]])
    R["hedging_slope"] = float(np.polyfit(ks, sd, 1)[0])
    print("hedging done", flush=True)

    # 8) speed: plain Python loop vs NumPy vs C++ (standard-library vs ziggurat sampler, 1..N threads), same European call
    n_cpp, n_np, n_py = (200_000, 200_000, 20_000) if q else (8_000_000, 8_000_000, 200_000)
    perf = []
    t, (pr, _) = best_of(lambda: ref.european_call_python(**BASE, paths=n_py), 1)
    perf.append({"impl": "Python loop", "threads": 1, "paths": n_py, "seconds": t, "paths_per_sec": n_py / t, "price": pr})
    t, (pr, _) = best_of(lambda: ref.european_call_numpy(**BASE, paths=n_np))
    perf.append({"impl": "NumPy (vectorised)", "threads": 1, "paths": n_np, "seconds": t, "paths_per_sec": n_np / t, "price": pr})
    t, e = best_of(lambda: mc.european(**BASE, paths=n_cpp, vr=0, threads=1, seed=61, fast_rng=False))
    perf.append({"impl": "C++ 1 thread, std::normal_distribution", "threads": 1, "paths": n_cpp, "seconds": t,
                 "paths_per_sec": n_cpp / t, "price": e["price"]})
    for th in sorted({1, 2, 4, 8, hw}):
        t, e = best_of(lambda: mc.european(**BASE, paths=n_cpp, vr=0, threads=th, seed=61))
        perf.append({"impl": f"C++ {th} thread" + ("s" if th > 1 else "") + ", ziggurat", "threads": th, "paths": n_cpp, "seconds": t,
                     "paths_per_sec": n_cpp / t, "price": e["price"]})
    base_py, base_np = perf[0]["paths_per_sec"], perf[1]["paths_per_sec"]
    for p in perf:
        p["vs_python"] = p["paths_per_sec"] / base_py
        p["vs_numpy"] = p["paths_per_sec"] / base_np
    R["performance"] = perf
    print("performance done", flush=True)

    # 9) interpolation of a zero-rate curve: natural cubic spline vs linear
    pillars = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]
    rates = ref.nelson_siegel(pillars).tolist()
    grid = np.round(np.arange(0.25, 30.0001, 0.01), 4).tolist()
    true = ref.nelson_siegel(grid)
    spl = np.array(mc.CubicSpline(pillars, rates).eval(grid))
    lin = np.array(mc.linear_interp(pillars, rates, grid))
    price = lambda r, T: mc.bs_price(S0=100, K=100, r=float(r), sigma=0.2, T=float(T))
    gi = np.arange(0, len(grid), 25)   # price check every 0.25y
    perr = lambda est: max(abs(price(est[i], grid[i]) - price(true[i], grid[i])) for i in gi)
    R["interpolation"] = {"pillars": pillars, "pillar_rates": rates,
                          "max_abs_error_bp": {"linear": float(np.max(np.abs(lin - true)) * 1e4), "cubic_spline": float(np.max(np.abs(spl - true)) * 1e4)},
                          "max_atm_call_price_error": {"linear": float(perr(lin)), "cubic_spline": float(perr(spl))},
                          "curve": {"t": grid[::10], "true": true[::10].tolist(), "linear": lin[::10].tolist(), "spline": spl[::10].tolist()}}

    json.dump(R, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(json.dumps({k: R[k] for k in ("ci_coverage", "hedging_slope")}, indent=1))
    for r in rows:
        print(f"{r['method']:22s} price {r['price']:.4f}  se {r['std_error']:.5f}  VRF {r['variance_reduction']:.1f}")
    for p in perf:
        print(f"{p['impl']:40s} {p['paths_per_sec']:,.0f} paths/s  ({p['vs_python']:.0f}x Python, {p['vs_numpy']:.1f}x NumPy)")


if __name__ == "__main__":
    main()
