"""Plots + REPORT.md from results/results.json.   python experiments/report.py [results]"""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=150); plt.close(fig)


def main(out="results"):
    R = json.load(open(os.path.join(out, "results.json")))
    S = R["setup"]; bs = S["bs_call"]

    # 1) convergence
    c = R["convergence"]; n = np.array([x["paths"] for x in c])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.loglog(n, [x["std_error"] for x in c], color=BLUE, lw=2, marker="o", ms=4, label="standard error (estimated)")
    ax.loglog(n, [max(x["abs_error"], 1e-6) for x in c], color=ORANGE, lw=0, marker="o", ms=6, label="|MC price - Black-Scholes|")
    ref = c[0]["std_error"] * np.sqrt(n[0] / n)
    ax.loglog(n, ref, color=MUTED, ls=(0, (4, 3)), lw=1.2, label="1/sqrt(N) reference")
    ax.set_xlabel("number of paths N"); ax.set_ylabel("error in price units")
    ax.set_title("European call: error shrinks like 1/sqrt(N)", loc="left"); ax.legend(fontsize=8.5)
    save(fig, out, "convergence.png")

    # 2) variance reduction factors
    vr = R["variance_reduction"]["rows"]
    labels = [f"European: {r['method']}" for r in vr] + ["Asian: geometric control variate"]
    vals = [r["variance_reduction"] for r in vr] + [R["asian"]["variance_reduction"]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(labels[::-1], vals[::-1], color=BLUE, height=0.55)
    for i, v in enumerate(vals[::-1]):
        ax.text(v * 1.08, i, f"{v:,.1f}x", va="center", color=INK2, fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(0.8, max(vals) * 4); ax.grid(axis="y", visible=False)
    ax.set_xlabel("variance reduction factor at the same number of paths (log scale, 1 = none)")
    ax.set_title("Variance reduction", loc="left")
    save(fig, out, "variance_reduction.png")

    # 3) delta hedging
    h = R["hedging"]; k = np.array([x["rebalances"] for x in h]); sd = np.array([x["std_pnl"] / x["premium"] * 100 for x in h])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.loglog(k, sd, color=AQUA, lw=2, marker="o", ms=5, label=f"simulated (slope {R['hedging_slope']:.2f})")
    ax.loglog(k, sd[0] * np.sqrt(k[0] / k), color=MUTED, ls=(0, (4, 3)), lw=1.2, label="theory: 1/sqrt(rebalances)")
    for x, y in zip(k, sd):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8.5, color=INK2)
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50"]); ax.set_ylim(sd.min() / 1.5, sd.max() * 1.5)
    ax.xaxis.set_major_locator(FixedLocator(list(k))); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticklabels([str(x) for x in k])
    ax.set_xlabel("rebalances per year"); ax.set_ylabel("std of hedging P&L, % of premium")
    ax.set_title("Delta-hedging a short call: hedge error vs rebalancing", loc="left"); ax.legend(fontsize=8.5)
    save(fig, out, "hedging.png")

    # 4) performance
    pf = R["performance"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    names = [p["impl"] for p in pf][::-1]; v = [p["paths_per_sec"] for p in pf][::-1]
    ax.barh(names, v, color=[BLUE if n.startswith("C++") else MUTED for n in names], height=0.55)
    for i, (val, p) in enumerate(zip(v, pf[::-1])):
        ax.text(val * 1.08, i, f"{val / 1e6:,.1f}M/s ({p['vs_python']:,.0f}x Python)", va="center", color=INK2, fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlim(min(v) / 2, max(v) * 12); ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"simulated paths per second, log scale ({S['machine']}, {S['hardware_threads']} hardware threads)")
    ax.set_title("Speed: same European call in Python, NumPy and C++", loc="left")
    save(fig, out, "performance.png")

    # 5) interpolation
    I = R["interpolation"]; cv = I["curve"]; t = np.array(cv["t"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot(t, np.array(cv["true"]) * 100, color=INK2, lw=2, label="true curve (Nelson-Siegel)")
    ax.plot(t, np.array(cv["linear"]) * 100, color=ORANGE, lw=1.6, ls=(0, (4, 2)), label="linear")
    ax.plot(t, np.array(cv["spline"]) * 100, color=BLUE, lw=1.6, ls=(0, (1, 1.5)), label="natural cubic spline")
    ax.plot(I["pillars"], np.array(I["pillar_rates"]) * 100, "o", color=INK, ms=4, label="pillars")
    ax.set_xscale("log"); ax.set_xticks([0.25, 1, 2, 5, 10, 30]); ax.set_xticklabels(["3m", "1y", "2y", "5y", "10y", "30y"])
    ax.set_xlabel("maturity"); ax.set_ylabel("zero rate, %"); ax.set_title("Zero curve from 10 pillars", loc="left"); ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(t, np.abs(np.array(cv["linear"]) - cv["true"]) * 1e4 + 1e-4, color=ORANGE, lw=1.6, ls=(0, (4, 2)), label="linear")
    ax.plot(t, np.abs(np.array(cv["spline"]) - cv["true"]) * 1e4 + 1e-4, color=BLUE, lw=1.6, label="cubic spline")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([0.25, 1, 2, 5, 10, 30]); ax.set_xticklabels(["3m", "1y", "2y", "5y", "10y", "30y"])
    ax.set_xlabel("maturity"); ax.set_ylabel("absolute error, basis points"); ax.set_title("Interpolation error", loc="left"); ax.legend(fontsize=8.5)
    save(fig, out, "interpolation.png")

    # ---------- REPORT.md ----------
    vrr = {r["method"]: r for r in vr}
    am = R["american"]; atm = [a for a in am if a["S0"] == 100][0]
    g = R["greeks"]; ex = g["exact"]
    fastest = max(pf, key=lambda p: p["paths_per_sec"]); c1 = [p for p in pf if p["impl"].startswith("C++ 1 thread, zig")][0]
    stdrng = [p for p in pf if "std::" in p["impl"]][0]; npy = [p for p in pf if p["impl"].startswith("NumPy")][0]
    big = c[-1]
    findings = [
        f"**Validated against Black-Scholes:** with {big['paths']:,} paths the European call prices at {big['price']:.4f} vs {bs:.4f} exact "
        f"(error {big['abs_error']:.4f}, standard error {big['std_error']:.4f}); 95% confidence intervals covered the exact price in "
        f"{R['ci_coverage']['coverage']:.1%} of {R['ci_coverage']['seeds']:,} independent runs.",
        f"**Variance reduction:** antithetic + control variate cut variance {vrr['antithetic + control']['variance_reduction']:.1f}x at the same number of paths; "
        f"for the arithmetic Asian option the geometric-Asian control variate cut it {R['asian']['variance_reduction']:,.0f}x.",
        f"**American put (Longstaff-Schwartz regression):** at S0=100 LSM gives {atm['lsm']:.4f} ± {atm['lsm_se']:.4f} vs {atm['binomial']:.4f} from a binomial tree; "
        f"early-exercise premium over the European put {atm['early_exercise_premium']:.4f}. Largest |LSM - tree| across spots: "
        f"{max(abs(a['lsm_minus_binomial']) for a in am):.4f}.",
        f"**Greeks:** pathwise delta {g['pathwise_delta']:.4f} ± {g['pathwise_delta_se']:.4f}, bump-and-revalue with common random numbers "
        f"delta {g['bump_crn']['delta']:.4f} / gamma {g['bump_crn']['gamma']:.4f} / vega {g['bump_crn']['vega']:.2f} vs exact "
        f"{ex['delta']:.4f} / {ex['gamma']:.4f} / {ex['vega']:.2f}.",
        f"**Delta hedging:** hedge error falls from {h[0]['std_pnl'] / h[0]['premium']:.1%} of the premium with {h[0]['rebalances']} rebalances to "
        f"{h[-1]['std_pnl'] / h[-1]['premium']:.1%} with {h[-1]['rebalances']}; log-log slope {R['hedging_slope']:.2f} (theory -0.5).",
        f"**Speed:** C++ with {fastest['threads']} threads runs {fastest['paths_per_sec'] / 1e6:,.0f}M paths/s, "
        f"{fastest['vs_python']:,.0f}x a plain Python loop and {fastest['vs_numpy']:.1f}x vectorised NumPy. Single-threaded, the ziggurat sampler is "
        f"{c1['paths_per_sec'] / stdrng['paths_per_sec']:.1f}x faster than std::normal_distribution and {c1['paths_per_sec'] / npy['paths_per_sec']:.1f}x NumPy.",
        f"**Interpolation:** on a 10-pillar zero curve the natural cubic spline's worst error is {I['max_abs_error_bp']['cubic_spline']:.2f} bp vs "
        f"{I['max_abs_error_bp']['linear']:.2f} bp for linear interpolation; worst resulting error in an at-the-money call price (maturities 3m-30y) "
        f"{I['max_atm_call_price_error']['cubic_spline']:.4f} vs {I['max_atm_call_price_error']['linear']:.4f}.",
    ]
    vr_rows = ["| Method | Price | Std. error | Variance reduction | Time, s | Efficiency gain |", "| --- | --- | --- | --- | --- | --- |"]
    for r in vr:
        vr_rows.append(f"| {r['method']} | {r['price']:.4f} | {r['std_error']:.5f} | {r['variance_reduction']:.1f}x | {r['seconds']:.3f} | {r['efficiency_gain']:.1f}x |")
    am_rows = ["| S0 | LSM (± s.e.) | Binomial tree | European put (BS) | Early-exercise premium |", "| --- | --- | --- | --- | --- |"]
    for a in am:
        am_rows.append(f"| {a['S0']} | {a['lsm']:.4f} ± {a['lsm_se']:.4f} | {a['binomial']:.4f} | {a['european_put']:.4f} | {a['early_exercise_premium']:.4f} |")
    h_rows = ["| Rebalances / year | Mean P&L | Std P&L | Std, % of premium |", "| --- | --- | --- | --- |"]
    for x in h:
        h_rows.append(f"| {x['rebalances']} | {x['mean_pnl']:+.4f} | {x['std_pnl']:.4f} | {x['std_pnl'] / x['premium']:.1%} |")
    p_rows = ["| Implementation | Threads | Paths | Paths / s | vs Python | vs NumPy |", "| --- | --- | --- | --- | --- | --- |"]
    for p in pf:
        p_rows.append(f"| {p['impl']} | {p['threads']} | {p['paths']:,} | {p['paths_per_sec']:,.0f} | {p['vs_python']:,.0f}x | {p['vs_numpy']:.2f}x |")
    report = f"""# Monte Carlo Option Pricing Engine (C++17 + Python): results

Run on {S['machine']} ({S['hardware_threads']} hardware threads). Base case: S0 = {S['params']['S0']:.0f}, K = {S['params']['K']:.0f}, r = {S['params']['r']:.0%}, sigma = {S['params']['sigma']:.0%}, T = {S['params']['T']:.0f} year; Black-Scholes call {bs:.4f}, put {S['bs_put']:.4f}.

## Findings

{chr(10).join('- ' + f for f in findings)}

## 1. Convergence and confidence intervals

![Convergence](convergence.png)

## 2. Variance reduction ({R['variance_reduction']['paths']:,} paths)

{chr(10).join(vr_rows)}

Efficiency gain = variance reduction x (plain time / method time). Asian arithmetic call ({R['asian']['steps']} monitoring dates, {R['asian']['paths']:,} paths): plain {R['asian']['plain']['price']:.4f} ± {R['asian']['plain']['std_error']:.4f}, with control variate {R['asian']['control']['price']:.4f} ± {R['asian']['control']['std_error']:.5f}.

![Variance reduction](variance_reduction.png)

## 3. American put: Longstaff-Schwartz vs binomial tree

{chr(10).join(am_rows)}

LSM: 50 exercise dates, cubic polynomial regression on in-the-money paths. It prices a Bermudan approximation and its exercise rule is estimated, so a small low bias vs the tree is expected.

## 4. Greeks ({g['paths']:,} paths, antithetic)

| Greek | Exact (BS) | Bump + common random numbers | Pathwise |
| --- | --- | --- | --- |
| Delta | {ex['delta']:.4f} | {g['bump_crn']['delta']:.4f} | {g['pathwise_delta']:.4f} ± {g['pathwise_delta_se']:.4f} |
| Gamma | {ex['gamma']:.4f} | {g['bump_crn']['gamma']:.4f} | — |
| Vega | {ex['vega']:.2f} | {g['bump_crn']['vega']:.2f} | — |

## 5. Discrete delta hedging

{chr(10).join(h_rows)}

![Hedging](hedging.png)

## 6. Performance

{chr(10).join(p_rows)}

![Performance](performance.png)

## 7. Interpolation of a zero curve

![Interpolation](interpolation.png)

## Limitations

Black-Scholes dynamics only (constant volatility and rate); the interpolation test uses an illustrative Nelson-Siegel curve, not market data; LSM uses one regression basis and no out-of-sample exercise policy; timings depend on the machine.
"""
    open(os.path.join(out, "REPORT.md"), "w").write(report)
    print(report)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
