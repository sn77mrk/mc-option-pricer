# Monte Carlo Option Pricing Engine (C++17 + Python): results

Run on Darwin arm64 (11 hardware threads). Base case: S0 = 100, K = 100, r = 5%, sigma = 20%, T = 1 year; Black-Scholes call 10.4506, put 5.5735.

## Findings

- **Validated against Black-Scholes:** with 10,000,000 paths the European call prices at 10.4482 vs 10.4506 exact (error 0.0024, standard error 0.0047); 95% confidence intervals covered the exact price in 94.0% of 1,000 independent runs.
- **Variance reduction:** antithetic + control variate cut variance 28.7x at the same number of paths; for the arithmetic Asian option the geometric-Asian control variate cut it 1,293x.
- **American put (Longstaff-Schwartz regression):** at S0=100 LSM gives 6.0655 ± 0.0160 vs 6.0902 from a binomial tree; early-exercise premium over the European put 0.5167. Largest |LSM - tree| across spots: 0.0247.
- **Greeks:** pathwise delta 0.6368 ± 0.0001, bump-and-revalue with common random numbers delta 0.6367 / gamma 0.0188 / vega 37.45 vs exact 0.6368 / 0.0188 / 37.52.
- **Delta hedging:** hedge error falls from 29.1% of the premium with 4 rebalances to 2.0% with 1000; log-log slope -0.48 (theory -0.5).
- **Speed:** C++ with 11 threads runs 595M paths/s, 172x a plain Python loop and 6.8x vectorised NumPy. Single-threaded, the ziggurat sampler is 2.4x faster than std::normal_distribution and 1.1x NumPy.
- **Interpolation:** on a 10-pillar zero curve the natural cubic spline's worst error is 0.12 bp vs 2.46 bp for linear interpolation; worst resulting error in an at-the-money call price (maturities 3m-30y) 0.0056 vs 0.0540.

## 1. Convergence and confidence intervals

![Convergence](convergence.png)

## 2. Variance reduction (1,000,000 paths)

| Method | Price | Std. error | Variance reduction | Time, s | Efficiency gain |
| --- | --- | --- | --- | --- | --- |
| plain | 10.4579 | 0.01474 | 1.0x | 0.002 | 1.0x |
| antithetic | 10.4583 | 0.01040 | 2.0x | 0.001 | 2.8x |
| control variate | 10.4539 | 0.00561 | 6.9x | 0.002 | 7.1x |
| antithetic + control | 10.4524 | 0.00275 | 28.7x | 0.001 | 40.3x |

Efficiency gain = variance reduction x (plain time / method time). Asian arithmetic call (252 monitoring dates, 200,000 paths): plain 5.7771 ± 0.0179, with control variate 5.7822 ± 0.00050.

![Variance reduction](variance_reduction.png)

## 3. American put: Longstaff-Schwartz vs binomial tree

| S0 | LSM (± s.e.) | Binomial tree | European put (BS) | Early-exercise premium |
| --- | --- | --- | --- | --- |
| 80 | 20.0000 ± 0.0072 | 20.0000 | 16.9824 | 3.0176 |
| 90 | 11.4837 ± 0.0174 | 11.4928 | 10.2142 | 1.2787 |
| 100 | 6.0655 ± 0.0160 | 6.0902 | 5.5735 | 0.5167 |
| 110 | 2.9620 ± 0.0122 | 2.9866 | 2.7859 | 0.2007 |
| 120 | 1.3566 ± 0.0083 | 1.3672 | 1.2920 | 0.0752 |

LSM: 50 exercise dates, cubic polynomial regression on in-the-money paths. It prices a Bermudan approximation and its exercise rule is estimated, so a small low bias vs the tree is expected.

## 4. Greeks (2,000,000 paths, antithetic)

| Greek | Exact (BS) | Bump + common random numbers | Pathwise |
| --- | --- | --- | --- |
| Delta | 0.6368 | 0.6367 | 0.6368 ± 0.0001 |
| Gamma | 0.0188 | 0.0188 | — |
| Vega | 37.52 | 37.45 | — |

## 5. Discrete delta hedging

| Rebalances / year | Mean P&L | Std P&L | Std, % of premium |
| --- | --- | --- | --- |
| 4 | -0.0147 | 3.0460 | 29.1% |
| 12 | +0.0036 | 1.8163 | 17.4% |
| 52 | -0.0020 | 0.8942 | 8.6% |
| 252 | -0.0013 | 0.4181 | 4.0% |
| 1000 | +0.0004 | 0.2106 | 2.0% |

![Hedging](hedging.png)

## 6. Performance

| Implementation | Threads | Paths | Paths / s | vs Python | vs NumPy |
| --- | --- | --- | --- | --- | --- |
| Python loop | 1 | 200,000 | 3,457,356 | 1x | 0.04x |
| NumPy (vectorised) | 1 | 8,000,000 | 87,631,458 | 25x | 1.00x |
| C++ 1 thread, std::normal_distribution | 1 | 8,000,000 | 40,091,576 | 12x | 0.46x |
| C++ 1 thread, ziggurat | 1 | 8,000,000 | 96,066,478 | 28x | 1.10x |
| C++ 2 threads, ziggurat | 2 | 8,000,000 | 188,779,236 | 55x | 2.15x |
| C++ 4 threads, ziggurat | 4 | 8,000,000 | 366,782,491 | 106x | 4.19x |
| C++ 8 threads, ziggurat | 8 | 8,000,000 | 430,936,779 | 125x | 4.92x |
| C++ 11 threads, ziggurat | 11 | 8,000,000 | 594,729,212 | 172x | 6.79x |

![Performance](performance.png)

## 7. Interpolation of a zero curve

![Interpolation](interpolation.png)

## Limitations

Black-Scholes dynamics only (constant volatility and rate); the interpolation test uses an illustrative Nelson-Siegel curve, not market data; LSM uses one regression basis and no out-of-sample exercise policy; timings depend on the machine.
