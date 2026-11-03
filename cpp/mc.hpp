// Monte Carlo option pricing engine: GBM paths, European / Asian / American options, Greeks,
// delta-hedging simulation and cubic-spline interpolation. C++17, multithreaded with std::thread.
#pragma once
#include <cstdint>
#include <vector>

namespace mc {

struct Market {
    double S0, r, sigma, T;   // spot, risk-free rate (cont. comp.), volatility, maturity in years
};

// ---------- Black-Scholes closed forms (used to validate the simulations) ----------
double norm_cdf(double x);
double bs_price(const Market& m, double K, bool call);
double bs_delta(const Market& m, double K, bool call);
double bs_gamma(const Market& m, double K);
double bs_vega(const Market& m, double K);

// ---------- Monte Carlo estimates ----------
struct Estimate {
    double price = 0, std_error = 0;   // price and its standard error
    double delta = 0, delta_se = 0;    // pathwise delta (European only)
    std::uint64_t paths = 0;
    double seconds = 0;
};

// variance reduction flags: 0 none, 1 antithetic, 2 control variate (discounted S_T), 3 both
// fast_rng: xoshiro256** + ziggurat (default) or std::mt19937_64 + std::normal_distribution
Estimate european(const Market& m, double K, bool call, std::uint64_t n_paths, int vr, unsigned threads, std::uint64_t seed,
                  bool fast_rng = true);

// arithmetic-average Asian call, n_steps equally spaced monitoring dates; control = geometric Asian (closed form)
Estimate asian_call(const Market& m, double K, int n_steps, std::uint64_t n_paths, bool control, unsigned threads, std::uint64_t seed);
double geometric_asian_call(const Market& m, double K, int n_steps);

// American put: Longstaff-Schwartz regression Monte Carlo, and a Cox-Ross-Rubinstein binomial tree as reference
Estimate american_put_lsm(const Market& m, double K, int n_steps, std::uint64_t n_paths, int degree, std::uint64_t seed);
double american_put_binomial(const Market& m, double K, int n_steps);

// Discrete delta hedging of a short European call: P&L distribution vs number of rebalances
struct HedgeStats {
    double mean_pnl = 0, std_pnl = 0, premium = 0;
    int rebalances = 0;
    std::uint64_t paths = 0;
};
HedgeStats delta_hedge(const Market& m, double K, int rebalances, std::uint64_t n_paths, unsigned threads, std::uint64_t seed);

// raw standard-normal draws (for testing the samplers)
std::vector<double> normal_samples(std::uint64_t n, std::uint64_t seed, bool fast_rng);

// ---------- Interpolation ----------
class CubicSpline {   // natural cubic spline, flat extrapolation
public:
    CubicSpline(std::vector<double> x, std::vector<double> y);
    double operator()(double t) const;
private:
    std::vector<double> x_, y_, m_;   // knots, values, second derivatives
};
double linear_interp(const std::vector<double>& x, const std::vector<double>& y, double t);

}  // namespace mc
