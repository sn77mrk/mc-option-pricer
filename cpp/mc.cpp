#include "mc.hpp"
#include "rng.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>
#include <thread>

namespace mc {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Running sums for a sample Y, a control X and a pathwise derivative D.
struct Acc {
    double sy = 0, syy = 0, sx = 0, sxx = 0, sxy = 0, sd = 0, sdd = 0;
    std::uint64_t n = 0;
    void add(double y, double x, double d) {
        sy += y; syy += y * y; sx += x; sxx += x * x; sxy += x * y; sd += d; sdd += d * d; ++n;
    }
    void merge(const Acc& o) {
        sy += o.sy; syy += o.syy; sx += o.sx; sxx += o.sxx; sxy += o.sxy; sd += o.sd; sdd += o.sdd; n += o.n;
    }
};

// Split `n` samples across threads and run `work(worker, count, acc)` in parallel.
template <class F>
Acc parallel(std::uint64_t n, unsigned threads, F work) {
    threads = std::max(1u, threads);
    std::vector<Acc> parts(threads);
    std::vector<std::thread> pool;
    std::uint64_t base = n / threads, extra = n % threads;
    for (unsigned w = 0; w < threads; ++w) {
        std::uint64_t cnt = base + (w < extra ? 1 : 0);
        pool.emplace_back([&, w, cnt] { work(w, cnt, parts[w]); });
    }
    for (auto& t : pool) t.join();
    Acc total;
    for (auto& p : parts) total.merge(p);
    return total;
}

// Mean and standard error, optionally with an optimal control-variate coefficient.
void finish(const Acc& a, bool control, double control_mean, double& price, double& se) {
    const double n = static_cast<double>(a.n);
    const double my = a.sy / n, vy = std::max(0.0, a.syy / n - my * my);
    if (!control) {
        price = my;
        se = std::sqrt(vy / (n - 1));
        return;
    }
    const double mx = a.sx / n, vx = std::max(1e-300, a.sxx / n - mx * mx), cxy = a.sxy / n - mx * my;
    const double b = cxy / vx;
    price = my - b * (mx - control_mean);
    se = std::sqrt(std::max(0.0, vy - 2 * b * cxy + b * b * vx) / (n - 1));
}

double payoff(double S, double K, bool call) { return call ? std::max(S - K, 0.0) : std::max(K - S, 0.0); }

}  // namespace

// ---------------- Black-Scholes ----------------
double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

static void d1d2(const Market& m, double K, double& d1, double& d2) {
    const double v = m.sigma * std::sqrt(m.T);
    d1 = (std::log(m.S0 / K) + (m.r + 0.5 * m.sigma * m.sigma) * m.T) / v;
    d2 = d1 - v;
}

double bs_price(const Market& m, double K, bool call) {
    double d1, d2;
    d1d2(m, K, d1, d2);
    const double df = std::exp(-m.r * m.T);
    return call ? m.S0 * norm_cdf(d1) - K * df * norm_cdf(d2) : K * df * norm_cdf(-d2) - m.S0 * norm_cdf(-d1);
}

double bs_delta(const Market& m, double K, bool call) {
    double d1, d2;
    d1d2(m, K, d1, d2);
    return call ? norm_cdf(d1) : norm_cdf(d1) - 1.0;
}

static double norm_pdf(double x) { return std::exp(-0.5 * x * x) / std::sqrt(2 * 3.14159265358979323846); }

double bs_gamma(const Market& m, double K) {
    double d1, d2;
    d1d2(m, K, d1, d2);
    return norm_pdf(d1) / (m.S0 * m.sigma * std::sqrt(m.T));
}

double bs_vega(const Market& m, double K) {
    double d1, d2;
    d1d2(m, K, d1, d2);
    return m.S0 * norm_pdf(d1) * std::sqrt(m.T);
}

// ---------------- European ----------------
Estimate european(const Market& m, double K, bool call, std::uint64_t n_paths, int vr, unsigned threads, std::uint64_t seed, bool fast_rng) {
    const auto t0 = Clock::now();
    const bool anti = vr & 1, control = vr & 2;
    const double drift = (m.r - 0.5 * m.sigma * m.sigma) * m.T, vol = m.sigma * std::sqrt(m.T), df = std::exp(-m.r * m.T);
    const std::uint64_t samples = anti ? n_paths / 2 : n_paths;

    auto one = [&](double z, double& y, double& x, double& d) {
        const double ST = m.S0 * std::exp(drift + vol * z);
        y = df * payoff(ST, K, call);
        x = df * ST;                                            // E[x] = S0 under the risk-neutral measure
        const bool itm = call ? ST > K : ST < K;
        d = itm ? (call ? 1.0 : -1.0) * df * ST / m.S0 : 0.0;  // pathwise delta
    };
    Acc acc = parallel(samples, threads, [&](unsigned w, std::uint64_t cnt, Acc& a) {
      with_normal(fast_rng, seed, w, [&](auto& N) {
        for (std::uint64_t i = 0; i < cnt; ++i) {
            const double z = N();
            double y, x, d;
            one(z, y, x, d);
            if (anti) {
                double y2, x2, d2;
                one(-z, y2, x2, d2);
                y = 0.5 * (y + y2); x = 0.5 * (x + x2); d = 0.5 * (d + d2);
            }
            a.add(y, x, d);
        }
      });
    });
    Estimate e;
    finish(acc, control, m.S0, e.price, e.std_error);
    const double n = static_cast<double>(acc.n), md = acc.sd / n;
    e.delta = md;
    e.delta_se = std::sqrt(std::max(0.0, acc.sdd / n - md * md) / (n - 1));
    e.paths = anti ? 2 * samples : samples;
    e.seconds = seconds_since(t0);
    return e;
}

// ---------------- Asian ----------------
double geometric_asian_call(const Market& m, double K, int n_steps) {
    // ln G is normal: mean ln S0 + (r - s^2/2) dt (n+1)/2, variance s^2 dt (n+1)(2n+1) / (6n)
    const double n = n_steps, dt = m.T / n;
    const double mu = std::log(m.S0) + (m.r - 0.5 * m.sigma * m.sigma) * dt * (n + 1) / 2;
    const double var = m.sigma * m.sigma * dt * (n + 1) * (2 * n + 1) / (6 * n), sd = std::sqrt(var);
    const double d2 = (mu - std::log(K)) / sd, d1 = d2 + sd;
    return std::exp(-m.r * m.T) * (std::exp(mu + 0.5 * var) * norm_cdf(d1) - K * norm_cdf(d2));
}

Estimate asian_call(const Market& m, double K, int n_steps, std::uint64_t n_paths, bool control, unsigned threads, std::uint64_t seed) {
    const auto t0 = Clock::now();
    const double dt = m.T / n_steps, drift = (m.r - 0.5 * m.sigma * m.sigma) * dt, vol = m.sigma * std::sqrt(dt);
    const double df = std::exp(-m.r * m.T);
    Acc acc = parallel(n_paths, threads, [&](unsigned w, std::uint64_t cnt, Acc& a) {
      with_normal(true, seed, w, [&](auto& N) {
        for (std::uint64_t i = 0; i < cnt; ++i) {
            double lnS = std::log(m.S0), sum = 0, sumln = 0;
            for (int k = 0; k < n_steps; ++k) {
                lnS += drift + vol * N();
                sum += std::exp(lnS);
                sumln += lnS;
            }
            const double A = sum / n_steps, G = std::exp(sumln / n_steps);
            a.add(df * std::max(A - K, 0.0), df * std::max(G - K, 0.0), 0.0);
        }
      });
    });
    Estimate e;
    finish(acc, control, geometric_asian_call(m, K, n_steps), e.price, e.std_error);
    e.paths = n_paths;
    e.seconds = seconds_since(t0);
    return e;
}

// ---------------- American put ----------------
namespace {
// Solve A x = b (small dense system) by Gaussian elimination with partial pivoting.
std::vector<double> solve(std::vector<double> A, std::vector<double> b, int n) {
    for (int c = 0; c < n; ++c) {
        int p = c;
        for (int r = c + 1; r < n; ++r)
            if (std::fabs(A[r * n + c]) > std::fabs(A[p * n + c])) p = r;
        if (std::fabs(A[p * n + c]) < 1e-14) throw std::runtime_error("singular regression matrix");
        if (p != c) {
            for (int k = 0; k < n; ++k) std::swap(A[c * n + k], A[p * n + k]);
            std::swap(b[c], b[p]);
        }
        for (int r = c + 1; r < n; ++r) {
            const double f = A[r * n + c] / A[c * n + c];
            for (int k = c; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    std::vector<double> x(n);
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int k = r + 1; k < n; ++k) s -= A[r * n + k] * x[k];
        x[r] = s / A[r * n + r];
    }
    return x;
}
}  // namespace

Estimate american_put_lsm(const Market& m, double K, int n_steps, std::uint64_t n_paths, int degree, std::uint64_t seed) {
    const auto t0 = Clock::now();
    const double dt = m.T / n_steps, drift = (m.r - 0.5 * m.sigma * m.sigma) * dt, vol = m.sigma * std::sqrt(dt);
    const double step_df = std::exp(-m.r * dt);
    const std::size_t N = n_paths, S = n_steps;
    std::vector<double> paths(N * S);   // paths[i*S + j] = price at time (j+1) dt
    FastNormal Z(seed, 0);
    for (std::size_t i = 0; i < N; ++i) {
        double lnS = std::log(m.S0);
        for (std::size_t j = 0; j < S; ++j) {
            lnS += drift + vol * Z();
            paths[i * S + j] = std::exp(lnS);
        }
    }
    std::vector<double> cash(N);   // cash flow of each path, already discounted to the current step
    for (std::size_t i = 0; i < N; ++i) cash[i] = std::max(K - paths[i * S + S - 1], 0.0);

    const int nb = degree + 1;
    for (int j = n_steps - 2; j >= 0; --j) {
        for (std::size_t i = 0; i < N; ++i) cash[i] *= step_df;   // discount one step back
        // regress continuation value on 1, x, x^2, ... over in-the-money paths (x = S/K)
        std::vector<double> AtA(nb * nb, 0.0), Atb(nb, 0.0), phi(nb);
        std::size_t itm = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const double s = paths[i * S + j];
            if (K - s <= 0) continue;
            ++itm;
            const double x = s / K;
            phi[0] = 1;
            for (int k = 1; k < nb; ++k) phi[k] = phi[k - 1] * x;
            for (int a = 0; a < nb; ++a) {
                Atb[a] += phi[a] * cash[i];
                for (int b = 0; b < nb; ++b) AtA[a * nb + b] += phi[a] * phi[b];
            }
        }
        if (itm < static_cast<std::size_t>(2 * nb)) continue;
        const auto beta = solve(AtA, Atb, nb);
        for (std::size_t i = 0; i < N; ++i) {
            const double s = paths[i * S + j], ex = K - s;
            if (ex <= 0) continue;
            const double x = s / K;
            double cont = 0, p = 1;
            for (int k = 0; k < nb; ++k) { cont += beta[k] * p; p *= x; }
            if (ex > cont) cash[i] = ex;   // exercise now
        }
    }
    double sum = 0, sum2 = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const double v = cash[i] * step_df;   // from the first exercise date back to t = 0
        sum += v; sum2 += v * v;
    }
    const double n = static_cast<double>(N), mean = sum / n;
    Estimate e;
    e.price = std::max(mean, std::max(K - m.S0, 0.0));
    e.std_error = std::sqrt(std::max(0.0, sum2 / n - mean * mean) / (n - 1));
    e.paths = n_paths;
    e.seconds = seconds_since(t0);
    return e;
}

double american_put_binomial(const Market& m, double K, int n_steps) {
    const double dt = m.T / n_steps, u = std::exp(m.sigma * std::sqrt(dt)), d = 1 / u;
    const double p = (std::exp(m.r * dt) - d) / (u - d), df = std::exp(-m.r * dt);
    std::vector<double> v(n_steps + 1);
    for (int i = 0; i <= n_steps; ++i) v[i] = std::max(K - m.S0 * std::pow(u, n_steps - i) * std::pow(d, i), 0.0);
    for (int step = n_steps - 1; step >= 0; --step)
        for (int i = 0; i <= step; ++i) {
            const double cont = df * (p * v[i] + (1 - p) * v[i + 1]);
            const double ex = K - m.S0 * std::pow(u, step - i) * std::pow(d, i);
            v[i] = std::max(cont, ex);
        }
    return v[0];
}

// ---------------- Delta hedging ----------------
HedgeStats delta_hedge(const Market& m, double K, int rebalances, std::uint64_t n_paths, unsigned threads, std::uint64_t seed) {
    const double dt = m.T / rebalances, drift = (m.r - 0.5 * m.sigma * m.sigma) * dt, vol = m.sigma * std::sqrt(dt);
    const double premium = bs_price(m, K, true), growth = std::exp(m.r * dt);
    Acc acc = parallel(n_paths, threads, [&](unsigned w, std::uint64_t cnt, Acc& a) {
      with_normal(true, seed, w, [&](auto& N) {
        for (std::uint64_t i = 0; i < cnt; ++i) {
            double S = m.S0, delta = bs_delta(m, K, true);
            double cash = premium - delta * S;   // sold the call, bought delta shares
            for (int k = 1; k <= rebalances; ++k) {
                S *= std::exp(drift + vol * N());
                cash *= growth;
                if (k < rebalances) {
                    const double nd = bs_delta(Market{S, m.r, m.sigma, m.T - k * dt}, K, true);
                    cash -= (nd - delta) * S;
                    delta = nd;
                }
            }
            const double pnl = std::exp(-m.r * m.T) * (cash + delta * S - std::max(S - K, 0.0));
            a.add(pnl, 0.0, 0.0);
        }
      });
    });
    HedgeStats h;
    double price, se;
    finish(acc, false, 0.0, price, se);
    const double n = static_cast<double>(acc.n);
    h.mean_pnl = price;
    h.std_pnl = std::sqrt(std::max(0.0, acc.syy / n - price * price));
    h.premium = premium;
    h.rebalances = rebalances;
    h.paths = n_paths;
    return h;
}

std::vector<double> normal_samples(std::uint64_t n, std::uint64_t seed, bool fast_rng) {
    std::vector<double> out(n);
    with_normal(fast_rng, seed, 0, [&](auto& N) {
        for (auto& v : out) v = N();
    });
    return out;
}

// ---------------- Interpolation ----------------
CubicSpline::CubicSpline(std::vector<double> x, std::vector<double> y) : x_(std::move(x)), y_(std::move(y)), m_(x_.size(), 0.0) {
    const std::size_t n = x_.size();
    if (n < 3 || y_.size() != n) throw std::invalid_argument("need >= 3 knots and matching sizes");
    for (std::size_t i = 1; i < n; ++i)
        if (!(x_[i] > x_[i - 1])) throw std::invalid_argument("knots must be strictly increasing");
    // tridiagonal system for interior second derivatives (Thomas algorithm), natural ends m0 = mn = 0
    std::vector<double> a(n, 0), b(n, 1), c(n, 0), d(n, 0);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        const double h0 = x_[i] - x_[i - 1], h1 = x_[i + 1] - x_[i];
        a[i] = h0; b[i] = 2 * (h0 + h1); c[i] = h1;
        d[i] = 6 * ((y_[i + 1] - y_[i]) / h1 - (y_[i] - y_[i - 1]) / h0);
    }
    for (std::size_t i = 1; i < n; ++i) {
        const double w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    m_[n - 1] = d[n - 1] / b[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) m_[i] = (d[i] - c[i] * m_[i + 1]) / b[i];
}

double CubicSpline::operator()(double t) const {
    if (t <= x_.front()) return y_.front();
    if (t >= x_.back()) return y_.back();
    const std::size_t i = std::upper_bound(x_.begin(), x_.end(), t) - x_.begin() - 1;
    const double h = x_[i + 1] - x_[i], A = (x_[i + 1] - t) / h, B = (t - x_[i]) / h;
    return A * y_[i] + B * y_[i + 1] + ((A * A * A - A) * m_[i] + (B * B * B - B) * m_[i + 1]) * h * h / 6;
}

double linear_interp(const std::vector<double>& x, const std::vector<double>& y, double t) {
    if (t <= x.front()) return y.front();
    if (t >= x.back()) return y.back();
    const std::size_t i = std::upper_bound(x.begin(), x.end(), t) - x.begin() - 1;
    const double w = (t - x[i]) / (x[i + 1] - x[i]);
    return (1 - w) * y[i] + w * y[i + 1];
}

}  // namespace mc
