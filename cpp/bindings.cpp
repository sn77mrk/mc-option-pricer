// Python bindings (pybind11): heavy loops run in C++ with the GIL released.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <thread>

#include "mc.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

static py::dict to_dict(const mc::Estimate& e) {
    return py::dict("price"_a = e.price, "std_error"_a = e.std_error, "delta"_a = e.delta, "delta_se"_a = e.delta_se,
                    "paths"_a = e.paths, "seconds"_a = e.seconds);
}

static unsigned default_threads() { return std::max(1u, std::thread::hardware_concurrency()); }

PYBIND11_MODULE(mcpricer, m) {
    m.doc() = "Monte Carlo option pricing engine (C++17, multithreaded)";
    m.def("hardware_threads", &default_threads);

    m.def("bs_price", [](double S0, double K, double r, double sigma, double T, bool call) {
        return mc::bs_price({S0, r, sigma, T}, K, call);
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "call"_a = true);
    m.def("bs_greeks", [](double S0, double K, double r, double sigma, double T, bool call) {
        mc::Market mk{S0, r, sigma, T};
        return py::dict("delta"_a = mc::bs_delta(mk, K, call), "gamma"_a = mc::bs_gamma(mk, K), "vega"_a = mc::bs_vega(mk, K));
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "call"_a = true);

    m.def("european", [](double S0, double K, double r, double sigma, double T, bool call, std::uint64_t paths, int vr,
                         unsigned threads, std::uint64_t seed, bool fast_rng) {
        mc::Estimate e;
        {
            py::gil_scoped_release release;
            e = mc::european({S0, r, sigma, T}, K, call, paths, vr, threads ? threads : default_threads(), seed, fast_rng);
        }
        return to_dict(e);
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "call"_a = true, "paths"_a = 1000000, "vr"_a = 0, "threads"_a = 0, "seed"_a = 42,
       "fast_rng"_a = true,
       "European option. vr: 0 none, 1 antithetic, 2 control variate, 3 both. threads=0 -> all cores. "
       "fast_rng: xoshiro256** + ziggurat (True) or std::mt19937_64 + std::normal_distribution (False).");
    m.def("normal_samples", [](std::uint64_t n, std::uint64_t seed, bool fast_rng) {
        return mc::normal_samples(n, seed, fast_rng);
    }, "n"_a, "seed"_a = 1, "fast_rng"_a = true);

    m.def("asian_call", [](double S0, double K, double r, double sigma, double T, int steps, std::uint64_t paths, bool control,
                           unsigned threads, std::uint64_t seed) {
        mc::Estimate e;
        {
            py::gil_scoped_release release;
            e = mc::asian_call({S0, r, sigma, T}, K, steps, paths, control, threads ? threads : default_threads(), seed);
        }
        return to_dict(e);
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "steps"_a = 252, "paths"_a = 100000, "control"_a = true, "threads"_a = 0, "seed"_a = 42);
    m.def("geometric_asian_call", [](double S0, double K, double r, double sigma, double T, int steps) {
        return mc::geometric_asian_call({S0, r, sigma, T}, K, steps);
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "steps"_a = 252);

    m.def("american_put_lsm", [](double S0, double K, double r, double sigma, double T, int steps, std::uint64_t paths, int degree,
                                 std::uint64_t seed) {
        mc::Estimate e;
        {
            py::gil_scoped_release release;
            e = mc::american_put_lsm({S0, r, sigma, T}, K, steps, paths, degree, seed);
        }
        return to_dict(e);
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "steps"_a = 50, "paths"_a = 100000, "degree"_a = 3, "seed"_a = 42);
    m.def("american_put_binomial", [](double S0, double K, double r, double sigma, double T, int steps) {
        py::gil_scoped_release release;
        return mc::american_put_binomial({S0, r, sigma, T}, K, steps);
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "steps"_a = 2000);

    m.def("delta_hedge", [](double S0, double K, double r, double sigma, double T, int rebalances, std::uint64_t paths,
                            unsigned threads, std::uint64_t seed) {
        mc::HedgeStats h;
        {
            py::gil_scoped_release release;
            h = mc::delta_hedge({S0, r, sigma, T}, K, rebalances, paths, threads ? threads : default_threads(), seed);
        }
        return py::dict("mean_pnl"_a = h.mean_pnl, "std_pnl"_a = h.std_pnl, "premium"_a = h.premium,
                        "rebalances"_a = h.rebalances, "paths"_a = h.paths);
    }, "S0"_a, "K"_a, "r"_a, "sigma"_a, "T"_a, "rebalances"_a = 52, "paths"_a = 20000, "threads"_a = 0, "seed"_a = 42);

    py::class_<mc::CubicSpline>(m, "CubicSpline")
        .def(py::init<std::vector<double>, std::vector<double>>(), "x"_a, "y"_a)
        .def("__call__", [](const mc::CubicSpline& s, double t) { return s(t); })
        .def("eval", [](const mc::CubicSpline& s, const std::vector<double>& ts) {
            std::vector<double> out(ts.size());
            for (std::size_t i = 0; i < ts.size(); ++i) out[i] = s(ts[i]);
            return out;
        });
    m.def("linear_interp", [](const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& ts) {
        std::vector<double> out(ts.size());
        for (std::size_t i = 0; i < ts.size(); ++i) out[i] = mc::linear_interp(x, y, ts[i]);
        return out;
    }, "x"_a, "y"_a, "t"_a);
}
