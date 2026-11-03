// Random number generation for the Monte Carlo engine.
//  - StdNormal:  std::mt19937_64 + std::normal_distribution (the standard-library baseline)
//  - FastNormal: xoshiro256** (Blackman & Vigna) + Marsaglia-Tsang ziggurat normal sampler.
// Each worker thread gets its own stream; FastNormal streams are separated with xoshiro's jump()
// (2^128 steps apart), so threads never overlap.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <random>

namespace mc {

class Xoshiro256ss {
public:
    explicit Xoshiro256ss(std::uint64_t seed) {
        std::uint64_t x = seed;
        for (auto& v : s_) v = splitmix64(x);
    }
    std::uint64_t next() {
        const std::uint64_t result = rotl(s_[1] * 5, 7) * 9, t = s_[1] << 17;
        s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }
    void jump() {   // advance 2^128 steps
        static constexpr std::uint64_t J[] = {0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL, 0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL};
        std::array<std::uint64_t, 4> t{0, 0, 0, 0};
        for (std::uint64_t j : J)
            for (int b = 0; b < 64; ++b) {
                if (j & (std::uint64_t{1} << b))
                    for (int k = 0; k < 4; ++k) t[k] ^= s_[k];
                next();
            }
        s_ = t;
    }
    double uniform_open() { return ((next() >> 11) + 0.5) * 0x1.0p-53; }   // in (0, 1)

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    static std::uint64_t splitmix64(std::uint64_t& x) {
        std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::array<std::uint64_t, 4> s_{};
};

// Marsaglia & Tsang (2000) ziggurat with 128 layers.
struct ZigguratTables {
    std::uint32_t kn[128];
    double wn[128], fn[128];
    ZigguratTables() {
        const double m1 = 2147483648.0, vn = 9.91256303526217e-3;
        double dn = 3.442619855899, tn = dn;
        const double q = vn / std::exp(-0.5 * dn * dn);
        kn[0] = static_cast<std::uint32_t>((dn / q) * m1);
        kn[1] = 0;
        wn[0] = q / m1;
        wn[127] = dn / m1;
        fn[0] = 1.0;
        fn[127] = std::exp(-0.5 * dn * dn);
        for (int i = 126; i >= 1; --i) {
            dn = std::sqrt(-2.0 * std::log(vn / dn + std::exp(-0.5 * dn * dn)));
            kn[i + 1] = static_cast<std::uint32_t>((dn / tn) * m1);
            tn = dn;
            fn[i] = std::exp(-0.5 * dn * dn);
            wn[i] = dn / m1;
        }
    }
};

inline const ZigguratTables& zig_tables() {
    static const ZigguratTables t;
    return t;
}

class FastNormal {
public:
    FastNormal(std::uint64_t seed, unsigned stream) : g_(seed), t_(zig_tables()) {
        for (unsigned i = 0; i < stream; ++i) g_.jump();
    }
    double operator()() {
        const std::int32_t hz = static_cast<std::int32_t>(g_.next() >> 32);
        const std::uint32_t iz = static_cast<std::uint32_t>(hz) & 127u;
        if (abs32(hz) < t_.kn[iz]) return hz * t_.wn[iz];   // ~99% of draws: one multiply
        return tail(hz, iz);
    }

private:
    static std::uint32_t abs32(std::int32_t v) { return v < 0 ? static_cast<std::uint32_t>(-static_cast<std::int64_t>(v)) : static_cast<std::uint32_t>(v); }
    double tail(std::int32_t hz, std::uint32_t iz) {
        const double r = 3.442620;
        for (;;) {
            double x = hz * t_.wn[iz];
            if (iz == 0) {   // base strip: sample from the tail beyond r
                double y;
                do {
                    x = -std::log(g_.uniform_open()) / r;
                    y = -std::log(g_.uniform_open());
                } while (y + y < x * x);
                return hz > 0 ? r + x : -r - x;
            }
            if (t_.fn[iz] + g_.uniform_open() * (t_.fn[iz - 1] - t_.fn[iz]) < std::exp(-0.5 * x * x)) return x;
            hz = static_cast<std::int32_t>(g_.next() >> 32);
            iz = static_cast<std::uint32_t>(hz) & 127u;
            if (abs32(hz) < t_.kn[iz]) return hz * t_.wn[iz];
        }
    }
    Xoshiro256ss g_;
    const ZigguratTables& t_;
};

class StdNormal {
public:
    StdNormal(std::uint64_t seed, unsigned stream) {
        std::seed_seq seq{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32), stream, 0x9E3779B9u};
        eng_.seed(seq);
    }
    double operator()() { return nd_(eng_); }

private:
    std::mt19937_64 eng_;
    std::normal_distribution<double> nd_{0.0, 1.0};
};

// Run f(gen) with the chosen generator (templated, so the hot loop is inlined for each).
template <class F>
void with_normal(bool fast, std::uint64_t seed, unsigned stream, F&& f) {
    if (fast) {
        FastNormal g(seed, stream);
        f(g);
    } else {
        StdNormal g(seed, stream);
        f(g);
    }
}

}  // namespace mc
