// heston.hpp  -  Heston model (x = ln S, v = variance): parameters, characteristic function,
// exact x-marginal of the Green's function by Fourier inversion, and a Monte Carlo sampler.
#pragma once
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

struct Params {            // dx = (mu - v/2) dt + sqrt(v) dW1 ;  dv = kappa (theta - v) dt + xi sqrt(v) dW2 ; corr = rho
    double mu,     // drift of x
           kappa,  // mean-reversion speed of v
           theta,  // long-run variance
           xi,     // vol-of-variance
           rho;    // correlation of the two Brownian motions
};

using cd = std::complex<double>;

// Characteristic function of x_T - x_0 given v_0 ("little trap" form, numerically stable).
inline cd heston_cf(double u, double v0, double T, const Params& p) {
    const cd i(0.0, 1.0), iu = i * u;
    const double xi2 = p.xi * p.xi;
    const cd b = p.kappa - p.rho * p.xi * iu;
    const cd d = std::sqrt(b * b + xi2 * (iu + u * u));
    const cd g = (b - d) / (b + d);
    const cd e = std::exp(-d * T);
    const cd C = p.kappa * p.theta / xi2 * ((b - d) * T - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
    const cd D = (b - d) / xi2 * (1.0 - e) / (1.0 - g * e);
    return std::exp(iu * p.mu * T + C + D * v0);
}

// pdf and cdf of y = x_T - x_0 at a single point, midpoint rule on u = (k+1/2) du (avoids u = 0).
struct PdfCdf { double pdf, cdf; };
inline PdfCdf heston_pdf_cdf(double y, double v0, double T, const Params& p, double du = 0.25, int nu = 40000) {
    double sp = 0.0, sc = 0.0;  // sp: pdf integrand sum, sc: cdf integrand sum
    for (int k = 0; k < nu; ++k) {
        const double u = (k + 0.5) * du;
        const cd f = heston_cf(u, v0, T, p) * std::exp(cd(0.0, -u * y));
        sp += f.real();
        sc += f.imag() / u;
        if (k > 50 && std::abs(f) < 1e-12) break;
    }
    return {sp * du / M_PI, 0.5 - sc * du / M_PI};
}

// xoshiro256++ generator (fast, no allocation) + Box-Muller pairs
struct Rng {
    uint64_t s[4];  // 256-bit state
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {  // splitmix64
            seed += 0x9e3779b97f4a7c15ULL; uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; s[i] = z ^ (z >> 31);
        }
    }
    uint64_t next() {
        const uint64_t r = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    double uni() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }  // uniform on (0, 1)
    // one Box-Muller pair of independent standard normals
    void normal2(double& a, double& b) { const double r = std::sqrt(-2.0 * std::log(uni())), t = 2.0 * M_PI * uni(); a = r * std::cos(t); b = r * std::sin(t); }
};

// Monte Carlo (full-truncation Euler) endpoint samples of (x_T - x_0, v_T). Output buffers preallocated by caller.
inline void heston_mc(const Params& p, double v0, double T, int steps, int npaths, uint64_t seed, double* xs, double* vs) {
    Rng rng(seed);
    const double dt = T / steps, sdt = std::sqrt(dt), rho2 = std::sqrt(1.0 - p.rho * p.rho);
    for (int n = 0; n < npaths; ++n) {
        double x = 0.0, v = v0;
        for (int s = 0; s < steps; ++s) {
            double z1, z2; rng.normal2(z1, z2);
            // correlate the shocks; full truncation keeps v non-negative
            const double w1 = z1, w2 = p.rho * z1 + rho2 * z2, vp = v > 0 ? v : 0.0, sv = std::sqrt(vp);
            x += (p.mu - 0.5 * vp) * dt + sv * sdt * w1;
            v += p.kappa * (p.theta - vp) * dt + p.xi * sv * sdt * w2;
        }
        xs[n] = x; vs[n] = v > 0 ? v : 0.0;
    }
}
