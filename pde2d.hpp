// pde2d.hpp  -  2D Green's function of the Heston Fokker-Planck equation on a fixed grid.
// State: (x, s) with x = ln S and s = sqrt(v). In s the diffusion coefficient is constant (xi^2/4),
// which resolves the integrable density singularity of v at v = 0 (Feller ratio < 1 for S&P 500 data) far better than a uniform v grid.
//   Ito:  dx = (mu - s^2/2) dt + s dW1 ;  ds = [kappa (theta - s^2) - xi^2/4] / (2 s) dt + (xi/2) dW2 ;  corr(W1,W2) = rho
//   dp/dt = -d_x Fx - d_s Fs   (conservative form, zero flux on all four walls => probability conserved to round-off)
//   Fx = (mu - s^2/2) p - 1/2 d_x(s^2 p) - 1/2 rho (xi/2) d_s(s p)
//   Fs = a_s p - 1/2 (xi^2/4) d_s p - 1/2 rho (xi/2) d_x(s p),   a_s = [kappa (theta - s^2) - xi^2/4] / (2 s)
// Explicit finite-volume scheme. All buffers are allocated once in the constructor; step() performs no allocation.
// Layout: index(i,j) = j*nx + i (x is the contiguous direction) so every inner loop is unit-stride.
#pragma once
#include "heston.hpp"
#include <algorithm>
#include <vector>

class HestonGreen2D {
public:
    HestonGreen2D(const Params& p, int nx, int ns, double xhalf, double smax)
        : P(p), nx(nx), ns(ns), dx(2.0 * xhalf / (nx - 1)), ds(smax / ns),
          p_(size_t(nx) * ns), q1_(size_t(nx) * ns), q2_(size_t(nx) * ns), fx_(size_t(nx) * ns), fs_(size_t(nx) * ns),
          sc_(ns), ix0_((nx - 1) / 2) {
        for (int j = 0; j < ns; ++j) sc_[j] = (j + 0.5) * ds;
        dtmax_ = 0.3 / (smax * smax / (dx * dx) + 0.25 * p.xi * p.xi / (ds * ds));
    }
    // grid coordinates and sizes
    double x_of(int i) const { return (i - ix0_) * dx; }
    double s_of(int j) const { return sc_[j]; }
    double v_of(int j) const { return sc_[j] * sc_[j]; }
    int nxg() const { return nx; }
    int nsg() const { return ns; }
    double dxg() const { return dx; }
    double dsg() const { return ds; }
    const double* data() const { return p_.data(); }
    int steps_for(double T) const { return int(std::ceil(T / dtmax_)); }

    // delta source in cell (x = 0, s nearest to sqrt(v0)). Returns the snapped v0 = s_cell^2.
    double set_delta(double v0) {
        std::fill(p_.begin(), p_.end(), 0.0);
        int j0 = std::min(ns - 1, std::max(0, int(std::sqrt(v0) / ds)));
        p_[size_t(j0) * nx + ix0_] = 1.0 / (dx * ds);
        return sc_[j0] * sc_[j0];
    }

    void step(double dt) {
        const double mu = P.mu, kap = P.kappa, th = P.theta, xi = P.xi, rho = P.rho;
        const double ix = 1.0 / dx, is = 1.0 / ds, cxs = 0.5 * rho * 0.5 * xi, dss = 0.5 * 0.25 * xi * xi;
        double* __restrict p = p_.data(); double* __restrict q1 = q1_.data(); double* __restrict q2 = q2_.data();
        double* __restrict fx = fx_.data(); double* __restrict fs = fs_.data();
        // pass 1: q1 = s p, q2 = s^2 p
        for (int j = 0; j < ns; ++j) {
            const double s = sc_[j], s2 = s * s; const size_t o = size_t(j) * nx;
            for (int i = 0; i < nx; ++i) { q1[o + i] = s * p[o + i]; q2[o + i] = s2 * p[o + i]; }
        }
        // pass 2a: x-fluxes on faces (i+1/2, j)
        for (int j = 0; j < ns; ++j) {
            const double s = sc_[j];
            const int jm = j > 0 ? j - 1 : j, jp = j < ns - 1 ? j + 1 : j;
            const double sc = (jp > jm) ? 1.0 / ((jp - jm) * ds) : 0.0;
            const double* pr = p + size_t(j) * nx; const double* q2r = q2 + size_t(j) * nx;
            const double* qm = q1 + size_t(jm) * nx; const double* qp = q1 + size_t(jp) * nx;
            double* f = fx + size_t(j) * nx; const double a = mu - 0.5 * s * s;
            for (int i = 0; i < nx - 1; ++i) {
                const double dqs = 0.5 * ((qp[i] - qm[i]) + (qp[i + 1] - qm[i + 1])) * sc;
                f[i] = a * 0.5 * (pr[i] + pr[i + 1]) - 0.5 * (q2r[i + 1] - q2r[i]) * ix - cxs * dqs;
            }
            f[nx - 1] = 0.0;
        }
        // pass 2b: s-fluxes on faces (i, j+1/2); zero flux at s=0 and s=smax
        for (int j = 0; j < ns - 1; ++j) {
            const double sf = (j + 1) * ds;
            const double a = (kap * (th - sf * sf) - 0.25 * xi * xi) / (2.0 * sf);
            const double* p0 = p + size_t(j) * nx; const double* p1 = p + size_t(j + 1) * nx;
            const double* a0 = q1 + size_t(j) * nx; const double* a1 = q1 + size_t(j + 1) * nx;
            double* f = fs + size_t(j) * nx;
            for (int i = 0; i < nx; ++i) {
                const int im = i > 0 ? i - 1 : i, ip = i < nx - 1 ? i + 1 : i;
                const double sc = (ip > im) ? 1.0 / ((ip - im) * dx) : 0.0;
                const double dqx = 0.5 * ((a0[ip] - a0[im]) + (a1[ip] - a1[im])) * sc;
                f[i] = a * 0.5 * (p0[i] + p1[i]) - dss * (p1[i] - p0[i]) * is - cxs * dqx;
            }
        }
        for (int i = 0; i < nx; ++i) fs[size_t(ns - 1) * nx + i] = 0.0;
        // pass 3: divergence of the fluxes
        for (int j = 0; j < ns; ++j) {
            double* pr = p + size_t(j) * nx; const double* f = fx + size_t(j) * nx;
            const double* fb = j > 0 ? fs + size_t(j - 1) * nx : nullptr; const double* ft = fs + size_t(j) * nx;
            pr[0] -= dt * (f[0] * ix + (ft[0] - (fb ? fb[0] : 0.0)) * is);
            for (int i = 1; i < nx; ++i) pr[i] -= dt * ((f[i] - f[i - 1]) * ix + (ft[i] - (fb ? fb[i] : 0.0)) * is);
        }
    }

    // integrate to time T in one call; returns the number of steps taken
    int run(double T) { const int n = steps_for(T); const double dt = T / n; for (int k = 0; k < n; ++k) step(dt); return n; }

    // diagnostics: total probability mass, most negative cell value, marginals
    double mass() const { double s = 0; for (double a : p_) s += a; return s * dx * ds; }
    double min_value() const { return *std::min_element(p_.begin(), p_.end()); }
    void x_marginal(std::vector<double>& out) const { out.assign(nx, 0.0); for (int j = 0; j < ns; ++j) for (int i = 0; i < nx; ++i) out[i] += p_[size_t(j) * nx + i] * ds; }
    void s_marginal(std::vector<double>& out) const { out.assign(ns, 0.0); for (int j = 0; j < ns; ++j) { double s = 0; for (int i = 0; i < nx; ++i) s += p_[size_t(j) * nx + i]; out[j] = s * dx; } }

private:
    Params P; int nx, ns; double dx, ds, dtmax_;              // model, grid shape, stable step size
    std::vector<double> p_, q1_, q2_, fx_, fs_, sc_;          // density, work buffers, fluxes, s coordinates
    int ix0_;                                                 // index of x = 0
};
