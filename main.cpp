// main.cpp - calibrate Heston to S&P 500 + VIX, compute the 2D Green's function G(x,v,t | 0,v0) by PDE,
// verify it (exact CF marginal, Monte Carlo), compare with empirical joint data, run out-of-sample tests, benchmark.
#include "pde2d.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static const double DT = 1.0 / 252.0;

struct Data { std::vector<std::string> date; std::vector<double> x, vix2; };   // x = ln SPX, vix2 = (VIX/100)^2

// read date,SPX,VIX rows; store log price and squared VIX fraction
static Data load(const char* path) {
    Data d; std::ifstream f(path); std::string line; std::getline(f, line);
    while (std::getline(f, line)) {
        std::stringstream ss(line); std::string a, b, c; std::getline(ss, a, ','); std::getline(ss, b, ','); std::getline(ss, c, ',');
        d.date.push_back(a); d.x.push_back(std::log(std::atof(b.c_str()))); double vx = std::atof(c.c_str()) / 100.0; d.vix2.push_back(vx * vx);
    }
    return d;
}
static double mean(const double* a, size_t n) { double s = 0; for (size_t i = 0; i < n; ++i) s += a[i]; return s / n; }

struct Calib { Params p; double c; double mean_v; };
// Calibrate on rows [a,b): variance proxy v = c*(VIX/100)^2, c matches mean(v) to realised variance of returns.
static Calib calibrate(const Data& d, size_t a, size_t b, size_t h = 1) {
    // Regression step of h trading days (h = 1: daily; h = 21: monthly persistence, matches the forecast horizon)
    const double Dh = h * DT; size_t n = b - a; std::vector<double> r(n - h);
    for (size_t t = 0; t + h < n; ++t) r[t] = d.x[a + t + h] - d.x[a + t];
    double mr = mean(r.data(), r.size()) / h, var = 0; for (size_t t = 0; t + 1 < n; ++t) { double z = d.x[a + t + 1] - d.x[a + t] - mr; var += z * z; } var /= (n - 2);
    double mv = mean(&d.vix2[a], n);
    Calib C; C.c = var / DT / mv;
    std::vector<double> v(n); for (size_t t = 0; t < n; ++t) v[t] = C.c * d.vix2[a + t];
    C.mean_v = mean(v.data(), n);
    // AR(1) on v:  v_{t+1} = A + B v_t + e
    double sx = 0, sy = 0, sxx = 0, sxy = 0; size_t m = n - h;
    for (size_t t = 0; t < m; ++t) { sx += v[t]; sy += v[t + h]; sxx += v[t] * v[t]; sxy += v[t] * v[t + h]; }
    double B = (m * sxy - sx * sy) / (m * sxx - sx * sx), A = (sy - B * sx) / m;
    C.p.kappa = -std::log(B) / Dh; C.p.theta = A / (1 - B);
    std::vector<double> e(m), e2(m);
    for (size_t t = 0; t < m; ++t) { e[t] = v[t + h] - A - B * v[t]; e2[t] = e[t] * e[t]; }
    // conditional variance regression  e^2 = alpha + beta v   (beta = xi^2 (e^{-k dt} - e^{-2k dt}) / k)
    double sx2 = 0, sxy2 = 0; for (size_t t = 0; t < m; ++t) { sx2 += e2[t]; sxy2 += v[t] * e2[t]; }
    double beta = (m * sxy2 - sx * sx2) / (m * sxx - sx * sx);
    double kk = C.p.kappa; C.p.xi = std::sqrt(std::max(1e-6, beta * kk / (std::exp(-kk * Dh) - std::exp(-2 * kk * Dh))));
    C.p.mu = mr / DT + 0.5 * C.mean_v;  // mr is the mean daily log return
    // rho: correlation of standardised return shock and standardised variance shock
    double s1 = 0, s2 = 0, s11 = 0, s22 = 0, s12 = 0;
    for (size_t t = 0; t < m; ++t) {
        double z1 = (r[t] - (C.p.mu - 0.5 * v[t]) * Dh) / std::sqrt(v[t] * Dh), z2 = e[t] / std::sqrt(v[t]);
        s1 += z1; s2 += z2; s11 += z1 * z1; s22 += z2 * z2; s12 += z1 * z2;
    }
    double cov = s12 / m - s1 / m * s2 / m; C.p.rho = cov / std::sqrt((s11 / m - s1 * s1 / (double)m / m) * (s22 / m - s2 * s2 / (double)m / m));
    return C;
}

// interpolated quantile of a gridded pdf
static double quant(const std::vector<double>& pdf, double dx, double x0, double q) {   // from gridded pdf
    double c = 0; for (size_t i = 0; i < pdf.size(); ++i) { double nc = c + pdf[i] * dx; if (nc >= q) return x0 + i * dx - dx * (nc - q) / (pdf[i] * dx + 1e-300); c = nc; } return x0 + (pdf.size() - 1) * dx;
}
// mean, std, skewness, excess kurtosis of a gridded pdf
static void moments(const std::vector<double>& pdf, double dx, double x0, double out[4]) {
    double m0 = 0, m1 = 0; for (size_t i = 0; i < pdf.size(); ++i) { m0 += pdf[i] * dx; m1 += pdf[i] * dx * (x0 + i * dx); }
    m1 /= m0; double m2 = 0, m3 = 0, m4 = 0; for (size_t i = 0; i < pdf.size(); ++i) { double y = x0 + i * dx - m1, w = pdf[i] * dx / m0; m2 += w * y * y; m3 += w * y * y * y; m4 += w * y * y * y * y; }
    out[0] = m1; out[1] = std::sqrt(m2); out[2] = m3 / std::pow(m2, 1.5); out[3] = m4 / (m2 * m2) - 3;
}

struct Case { std::string tag; double v0; double T; };   // one Green's-function run: label, starting variance, horizon

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* dpath = argc > 1 ? argv[1] : "../data/spx_vix.csv";
    const std::string out = argc > 2 ? argv[2] : "../results/";
    Data d = load(dpath); const size_t N = d.x.size();
    std::ofstream sum(out + "summary.txt"); sum.setf(std::ios::scientific); sum.precision(6);
    auto K = [&](const std::string& k, double v) { sum << k << " " << v << std::endl; std::printf("%-28s %.6g\n", k.c_str(), v); };
    std::printf("rows %zu  %s -> %s\n", N, d.date.front().c_str(), d.date.back().c_str());
    K("n_rows", N);

    // ---------- 1. calibration: full sample and train (1990-2009)
    size_t split = 0; while (d.date[split] < "2010-01-01") ++split;
    Calib full = calibrate(d, 0, N, 21), train = calibrate(d, 0, split, 21), daily = calibrate(d, 0, N, 1);
    auto show = [&](const char* nm, const Calib& c) {
        K(std::string(nm) + "_kappa", c.p.kappa); K(std::string(nm) + "_theta", c.p.theta); K(std::string(nm) + "_xi", c.p.xi);
        K(std::string(nm) + "_rho", c.p.rho); K(std::string(nm) + "_mu", c.p.mu); K(std::string(nm) + "_c", c.c);
        K(std::string(nm) + "_feller", 2 * c.p.kappa * c.p.theta / (c.p.xi * c.p.xi)); };
    show("full", full); show("train", train); show("daily", daily); K("split_index", split);
    const Params P = full.p;
    std::vector<double> vfull(N); for (size_t t = 0; t < N; ++t) vfull[t] = full.c * d.vix2[t];
    std::vector<double> vs = vfull; std::sort(vs.begin(), vs.end());
    auto pct = [&](double q) { return vs[size_t(q * (N - 1))]; };
    const double vlast = vfull[N - 1];
    K("v_p10", pct(.1)); K("v_p50", pct(.5)); K("v_p90", pct(.9)); K("v_p99", pct(.99)); K("v_max", vs.back()); K("v_last", vlast);

    // ---------- 2. 2D Green's function for several starting variances, horizon 21 days
    const int NX = 321, NV = 90; const double XH = 0.8, SMAX = 0.75;
    std::vector<Case> cases = {{"low", pct(.1), 21 * DT}, {"mid", pct(.5), 21 * DT}, {"high", pct(.9), 21 * DT},
                               {"now21", vlast, 21 * DT}, {"now5", vlast, 5 * DT}};
    HestonGreen2D G(P, NX, NV, XH, SMAX);
    const int NMC = 400000, MCSTEPS = 200;
    std::vector<double> mx(NMC), mv(NMC), xm, vm;
    for (auto& cs : cases) {
        double v0 = G.set_delta(cs.v0);
        auto t0 = Clock::now(); int ns = G.run(cs.T); auto t1 = Clock::now();
        const std::string k = "pde_" + cs.tag + "_";
        K(k + "v0_snapped", v0); K(k + "T_days", cs.T / DT); K(k + "steps", ns); K(k + "seconds", secs(t0, t1));
        K(k + "mass", G.mass()); K(k + "minval", G.min_value());
        G.x_marginal(xm); G.s_marginal(vm);
        // exact x-marginal from the characteristic function, and Monte Carlo
        auto m0 = Clock::now(); heston_mc(P, v0, cs.T, MCSTEPS, NMC, 12345, mx.data(), mv.data()); auto m1 = Clock::now();
        K(k + "mc_seconds", secs(m0, m1));
        std::vector<double> cf(NX), hx(NX, 0.0), hv(NV, 0.0);
        double l1 = 0, linf = 0, l1mc = 0;
        for (int i = 0; i < NX; ++i) { cf[i] = heston_pdf_cdf(G.x_of(i), v0, cs.T, P).pdf; l1 += std::fabs(xm[i] - cf[i]) * G.dxg(); linf = std::max(linf, std::fabs(xm[i] - cf[i])); }
        for (int n = 0; n < NMC; ++n) {
            int i = int(std::lround(mx[n] / G.dxg())) + (NX - 1) / 2; if (i >= 0 && i < NX) hx[i] += 1.0 / (NMC * G.dxg());
            int j = int(std::sqrt(mv[n]) / G.dsg()); if (j >= NV) j = NV - 1; hv[j] += 1.0 / (NMC * G.dsg());
        }
        double l1v = 0; for (int j = 0; j < NV; ++j) l1v += std::fabs(vm[j] - hv[j]) * G.dsg();
        for (int i = 0; i < NX; ++i) l1mc += std::fabs(xm[i] - hx[i]) * G.dxg();
        K(k + "L1_x_vs_cf", l1); K(k + "Linf_x_vs_cf", linf); K(k + "L1_x_vs_mc", l1mc); K(k + "L1_s_vs_mc", l1v);
        double mo[4]; moments(xm, G.dxg(), G.x_of(0), mo);
        K(k + "x_mean", mo[0]); K(k + "x_std", mo[1]); K(k + "x_skew", mo[2]); K(k + "x_exkurt", mo[3]);
        double ev = 0, ev2 = 0; for (int j = 0; j < NV; ++j) { ev += vm[j] * G.dsg() * G.v_of(j); ev2 += vm[j] * G.dsg() * G.v_of(j) * G.v_of(j); }
        K(k + "v_mean", ev); K(k + "v_std", std::sqrt(ev2 - ev * ev));
        // exact E[v_T] = theta + (v0-theta) e^{-kappa T}
        K(k + "v_mean_exact", P.theta + (v0 - P.theta) * std::exp(-P.kappa * cs.T));
        // correlation between x and v at T
        double cxy = 0; const double* pp = G.data();
        for (int j = 0; j < NV; ++j) for (int i = 0; i < NX; ++i) cxy += pp[size_t(j) * NX + i] * G.dxg() * G.dsg() * (G.x_of(i) - mo[0]) * (G.v_of(j) - ev);
        K(k + "corr_xv", cxy / (mo[1] * std::sqrt(ev2 - ev * ev)));
        K(k + "q05", quant(xm, G.dxg(), G.x_of(0), .05)); K(k + "q50", quant(xm, G.dxg(), G.x_of(0), .50)); K(k + "q95", quant(xm, G.dxg(), G.x_of(0), .95));
        K(k + "q01", quant(xm, G.dxg(), G.x_of(0), .01));
        // write marginals
        { std::ofstream f(out + "xmarg_" + cs.tag + ".csv"); f << "x,pde,cf,mc\n"; for (int i = 0; i < NX; ++i) f << G.x_of(i) << "," << xm[i] << "," << cf[i] << "," << hx[i] << "\n"; }
        { std::ofstream f(out + "vmarg_" + cs.tag + ".csv"); f << "s,pde,mc\n"; for (int j = 0; j < NV; ++j) f << G.s_of(j) << "," << vm[j] << "," << hv[j] << "\n"; }
        // joint, block-averaged 4x4 for plotting
        { std::ofstream f(out + "joint_" + cs.tag + ".csv"); const int bx = 4, bv = 4;
          f << "s\\x"; for (int i = 0; i + bx <= NX; i += bx) f << "," << G.x_of(i + bx / 2); f << "\n";
          for (int j = 0; j + bv <= NV; j += bv) { f << G.s_of(j + bv / 2); for (int i = 0; i + bx <= NX; i += bx) { double s = 0; for (int a = 0; a < bv; ++a) for (int b = 0; b < bx; ++b) s += pp[size_t(j + a) * NX + i + b]; f << "," << s / (bx * bv); } f << "\n"; } }
        // empirical pairs: days whose variance is within +-10% of v0, 21-day (or 5-day) horizon
        { int h = int(std::lround(cs.T / DT)); std::ofstream f(out + "emp_" + cs.tag + ".csv"); f << "y,vT\n"; int cnt = 0; std::vector<double> ys, vts;
          for (size_t t = 0; t + h < N; ++t) if (std::fabs(vfull[t] / v0 - 1.0) < 0.10) { double y = d.x[t + h] - d.x[t]; f << y << "," << vfull[t + h] << "\n"; ys.push_back(y); vts.push_back(vfull[t + h]); ++cnt; }
          K(k + "emp_n", cnt);
          if (cnt > 10) { double my = mean(ys.data(), cnt), mvv = mean(vts.data(), cnt), s2 = 0, s3 = 0, s4 = 0, sv2 = 0, sc = 0;
            for (int n = 0; n < cnt; ++n) { double a = ys[n] - my, b = vts[n] - mvv; s2 += a * a; s3 += a * a * a; s4 += a * a * a * a; sv2 += b * b; sc += a * b; }
            s2 /= cnt; K(k + "emp_x_mean", my); K(k + "emp_x_std", std::sqrt(s2)); K(k + "emp_x_skew", s3 / cnt / std::pow(s2, 1.5)); K(k + "emp_x_exkurt", s4 / cnt / (s2 * s2) - 3);
            K(k + "emp_v_mean", mvv); K(k + "emp_v_std", std::sqrt(sv2 / cnt)); K(k + "emp_corr_xv", sc / cnt / std::sqrt(s2 * sv2 / cnt)); } }
    }

    // ---------- 3. grid convergence at the median variance, 21 days
    { struct L { int nx, nv; }; L lv[3] = {{161, 45}, {321, 90}, {641, 180}};
      for (int a = 0; a < 3; ++a) {
        HestonGreen2D g(P, lv[a].nx, lv[a].nv, XH, SMAX); double v0 = g.set_delta(pct(.5));
        double best = 1e9; int ns = 0;
        for (int rep = 0; rep < (a < 2 ? 3 : 1); ++rep) { g.set_delta(pct(.5)); auto t0 = Clock::now(); ns = g.run(21 * DT); best = std::min(best, secs(t0, Clock::now())); }
        std::vector<double> m; g.x_marginal(m); double l1 = 0; for (int i = 0; i < g.nxg(); ++i) l1 += std::fabs(m[i] - heston_pdf_cdf(g.x_of(i), v0, 21 * DT, P).pdf) * g.dxg();
        const std::string k = "conv" + std::to_string(a) + "_"; K(k + "nx", lv[a].nx); K(k + "nv", lv[a].nv); K(k + "steps", ns); K(k + "seconds", best);
        K(k + "cell_updates_per_s", double(lv[a].nx) * lv[a].nv * ns / best); K(k + "L1_x_vs_cf", l1); K(k + "mass", g.mass()); } }

    // ---------- 4. out-of-sample (train <2010, test >=2010): conditional density of y = x_{t+h}-x_t given v_t
    { const Params Q = train.p; std::vector<double> vt(N); for (size_t t = 0; t < N; ++t) vt[t] = train.c * d.vix2[t];
      std::vector<double> rr; for (size_t t = 1; t < split; ++t) rr.push_back(d.x[t] - d.x[t - 1]);
      double mr = mean(rr.data(), rr.size()), vr = 0; for (double z : rr) vr += (z - mr) * (z - mr); vr /= rr.size() - 1;
      for (int h : {1, 5, 21}) {
        double ls[3] = {0, 0, 0}; int n = 0; std::vector<double> pit[3]; double se_h = 0, se_p = 0;
        for (size_t t = split; t + h < N; t += h) {
            double y = d.x[t + h] - d.x[t], v = vt[t], H = h * DT;
            auto ph = heston_pdf_cdf(y, v, H, Q, 0.25, 40000);
            auto g = [&](double mu, double var) { double s = std::sqrt(var); double z = (y - mu) / s; return PdfCdf{std::exp(-0.5 * z * z) / (s * std::sqrt(2 * M_PI)), 0.5 * std::erfc(-z / std::sqrt(2.0))}; };
            PdfCdf p0 = g(mr * h, vr * h), p1 = g((Q.mu - 0.5 * v) * H, v * H);
            PdfCdf pp[3] = {p0, p1, ph};
            for (int m = 0; m < 3; ++m) { ls[m] += std::log(std::max(pp[m].pdf, 1e-300)); pit[m].push_back(pp[m].cdf); }
            double ev = Q.theta + (v - Q.theta) * std::exp(-Q.kappa * H), act = vt[t + h]; se_h += (ev - act) * (ev - act); se_p += (v - act) * (v - act); ++n;
        }
        const char* nm[3] = {"bs_const", "bs_spotvar", "heston2d"};
        for (int m = 0; m < 3; ++m) {
            std::sort(pit[m].begin(), pit[m].end()); double ks = 0, lo = 0, hi = 0;
            for (int i = 0; i < n; ++i) { ks = std::max(ks, std::max(std::fabs(pit[m][i] - (i + 1.0) / n), std::fabs(pit[m][i] - double(i) / n))); lo += pit[m][i] < 0.01; hi += pit[m][i] > 0.99; }
            std::string k = "oos_h" + std::to_string(h) + "_" + nm[m] + "_"; K(k + "logscore", ls[m] / n); K(k + "pit_ks", ks); K(k + "viol_lo1pct", lo / n); K(k + "viol_hi1pct", hi / n);
        }
        K("oos_h" + std::to_string(h) + "_n", n); K("oos_h" + std::to_string(h) + "_rmse_v_heston", std::sqrt(se_h / n)); K("oos_h" + std::to_string(h) + "_rmse_v_persist", std::sqrt(se_p / n));
      } }

    // ---------- 5. micro-benchmarks
    { auto t0 = Clock::now(); double acc = 0; for (int i = 0; i < 200; ++i) acc += heston_pdf_cdf(0.01 * (i % 7 - 3), 0.03 + 1e-4 * i, 21 * DT, P).pdf; double s = secs(t0, Clock::now());
      K("bench_cf_pdfcdf_us", s / 200 * 1e6); K("bench_acc", acc);
      HestonGreen2D g(P, NX, NV, XH, SMAX); g.set_delta(pct(.5)); const int ns = 2000; double dt = 21 * DT / g.steps_for(21 * DT);
      auto a = Clock::now(); for (int i = 0; i < ns; ++i) g.step(dt); double ss = secs(a, Clock::now());
      K("bench_step_us", ss / ns * 1e6); K("bench_ns_per_cell_step", ss / ns / (double(NX) * NV) * 1e9);
      const int npth = 100000; std::vector<double> a1(npth), b1(npth); auto m0 = Clock::now(); heston_mc(P, pct(.5), 21 * DT, MCSTEPS, npth, 7, a1.data(), b1.data());
      K("bench_mc_paths_per_s", npth / secs(m0, Clock::now())); }
    std::printf("done\n");
    return 0;
}
