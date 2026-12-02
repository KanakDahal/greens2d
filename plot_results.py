"""Make all figures from the CSV files written by the C++ program
(results/*.csv, results/summary.txt). Saves PNGs into figs/.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
F = os.path.join(R, "..", "figs")

plt.rcParams.update({"figure.dpi": 150, "font.size": 8, "axes.grid": True, "grid.alpha": .3})

# scalar run parameters written by the C++ program
S = {l.split()[0]: float(l.split()[1]) for l in open(f"{R}/summary.txt") if len(l.split()) == 2}

rd = lambda f: np.genfromtxt(f"{R}/{f}", delimiter=",", names=True)  # read a results CSV

names = {"low": "low variance (10th pct)", "mid": "median variance",
         "high": "high variance (90th pct)", "now21": "today's variance, 21 d"}

# 1. joint Green's function in (log-return x, variance v), four starting points
fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.7), sharey=True)
for a, t in zip(ax, ["low", "mid", "high", "now21"]):
    M = np.genfromtxt(f"{R}/joint_{t}.csv", delimiter=",", skip_header=1)
    x = np.genfromtxt(f"{R}/joint_{t}.csv", delimiter=",", max_rows=1)[1:] if False else None
    hdr = open(f"{R}/joint_{t}.csv").readline().strip().split(",")[1:]
    x = np.array(hdr, float); s = M[:, 0]; P = M[:, 1:]
    pv = P / (2 * s[:, None])  # density in (x, v): s = sqrt(v), Jacobian factor 2s
    v = s ** 2
    vedge = np.r_[0, 0.5 * (v[1:] + v[:-1]), v[-1] + (v[-1] - v[-2]) / 2]
    dxx = x[1] - x[0]; xedge = np.r_[x - dxx / 2, x[-1] + dxx / 2]
    m = a.pcolormesh(xedge, vedge, pv, norm=LogNorm(vmin=1e-2, vmax=max(pv.max(), 1)), cmap="viridis", shading="flat")
    a.set_ylim(0, 0.2); a.set_xlim(-0.35, 0.3); a.set_title(names[t], fontsize=7); a.set_xlabel("x = ln(S_T/S_0)")
ax[0].set_ylabel("variance v")
fig.colorbar(m, ax=ax, label="G(x,v,T)", fraction=.02)
fig.savefig(f"{F}/joint.png", bbox_inches="tight"); plt.close()

# 2. x-marginals vs CF, MC, empirical, and 1D Black-Scholes
fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.8))
for a, t in zip(ax, ["low", "mid", "high"]):
    d = rd(f"xmarg_{t}.csv"); e = rd(f"emp_{t}.csv")["y"]
    v0 = S[f"pde_{t}_v0_snapped"]; T = 21 / 252; sg = np.sqrt(v0 * T)
    a.semilogy(d["x"], d["pde"], "r-", lw=1.4, label="2D PDE (C++)")
    a.semilogy(d["x"], d["cf"], "k--", lw=.8, label="exact (Fourier)")
    a.semilogy(d["x"], np.exp(-0.5 * ((d["x"] - (0.1 - v0 / 2) * T) / sg) ** 2) / (sg * np.sqrt(2 * np.pi)), "b:", lw=1, label="1D Gaussian (BS, $\\sigma^2=v_0$)")
    h, b = np.histogram(e, bins=np.linspace(-0.4, 0.3, 36), density=True); c = .5 * (b[1:] + b[:-1])
    a.semilogy(c[h > 0], h[h > 0], "go", ms=3, label=f"empirical (n={len(e)})")
    a.set_ylim(1e-2, 40); a.set_xlim(-.4, .3); a.set_title(names[t], fontsize=7); a.set_xlabel("x = ln(S_T/S_0), T = 21 days")
ax[0].legend(fontsize=5.5); ax[0].set_ylabel("density")
fig.tight_layout(); fig.savefig(f"{F}/xmarg.png"); plt.close()

# 3. variance marginals
fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.6))
for a, t in zip(ax, ["low", "mid", "high"]):
    d = rd(f"vmarg_{t}.csv"); e = rd(f"emp_{t}.csv")["vT"]; v = d["s"] ** 2
    a.plot(v, d["pde"] / (2 * d["s"]), "r-", label="2D PDE")
    a.plot(v, d["mc"] / (2 * d["s"]), "k--", lw=.8, label="Monte Carlo")
    h, b = np.histogram(e, bins=np.linspace(0, 0.2, 41), density=True)
    a.plot(.5 * (b[1:] + b[:-1]), h, "go", ms=3, label="empirical")
    a.set_xlim(0, .2); a.set_ylim(0, 80); a.set_title(names[t], fontsize=7); a.set_xlabel("variance $v_T$ after 21 days")
ax[0].legend(fontsize=6); ax[0].set_ylabel("density")
fig.tight_layout(); fig.savefig(f"{F}/vmarg.png"); plt.close()

# 4. scatter of empirical pairs with PDE contours
fig, ax = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
for a, t in zip(ax, ["mid", "now21"]):
    e = rd(f"emp_{t}.csv")
    a.scatter(e["y"], e["vT"], s=4, c="g", alpha=.4)
    M = np.genfromtxt(f"{R}/joint_{t}.csv", delimiter=",", skip_header=1)
    x = np.array(open(f"{R}/joint_{t}.csv").readline().strip().split(",")[1:], float)
    s = M[:, 0]; pv = M[:, 1:] / (2 * s[:, None])
    a.contour(x, s ** 2, pv, levels=[0.5, 2, 8, 20, 40], colors="r", linewidths=.8)
    a.set_xlim(-.3, .25); a.set_ylim(0, .15); a.set_title(names[t], fontsize=7); a.set_xlabel("x after 21 d")
ax[0].set_ylabel("v after 21 d")
fig.suptitle("empirical pairs (green) vs PDE Green's function contours (red)", fontsize=8)
fig.tight_layout(); fig.savefig(f"{F}/scatter.png"); plt.close()

# 5. convergence and timing
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4))
nx = [S[f"conv{i}_nx"] for i in range(3)]
ax[0].loglog(nx, [S[f"conv{i}_L1_x_vs_cf"] for i in range(3)], "ro-", label="measured")
ax[0].loglog(nx, 0.0368 * (161 / np.array(nx)) ** 2, "k--", lw=.7, label="second order")
ax[0].set_xlabel("n_x"); ax[0].set_ylabel("L1 error of x-marginal"); ax[0].legend(fontsize=6)
ax[1].loglog(nx, [S[f"conv{i}_seconds"] for i in range(3)], "bs-")
ax[1].set_xlabel("n_x"); ax[1].set_ylabel("seconds for 21-day solve")
fig.tight_layout(); fig.savefig(f"{F}/convergence.png"); plt.close()

# 6. out-of-sample log scores
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
hs = [1, 5, 21]; w = .25
for k, (m, c) in enumerate([("bs_const", "C0"), ("bs_spotvar", "C1"), ("heston2d", "C3")]):
    ax[0].bar(np.arange(3) + (k - 1) * w, [S[f"oos_h{h}_{m}_logscore"] for h in hs], w, color=c, label=m)
    ax[1].bar(np.arange(3) + (k - 1) * w, [S[f"oos_h{h}_{m}_pit_ks"] for h in hs], w, color=c)
for a in ax:
    a.set_xticks(range(3)); a.set_xticklabels([f"{h} d" for h in hs])
ax[0].set_title("mean log score (higher better)", fontsize=7)
ax[1].set_title("PIT KS distance (lower better)", fontsize=7)
ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(f"{F}/oos.png"); plt.close()

# 7. nowcast: predictive density of the S&P level from the last close
last = float(open(f"{R}/../data/spx_vix.csv").read().strip().split("\n")[-1].split(",")[1])
fig, ax = plt.subplots(figsize=(4.2, 2.7))
for t, c, l in [("now5", "C0", "+5 trading days"), ("now21", "C3", "+21 trading days")]:
    d = rd(f"xmarg_{t}.csv")
    ax.plot(last * np.exp(d["x"]), d["pde"] / (last * np.exp(d["x"])), color=c, label=l)
ax.set_xlim(last * .8, last * 1.15)
ax.set_xlabel("S&P 500 level"); ax.set_ylabel("G (density in S)")
ax.axvline(last, color="k", lw=.5); ax.legend(fontsize=6)
ax.set_title(f"2D Green's function from last close {last:.1f}", fontsize=7)
fig.tight_layout(); fig.savefig(f"{F}/nowcast.png"); plt.close()

print("figs done", last)
