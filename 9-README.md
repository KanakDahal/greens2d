2D (price, variance) Green's function of the S&P 500 - Heston Fokker-Planck propagator
Build and run (Linux/macOS, g++ 9+ or clang++, Python 3 with numpy + matplotlib for the plots only):
  cd cpp && make run          # downloads data, runs the C++ solver (about 1.5 min), makes figures
or step by step:
  python3 python/fetch_data.py                 # data/spx_vix.csv  (S&P 500 + VIX daily closes, Yahoo Finance)
  cd cpp && g++ -O3 -march=native -std=c++17 -o greens2d main.cpp
  ./greens2d ../data/spx_vix.csv ../results/   # writes results/summary.txt and CSV files
  python3 ../python/plot_results.py            # figures in figs/
Files: cpp/heston.hpp (parameters, characteristic function, Monte Carlo), cpp/pde2d.hpp (2D PDE solver),
cpp/main.cpp (calibration, experiments, benchmarks), python/fetch_data.py, python/plot_results.py.
Re-run the program any time: each run uses the latest close and VIX as the starting point of the "now" Green's function.
