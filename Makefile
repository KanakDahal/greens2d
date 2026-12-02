CXX ?= g++
CXXFLAGS = -O3 -march=native -std=c++17 -Wall
greens2d: main.cpp heston.hpp pde2d.hpp
	$(CXX) $(CXXFLAGS) -o greens2d main.cpp
run: greens2d
	python3 ../python/fetch_data.py && ./greens2d ../data/spx_vix.csv ../results/ && python3 ../python/plot_results.py
clean:
	rm -f greens2d
