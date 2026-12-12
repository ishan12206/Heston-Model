#include "fdm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t ns = 201, nv = 41, nt = 100;
    constexpr double Smax = 400.0, vmax = 0.4, T = 1.0, strike = 100.0;
    constexpr double r = 0.05, q = 0.0, xi = 0.3, kappa = 2.0, theta = 0.04;
    constexpr std::size_t atm = 4 * ns + 50;  // S = 100, v = 0.04

    // Analytic European call prices from Heston characteristic-function integration.
    struct Benchmark {
        double rho;
        double price;
    };
    constexpr Benchmark cases[] = {
        {-0.7, 10.394218565150},
        { 0.0, 10.274631120626},
        { 0.7, 10.055051179294}
    };

    bool passed = true;
    auto check = [&](const char* name, double rho, double actual,
                     double expected, double tolerance) {
        const bool ok = std::isfinite(actual) && std::abs(actual - expected) <= tolerance;
        std::cout << (ok ? "PASS " : "FAIL ") << name << " (rho=" << rho << ")"
                  << "  actual=" << actual << "  expected=" << expected
                  << "  tolerance=" << tolerance << '\n';
        if (!ok) passed = false;
    };

    std::cout << std::setprecision(12);
    const double right_edge = Smax * std::exp(-q * T) - strike * std::exp(-r * T);
    for (const auto& [rho, reference] : cases) {
        const auto U = solve_heston_cs(ns, nv, nt, Smax, vmax, T, strike,
                                       r, q, xi, kappa, theta, rho);
        if (U.size() != ns * nv ||
            !std::all_of(U.begin(), U.end(), [](double x) { return std::isfinite(x); })) {
            std::cerr << "FAIL invalid CS surface (rho=" << rho << ")\n";
            return 1;
        }

        // The computed price has spatial and temporal discretization error.
        check("Heston call price", rho, U[atm], reference, 0.015);

        check("interpolation at grid node", rho,
              interpolate_price(U, ns, nv, Smax, vmax, 100.0, 0.04), U[atm], 1e-10);
        // S = 100.5 is 1/4 across the cell; v = 0.0475 is 3/4 up.
        const double off_grid = (3 * U[atm] + U[atm + 1] +
                                 9 * U[atm + ns] + 3 * U[atm + ns + 1]) / 16.0;
        check("off-grid interpolation", rho,
              interpolate_price(U, ns, nv, Smax, vmax, 100.5, 0.0475), off_grid, 1e-10);
        check("interpolation at upper corner", rho,
              interpolate_price(U, ns, nv, Smax, vmax, Smax, vmax), U.back(), 1e-10);

        // These are imposed boundary equations, so use much tighter tolerances.
        double left_error = 0.0, right_error = 0.0, top_error = 0.0;
        for (std::size_t j = 0; j < nv; ++j) {
            left_error = std::max(left_error, std::abs(U[j * ns]));
            right_error = std::max(right_error, std::abs(U[j * ns + ns - 1] - right_edge));
        }
        for (std::size_t i = 0; i < ns; ++i) {
            top_error = std::max(top_error, std::abs(U[(nv - 1) * ns + i] - U[(nv - 2) * ns + i]));
        }
        check("zero spot: max error", rho, left_error, 0.0, 1e-10);
        check("upper spot at T: max error", rho, right_error, 0.0, 1e-10);
        check("upper variance: max row difference", rho, top_error, 0.0, 1e-10);

        if (rho == 0.0) {
            const auto pr = solve_heston_pr(ns, nv, nt, Smax, vmax, T, strike,
                                            r, q, xi, kappa, theta);
            check("CS vs PR at S=100, v=0.04", rho, U[atm], pr.at(atm), 1e-9);
        }
    }
    return passed ? 0 : 1;
}
