#include <cmath>
#include <iomanip>
#include <iostream>
#include "../src/heston_fdm.cpp"

int main() {
    constexpr std::size_t ns = 201;
    constexpr std::size_t nv = 41;

    const auto U = solve_heston_pr(
        ns, nv, 100, 400.0, 0.4, 1.0, 100.0,
        0.05, 0.0, 0.0, 2.0, 0.04
    );

    const double node = interpolate_price(U, ns, nv, 400.0, 0.4, 100.0, 0.04);
    const double midpoint = interpolate_price(U, ns, nv, 400.0, 0.4, 101.0, 0.045);
    const double average = (U[4 * ns + 50] + U[4 * ns + 51]
                          + U[5 * ns + 50] + U[5 * ns + 51]) / 4.0;

    bool passed = true;
    auto check = [&](const char* name, double actual, double expected, double tolerance) {
        const bool ok = std::abs(actual - expected) <= tolerance;
        std::cout << (ok ? "PASS " : "FAIL ") << name
                  << "  actual=" << std::setprecision(12) << actual
                  << "  expected=" << expected << '\n';
        passed = passed && ok;
    };

    check("grid-node lookup", node, U[4 * ns + 50], 1e-10);
    check("midpoint interpolation", midpoint, average, 1e-10);
    check("Black-Scholes limit", node, 10.450583572, 0.011);
    check("deterministic variance off-grid", midpoint, 11.295297108, 0.005);
    return passed ? 0 : 1;
}
