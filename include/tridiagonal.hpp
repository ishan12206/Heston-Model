#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace heston {

// Thomas factorization without pivoting. For n rows:
// diag[i] = A(i,i), lower[i] = A(i+1,i), upper[i] = A(i,i+1).
class TridiagonalLU {
public:
    TridiagonalLU(std::vector<double> lower, std::vector<double> diag,
                  std::vector<double> upper)
        : lower_(std::move(lower)), diag_(std::move(diag)),
          upper_(std::move(upper)) {
        const std::size_t n = diag_.size();
        if (n == 0 || lower_.size() != n - 1 || upper_.size() != n - 1) {
            throw std::invalid_argument("Expected diagonal sizes n-1, n, n-1 with n >= 1");
        }

        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0) {
                lower_[i - 1] /= diag_[i - 1];
                diag_[i] -= lower_[i - 1] * upper_[i - 1];
            }
            if (diag_[i] == 0.0 || !std::isfinite(diag_[i])) {
                throw std::runtime_error("Thomas factorization encountered an invalid pivot");
            }
        }
    }

    // On entry rhs contains b. On return it contains the solution to Ax = b.
    void solve_in_place(std::vector<double>& rhs) const {
        const std::size_t n = diag_.size();
        if (rhs.size() != n) {
            throw std::invalid_argument("Right-hand side has the wrong length");
        }

        for (std::size_t i = 1; i < n; ++i) {
            rhs[i] -= lower_[i - 1] * rhs[i - 1];
        }

        rhs.back() /= diag_.back();
        for (std::size_t i = n - 1; i > 0; --i) {
            rhs[i - 1] = (rhs[i - 1] - upper_[i - 1] * rhs[i]) / diag_[i - 1];
        }
    }

private:
    std::vector<double> lower_;  // elimination multipliers
    std::vector<double> diag_;   // pivots after elimination
    std::vector<double> upper_;
};

}  // namespace heston
