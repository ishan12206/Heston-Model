#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <omp.h> 
#include <pybind11/pybind11.h>
#include "xoshiro256.hpp" 

namespace py = pybind11;

double control_variate_call_price(double S0, double K, double T, double r, 
                                  double v0, double kappa, double theta, 
                                  double xi, double rho, int num_paths, int num_steps) {

    const double dt = T / num_steps;
    const double sq_dt = std::sqrt(dt);
    const double rho_sig = std::sqrt(1.0 - rho * rho);
    
    // Constant volatility for BS path & exact calculation
    const double sigma_bs = std::sqrt(v0);

    auto compute_bs_exact = [=](double sigma) -> double {
        if (sigma <= 0.0) return std::max(S0 - K * std::exp(-r * T), 0.0);

        auto norm_cdf = [](double x) { 
            return 0.5 * std::erfc(-x * M_SQRT1_2); 
        };

        double sqrt_T = std::sqrt(T);
        double d1 = (std::log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T);
        double d2 = d1 - sigma * sqrt_T;

        return S0 * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
    };

    double bs_exact = compute_bs_exact(sigma_bs);

    double total_heston_payoff = 0.0;
    double total_bs_payoff = 0.0;

    // Fixed OpenMP parallel block scope
    #pragma omp parallel reduction(+:total_heston_payoff, total_bs_payoff)
    {
        int thread_id = omp_get_thread_num();
        Xoshiro256PlusPlus local_generator = create_xoshiro_generator(1337ULL + thread_id);
        
        auto generate_uniform = [](Xoshiro256PlusPlus& gen) {
            return static_cast<double>(gen()) * (1.0 / static_cast<double>(Xoshiro256PlusPlus::max()));
        };
            
        #pragma omp for
        for (int i = 0; i < num_paths; ++i) {
            double S_heston = S0;
            double S_bs = S0;
            double v = v0;
            
            for (int t = 0; t < num_steps; ++t) {
                double u1 = generate_uniform(local_generator); 
                double u2 = generate_uniform(local_generator);
                
                if (u1 < 1e-15) u1 = 1e-15;
                double r_scale = std::sqrt(-2.0 * std::log(u1));
                double theta_param = 6.283185307179586 * u2;
                
                double Z1 = r_scale * std::cos(theta_param);
                double Z2 = r_scale * std::sin(theta_param);
                
                double Z2_correlated = rho * Z1 + rho_sig * Z2;
                
                double v_floored = std::max(v, 0.0);
                double sqrt_v = std::sqrt(v_floored);
                
                // 1. Step Heston Path
                S_heston += r * S_heston * dt + sqrt_v * S_heston * sq_dt * Z1;
                v += kappa * (theta - v_floored) * dt + xi * sqrt_v * sq_dt * Z2_correlated;

                // 2. Step Black-Scholes Path using identical Z1 shock
                S_bs += r * S_bs * dt + sigma_bs * S_bs * sq_dt * Z1;
            }
            
            total_heston_payoff += std::max(S_heston - K, 0.0);
            total_bs_payoff += std::max(S_bs - K, 0.0);
        }
    }

    double discount = std::exp(-r * T);
    double mc_heston_price = discount * (total_heston_payoff / num_paths);
    double mc_bs_price = discount * (total_bs_payoff / num_paths);

    // Control Variate formula: Price_CV = Price_Heston - (Price_BS_MC - Price_BS_Exact)
    return mc_heston_price - (mc_bs_price - bs_exact);
}

PYBIND11_MODULE(control_variate_heston_engine, m) {
    m.doc() = "C++ Heston Engine with Black-Scholes Control Variate";
    
    m.def("call_price", &control_variate_call_price, 
          "Calculates European Call Price using Control Variate Monte Carlo",
          py::arg("S0"), py::arg("K"), py::arg("T"), py::arg("r"),
          py::arg("v0"), py::arg("kappa"), py::arg("theta"),
          py::arg("xi"), py::arg("rho"), py::arg("num_paths"), py::arg("num_steps"),
          py::call_guard<py::gil_scoped_release>());
}