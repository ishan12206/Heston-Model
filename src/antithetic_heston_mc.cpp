#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <omp.h> 
#include <pybind11/pybind11.h>
#include "xoshiro256.hpp" 

namespace py = pybind11;

double heston_call_price(double S0, double K, double T, double r, 
                         double v0, double kappa, double theta, 
                         double xi, double rho, int num_paths, int num_steps) {
    
    const double dt = T / num_steps;
    const double sq_dt = std::sqrt(dt);
    const double rho_sig = std::sqrt(1.0 - rho * rho);
    
    double total_payoff_sum = 0.0;
    int half_paths = num_paths / 2;

    #pragma omp parallel reduction(+:total_payoff_sum)
    {
        int thread_id = omp_get_thread_num();
        Xoshiro256PlusPlus local_generator = create_xoshiro_generator(1337ULL + thread_id);
        
        auto generate_uniform = [](Xoshiro256PlusPlus& gen) {
            return static_cast<double>(gen()) * (1.0 / static_cast<double>(Xoshiro256PlusPlus::max()));
        };

        #pragma omp for
        for (int i = 0; i < half_paths; ++i) {
            double S1 = S0, S2 = S0;
            double v1 = v0, v2 = v0;
            
            for (int t = 0; t < num_steps; ++t) {
                double u1 = generate_uniform(local_generator); 
                double u2 = generate_uniform(local_generator);
                
                if (u1 < 1e-15) u1 = 1e-15;
                double r_scale = std::sqrt(-2.0 * std::log(u1));
                double theta_param = 6.283185307179586 * u2;
                
                double Z1 = r_scale * std::cos(theta_param);
                double Z2 = r_scale * std::sin(theta_param);
                
                double Z2_corr1 = rho * Z1 + rho_sig * Z2;
                double Z2_corr2 = rho * (-Z1) + rho_sig * (-Z2);
                
                // Path 1 (+Z1, +Z2)
                double v1_floored = std::max(v1, 0.0);
                double sqrt_v1 = std::sqrt(v1_floored);
                S1 += r * S1 * dt + sqrt_v1 * S1 * sq_dt * Z1;
                v1 += kappa * (theta - v1_floored) * dt + xi * sqrt_v1 * sq_dt * Z2_corr1;

                // Path 2 (-Z1, -Z2) [Antithetic]
                double v2_floored = std::max(v2, 0.0);
                double sqrt_v2 = std::sqrt(v2_floored);
                S2 += r * S2 * dt + sqrt_v2 * S2 * sq_dt * (-Z1);
                v2 += kappa * (theta - v2_floored) * dt + xi * sqrt_v2 * sq_dt * Z2_corr2;
            }
            
            total_payoff_sum += std::max(S1 - K, 0.0) + std::max(S2 - K, 0.0);
        }
    }

    double average_payoff = total_payoff_sum / (half_paths * 2);
    return std::exp(-r * T) * average_payoff;
}

PYBIND11_MODULE(antithetic_heston_engine, m) {
    m.doc() = "High-Performance Multi-Threaded C++ Antithetic Heston Engine";
    
    m.def("call_price", &heston_call_price, 
          "Calculates European Call Price using Antithetic Heston Monte Carlo across all available cores",
          py::arg("S0"), 
          py::arg("K"), 
          py::arg("T"), 
          py::arg("r"),
          py::arg("v0"), 
          py::arg("kappa"), 
          py::arg("theta"),
          py::arg("xi"), 
          py::arg("rho"), 
          py::arg("num_paths"), 
          py::arg("num_steps"),
          py::call_guard<py::gil_scoped_release>());
}
