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

    //multi-threading Monte Carlo with OpenMP
    #pragma omp parallel reduction(+:total_payoff_sum)
    {
        //seeding each Xoshiro generator differently for each thread for independent rvs
        int thread_id = omp_get_thread_num();
        Xoshiro256PlusPlus local_generator = create_xoshiro_generator(1337ULL + thread_id);
        
        // thread-local Xoshiro
        auto generate_uniform = [](Xoshiro256PlusPlus& gen) {
            return static_cast<double>(gen()) * (1.0 / static_cast<double>(Xoshiro256PlusPlus::max()));
        };
        // each thread simulates a portion of the paths
        #pragma omp for
        for (int i = 0; i < num_paths; ++i) {
            double S = S0;
            double v = v0;
            
            for (int t = 0; t < num_steps; ++t) {
                //generating two independent uniform random numbers for box-muller
                double u1 = generate_uniform(local_generator); 
                double u2 = generate_uniform(local_generator);
                
                //box-muller transform to get standard normal
                if (u1 < 1e-15) u1 = 1e-15; // Shield against log(0)
                double r_scale = std::sqrt(-2.0 * std::log(u1));
                double theta_param = 6.283185307179586 * u2; // 2 * pi
                
                double Z1 = r_scale * std::cos(theta_param); // Asset shock
                double Z2 = r_scale * std::sin(theta_param); // Volatility shock
                
                // cholesky correlation
                double Z2_correlated = rho * Z1 + rho_sig * Z2;
                
                // non-negative variance, if negative use 0.0
                double v_floored = std::max(v, 0.0);
                double sqrt_v = std::sqrt(v_floored);
                
                //heston equations with Euler-Maruyama
                S += r * S * dt + sqrt_v * S * sq_dt * Z1;
                v += kappa * (theta - v_floored) * dt + xi * sqrt_v * sq_dt * Z2_correlated;
            }
            
            total_payoff_sum += std::max(S - K, 0.0);
        }
    }

    //discount the payoff for current price
    
    double average_payoff = total_payoff_sum / num_paths;
    return std::exp(-r * T) * average_payoff;
}

//creating a pybind11 module to use this cpp function in python
PYBIND11_MODULE(heston_engine, m) {
    m.doc() = "High-Performance Multi-Threaded C++ Heston Engine";
    
    m.def("call_price", &heston_call_price, 
          "Calculates European Call Price using Heston Monte Carlo across all available cores",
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
          py::call_guard<py::gil_scoped_release>()); // Releases the Python GIL
}
