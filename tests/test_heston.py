import sys
import os
# Dynamically add the parent directory (project root) to the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import time
import heston_engine
import antithetic_heston_engine
import control_variate_heston_engine

# Input Parameters
S0, K, T, r = 100.0, 100.0, 1.0, 0.05
v0, kappa, theta, xi, rho = 0.04, 2.0, 0.04, 0.3, -0.7
num_paths, num_steps = 100000, 252

# Warmup run to prime OpenMP thread pool
_ = heston_engine.call_price(S0, K, T, r, v0, kappa, theta, xi, rho, 1000, 10)

print(f"Running Heston Engines ({num_paths:,} paths, {num_steps} steps)...\n" + "="*50)

# 1. Standard MC
t0 = time.perf_counter()
p_std = heston_engine.call_price(S0, K, T, r, v0, kappa, theta, xi, rho, num_paths, num_steps)
t_std = (time.perf_counter() - t0) * 1000
print(f"Standard MC       : Price = ${p_std:.4f} | Time = {t_std:.2f} ms")

# 2. Antithetic MC
t0 = time.perf_counter()
p_anti = antithetic_heston_engine.call_price(S0, K, T, r, v0, kappa, theta, xi, rho, num_paths, num_steps)
t_anti = (time.perf_counter() - t0) * 1000
print(f"Antithetic MC     : Price = ${p_anti:.4f} | Time = {t_anti:.2f} ms")

# 3. Control Variate MC
t0 = time.perf_counter()
p_cv = control_variate_heston_engine.call_price(S0, K, T, r, v0, kappa, theta, xi, rho, num_paths, num_steps)
t_cv = (time.perf_counter() - t0) * 1000
print(f"Control Variate   : Price = ${p_cv:.4f} | Time = {t_cv:.2f} ms")
print("="*50)