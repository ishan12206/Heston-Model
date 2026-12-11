# Heston Monte Carlo Engine

A multithreaded C++ engine for simulating asset prices and stochastic variance under the Heston model. It uses `xoshiro256++` for pseudorandom number generation, Box–Muller sampling for Gaussian shocks, and antithetic and control variates for variance reduction.

The optimized engine completed the project's **25.2-million-operation benchmark in under 70 ms**, with a reported **3.6× speedup** over the original implementation.

## Build and run

Example GCC release build for Linux or WSL, assuming the source file is named `heston.cpp`:

```bash
g++ -std=c++17 -O3 -march=native -ffast-math -flto -pthread \
    heston.cpp -o heston

./heston
```

| Flag | Purpose |
| --- | --- |
| `-O3` | Enables aggressive optimization, including inlining and loop transformations. |
| `-march=native` | Targets the instruction set of the CPU used for compilation. |
| `-ffast-math` | Allows floating-point transformations such as reassociation, which can change numerical results. |
| `-flto` | Enables link-time optimization. |
| `-pthread` | Enables POSIX thread support during compilation and linking. |

## Model

The engine simulates the asset price `S_t` and its instantaneous variance `v_t`. Under the risk-neutral measure, with constant interest rate `r` and continuous dividend yield `q`, the dynamics are:

* `dS_t = (r - q) S_t dt + S_t √(v_t) dW_t^S`
* `dv_t = κ(θ - v_t) dt + ξ √(v_t) dW_t^v`
* `d⟨W^S, W^v⟩_t = ρ dt`

| Parameter | Meaning |
| --- | --- |
| `v_0` | Initial variance |
| `κ` | Speed of mean reversion |
| `θ` | Long-run variance |
| `ξ` | Volatility of volatility |
| `ρ` | Correlation between price and variance shocks |

## Path generation

At each time step, the engine draws uniforms with `xoshiro256++` and applies the Box–Muller transform to obtain two independent standard normals, `Z_1` and `Z_2`. The price and variance shocks are constructed as:

* `Z_S = Z_1`
* `Z_v = ρ Z_1 + √(1 - ρ²) Z_2`

Both shocks have unit variance. Their covariance is `ρ` because they share the `Z_1` term. A negative `ρ` makes downward price shocks tend to coincide with upward variance shocks.

Each path advances sequentially because its next step depends on its current price and variance. Separate paths can run across CPU threads.

## Variance reduction

**Antithetic variates.** Each sequence of shocks is paired with its sign-reversed sequence. Negating both the price and variance shocks preserves their correlation within the paired path. If the resulting observations `Y^+` and `Y^-` are negatively correlated, averaging them reduces sampling variance:

`Y_anti = (Y^+ + Y^-) / 2`

**Control variates.** A correlated control `C` with known mean is used to adjust the simulated quantity `Y`:

`Y_cv = Y - β(C - E[C])`

For a fixed `β`, the adjustment has zero mean. A suitable control and coefficient reduce the estimator's variance while preserving its expected value.

## Benchmark

| Metric | Reported result |
| --- | ---: |
| Workload | 25.2 million operations |
| Original runtime | Under 250 ms |
| Optimized runtime | Under 70 ms |
| Speedup | Approximately 3.6× |

Timings cover the full benchmark workload. A paths-per-second figure would also require the path count and the number of time steps per path.

# Heston finite-difference solver

The C++23 solver prices European call options under the Heston model with zero spot–variance correlation (`rho = 0`). It uses the Peaceman–Rachford alternating-direction implicit (ADI) scheme on a uniform grid in spot price and variance.

Each time step performs two tridiagonal solves per pair of directions: a sweep along spot at fixed variance, followed by a sweep along variance at fixed spot. The solver reuses the Thomas factorizations across time steps and uses bilinear interpolation to price options between grid nodes.

| File | Purpose |
|---|---|
| `src/heston_fdm.cpp` | Grid construction, boundary conditions, ADI sweeps, and price interpolation |
| `include/tridiagonal.hpp` | Tridiagonal factorization and in-place line solves |
| `tests/test_heston_pr.cpp` | Regression tests for interpolation and pricing accuracy |

### Running the tests

From the repository root on Linux or WSL, compile and run:

```bash
g++ -std=c++23 -O3 -ffast-math -fno-finite-math-only -march=native -flto \
    -Wall -Wextra -Iinclude tests/test_heston_pr.cpp -o /tmp/test_heston_pr \
    && /tmp/test_heston_pr
```

The four checks cover direct lookup at a grid node, interpolation at a cell midpoint, the Black–Scholes limit, and an off-grid call with deterministic mean-reverting variance.

### Benchmark results

Both cases use a one-year call with strike `100`, risk-free rate `0.05`, dividend yield `0`, mean-reversion speed `2`, long-run variance `0.04`, and vol-of-vol `0`. The grid spans spot prices from `0` to `400` and variances from `0` to `0.4`, with 201 spot points, 41 variance points, and 100 time steps.

| Spot | Initial variance | ADI price | Analytic price | Absolute error |
|---:|---:|---:|---:|---:|
| 100 | 0.040 | 10.440709 | 10.450584 | 0.009875 |
| 101 | 0.045 | 11.292301 | 11.295297 | 0.002996 |

In the first case, variance stays at `0.04`, giving the Black–Scholes benchmark at 20% volatility. In the second, variance starts at `0.045` and decays toward `0.04`. Its analytic price uses the integrated variance over the option’s life. The requested spot and variance both fall halfway between grid points, so this case also exercises bilinear interpolation.

## Reference

Steven L. Heston (1993). *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options*. The Review of Financial Studies, 6(2), 327–343. [Paper](https://doi.org/10.1093/rfs/6.2.327)
