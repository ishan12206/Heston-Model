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

## Reference

Steven L. Heston (1993). *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options*. The Review of Financial Studies, 6(2), 327–343. [Paper](https://doi.org/10.1093/rfs/6.2.327)
