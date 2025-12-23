# CUDA Monte Carlo Pricing

GPU-accelerated Monte Carlo engine for derivatives pricing. Implements massively parallel path simulation with CUDA for exotic options, structured products, and portfolio risk.

## Overview

Production-grade Monte Carlo engine leveraging NVIDIA GPUs:

- **Path Simulation**: Millions of paths per second on GPU
- **Exotic Options**: Asian, barrier, lookback, basket options
- **Greeks Computation**: Pathwise and likelihood ratio methods
- **Model Calibration**: GPU-accelerated optimizer

## Key Features

### Stochastic Models
- Black-Scholes, Local Volatility
- Heston, SABR stochastic volatility
- Jump-diffusion (Merton, Kou)
- Multi-factor interest rate models

### GPU Optimization
- cuRAND for parallel RNG
- Warp-level reduction for Greeks
- Shared memory for path storage
- Multi-GPU distribution

### Exotic Products
- Path-dependent options
- Multi-asset correlation
- Early exercise (Longstaff-Schwartz)
- Structured notes and CLNs

## Installation

```bash
pip install cuda-monte-carlo

# From source (requires CUDA 11.8+)
git clone https://github.com/drmysore/cuda-monte-carlo-pricing.git
cd cuda-monte-carlo-pricing
pip install -e .
```

## Quick Start

```python
from monte_carlo import MonteCarloEngine, HestonModel, AsianOption

# Initialize GPU engine
engine = MonteCarloEngine(
    n_paths=10_000_000,
    n_steps=252,
    device="cuda:0"
)

# Heston stochastic volatility model
model = HestonModel(
    spot=100,
    rate=0.05,
    v0=0.04,          # Initial variance
    kappa=2.0,        # Mean reversion
    theta=0.04,       # Long-term variance
    sigma=0.3,        # Vol of vol
    rho=-0.7          # Correlation
)

# Price Asian option
option = AsianOption(
    strike=100,
    maturity=1.0,
    averaging="arithmetic",
    average_period=0.25
)

result = engine.price(model, option)

print(f"Price: ${result.price:.4f}")
print(f"Delta: {result.delta:.4f}")
print(f"Gamma: {result.gamma:.6f}")
print(f"Vega: {result.vega:.4f}")
print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
```

## CUDA Kernel

```cuda
__global__ void simulate_heston_paths(
    float* paths,
    float* variances,
    const float* randoms,
    HestonParams params,
    int n_paths,
    int n_steps
) {
    int path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id >= n_paths) return;

    float S = params.spot;
    float v = params.v0;
    float dt = params.T / n_steps;

    for (int t = 0; t < n_steps; t++) {
        int idx = path_id * n_steps * 2 + t * 2;
        float z1 = randoms[idx];
        float z2 = params.rho * z1 + sqrt(1 - params.rho * params.rho) * randoms[idx + 1];

        v = fmaxf(v + params.kappa * (params.theta - v) * dt +
                  params.sigma * sqrtf(v * dt) * z2, 0.0f);

        S *= expf((params.rate - 0.5f * v) * dt + sqrtf(v * dt) * z1);

        paths[path_id * n_steps + t] = S;
        variances[path_id * n_steps + t] = v;
    }
}
```

## Performance

On NVIDIA A100 (80GB):

| Product | Paths | Time | Throughput |
|---------|-------|------|------------|
| European | 100M | 0.3s | 333M paths/s |
| Asian | 10M | 0.8s | 12.5M paths/s |
| Barrier | 10M | 1.2s | 8.3M paths/s |
| American (LSM) | 1M | 2.5s | 400K paths/s |

## License

MIT License

## Author

Dr. Supreeth Mysore
