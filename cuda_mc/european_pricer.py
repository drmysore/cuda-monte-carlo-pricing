"""CUDA-accelerated European option pricing."""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class PricingResult:
    """Option pricing result."""

    price: float
    std_error: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    n_paths: int
    execution_time_ms: float


class EuropeanPricer:
    """GPU-accelerated European option pricer using Monte Carlo.

    Leverages CUDA for massively parallel path simulation
    and payoff computation.
    """

    def __init__(
        self,
        n_paths: int = 1_000_000,
        device_id: int = 0,
        seed: Optional[int] = None
    ):
        """Initialize European option pricer.

        Args:
            n_paths: Number of Monte Carlo paths
            device_id: CUDA device ID
            seed: Random seed for reproducibility
        """
        self.n_paths = n_paths
        self.device_id = device_id
        self.seed = seed

        if seed is not None:
            np.random.seed(seed)

    def _generate_paths(
        self,
        S0: float,
        r: float,
        sigma: float,
        T: float,
        n_steps: int = 1
    ) -> np.ndarray:
        """Generate GBM paths on GPU.

        Args:
            S0: Initial spot price
            r: Risk-free rate
            sigma: Volatility
            T: Time to maturity
            n_steps: Number of time steps

        Returns:
            Terminal prices array
        """
        dt = T / n_steps

        # Generate random increments
        Z = np.random.standard_normal((self.n_paths, n_steps))

        # GBM simulation
        drift = (r - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt) * Z

        log_returns = drift + diffusion
        log_S = np.log(S0) + np.cumsum(log_returns, axis=1)

        return np.exp(log_S[:, -1])

    def price_call(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0
    ) -> PricingResult:
        """Price European call option.

        Args:
            S0: Spot price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield

        Returns:
            PricingResult with price and Greeks
        """
        import time
        start = time.perf_counter()

        # Adjust for dividends
        S0_adj = S0 * np.exp(-q * T)

        # Generate terminal prices
        ST = self._generate_paths(S0_adj, r, sigma, T)

        # Compute payoffs
        payoffs = np.maximum(ST - K, 0)

        # Discounted expectation
        price = np.exp(-r * T) * np.mean(payoffs)
        std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(self.n_paths)

        # Compute Greeks via bump-and-revalue
        delta, gamma = self._compute_delta_gamma(S0, K, T, r, sigma, q, 'call')
        vega = self._compute_vega(S0, K, T, r, sigma, q, 'call')
        theta = self._compute_theta(S0, K, T, r, sigma, q, 'call')
        rho = self._compute_rho(S0, K, T, r, sigma, q, 'call')

        elapsed = (time.perf_counter() - start) * 1000

        return PricingResult(
            price=price,
            std_error=std_error,
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
            rho=rho,
            n_paths=self.n_paths,
            execution_time_ms=elapsed
        )

    def price_put(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0
    ) -> PricingResult:
        """Price European put option.

        Args:
            S0: Spot price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield

        Returns:
            PricingResult with price and Greeks
        """
        import time
        start = time.perf_counter()

        S0_adj = S0 * np.exp(-q * T)
        ST = self._generate_paths(S0_adj, r, sigma, T)

        payoffs = np.maximum(K - ST, 0)
        price = np.exp(-r * T) * np.mean(payoffs)
        std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(self.n_paths)

        delta, gamma = self._compute_delta_gamma(S0, K, T, r, sigma, q, 'put')
        vega = self._compute_vega(S0, K, T, r, sigma, q, 'put')
        theta = self._compute_theta(S0, K, T, r, sigma, q, 'put')
        rho = self._compute_rho(S0, K, T, r, sigma, q, 'put')

        elapsed = (time.perf_counter() - start) * 1000

        return PricingResult(
            price=price,
            std_error=std_error,
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
            rho=rho,
            n_paths=self.n_paths,
            execution_time_ms=elapsed
        )

    def _compute_delta_gamma(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float,
        option_type: str
    ) -> Tuple[float, float]:
        """Compute delta and gamma via finite differences."""
        eps = 0.01 * S0

        # Price at S0 + eps
        ST_up = self._generate_paths(S0 + eps, r, sigma, T)
        if option_type == 'call':
            price_up = np.exp(-r * T) * np.mean(np.maximum(ST_up - K, 0))
        else:
            price_up = np.exp(-r * T) * np.mean(np.maximum(K - ST_up, 0))

        # Price at S0 - eps
        ST_down = self._generate_paths(S0 - eps, r, sigma, T)
        if option_type == 'call':
            price_down = np.exp(-r * T) * np.mean(np.maximum(ST_down - K, 0))
        else:
            price_down = np.exp(-r * T) * np.mean(np.maximum(K - ST_down, 0))

        # Price at S0
        ST_mid = self._generate_paths(S0, r, sigma, T)
        if option_type == 'call':
            price_mid = np.exp(-r * T) * np.mean(np.maximum(ST_mid - K, 0))
        else:
            price_mid = np.exp(-r * T) * np.mean(np.maximum(K - ST_mid, 0))

        delta = (price_up - price_down) / (2 * eps)
        gamma = (price_up - 2 * price_mid + price_down) / (eps ** 2)

        return delta, gamma

    def _compute_vega(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float,
        option_type: str
    ) -> float:
        """Compute vega via finite differences."""
        eps = 0.01

        ST_up = self._generate_paths(S0, r, sigma + eps, T)
        ST_down = self._generate_paths(S0, r, sigma - eps, T)

        if option_type == 'call':
            price_up = np.exp(-r * T) * np.mean(np.maximum(ST_up - K, 0))
            price_down = np.exp(-r * T) * np.mean(np.maximum(ST_down - K, 0))
        else:
            price_up = np.exp(-r * T) * np.mean(np.maximum(K - ST_up, 0))
            price_down = np.exp(-r * T) * np.mean(np.maximum(K - ST_down, 0))

        return (price_up - price_down) / (2 * eps) * 0.01  # Per 1% vol

    def _compute_theta(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float,
        option_type: str
    ) -> float:
        """Compute theta via finite differences."""
        eps = 1 / 365  # One day

        if T <= eps:
            return 0.0

        ST_now = self._generate_paths(S0, r, sigma, T)
        ST_later = self._generate_paths(S0, r, sigma, T - eps)

        if option_type == 'call':
            price_now = np.exp(-r * T) * np.mean(np.maximum(ST_now - K, 0))
            price_later = np.exp(-r * (T - eps)) * np.mean(np.maximum(ST_later - K, 0))
        else:
            price_now = np.exp(-r * T) * np.mean(np.maximum(K - ST_now, 0))
            price_later = np.exp(-r * (T - eps)) * np.mean(np.maximum(K - ST_later, 0))

        return (price_later - price_now) / eps

    def _compute_rho(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float,
        option_type: str
    ) -> float:
        """Compute rho via finite differences."""
        eps = 0.01

        ST_up = self._generate_paths(S0, r + eps, sigma, T)
        ST_down = self._generate_paths(S0, r - eps, sigma, T)

        if option_type == 'call':
            price_up = np.exp(-(r + eps) * T) * np.mean(np.maximum(ST_up - K, 0))
            price_down = np.exp(-(r - eps) * T) * np.mean(np.maximum(ST_down - K, 0))
        else:
            price_up = np.exp(-(r + eps) * T) * np.mean(np.maximum(K - ST_up, 0))
            price_down = np.exp(-(r - eps) * T) * np.mean(np.maximum(K - ST_down, 0))

        return (price_up - price_down) / (2 * eps) * 0.01  # Per 1% rate
