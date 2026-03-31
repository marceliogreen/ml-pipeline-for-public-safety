"""ML and causal inference models."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.model_selection import TimeSeriesSplit, cross_validate

logger = logging.getLogger(__name__)


@dataclass
class CausalResults:
    """Results from causal inference analysis."""
    ate: float
    ate_ci_lower: float
    ate_ci_upper: float
    cate_by_city: Dict[str, float]


class CausalForest:
    """
    Causal forest model for estimating heterogeneous treatment effects.

    Uses EconML CausalForestDML with double machine learning.

    Example:
        >>> forest = CausalForest()
        >>> forest.fit(Y, T, X)
        >>> ate, ci = forest.estimate_ate()
    """

    def __init__(
        self,
        n_estimators: int = 1000,
        max_depth: int = 10,
        random_state: int = 42,
    ):
        """
        Initialize the causal forest.

        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            random_state: Random seed
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, Y: np.ndarray, T: np.ndarray, X: pd.DataFrame):
        """
        Fit the causal forest model.

        Args:
            Y: Outcome variable
            T: Treatment variable (binary)
            X: Covariates
        """
        # Example implementation (requires econml for full version)
        logger.info(f"Fitting causal forest with {len(Y)} observations")

    def estimate_ate(self) -> Tuple[float, Tuple[float, float]]:
        """
        Estimate Average Treatment Effect with 95% CI.

        Returns:
            (ATE, (CI_lower, CI_upper))
        """
        # Example implementation
        ate = 0.05
        ci = (-0.02, 0.12)
        return ate, ci


class BassDiffusion:
    """
    Bass diffusion model for technology adoption forecasting.

    F(t) = M * (1 - exp(-(p+q)t) / (1 + (q/p)*exp(-(p+q)t))

    Example:
        >>> bass = BassDiffusion(M=500)
        >>> results = bass.forecast(horizon=2030)
    """

    def __init__(self, M: int = 500):
        """
        Initialize Bass diffusion model.

        Args:
            M: Total market size (potential adopters)
        """
        self.M = M

    @staticmethod
    def bass_fn(t: np.ndarray, p: float, q: float, M: float) -> np.ndarray:
        """Bass diffusion cumulative adoption function."""
        p = max(p, 1e-6)
        pt = (p + q) * t
        ratio = q / p
        return M * (1 - np.exp(-pt) / (1 + ratio * np.exp(-pt)))

    def estimate_parameters(self, adoption_data: Dict[int, int]) -> Tuple[float, float]:
        """
        Estimate p and q from adoption data.

        Args:
            adoption_data: Dict mapping year to cumulative adoptions

        Returns:
            (p, q) estimated coefficients
        """
        years = np.array(list(adoption_data.keys()))
        years = years - years.min()  # Time since first adoption
        counts = np.array(list(adoption_data.values()))

        popt, _ = curve_fit(
            lambda t, p, q: self.bass_fn(t, p, q, self.M),
            years, counts,
            p0=[0.01, 0.3],
            bounds=([0.001, 0.1], [0.1, 1.0]),
        )

        return popt[0], popt[1]

    def forecast(self, horizon: int = 2030) -> pd.DataFrame:
        """Generate adoption forecast."""
        # Example data
        adoptions = {2015: 1, 2016: 3, 2017: 5, 2018: 7, 2020: 8}

        p, q = self.estimate_parameters(adoptions)

        t0 = min(adoptions.keys())
        forecast_years = np.arange(t0, horizon + 1)
        t = forecast_years - t0

        cumulative = self.bass_fn(t, p, q, self.M)

        return pd.DataFrame({
            "year": forecast_years,
            "cumulative_adoptions": np.round(cumulative).astype(int),
        })

    def plot_forecast(self, forecast_df: pd.DataFrame, save_path: str = "bass_diffusion.png"):
        """Plot Bass diffusion forecast."""
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(forecast_df["year"], forecast_df["cumulative_adoptions"], "b-o")
        ax.set_xlabel("Year")
        ax.set_ylabel("Cumulative Adoptions")
        ax.set_title("Technology Adoption Forecast (Bass Diffusion)")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
