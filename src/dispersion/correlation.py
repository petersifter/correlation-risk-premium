from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

_WEIGHT_TOLERANCE = 1e-8


def _validate(weights: ArrayLike, component_vols: ArrayLike) -> tuple[NDArray, NDArray]:
    w = np.asarray(weights, dtype=float)
    sigma = np.asarray(component_vols, dtype=float)

    if abs(w.sum() - 1.0) > _WEIGHT_TOLERANCE:
        raise ValueError(f"weights must sum to 1, got {w.sum():.10g}")
    return w, sigma


def index_variance(
    component_vols: ArrayLike,
    weights: ArrayLike,
    correlation_matrix: ArrayLike,
) -> float:
    w, sigma = _validate(weights, component_vols)
    rho = np.asarray(correlation_matrix, dtype=float)
    covariance = rho * np.outer(sigma, sigma)
    return float(w @ covariance @ w)


def index_vol_from_average_correlation(
    component_vols: ArrayLike,
    weights: ArrayLike,
    rho_bar: float,
) -> float:
    w, sigma = _validate(weights, component_vols)

    weighted_avg_vol = float(w @ sigma)
    diagonal = float(np.sum(w**2 * sigma**2))
    variance = diagonal + rho_bar * (weighted_avg_vol**2 - diagonal)
    return float(np.sqrt(variance))


def average_correlation(
    index_vol: float,
    component_vols: ArrayLike,
    weights: ArrayLike,
) -> float:
    """rho_bar = (sigma_I^2 - B) / (A^2 - B), A = sum w_i sigma_i, B = sum w_i^2 sigma_i^2."""
    w, sigma = _validate(weights, component_vols)

    weighted_avg_vol = float(w @ sigma)
    diagonal = float(np.sum(w**2 * sigma**2))
    off_diagonal = weighted_avg_vol**2 - diagonal

    if off_diagonal <= 0.0:
        raise ValueError("A^2 - B is not positive, so average correlation is undefined")
    return (index_vol**2 - diagonal) / off_diagonal
