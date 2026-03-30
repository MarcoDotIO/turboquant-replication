"""Lloyd-Max optimal codebook computation for the Beta distribution on S^{d-1}.

When a unit vector is randomly rotated by an orthogonal matrix drawn from the Haar
measure, each coordinate of the rotated vector follows a distribution with density:

    f(z) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - z^2)^{(d-3)/2}

for z in (-1, 1).  For large d this converges to N(0, 1/d).

This module computes optimal Lloyd-Max quantization codebooks for that distribution
at various bit-widths, and caches the results to disk as JSON.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from scipy import integrate
from scipy.special import gammaln

# ---------------------------------------------------------------------------
# Distribution helpers
# ---------------------------------------------------------------------------

_CACHE_DIR = Path(__file__).resolve().parent.parent / "codebook_cache"


def beta_pdf(x: np.ndarray, d: int) -> np.ndarray:
    """PDF of a single coordinate of a uniform random point on S^{d-1}.

    f(z) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - z^2)^{(d-3)/2}

    Parameters
    ----------
    x : array_like
        Evaluation points in (-1, 1).
    d : int
        Ambient dimension (e.g. 128).

    Returns
    -------
    np.ndarray
        Density values, same shape as *x*.
    """
    x = np.asarray(x, dtype=np.float64)
    # Use gammaln for numerical stability
    log_norm = gammaln(d / 2.0) - 0.5 * np.log(np.pi) - gammaln((d - 1) / 2.0)
    exponent = (d - 3) / 2.0

    result = np.zeros_like(x)
    mask = np.abs(x) < 1.0
    result[mask] = np.exp(log_norm + exponent * np.log(1.0 - x[mask] ** 2))
    return result


def _beta_cdf_value(z: float, d: int) -> float:
    """CDF of the spherical-coordinate distribution evaluated at *z*."""
    val, _ = integrate.quad(lambda t: beta_pdf(t, d), -1.0, z, limit=200)
    return val


def _conditional_expectation(a: float, b: float, d: int) -> float:
    """E[Z | a < Z < b] under the spherical-coordinate distribution."""
    numerator, _ = integrate.quad(lambda t: t * beta_pdf(t, d), a, b, limit=200)
    denominator, _ = integrate.quad(lambda t: beta_pdf(t, d), a, b, limit=200)
    if abs(denominator) < 1e-30:
        return (a + b) / 2.0
    return numerator / denominator


def _quantile(p: float, d: int, lo: float = -1.0, hi: float = 1.0,
              tol: float = 1e-14) -> float:
    """Inverse CDF via bisection."""
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _beta_cdf_value(mid, d) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2.0


# ---------------------------------------------------------------------------
# Lloyd-Max algorithm
# ---------------------------------------------------------------------------

def compute_lloyd_max_codebook(
    d: int,
    bits: int,
    max_iter: int = 1000,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the optimal Lloyd-Max scalar quantizer for the spherical Beta distribution.

    Parameters
    ----------
    d : int
        Dimension of the ambient space (head_dim, e.g. 128).
    bits : int
        Number of quantization bits.  The codebook has 2**bits levels.
    max_iter : int
        Maximum number of Lloyd-Max iterations.
    tol : float
        Convergence tolerance on centroid movement (L-inf).

    Returns
    -------
    centroids : np.ndarray, shape (2**bits,)
        Sorted centroid values.
    boundaries : np.ndarray, shape (2**bits - 1,)
        Decision boundaries between consecutive centroids.
    """
    n_levels = 1 << bits

    # ---- Initialise centroids at midpoints of quantile intervals ----------
    quantile_edges = np.array(
        [_quantile(i / n_levels, d) for i in range(n_levels + 1)]
    )
    centroids = np.array(
        [
            _conditional_expectation(quantile_edges[i], quantile_edges[i + 1], d)
            for i in range(n_levels)
        ]
    )

    # ---- Iterate ----------------------------------------------------------
    for _ in range(max_iter):
        # Decision boundaries = midpoints between consecutive centroids
        boundaries = 0.5 * (centroids[:-1] + centroids[1:])

        # Recompute centroids as conditional expectations
        # Build partition edges: [-1, b_1, ..., b_{K-1}, 1]
        edges = np.concatenate([[-1.0], boundaries, [1.0]])
        new_centroids = np.array(
            [
                _conditional_expectation(edges[i], edges[i + 1], d)
                for i in range(n_levels)
            ]
        )

        if np.max(np.abs(new_centroids - centroids)) < tol:
            centroids = new_centroids
            break
        centroids = new_centroids

    # Final boundaries after convergence
    boundaries = 0.5 * (centroids[:-1] + centroids[1:])
    return centroids, boundaries


# ---------------------------------------------------------------------------
# Cached loader
# ---------------------------------------------------------------------------

_MEMORY_CACHE: dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def get_codebook(
    d: int,
    bits: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (centroids, boundaries) tensors, using a JSON file cache.

    Codebooks are stored under ``<project>/codebook_cache/d{d}_b{bits}.json``.
    A process-level memory cache avoids repeated disk I/O or recomputation.

    Parameters
    ----------
    d : int
        Dimension.
    bits : int
        Bit-width.
    device : str
        Target torch device.
    dtype : torch.dtype
        Target dtype for returned tensors.

    Returns
    -------
    centroids : torch.Tensor, shape (2**bits,)
    boundaries : torch.Tensor, shape (2**bits - 1,)
    """
    key = (d, bits)
    if key not in _MEMORY_CACHE:
        cache_path = _CACHE_DIR / f"d{d}_b{bits}.json"

        if cache_path.exists():
            with open(cache_path, "r") as f:
                data = json.load(f)
            centroids_np = np.array(data["centroids"], dtype=np.float64)
            boundaries_np = np.array(data["boundaries"], dtype=np.float64)
        else:
            centroids_np, boundaries_np = compute_lloyd_max_codebook(d, bits)
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(
                    {
                        "centroids": centroids_np.tolist(),
                        "boundaries": boundaries_np.tolist(),
                    },
                    f,
                )

        _MEMORY_CACHE[key] = (
            torch.tensor(centroids_np, dtype=torch.float32),
            torch.tensor(boundaries_np, dtype=torch.float32),
        )

    centroids, boundaries = _MEMORY_CACHE[key]
    return centroids.to(device=device, dtype=dtype), boundaries.to(device=device, dtype=dtype)


def precompute_codebooks(
    d: int = 128,
    bits_list: Tuple[int, ...] = (1, 2, 3, 4),
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> None:
    """Pre-compute and cache codebooks for all requested bit-widths."""
    for b in bits_list:
        get_codebook(d, b, device=device, dtype=dtype)
