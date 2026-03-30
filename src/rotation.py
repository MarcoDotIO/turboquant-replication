"""Random rotation and QJL (Quantized Johnson-Lindenstrauss) matrix generation.

TurboQuant uses two random matrices per KV-cache head:
1.  A Haar-random orthogonal rotation Pi obtained via QR decomposition of a
    Gaussian random matrix.  This randomises the coordinate axes so that every
    coordinate of the rotated vector follows the spherical Beta distribution,
    enabling optimal scalar quantization.
2.  A dense Gaussian matrix S ~ N(0, 1/d) used for the QJL step (sign-bit
    inner-product estimation on the residual).
"""

from __future__ import annotations

import torch


# ---------------------------------------------------------------------------
# Rotation matrix
# ---------------------------------------------------------------------------

def generate_rotation_matrix(
    d: int,
    seed: int | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a Haar-random orthogonal matrix via QR decomposition.

    The sign of each column of Q is fixed by the convention ``diag(R) > 0``,
    which makes the decomposition deterministic given the seed.

    Parameters
    ----------
    d : int
        Matrix dimension (equal to head_dim, e.g. 128).
    seed : int or None
        RNG seed for reproducibility.
    device : str
        Target device.
    dtype : torch.dtype
        Target dtype.

    Returns
    -------
    torch.Tensor
        Orthogonal matrix of shape (d, d).
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)

    # Sample on CPU for reproducibility, then move
    z = torch.randn(d, d, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(z)

    # Sign correction: ensure diag(R) > 0 so Q is unique
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs.unsqueeze(0)  # broadcast multiply columns

    return q.to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# QJL projection matrix
# ---------------------------------------------------------------------------

def generate_qjl_matrix(
    d: int,
    seed: int | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate i.i.d. N(0, 1/d) projection matrix for the QJL step.

    Parameters
    ----------
    d : int
        Dimension (head_dim).
    seed : int or None
        RNG seed.  Should differ from the rotation seed.
    device : str
        Target device.
    dtype : torch.dtype
        Target dtype.

    Returns
    -------
    torch.Tensor
        Matrix of shape (d, d) with entries ~ N(0, 1/d).
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)

    s = torch.randn(d, d, generator=gen, dtype=torch.float64) / (d ** 0.5)
    return s.to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Forward / inverse rotation helpers
# ---------------------------------------------------------------------------

def rotate_forward(x: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    """Rotate vectors into the randomised basis.

    Parameters
    ----------
    x : torch.Tensor
        Input vectors of shape (..., d).
    pi : torch.Tensor
        Orthogonal rotation matrix of shape (d, d).

    Returns
    -------
    torch.Tensor
        Rotated vectors, same shape as *x*.
    """
    return x @ pi.T


def rotate_backward(y: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    """Rotate vectors back from the randomised basis.

    Parameters
    ----------
    y : torch.Tensor
        Rotated vectors of shape (..., d).
    pi : torch.Tensor
        Orthogonal rotation matrix of shape (d, d).

    Returns
    -------
    torch.Tensor
        Original-basis vectors, same shape as *y*.
    """
    return y @ pi
