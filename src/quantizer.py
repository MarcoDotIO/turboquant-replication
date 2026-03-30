"""Core TurboQuant quantizer classes.

Two-stage vector quantization for KV cache compression:

*  **TurboQuantMSE** (Stage 1) -- random rotation followed by optimal scalar
   quantization with a Lloyd-Max codebook.  Minimises mean-squared error.
*  **TurboQuantProd** (Stage 2) -- MSE quantization at (b-1) bits *plus*
   a 1-bit QJL (Quantized Johnson-Lindenstrauss) sketch of the residual.
   Produces *unbiased* inner-product estimates, which is critical for
   attention score fidelity.
"""

from __future__ import annotations

import math
from typing import List, NamedTuple, Optional

import torch

from codebook import get_codebook
from rotation import (
    generate_qjl_matrix,
    generate_rotation_matrix,
    rotate_backward,
    rotate_forward,
)


# ---------------------------------------------------------------------------
# Quantized representations
# ---------------------------------------------------------------------------

class QuantizedMSE(NamedTuple):
    """Packed representation produced by :class:`TurboQuantMSE`."""
    indices: torch.Tensor   # (..., dim) uint8 codebook indices
    norms: torch.Tensor     # (...,) original vector norms
    bits: int


class QuantizedProd(NamedTuple):
    """Packed representation produced by :class:`TurboQuantProd`."""
    mse_quantized: QuantizedMSE
    qjl_signs: torch.Tensor     # (..., dim) int8 {0, 1}
    residual_norms: torch.Tensor  # (...,) ||residual||


# ---------------------------------------------------------------------------
# Stage 1 -- MSE-optimal scalar quantization with random rotation
# ---------------------------------------------------------------------------

class TurboQuantMSE:
    """MSE-optimal scalar quantizer with random rotation.

    After rotating the (unit-normalised) input into a random orthonormal
    basis, every coordinate independently follows the spherical Beta
    distribution.  A pre-computed Lloyd-Max codebook is then applied
    coordinate-wise.

    Parameters
    ----------
    dim : int
        Vector dimension (``head_dim``, e.g. 128).
    bits : int
        Quantization bit-width (1--4).
    seed : int
        RNG seed for the rotation matrix.
    device : str
        Torch device.
    dtype : torch.dtype
        Working dtype for rotation / dequantization.
    """

    def __init__(
        self,
        dim: int,
        bits: int,
        seed: int = 0,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.dim = dim
        self.bits = bits
        self.device = device
        self.dtype = dtype

        # Rotation matrix -- generated once, reused for every token
        self.pi: torch.Tensor = generate_rotation_matrix(
            dim, seed=seed, device=device, dtype=dtype,
        )

        # Lloyd-Max codebook -- always stored in float32 for precision
        self.centroids: torch.Tensor
        self.boundaries: torch.Tensor
        self.centroids, self.boundaries = get_codebook(
            dim, bits, device=device, dtype=torch.float32,
        )

    # ---- public API -------------------------------------------------------

    def quantize(self, x: torch.Tensor) -> QuantizedMSE:
        """Quantize input vectors.

        Parameters
        ----------
        x : torch.Tensor
            Vectors of shape ``(..., dim)``.

        Returns
        -------
        QuantizedMSE
            Packed representation with codebook indices and norms.
        """
        # 1. Norms and unit normalisation
        norms = torch.norm(x.float(), dim=-1, keepdim=True)  # (..., 1)
        # Guard against zero vectors
        safe_norms = torch.clamp(norms, min=1e-10)
        x_unit = x.float() / safe_norms  # (..., dim)

        # 2. Rotate into randomised basis
        x_rot = rotate_forward(x_unit.to(self.dtype), self.pi)  # (..., dim)

        # 3. Scalar quantization via searchsorted
        #    boundaries: sorted 1-D tensor of length (2^bits - 1)
        #    searchsorted returns indices in [0, 2^bits)
        x_rot_f32 = x_rot.float()
        indices = torch.searchsorted(self.boundaries, x_rot_f32)  # (..., dim)
        indices = indices.to(torch.uint8)

        return QuantizedMSE(
            indices=indices,
            norms=norms.squeeze(-1),  # (...,)
            bits=self.bits,
        )

    def dequantize(self, q: QuantizedMSE) -> torch.Tensor:
        """Dequantize back to approximate vectors.

        Parameters
        ----------
        q : QuantizedMSE

        Returns
        -------
        torch.Tensor
            Reconstructed vectors, shape ``(..., dim)``.
        """
        # 1. Look up centroids (float32 for precision)
        x_rot_hat = self.centroids[q.indices.long()]  # (..., dim)

        # 2. Rotate back
        x_rot_hat = x_rot_hat.to(self.dtype)
        x_unit_hat = rotate_backward(x_rot_hat, self.pi)  # (..., dim)

        # 3. Rescale by original norms
        norms = q.norms.unsqueeze(-1).to(x_unit_hat.dtype)  # (..., 1)
        return x_unit_hat * norms

    def to(self, device: Optional[str] = None, dtype: Optional[torch.dtype] = None) -> "TurboQuantMSE":
        """Move all internal tensors to a new device / dtype."""
        if device is not None:
            self.device = device
        if dtype is not None:
            self.dtype = dtype
        self.pi = self.pi.to(device=self.device, dtype=self.dtype)
        self.centroids = self.centroids.to(device=self.device)
        self.boundaries = self.boundaries.to(device=self.device)
        return self


# ---------------------------------------------------------------------------
# Stage 2 -- Unbiased inner-product quantization (MSE + QJL residual)
# ---------------------------------------------------------------------------

class TurboQuantProd:
    """Two-stage quantizer for unbiased inner-product preservation.

    *Stage 1*: MSE quantization at ``(bits - 1)`` bits.
    *Stage 2*: 1-bit QJL sketch of the residual ``r = x - x_hat``.

    The inner-product estimator is *unbiased*:

        E[<q, x_tilde>] = <q, x>

    Parameters
    ----------
    dim : int
        Vector dimension.
    bits : int
        Total budget in bits per coordinate (>= 2; stage-1 uses bits-1).
    seed : int
        RNG seed.  The QJL matrix uses ``seed + 2**20`` to avoid correlation.
    device : str
        Torch device.
    dtype : torch.dtype
        Working dtype.
    """

    def __init__(
        self,
        dim: int,
        bits: int,
        seed: int = 0,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        assert bits >= 2, "TurboQuantProd requires at least 2 bits (1 for MSE + 1 for QJL)"
        self.dim = dim
        self.bits = bits
        self.device = device
        self.dtype = dtype

        # Stage 1: MSE quantizer at (bits-1) bits
        self.mse_quantizer = TurboQuantMSE(
            dim=dim, bits=bits - 1, seed=seed, device=device, dtype=dtype,
        )

        # QJL projection matrix S ~ N(0, 1/d), shape (dim, dim)
        self.S: torch.Tensor = generate_qjl_matrix(
            dim, seed=seed + (1 << 20), device=device, dtype=dtype,
        )

    # ---- public API -------------------------------------------------------

    def quantize(self, x: torch.Tensor) -> QuantizedProd:
        """Quantize for inner-product preservation.

        Parameters
        ----------
        x : torch.Tensor
            Input vectors, shape ``(..., dim)``.

        Returns
        -------
        QuantizedProd
        """
        # 1. MSE quantize at (bits-1) bits
        mse_q = self.mse_quantizer.quantize(x)

        # 2. Dequantize to get MSE approximation
        x_hat = self.mse_quantizer.dequantize(mse_q)  # (..., dim)

        # 3. Residual
        residual = x.to(x_hat.dtype) - x_hat  # (..., dim)

        # 4. Residual norms
        residual_norms = torch.norm(residual.float(), dim=-1)  # (...,)

        # 5. Project residual through S and take sign bits
        projected = residual @ self.S.T  # (..., dim)
        qjl_signs = (projected >= 0).to(torch.int8)  # (..., dim)

        return QuantizedProd(
            mse_quantized=mse_q,
            qjl_signs=qjl_signs,
            residual_norms=residual_norms,
        )

    def dequantize(self, q: QuantizedProd) -> torch.Tensor:
        """Full dequantization (MSE + QJL reconstruction).

        Parameters
        ----------
        q : QuantizedProd

        Returns
        -------
        torch.Tensor
            Reconstructed vectors, shape ``(..., dim)``.
        """
        # 1. MSE reconstruction
        x_hat_mse = self.mse_quantizer.dequantize(q.mse_quantized)

        # 2. QJL residual reconstruction
        #    Derivation: let s_j be row j of S, so s_j ~ N(0, 1/d * I_d).
        #    Define sigma_j = sign(s_j^T r).
        #    E[sigma_j * s_j^T q] = sqrt(2/pi) * Cov(s_j^T r, s_j^T q) / std(s_j^T r)
        #                         = sqrt(2/pi) * (<r,q>/d) / (||r||/sqrt(d))
        #                         = sqrt(2/pi) * <r,q> / (sqrt(d) * ||r||)
        #    Summing over d rows:
        #    E[sum_j sigma_j * s_j^T q] = sqrt(2/pi) * sqrt(d) * <r,q> / ||r||
        #
        #    We want q^T r_hat = <q, r>, so:
        #    r_hat = ||r|| * coeff * signs_pm @ S,   with
        #    coeff = 1 / (sqrt(d) * sqrt(2/pi)) = sqrt(pi/2) / sqrt(d)
        signs_pm = (2.0 * q.qjl_signs.to(self.dtype) - 1.0)  # (..., dim) in {-1, +1}
        scale = q.residual_norms.unsqueeze(-1).to(self.dtype)  # (..., 1)
        coeff = math.sqrt(math.pi / 2.0) / math.sqrt(self.dim)

        # (signs_pm @ S)_i = sum_j sigma_j * S_{j,i} = sum_j sigma_j * s_j[i]
        r_hat = coeff * scale * (signs_pm @ self.S)  # (..., dim)

        return x_hat_mse + r_hat

    def compute_attention_scores(
        self,
        query: torch.Tensor,
        quantized_keys: List[QuantizedProd],
    ) -> torch.Tensor:
        """Compute asymmetric attention scores between full-precision queries
        and quantized keys.

        This avoids full dequantization by decomposing the inner product into
        an MSE contribution and a QJL contribution, computed efficiently via
        matrix multiplication.

        Parameters
        ----------
        query : torch.Tensor
            Full-precision queries, shape ``(batch, n_heads, seq_q, head_dim)``.
        quantized_keys : list of QuantizedProd
            One entry per key token.  Each element's tensors have shape
            ``(batch, n_heads, head_dim)`` (single-token cache entries).

        Returns
        -------
        torch.Tensor
            Pre-softmax attention scores, shape ``(batch, n_heads, seq_q, seq_k)``.
        """
        seq_k = len(quantized_keys)
        if seq_k == 0:
            b, h, sq, d = query.shape
            return query.new_zeros(b, h, sq, 0)

        # --- Stack all key data into batched tensors ----------------------
        # MSE part: dequantize all keys
        mse_keys = torch.stack(
            [self.mse_quantizer.dequantize(qk.mse_quantized) for qk in quantized_keys],
            dim=-2,
        )  # (batch, n_heads, seq_k, head_dim)

        # MSE contribution: query @ mse_keys^T
        mse_scores = torch.matmul(
            query.to(self.dtype), mse_keys.transpose(-1, -2),
        )  # (batch, n_heads, seq_q, seq_k)

        # --- QJL contribution (vectorised) --------------------------------
        # Pre-project query through S: q_proj = query @ S^T
        q_proj = query.to(self.dtype) @ self.S.T  # (batch, n_heads, seq_q, dim)

        # Stack sign bits and residual norms
        signs_stacked = torch.stack(
            [qk.qjl_signs for qk in quantized_keys], dim=-2,
        ).to(self.dtype)  # (batch, n_heads, seq_k, dim)
        signs_pm = 2.0 * signs_stacked - 1.0  # {-1, +1}

        res_norms = torch.stack(
            [qk.residual_norms for qk in quantized_keys], dim=-1,
        ).to(self.dtype)  # (batch, n_heads, seq_k)

        # qjl_raw[..., q, k] = q_proj[q] @ signs_pm[k]
        qjl_raw = torch.matmul(
            q_proj, signs_pm.transpose(-1, -2),
        )  # (batch, n_heads, seq_q, seq_k)

        coeff = math.sqrt(math.pi / 2.0) / math.sqrt(self.dim)
        qjl_scores = coeff * qjl_raw * res_norms.unsqueeze(-2)

        return mse_scores + qjl_scores

    def compute_attention_scores_batched(
        self,
        query: torch.Tensor,
        quantized_keys: QuantizedProd,
    ) -> torch.Tensor:
        """Compute attention scores from pre-stacked quantized keys.

        This is a more efficient variant where all key tokens have already
        been batched into a single :class:`QuantizedProd` whose tensors have
        a ``seq_k`` dimension.

        Parameters
        ----------
        query : torch.Tensor
            Shape ``(batch, n_heads, seq_q, head_dim)``.
        quantized_keys : QuantizedProd
            Batched keys.  ``mse_quantized.indices`` has shape
            ``(batch, n_heads, seq_k, head_dim)``, etc.

        Returns
        -------
        torch.Tensor
            Pre-softmax scores, shape ``(batch, n_heads, seq_q, seq_k)``.
        """
        # MSE part
        mse_keys = self.mse_quantizer.dequantize(
            quantized_keys.mse_quantized,
        )  # (..., seq_k, head_dim)
        mse_scores = torch.matmul(
            query.to(self.dtype), mse_keys.transpose(-1, -2),
        )

        # QJL part
        q_proj = query.to(self.dtype) @ self.S.T
        signs_pm = 2.0 * quantized_keys.qjl_signs.to(self.dtype) - 1.0
        qjl_raw = torch.matmul(q_proj, signs_pm.transpose(-1, -2))
        coeff = math.sqrt(math.pi / 2.0) / math.sqrt(self.dim)
        res_norms = quantized_keys.residual_norms.to(self.dtype)
        qjl_scores = coeff * qjl_raw * res_norms.unsqueeze(-2)

        return mse_scores + qjl_scores

    def to(self, device: Optional[str] = None, dtype: Optional[torch.dtype] = None) -> "TurboQuantProd":
        """Move all internal tensors to a new device / dtype."""
        if device is not None:
            self.device = device
        if dtype is not None:
            self.dtype = dtype
        self.mse_quantizer.to(device=device, dtype=dtype)
        self.S = self.S.to(
            device=self.device if device else self.S.device,
            dtype=self.dtype if dtype else self.S.dtype,
        )
        return self
