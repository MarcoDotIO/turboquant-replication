"""TurboQuant KV Cache manager for LLM inference.

This module provides the core cache management layer that sits between the
quantizer implementations (TurboQuantProd for keys, TurboQuantMSE for values)
and the Llama model's attention layers.

Design
------
* **Keys** are quantized with ``TurboQuantProd`` because attention requires
  faithful inner-product estimation between queries and keys.
* **Values** are quantized with ``TurboQuantMSE`` because the attention-weighted
  sum only needs MSE-optimal reconstruction.
* A **buffer** of the most recent ``buffer_size`` tokens is kept in FP16.
  This ensures high accuracy for local attention patterns where recent tokens
  dominate the softmax.

Lifecycle
---------
1. **Prefill** -- the prompt is encoded in one shot; all KV pairs except the
   last ``buffer_size`` tokens are quantized and stored.
2. **Decode** -- each generated token appends one KV pair to the FP16 buffer.
   When the buffer exceeds ``buffer_size``, the oldest tokens are flushed into
   the quantized store.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from quantizer import TurboQuantMSE, TurboQuantProd

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _gqa_group_size(num_query_heads: int, num_kv_heads: int) -> int:
    """Number of query heads that share one KV head (GQA group size)."""
    assert num_query_heads % num_kv_heads == 0, (
        f"num_query_heads ({num_query_heads}) must be divisible by "
        f"num_kv_heads ({num_kv_heads})"
    )
    return num_query_heads // num_kv_heads


# --------------------------------------------------------------------------- #
# Per-layer cache state
# --------------------------------------------------------------------------- #

class _LayerCacheState:
    """Internal bookkeeping for one decoder layer's KV cache."""

    __slots__ = (
        "quantized_keys",      # dequantized key tensor or None
        "quantized_values",    # dequantized value tensor or None
        "buffer_keys",         # (batch, num_kv_heads, buf_len, head_dim) FP16
        "buffer_values",       # (batch, num_kv_heads, buf_len, head_dim) FP16
        "quantized_seq_len",   # int -- tokens in quantized store
    )

    def __init__(self) -> None:
        self.quantized_keys: Optional[torch.Tensor] = None
        self.quantized_values: Optional[torch.Tensor] = None
        self.buffer_keys: Optional[torch.Tensor] = None
        self.buffer_values: Optional[torch.Tensor] = None
        self.quantized_seq_len: int = 0


# --------------------------------------------------------------------------- #
# TurboQuantKVCache
# --------------------------------------------------------------------------- #

class TurboQuantKVCache:
    """Manages quantized key-value cache for all layers.

    Parameters
    ----------
    num_layers : int
        Number of decoder layers (e.g. 32 for Llama-3.1-8B).
    num_kv_heads : int
        Number of key/value attention heads (8 for Llama-3.1-8B with GQA).
    head_dim : int
        Dimension of each head (128 for Llama-3.1-8B).
    key_bits : int
        Bit-width for key quantization (1--4).
    value_bits : int
        Bit-width for value quantization (1--4).
    buffer_size : int
        Number of recent tokens kept in full precision (FP16).
    device : str
        Torch device string.
    dtype : torch.dtype
        Working dtype (typically ``torch.float16``).
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        key_bits: int,
        value_bits: int,
        buffer_size: int = 128,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.key_bits = key_bits
        self.value_bits = value_bits
        self.buffer_size = buffer_size
        self.device = device
        self.dtype = dtype

        # Per-layer, per-head quantizers.
        # Each head gets a unique seed so that the random rotation matrices
        # are independent across layers and heads.
        self.key_quantizers: List[List[TurboQuantProd]] = []
        self.value_quantizers: List[List[TurboQuantMSE]] = []

        for layer_idx in range(num_layers):
            layer_key_quants: List[TurboQuantProd] = []
            layer_val_quants: List[TurboQuantMSE] = []
            for head_idx in range(num_kv_heads):
                seed = layer_idx * 1000 + head_idx
                layer_key_quants.append(
                    TurboQuantProd(
                        dim=head_dim,
                        bits=key_bits,
                        seed=seed,
                        device=device,
                        dtype=dtype,
                    )
                )
                layer_val_quants.append(
                    TurboQuantMSE(
                        dim=head_dim,
                        bits=value_bits,
                        seed=seed + 500,  # offset to avoid seed collision
                        device=device,
                        dtype=dtype,
                    )
                )
            self.key_quantizers.append(layer_key_quants)
            self.value_quantizers.append(layer_val_quants)

        # Per-layer state
        self._states: List[_LayerCacheState] = [
            _LayerCacheState() for _ in range(num_layers)
        ]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def prefill(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Store prefill KV pairs.  Quantize all but the last ``buffer_size`` tokens.

        Parameters
        ----------
        keys : Tensor
            Shape ``(batch, num_kv_heads, seq_len, head_dim)``.
        values : Tensor
            Shape ``(batch, num_kv_heads, seq_len, head_dim)``.
        """
        state = self._states[layer_idx]
        batch, num_kv_heads, seq_len, head_dim = keys.shape

        if seq_len <= self.buffer_size:
            # Everything fits in the FP16 buffer -- nothing to quantize.
            state.buffer_keys = keys.to(dtype=self.dtype)
            state.buffer_values = values.to(dtype=self.dtype)
            state.quantized_seq_len = 0
            return

        quant_len = seq_len - self.buffer_size
        keys_to_quantize = keys[:, :, :quant_len, :]
        values_to_quantize = values[:, :, :quant_len, :]

        # Quantize each head independently, then dequantize to FP16 tensor
        # for straightforward attention computation in the first implementation.
        dequant_keys = self._quantize_and_dequantize_keys(
            layer_idx, keys_to_quantize
        )
        dequant_values = self._quantize_and_dequantize_values(
            layer_idx, values_to_quantize
        )

        state.quantized_keys = dequant_keys      # (B, H_kv, quant_len, D)
        state.quantized_values = dequant_values   # (B, H_kv, quant_len, D)
        state.quantized_seq_len = quant_len

        # Remaining tokens go into the FP16 buffer
        state.buffer_keys = keys[:, :, quant_len:, :].to(dtype=self.dtype)
        state.buffer_values = values[:, :, quant_len:, :].to(dtype=self.dtype)

    def append(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Append one or more decode tokens to the cache.

        Parameters
        ----------
        key : Tensor
            Shape ``(batch, num_kv_heads, num_new, head_dim)``, typically
            ``num_new = 1`` during autoregressive decode.
        value : Tensor
            Same shape as *key*.
        """
        state = self._states[layer_idx]

        new_key = key.to(dtype=self.dtype)
        new_value = value.to(dtype=self.dtype)

        if state.buffer_keys is None:
            state.buffer_keys = new_key
            state.buffer_values = new_value
        else:
            state.buffer_keys = torch.cat(
                [state.buffer_keys, new_key], dim=2
            )
            state.buffer_values = torch.cat(
                [state.buffer_values, new_value], dim=2
            )

        # Flush oldest buffer tokens to quantized store when buffer is full.
        buf_len = state.buffer_keys.shape[2]
        if buf_len > self.buffer_size:
            overflow = buf_len - self.buffer_size

            keys_to_flush = state.buffer_keys[:, :, :overflow, :]
            values_to_flush = state.buffer_values[:, :, :overflow, :]

            dq_keys = self._quantize_and_dequantize_keys(
                layer_idx, keys_to_flush
            )
            dq_values = self._quantize_and_dequantize_values(
                layer_idx, values_to_flush
            )

            if state.quantized_keys is None:
                state.quantized_keys = dq_keys
                state.quantized_values = dq_values
            else:
                state.quantized_keys = torch.cat(
                    [state.quantized_keys, dq_keys], dim=2
                )
                state.quantized_values = torch.cat(
                    [state.quantized_values, dq_values], dim=2
                )
            state.quantized_seq_len += overflow

            # Trim the buffer
            state.buffer_keys = state.buffer_keys[:, :, overflow:, :]
            state.buffer_values = state.buffer_values[:, :, overflow:, :]

    def get_attention_output(
        self,
        layer_idx: int,
        query: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute full attention output using quantized + buffer KV cache.

        Parameters
        ----------
        query : Tensor
            Shape ``(batch, num_query_heads, seq_q, head_dim)``.
        attention_mask : Tensor or None
            Additive mask of shape broadcastable to
            ``(batch, num_query_heads, seq_q, total_kv_len)``.
            Values of ``0`` mean "attend", large negative values mean "mask".

        Returns
        -------
        Tensor
            Shape ``(batch, num_query_heads, seq_q, head_dim)``.
        """
        state = self._states[layer_idx]
        batch, num_q_heads, seq_q, head_dim = query.shape
        group_size = _gqa_group_size(num_q_heads, self.num_kv_heads)
        scale = 1.0 / math.sqrt(head_dim)

        # ---- Gather keys / values for the full sequence ---- #
        all_keys_parts: List[torch.Tensor] = []
        all_values_parts: List[torch.Tensor] = []

        quant_len = state.quantized_seq_len
        if quant_len > 0 and state.quantized_keys is not None:
            all_keys_parts.append(state.quantized_keys)
            all_values_parts.append(state.quantized_values)

        if state.buffer_keys is not None:
            all_keys_parts.append(state.buffer_keys)
            all_values_parts.append(state.buffer_values)

        if not all_keys_parts:
            raise RuntimeError(
                f"Layer {layer_idx}: KV cache is empty; call prefill() or "
                "append() first."
            )

        # (batch, num_kv_heads, total_kv_len, head_dim)
        all_keys = torch.cat(all_keys_parts, dim=2)
        all_values = torch.cat(all_values_parts, dim=2)
        total_kv_len = all_keys.shape[2]

        # ---- Expand KV heads for GQA ---- #
        # repeat_interleave along the head dimension:
        # (B, H_kv, S, D) -> (B, H_q, S, D)
        all_keys = all_keys.repeat_interleave(group_size, dim=1)
        all_values = all_values.repeat_interleave(group_size, dim=1)

        # ---- Attention scores (in float32 for numerical stability) ---- #
        # query: (B, H_q, S_q, D),  all_keys: (B, H_q, S_kv, D)
        attn_scores = torch.matmul(
            query.to(torch.float32),
            all_keys.to(torch.float32).transpose(-2, -1),
        ) * scale  # (B, H_q, S_q, S_kv)

        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask.to(torch.float32)

        attn_weights = F.softmax(attn_scores, dim=-1).to(self.dtype)

        # ---- Weighted sum ---- #
        # attn_weights: (B, H_q, S_q, S_kv),  all_values: (B, H_q, S_kv, D)
        output = torch.matmul(attn_weights, all_values)  # (B, H_q, S_q, D)
        return output

    # ------------------------------------------------------------------ #
    # Inspection helpers
    # ------------------------------------------------------------------ #

    def seq_len_for_layer(self, layer_idx: int) -> int:
        """Total cached sequence length for *layer_idx*."""
        state = self._states[layer_idx]
        buf_len = 0
        if state.buffer_keys is not None:
            buf_len = state.buffer_keys.shape[2]
        return state.quantized_seq_len + buf_len

    @property
    def seq_len(self) -> int:
        """Total cached sequence length (quantized + buffer).

        Returns the length for layer 0; assumes all layers have the same length.
        """
        if self.num_layers == 0:
            return 0
        return self.seq_len_for_layer(0)

    def memory_bytes(self) -> int:
        """Approximate total GPU memory consumed by the cache (bytes)."""
        total = 0
        bytes_per_element = 2 if self.dtype == torch.float16 else 4
        for state in self._states:
            if state.quantized_keys is not None:
                total += state.quantized_keys.nelement() * bytes_per_element
            if state.quantized_values is not None:
                total += state.quantized_values.nelement() * bytes_per_element
            if state.buffer_keys is not None:
                total += state.buffer_keys.nelement() * bytes_per_element
            if state.buffer_values is not None:
                total += state.buffer_values.nelement() * bytes_per_element
        return total

    def reset(self) -> None:
        """Clear all cached KV data across every layer."""
        self._states = [_LayerCacheState() for _ in range(self.num_layers)]

    # ------------------------------------------------------------------ #
    # Internal quantization helpers
    # ------------------------------------------------------------------ #

    def _quantize_and_dequantize_keys(
        self,
        layer_idx: int,
        keys: torch.Tensor,
    ) -> torch.Tensor:
        """Quantize and immediately dequantize keys for simplified storage.

        Parameters
        ----------
        keys : Tensor
            Shape ``(batch, num_kv_heads, seq_len, head_dim)``.

        Returns
        -------
        Tensor
            Dequantized keys, same shape as input, in ``self.dtype``.
        """
        batch, num_kv_heads, seq_len, head_dim = keys.shape
        dequant_parts: List[torch.Tensor] = []

        for b in range(batch):
            head_parts: List[torch.Tensor] = []
            for h in range(num_kv_heads):
                # (seq_len, head_dim)
                head_keys = keys[b, h]
                quantizer = self.key_quantizers[layer_idx][h]
                q = quantizer.quantize(head_keys)
                dq = quantizer.dequantize(q)  # (seq_len, head_dim)
                head_parts.append(dq.unsqueeze(0).unsqueeze(0))
            # (1, num_kv_heads, seq_len, head_dim)
            dequant_parts.append(torch.cat(head_parts, dim=1))

        return torch.cat(dequant_parts, dim=0).to(dtype=self.dtype)

    def _quantize_and_dequantize_values(
        self,
        layer_idx: int,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Quantize and immediately dequantize values for simplified storage.

        Parameters
        ----------
        values : Tensor
            Shape ``(batch, num_kv_heads, seq_len, head_dim)``.

        Returns
        -------
        Tensor
            Dequantized values, same shape as input, in ``self.dtype``.
        """
        batch, num_kv_heads, seq_len, head_dim = values.shape
        dequant_parts: List[torch.Tensor] = []

        for b in range(batch):
            head_parts: List[torch.Tensor] = []
            for h in range(num_kv_heads):
                head_values = values[b, h]  # (seq_len, head_dim)
                quantizer = self.value_quantizers[layer_idx][h]
                q = quantizer.quantize(head_values)
                dq = quantizer.dequantize(q)  # (seq_len, head_dim)
                head_parts.append(dq.unsqueeze(0).unsqueeze(0))
            dequant_parts.append(torch.cat(head_parts, dim=1))

        return torch.cat(dequant_parts, dim=0).to(dtype=self.dtype)
