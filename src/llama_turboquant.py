"""Patch HuggingFace Llama model to use TurboQuant KV cache.

This module provides a drop-in replacement for :class:`LlamaAttention` that
stores key/value projections in the :class:`TurboQuantKVCache` instead of
a plain tensor cache.  The public entry point is :func:`patch_model_for_turboquant`,
which rewires every attention layer in-place and returns the modified model.

Usage
-----
.. code-block:: python

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llama_turboquant import patch_model_for_turboquant, reset_cache

    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct", torch_dtype=torch.float16, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

    model = patch_model_for_turboquant(model, key_bits=4, value_bits=4, buffer_size=128)

    inputs = tokenizer("Hello, world!", return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=128)

    reset_cache(model)  # clear cache before next input
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaForCausalLM, LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    apply_rotary_pos_emb,
)

from kv_cache import TurboQuantKVCache


class TurboQuantLlamaAttention(nn.Module):
    """Drop-in replacement for :class:`LlamaAttention` with TurboQuant KV cache.

    Differences from the stock HuggingFace implementation:

    1. After computing K, V and applying RoPE the tensors are stored in
       :class:`TurboQuantKVCache` (quantized) instead of a simple past-key-value
       tuple.
    2. Attention computation delegates to the cache's
       :meth:`~TurboQuantKVCache.get_attention_output` method.
    3. During **prefill** (first forward for a given sequence) all KV pairs are
       cached via :meth:`~TurboQuantKVCache.prefill`.
    4. During **decode** (subsequent tokens) new KV pairs are appended via
       :meth:`~TurboQuantKVCache.append`.

    Parameters
    ----------
    original_attention : LlamaAttention
        The pre-trained attention module whose weights we copy.
    kv_cache : TurboQuantKVCache
        Shared quantized cache manager.
    layer_idx : int
        Index of this layer inside the decoder stack.
    """

    def __init__(
        self,
        original_attention: LlamaAttention,
        kv_cache: TurboQuantKVCache,
        layer_idx: int,
    ) -> None:
        super().__init__()

        self.kv_cache = kv_cache
        self.layer_idx = layer_idx

        # ---- Copy weights from the original attention layer ---- #
        self.q_proj = original_attention.q_proj
        self.k_proj = original_attention.k_proj
        self.v_proj = original_attention.v_proj
        self.o_proj = original_attention.o_proj

        # ---- Copy the rotary embedding module ---- #
        # Handle different transformers versions (rotary_emb vs rotary_fn)
        if hasattr(original_attention, 'rotary_emb'):
            self.rotary_emb = original_attention.rotary_emb
        elif hasattr(original_attention, 'rotary_fn'):
            self.rotary_emb = original_attention.rotary_fn
        else:
            self.rotary_emb = None

        # ---- Copy config scalars ---- #
        config: LlamaConfig = original_attention.config
        self.hidden_size: int = config.hidden_size
        self.num_heads: int = config.num_attention_heads
        self.num_kv_heads: int = config.num_key_value_heads
        self.head_dim: int = self.hidden_size // self.num_heads
        self.num_key_value_groups: int = self.num_heads // self.num_kv_heads

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = True,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Modified forward pass with TurboQuant KV caching.

        The signature deliberately matches what HuggingFace's ``generate()``
        framework expects so that this module is a transparent substitute.

        Parameters
        ----------
        hidden_states : Tensor
            Shape ``(batch, seq_len, hidden_size)``.
        attention_mask : Tensor or None
            Additive attention mask broadcastable to
            ``(batch, 1, seq_q, seq_kv)``.
        position_ids : LongTensor or None
            Shape ``(batch, seq_len)`` with absolute position indices.
        past_key_value : tuple or None
            Ignored -- we use :attr:`kv_cache` exclusively.
        output_attentions : bool
            If ``True`` we would return attention weights, but quantized
            attention does not support this; always returns ``None``.
        use_cache : bool
            Whether to store / update the KV cache.
        cache_position : LongTensor or None
            Alternative position index used by newer HF internals.
        position_embeddings : tuple or None
            Pre-computed ``(cos, sin)`` for RoPE.  Used by newer HF versions
            that pass these from the model wrapper to avoid recomputation.

        Returns
        -------
        tuple
            ``(attn_output, None, None)`` -- compatible with the expected
            3-tuple ``(output, attn_weights, past_key_value)``.
        """
        bsz, q_len, _ = hidden_states.size()

        # ---- Q / K / V projections ---- #
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # Reshape: (B, S, H*D) -> (B, H, S, D)
        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        # ---- Apply Rotary Position Embeddings (RoPE) ---- #
        if position_embeddings is not None:
            cos, sin = position_embeddings
        else:
            cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        # ---- KV cache management ---- #
        if use_cache:
            if self.kv_cache.seq_len_for_layer(self.layer_idx) == 0:
                # Prefill phase: store all tokens at once.
                self.kv_cache.prefill(self.layer_idx, key_states, value_states)
            else:
                # Decode phase: append new token(s).
                self.kv_cache.append(self.layer_idx, key_states, value_states)

            # Build the right attention mask for the *full* cached sequence.
            attn_mask = self._build_attention_mask(
                bsz, q_len, attention_mask
            )

            # Compute attention via the quantized cache.
            attn_output = self.kv_cache.get_attention_output(
                self.layer_idx, query_states, attention_mask=attn_mask
            )
        else:
            # ``use_cache=False`` -- standard attention with no caching.
            attn_output = self._standard_attention(
                query_states, key_states, value_states, attention_mask
            )

        # ---- Reshape & output projection ---- #
        # (B, H_q, S_q, D) -> (B, S_q, H_q*D)
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        )
        attn_output = self.o_proj(attn_output)

        return attn_output, None

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _build_attention_mask(
        self,
        bsz: int,
        q_len: int,
        hf_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Construct an additive causal mask for the full KV length.

        During prefill the HuggingFace-provided mask already covers the
        sequence, so we can pass it through directly.  During decode the query
        length is typically 1 and we should attend to all cached positions,
        so ``None`` (no masking) is correct.

        For edge cases (e.g. chunked prefill) we fall back to the mask that
        HF already computed, which is broadcastable to
        ``(B, 1, q_len, total_kv_len)``.
        """
        total_kv_len = self.kv_cache.seq_len_for_layer(self.layer_idx)

        if hf_mask is not None:
            # The HF mask shape is usually (B, 1, q_len, past_len + q_len).
            # If it already covers the full KV length, use it as-is.
            if hf_mask.shape[-1] >= total_kv_len:
                return hf_mask
            # Otherwise we need to extend: pad the left (older positions)
            # with zeros (= attend) so that quantized tokens are visible.
            pad_len = total_kv_len - hf_mask.shape[-1]
            # Pad on the *left* of the last dimension.
            extended = F.pad(hf_mask, (pad_len, 0), value=0.0)
            return extended

        # No mask provided -- during single-token decode this is fine.
        return None

    def _standard_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Vanilla scaled-dot-product attention (no cache, ``use_cache=False``).

        Used for evaluation modes that disable caching entirely.

        Parameters
        ----------
        query : Tensor  -- (B, H_q, S_q, D)
        key   : Tensor  -- (B, H_kv, S_kv, D)
        value : Tensor  -- (B, H_kv, S_kv, D)
        mask  : Tensor or None -- broadcastable to (B, H_q, S_q, S_kv)

        Returns
        -------
        Tensor -- (B, H_q, S_q, D)
        """
        # Expand KV heads for GQA
        key = key.repeat_interleave(self.num_key_value_groups, dim=1)
        value = value.repeat_interleave(self.num_key_value_groups, dim=1)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(
            query.to(torch.float32), key.to(torch.float32).transpose(-2, -1)
        ) * scale

        if mask is not None:
            scores = scores + mask.to(torch.float32)

        weights = F.softmax(scores, dim=-1).to(query.dtype)
        return torch.matmul(weights, value)


# ======================================================================= #
# Model patching
# ======================================================================= #

def patch_model_for_turboquant(
    model: LlamaForCausalLM,
    key_bits: int = 4,
    value_bits: int = 4,
    buffer_size: int = 128,
) -> LlamaForCausalLM:
    """Patch a HuggingFace :class:`LlamaForCausalLM` to use TurboQuant KV caching.

    Every :class:`LlamaAttention` layer inside ``model.model.layers`` is
    replaced with a :class:`TurboQuantLlamaAttention` that delegates KV
    storage to a shared :class:`TurboQuantKVCache`.

    Parameters
    ----------
    model : LlamaForCausalLM
        Pre-loaded model (already on the target device).
    key_bits : int
        Bit-width for key cache quantization (1--4).
    value_bits : int
        Bit-width for value cache quantization (1--4).
    buffer_size : int
        Number of most-recent tokens kept in FP16.

    Returns
    -------
    LlamaForCausalLM
        The same model object, modified in place, with TurboQuant attention.
    """
    config: LlamaConfig = model.config
    num_layers: int = config.num_hidden_layers           # 32
    num_kv_heads: int = config.num_key_value_heads       # 8
    head_dim: int = config.hidden_size // config.num_attention_heads  # 128

    device = str(next(model.parameters()).device)
    dtype = next(model.parameters()).dtype

    # ---- Create shared KV cache ---- #
    kv_cache = TurboQuantKVCache(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        key_bits=key_bits,
        value_bits=value_bits,
        buffer_size=buffer_size,
        device=device,
        dtype=dtype,
    )

    # ---- Replace each attention layer ---- #
    for layer_idx, layer in enumerate(model.model.layers):
        original_attn: LlamaAttention = layer.self_attn
        new_attn = TurboQuantLlamaAttention(original_attn, kv_cache, layer_idx)
        layer.self_attn = new_attn

    # Attach cache to the model so callers can inspect / reset it.
    model._turboquant_cache = kv_cache  # type: ignore[attr-defined]

    return model


def reset_cache(model: LlamaForCausalLM) -> None:
    """Reset the TurboQuant KV cache.

    Call this between different inputs / sequences so that stale KV data
    from a previous generation does not leak into the next one.
    """
    cache: Optional[TurboQuantKVCache] = getattr(
        model, "_turboquant_cache", None
    )
    if cache is not None:
        cache.reset()
    else:
        raise AttributeError(
            "Model does not have a TurboQuant cache.  Did you call "
            "patch_model_for_turboquant() first?"
        )
