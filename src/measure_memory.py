#!/usr/bin/env python3
"""Measure GPU memory usage for different TurboQuant configurations.

Loads the model under each KV-cache configuration, runs a forward pass with
a synthetic input of a given sequence length, and records peak GPU memory.
Results include model-only memory, KV-cache overhead, and (where applicable)
compression ratios relative to the FP16 baseline.

Usage
-----
    python measure_memory.py --seq_length 8192
    python measure_memory.py --seq_length 16384 --output ../results/memory_16k.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def measure_config(
    model_name: str,
    key_bits: int,
    value_bits: int,
    buffer_size: int,
    seq_length: int,
    device: str,
) -> dict:
    """Measure peak GPU memory for a single configuration.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.
    key_bits, value_bits : int
        Bit-widths for key/value quantization.  16 = FP16 (no quantization).
    buffer_size : int
        Number of recent tokens kept in full precision.
    seq_length : int
        Length of the synthetic input sequence.
    device : str
        Torch device string.

    Returns
    -------
    dict
        Keys: ``peak_gpu_gb``, ``kv_cache_gb``, ``model_only_gb``.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU memory measurement.")

    torch.cuda.reset_peak_memory_stats()
    gc.collect()
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    if key_bits < 16 or value_bits < 16:
        from llama_turboquant import patch_model_for_turboquant, reset_cache
        model = patch_model_for_turboquant(
            model, key_bits, value_bits, buffer_size,
        )

    # Record baseline (model weights only, no KV cache)
    torch.cuda.synchronize()
    baseline_mem = torch.cuda.max_memory_allocated() / 1e9

    # Generate a synthetic input and run a short generation to populate KV cache
    input_ids = torch.randint(
        1, tokenizer.vocab_size, (1, seq_length),
        device=device, dtype=torch.long,
    )

    with torch.no_grad():
        _ = model.generate(input_ids, max_new_tokens=32, do_sample=False)

    torch.cuda.synchronize()
    peak_mem = torch.cuda.max_memory_allocated() / 1e9
    kv_mem = max(peak_mem - baseline_mem, 0.0)

    # Cleanup
    del model, tokenizer, input_ids
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "peak_gpu_gb": round(peak_mem, 2),
        "kv_cache_gb": round(kv_mem, 2),
        "model_only_gb": round(baseline_mem, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure GPU memory for TurboQuant configurations.",
    )
    parser.add_argument(
        "--model_name", default="meta-llama/Llama-3.1-8B-Instruct",
        help="HuggingFace model identifier.",
    )
    parser.add_argument(
        "--seq_length", type=int, default=8192,
        help="Synthetic input sequence length.",
    )
    parser.add_argument(
        "--output", default="../results/memory_profile.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. GPU memory measurement requires CUDA.",
              file=sys.stderr)
        sys.exit(1)

    device = "cuda"

    configs = [
        {"key_bits": 16, "value_bits": 16, "buffer_size": 0,   "label": "FP16"},
        {"key_bits": 4,  "value_bits": 4,  "buffer_size": 128, "label": "TurboQuant-4bit"},
        {"key_bits": 3,  "value_bits": 3,  "buffer_size": 128, "label": "TurboQuant-3bit"},
        {"key_bits": 2,  "value_bits": 2,  "buffer_size": 128, "label": "TurboQuant-2bit"},
    ]

    results: dict[str, dict] = {}

    for cfg in configs:
        label = cfg["label"]
        print(f"\nMeasuring: {label} (seq_len={args.seq_length})...")

        try:
            mem = measure_config(
                args.model_name,
                cfg["key_bits"],
                cfg["value_bits"],
                cfg["buffer_size"],
                args.seq_length,
                device,
            )
            results[label] = {
                "key_bits": cfg["key_bits"],
                "value_bits": cfg["value_bits"],
                "buffer_size": cfg["buffer_size"],
                "seq_length": args.seq_length,
                **mem,
            }
            print(
                f"  Peak: {mem['peak_gpu_gb']:.2f} GB | "
                f"KV cache: {mem['kv_cache_gb']:.2f} GB | "
                f"Model: {mem['model_only_gb']:.2f} GB"
            )
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            results[label] = {"error": str(exc)}

    # Compute compression ratios relative to FP16
    fp16_result = results.get("FP16", {})
    fp16_kv = fp16_result.get("kv_cache_gb", 0.0)

    if fp16_kv > 0:
        for label, mem in results.items():
            if label == "FP16":
                continue
            quant_kv = mem.get("kv_cache_gb")
            if quant_kv is not None and quant_kv > 0:
                mem["compression_ratio"] = round(fp16_kv / quant_kv, 2)
            elif quant_kv == 0:
                mem["compression_ratio"] = float("inf")

    # Save results
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Print summary table
    print(f"\n{'Label':<22} {'Peak (GB)':>10} {'KV (GB)':>10} {'Ratio':>8}")
    print("-" * 54)
    for label, mem in results.items():
        if "error" in mem:
            print(f"{label:<22} {'ERROR':>10}")
            continue
        ratio = mem.get("compression_ratio", 1.0)
        ratio_str = f"{ratio:.2f}x" if ratio != float("inf") else "inf"
        if label == "FP16":
            ratio_str = "1.00x"
        print(
            f"{label:<22} {mem['peak_gpu_gb']:>10.2f} "
            f"{mem['kv_cache_gb']:>10.2f} {ratio_str:>8}"
        )


if __name__ == "__main__":
    main()
