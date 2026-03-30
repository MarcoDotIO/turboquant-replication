#!/usr/bin/env python3
"""Generate LongBench predictions with optional TurboQuant KV cache quantization.

Usage examples
--------------
# FP16 baseline (no quantization):
    python run_longbench.py --output_dir ../results/predictions

# TurboQuant 4-bit keys + 4-bit values:
    python run_longbench.py --key_bits 4 --value_bits 4 --buffer_size 128

# Quick test on 5 samples of a single task:
    python run_longbench.py --tasks narrativeqa --n_samples 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# LongBench task configurations
# ---------------------------------------------------------------------------

LONGBENCH_TASKS: dict[str, dict] = {
    "narrativeqa":      {"type": "qa",              "max_gen": 128},
    "qasper":           {"type": "qa",              "max_gen": 128},
    "multifieldqa_en":  {"type": "qa",              "max_gen": 64},
    "hotpotqa":         {"type": "qa",              "max_gen": 32},
    "2wikimqa":         {"type": "qa",              "max_gen": 32},
    "gov_report":       {"type": "summarization",   "max_gen": 512},
    "multi_news":       {"type": "summarization",   "max_gen": 512},
    "trec":             {"type": "classification",  "max_gen": 64},
}

# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_prompt(sample: dict, task_name: str) -> str:
    """Build a task-specific prompt from a LongBench sample.

    LongBench samples have ``context`` (the passages/documents) and ``input``
    (the question or instruction). We combine them with a task-appropriate
    template following the standard LongBench evaluation format.
    """
    context: str = sample.get("context", "")
    question: str = sample.get("input", "")

    task_type = LONGBENCH_TASKS.get(task_name, {}).get("type", "qa")

    if task_type == "qa":
        return (
            f"Read the following text and answer the question. "
            f"Answer the question as concisely as possible.\n\n"
            f"{context}\n\n"
            f"Question: {question}\nAnswer:"
        )
    elif task_type == "summarization":
        return (
            f"Write a concise summary of the following text.\n\n"
            f"{context}\n\n"
            f"Summary:"
        )
    elif task_type == "classification":
        all_classes = sample.get("all_classes", [])
        if all_classes:
            classes_str = ", ".join(all_classes)
            return (
                f"Classify the following text into one of these categories: "
                f"{classes_str}. Respond with only the category label.\n\n"
                f"{context}\n\n"
                f"Question: {question}\nCategory:"
            )
        return (
            f"Classify the following text. Respond with only the label.\n\n"
            f"{context}\n\n"
            f"Question: {question}\nLabel:"
        )
    else:
        return f"{context}\n\n{question}"

# ---------------------------------------------------------------------------
# Middle truncation
# ---------------------------------------------------------------------------

def truncate_middle(
    input_ids: torch.Tensor,
    max_length: int,
    tokenizer,  # AutoTokenizer
) -> torch.Tensor:
    """Truncate *input_ids* by removing tokens from the middle.

    This preserves the system instruction at the start and the question /
    generation prompt at the end -- both are critical for correct output.

    Parameters
    ----------
    input_ids : torch.Tensor
        Shape ``(1, seq_len)`` token IDs.
    max_length : int
        Maximum number of tokens to keep.
    tokenizer
        HuggingFace tokenizer (used only for its ``eos_token_id`` -- kept in
        the signature for potential future use).

    Returns
    -------
    torch.Tensor
        Truncated token IDs with shape ``(1, max_length)``.
    """
    seq_len = input_ids.shape[1]
    if seq_len <= max_length:
        return input_ids

    # Keep first half and last half (with a small safety margin)
    first_half = max_length // 2
    second_half = max_length - first_half
    truncated = torch.cat(
        [input_ids[:, :first_half], input_ids[:, -second_half:]],
        dim=1,
    )
    return truncated

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate LongBench predictions with optional TurboQuant."
    )
    parser.add_argument(
        "--model_name", default="meta-llama/Llama-3.1-8B-Instruct",
        help="HuggingFace model identifier.",
    )
    parser.add_argument(
        "--key_bits", type=int, default=16,
        help="KV cache key bit-width. 16 = FP16 (no quantization).",
    )
    parser.add_argument(
        "--value_bits", type=int, default=16,
        help="KV cache value bit-width. 16 = FP16 (no quantization).",
    )
    parser.add_argument(
        "--buffer_size", type=int, default=128,
        help="Number of recent tokens kept in full precision.",
    )
    parser.add_argument(
        "--max_length", type=int, default=7500,
        help="Maximum input token length (middle-truncated if exceeded).",
    )
    parser.add_argument(
        "--tasks", nargs="+", default=list(LONGBENCH_TASKS.keys()),
        help="LongBench tasks to evaluate.",
    )
    parser.add_argument(
        "--output_dir", default="../results/predictions",
        help="Root directory for prediction outputs.",
    )
    parser.add_argument(
        "--n_samples", type=int, default=0,
        help="Number of samples per task (0 = all).",
    )
    args = parser.parse_args()

    # Validate tasks
    unknown = set(args.tasks) - set(LONGBENCH_TASKS)
    if unknown:
        parser.error(f"Unknown task(s): {unknown}")

    # ------------------------------------------------------------------
    # Load model and tokenizer
    # ------------------------------------------------------------------
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # ------------------------------------------------------------------
    # Optionally apply TurboQuant
    # ------------------------------------------------------------------
    use_turboquant = args.key_bits < 16 or args.value_bits < 16
    reset_cache_fn = None

    if use_turboquant:
        from llama_turboquant import patch_model_for_turboquant, reset_cache
        print(
            f"Applying TurboQuant: key_bits={args.key_bits}, "
            f"value_bits={args.value_bits}, buffer_size={args.buffer_size}"
        )
        model = patch_model_for_turboquant(
            model, args.key_bits, args.value_bits, args.buffer_size,
        )
        reset_cache_fn = reset_cache

    config_name = f"k{args.key_bits}_v{args.value_bits}"

    # ------------------------------------------------------------------
    # Iterate over tasks
    # ------------------------------------------------------------------
    for task_name in args.tasks:
        print(f"\n{'=' * 60}")
        print(f"Task: {task_name} | Config: {config_name}")
        print("=" * 60)

        dataset = load_dataset("THUDM/LongBench", task_name, split="test", trust_remote_code=True)
        task_config = LONGBENCH_TASKS[task_name]
        predictions: list[dict] = []
        total_time = 0.0

        n_total = len(dataset)
        n_eval = args.n_samples if args.n_samples > 0 else n_total

        for i, sample in enumerate(dataset):
            if args.n_samples > 0 and i >= args.n_samples:
                break

            # Reset KV cache state between samples
            if use_turboquant and reset_cache_fn is not None:
                reset_cache_fn(model)

            # Build prompt and apply chat template
            prompt = build_prompt(sample, task_name)
            messages = [{"role": "user", "content": prompt}]
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            input_ids = tokenizer.encode(
                input_text, return_tensors="pt",
            ).to(model.device)

            # Truncate if needed
            original_len = input_ids.shape[1]
            if input_ids.shape[1] > args.max_length:
                input_ids = truncate_middle(input_ids, args.max_length, tokenizer)

            # Generate
            t0 = time.perf_counter()
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=task_config["max_gen"],
                    do_sample=False,
                    temperature=1.0,
                    top_p=1.0,
                )
            elapsed = time.perf_counter() - t0
            total_time += elapsed

            # Decode only the newly generated tokens
            generated = tokenizer.decode(
                output_ids[0][input_ids.shape[1]:], skip_special_tokens=True,
            ).strip()

            # Parse answers -- the dataset stores them as a list or a string
            raw_answers = sample.get("answers", sample.get("answer", ""))
            if isinstance(raw_answers, str):
                try:
                    raw_answers = json.loads(raw_answers)
                except (json.JSONDecodeError, TypeError):
                    raw_answers = [raw_answers]
            if not isinstance(raw_answers, list):
                raw_answers = [raw_answers]

            predictions.append({
                "pred": generated,
                "answers": raw_answers,
                "input_length": original_len,
                "truncated_length": input_ids.shape[1],
                "task": task_name,
            })

            if (i + 1) % 10 == 0 or (i + 1) == n_eval:
                avg_t = total_time / (i + 1)
                print(
                    f"  [{i+1}/{min(n_eval, n_total)}] "
                    f"avg {avg_t:.1f}s/sample | "
                    f"pred: {generated[:80]}..."
                )

        # Save predictions
        out_dir = Path(args.output_dir) / config_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{task_name}.jsonl"
        with open(out_path, "w") as f:
            for p in predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(
            f"  Saved {len(predictions)} predictions to {out_path} "
            f"({total_time:.1f}s total)"
        )

    # ------------------------------------------------------------------
    # Report peak GPU memory
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"\nPeak GPU memory: {peak_mem:.2f} GB")

    print("\nDone.")


if __name__ == "__main__":
    main()
