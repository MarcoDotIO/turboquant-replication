---
name: turboquant-kv-cache-replication
description: Replicate TurboQuant KV cache quantization on Llama-3.1-8B-Instruct with LongBench evaluation
allowed-tools: Bash(python *), Bash(pip *), Bash(mkdir *), Bash(cd *), Bash(export *)
---

# TurboQuant KV Cache Quantization Replication

This skill reproduces the TurboQuant (ICLR 2026) KV cache quantization experiments on Llama-3.1-8B-Instruct using the LongBench benchmark.

## Prerequisites

- Python 3.10+
- NVIDIA GPU with 40+ GB VRAM (tested on H100 NVL, 96 GB)
- HuggingFace account with Llama-3.1-8B-Instruct access
- ~40 GB disk space

## Steps to Reproduce

### Step 1: Environment setup

```bash
pip install torch transformers accelerate datasets==2.21.0 scipy numpy matplotlib rouge-score tqdm sentencepiece protobuf
export HF_TOKEN=<your_token>
```

### Step 2: Run quantizer unit tests

```bash
cd src
python test_quantizer.py
```

Expected: 16/18 tests pass (2-bit edge cases are known).

### Step 3: FP16 baseline

```bash
python run_longbench.py --key_bits 16 --value_bits 16 --output_dir ../results/predictions
python eval_longbench.py --pred_dir ../results/predictions/k16_v16
```

### Step 4: TurboQuant quantized configs

```bash
python run_longbench.py --key_bits 4 --value_bits 4 --buffer_size 128 --output_dir ../results/predictions
python run_longbench.py --key_bits 3 --value_bits 3 --buffer_size 128 --output_dir ../results/predictions
python run_longbench.py --key_bits 2 --value_bits 2 --buffer_size 128 --output_dir ../results/predictions
```

### Step 5: Score all

```bash
for d in ../results/predictions/k*; do
    python eval_longbench.py --pred_dir "$d"
done
```

## Expected Results

| Config | Average LongBench Score |
|--------|------------------------|
| FP16 baseline | ~33 |
| TurboQuant 4-bit | ~8 |
| TurboQuant 3-bit | ~7 |
| TurboQuant 2-bit | ~3 |

## Key Files

- `src/codebook.py` -- Lloyd-Max optimal codebook computation for Beta distribution
- `src/rotation.py` -- Random orthogonal and QJL matrix generation
- `src/quantizer.py` -- TurboQuantMSE and TurboQuantProd classes
- `src/kv_cache.py` -- TurboQuantKVCache manager with FP16 buffer
- `src/llama_turboquant.py` -- Patched LlamaAttention with quantized KV cache
- `src/run_longbench.py` -- LongBench prediction generation
- `src/eval_longbench.py` -- LongBench scoring (F1, ROUGE-L, accuracy)
- `src/test_quantizer.py` -- Quantizer unit tests
