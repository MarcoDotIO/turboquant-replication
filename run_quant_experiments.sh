#!/bin/bash
set -e
cd ~/turboquant_project
source venv/bin/activate
export HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN environment variable}"
cd src

echo "========================================" >> ../results/quant_log2.txt
echo "Starting quantized experiments: $(date)" >> ../results/quant_log2.txt

# 4-bit
echo "[1/3] TurboQuant 4-bit: $(date)" >> ../results/quant_log2.txt
python3 run_longbench.py --key_bits 4 --value_bits 4 --buffer_size 128 --output_dir ../results/predictions 2>&1 >> ../results/quant_log2.txt
echo "4-bit done: $(date)" >> ../results/quant_log2.txt

# 3-bit
echo "[2/3] TurboQuant 3-bit: $(date)" >> ../results/quant_log2.txt
python3 run_longbench.py --key_bits 3 --value_bits 3 --buffer_size 128 --output_dir ../results/predictions 2>&1 >> ../results/quant_log2.txt
echo "3-bit done: $(date)" >> ../results/quant_log2.txt

# 2-bit
echo "[3/3] TurboQuant 2-bit: $(date)" >> ../results/quant_log2.txt
python3 run_longbench.py --key_bits 2 --value_bits 2 --buffer_size 128 --output_dir ../results/predictions 2>&1 >> ../results/quant_log2.txt
echo "2-bit done: $(date)" >> ../results/quant_log2.txt

# Score all
echo "Scoring..." >> ../results/quant_log2.txt
for d in ../results/predictions/k[234]*; do
    python3 eval_longbench.py --pred_dir "$d" 2>&1 >> ../results/quant_log2.txt
done
echo "ALL COMPLETE: $(date)" >> ../results/quant_log2.txt
