#!/bin/bash
# Run all TurboQuant LongBench experiments sequentially
set -e

cd ~/turboquant_project
source venv/bin/activate
export HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN environment variable}"
cd src

echo "========================================" | tee -a ../results/experiment_log.txt
echo "Starting experiments: $(date)" | tee -a ../results/experiment_log.txt
echo "========================================" | tee -a ../results/experiment_log.txt

# 1. FP16 Baseline
echo "[1/4] FP16 Baseline" | tee -a ../results/experiment_log.txt
python3 run_longbench.py --key_bits 16 --value_bits 16 --output_dir ../results/predictions 2>&1 | tee -a ../results/experiment_log.txt
echo "FP16 done: $(date)" | tee -a ../results/experiment_log.txt

# 2. TurboQuant 4-bit
echo "[2/4] TurboQuant 4-bit" | tee -a ../results/experiment_log.txt
python3 run_longbench.py --key_bits 4 --value_bits 4 --buffer_size 128 --output_dir ../results/predictions 2>&1 | tee -a ../results/experiment_log.txt
echo "4-bit done: $(date)" | tee -a ../results/experiment_log.txt

# 3. TurboQuant 3-bit
echo "[3/4] TurboQuant 3-bit" | tee -a ../results/experiment_log.txt
python3 run_longbench.py --key_bits 3 --value_bits 3 --buffer_size 128 --output_dir ../results/predictions 2>&1 | tee -a ../results/experiment_log.txt
echo "3-bit done: $(date)" | tee -a ../results/experiment_log.txt

# 4. TurboQuant 2-bit
echo "[4/4] TurboQuant 2-bit" | tee -a ../results/experiment_log.txt
python3 run_longbench.py --key_bits 2 --value_bits 2 --buffer_size 128 --output_dir ../results/predictions 2>&1 | tee -a ../results/experiment_log.txt
echo "2-bit done: $(date)" | tee -a ../results/experiment_log.txt

# 5. Score all
echo "Scoring all configurations..." | tee -a ../results/experiment_log.txt
for d in ../results/predictions/k*; do
    echo "--- Scoring: $d ---" | tee -a ../results/experiment_log.txt
    python3 eval_longbench.py --pred_dir "$d" 2>&1 | tee -a ../results/experiment_log.txt
done

echo "========================================" | tee -a ../results/experiment_log.txt
echo "ALL EXPERIMENTS COMPLETE: $(date)" | tee -a ../results/experiment_log.txt
echo "========================================" | tee -a ../results/experiment_log.txt
