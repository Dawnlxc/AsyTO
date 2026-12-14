#!/bin/bash
set -e
cd "$(dirname "$0")/../.."

for length in 24 48 96; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model OperatorControl \
      --model_id asym \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS08.npz \
      --enc_in 170 \
      --cycle 288 \
      --seq_len $length \
      --pred_len $length \
      --use_revin 1 \
      --cycle_rank 8 \
      --operator asym \
      --mode_rank 32 \
      --batch_size 256 \
      --learning_rate 0.01 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 10 \
      "$@"
  done
done
