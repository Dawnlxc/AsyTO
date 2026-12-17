#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model DLinear \
      --model_id DLinear \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/electricity/ \
      --data_path electricity.csv \
      --enc_in 321 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --batch_size 16 \
      --learning_rate 0.001 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 5 \
      "$@"
  done
done
