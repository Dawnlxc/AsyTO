#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FreTS \
      --model_id FreTS \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/electricity/ \
      --data_path electricity.csv \
      --enc_in 321 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --embed_size 128 \
      --hidden_size 256 \
      --batch_size 32 \
      --learning_rate 0.0001 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 5 \
      "$@"
  done
done
