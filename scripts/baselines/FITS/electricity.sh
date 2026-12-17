#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FITS \
      --model_id FITS \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/electricity/ \
      --data_path electricity.csv \
      --enc_in 321 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --cut_freq 320 \
      --individual 0 \
      --batch_size 128 \
      --learning_rate 0.0005 \
      --lradj fits \
      --train_epochs 100 \
      --patience 20 \
      "$@"
  done
done
