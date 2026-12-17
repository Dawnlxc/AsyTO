#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FreqCycle \
      --model_id FreqCycle \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/traffic/ \
      --data_path traffic.csv \
      --enc_in 862 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --d_model 128 \
      --seg_window 6 \
      --seg_stride 6 \
      --window_type rect \
      --batch_size 16 \
      --learning_rate 0.01 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 15 \
      "$@"
  done
done
