#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model MixLinear \
      --model_id MixLinear \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/electricity/ \
      --data_path electricity.csv \
      --enc_in 321 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --period_len 24 \
      --alpha 0.5 \
      --lpf 5 \
      --batch_size 64 \
      --learning_rate 0.03 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 10 \
      "$@"
  done
done
