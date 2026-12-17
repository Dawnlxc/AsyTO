#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model MixLinear \
      --model_id MixLinear \
      --random_seed $seed \
      --data ETTh2 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh2.csv \
      --enc_in 7 \
      --cycle 24 \
      --seq_len 720 \
      --pred_len $pred_len \
      --period_len 24 \
      --alpha 0.99 \
      --lpf 15 \
      --batch_size 256 \
      --learning_rate 0.02 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 10 \
      "$@"
  done
done
