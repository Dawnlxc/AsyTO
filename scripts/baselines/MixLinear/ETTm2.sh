#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model MixLinear \
      --model_id MixLinear \
      --random_seed $seed \
      --data ETTm2 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTm2.csv \
      --enc_in 7 \
      --cycle 96 \
      --seq_len 720 \
      --pred_len $pred_len \
      --period_len 2 \
      --alpha 0.99 \
      --lpf 144 \
      --batch_size 64 \
      --learning_rate 0.005 \
      --lradj type3 \
      --train_epochs 15 \
      --patience 10 \
      "$@"
  done
done
