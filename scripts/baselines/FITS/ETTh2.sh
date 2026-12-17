#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FITS \
      --model_id FITS \
      --random_seed $seed \
      --data ETTh2 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh2.csv \
      --enc_in 7 \
      --cycle 24 \
      --seq_len 720 \
      --pred_len $pred_len \
      --cut_freq 196 \
      --individual 0 \
      --batch_size 128 \
      --learning_rate 0.0005 \
      --lradj fits \
      --train_epochs 100 \
      --patience 20 \
      "$@"
  done
done
