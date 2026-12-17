#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FilterNet \
      --model_id FilterNet \
      --random_seed $seed \
      --data ETTh1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --enc_in 7 \
      --cycle 24 \
      --seq_len 720 \
      --pred_len $pred_len \
      --model_variant PaiFilter \
      --hidden_size 256 \
      --batch_size 16 \
      --learning_rate 0.005 \
      --lradj type3 \
      --train_epochs 15 \
      --patience 5 \
      "$@"
  done
done
