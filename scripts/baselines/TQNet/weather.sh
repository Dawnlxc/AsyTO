#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model TQNet \
      --model_id TQNet \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/weather/ \
      --data_path weather.csv \
      --enc_in 21 \
      --cycle 144 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --d_model 512 \
      --dropout 0.5 \
      --batch_size 64 \
      --learning_rate 0.001 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 5 \
      "$@"
  done
done
