#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FilterNet \
      --model_id FilterNet \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/weather/ \
      --data_path weather.csv \
      --enc_in 21 \
      --cycle 144 \
      --seq_len 720 \
      --pred_len $pred_len \
      --model_variant TexFilter \
      --embed_size 128 \
      --hidden_size 128 \
      --batch_size 128 \
      --learning_rate 0.01 \
      --lradj type3 \
      --train_epochs 20 \
      --patience 6 \
      "$@"
  done
done
