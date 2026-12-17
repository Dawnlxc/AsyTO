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
      --root_path ./dataset/traffic/ \
      --data_path traffic.csv \
      --enc_in 862 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --model_variant TexFilter \
      --embed_size 256 \
      --hidden_size 512 \
      --batch_size 16 \
      --learning_rate 0.005 \
      --lradj type3 \
      --train_epochs 20 \
      --patience 6 \
      "$@"
  done
done
