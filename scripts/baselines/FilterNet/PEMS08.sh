#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 12 24 48 96; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FilterNet \
      --model_id FilterNet \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS08.npz \
      --enc_in 170 \
      --cycle 288 \
      --seq_len 96 \
      --pred_len $pred_len \
      --model_variant TexFilter \
      --embed_size 512 \
      --hidden_size 512 \
      --batch_size 4 \
      --learning_rate 0.001 \
      --lradj type3 \
      --train_epochs 20 \
      --patience 6 \
      "$@"
  done
done
