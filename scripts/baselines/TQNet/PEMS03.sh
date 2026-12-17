#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 12 24 48 96; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model TQNet \
      --model_id TQNet \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS03.npz \
      --enc_in 358 \
      --cycle 288 \
      --seq_len 96 \
      --pred_len $pred_len \
      --use_revin 0 \
      --d_model 512 \
      --dropout 0.0 \
      --batch_size 16 \
      --learning_rate 0.003 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 5 \
      "$@"
  done
done
