#!/bin/bash
set -e
cd "$(dirname "$0")/../.."

for pred_len in 12 24 48 96; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model AsyTO \
      --model_id AsyTO \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS03.npz \
      --enc_in 358 \
      --cycle 288 \
      --seq_len 96 \
      --pred_len $pred_len \
      --use_revin 0 \
      --cycle_rank 64 \
      --mode_rank 96 \
      --history_basis cosine \
      --dct_dim 64 \
      --recent_len 48 \
      --batch_size 128 \
      --learning_rate 0.02 \
      --lradj type3slow \
      --train_epochs 100 \
      --patience 25 \
      "$@"
  done
done
