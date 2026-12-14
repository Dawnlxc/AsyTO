#!/bin/bash
set -e
cd "$(dirname "$0")/../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model AsyTO \
      --model_id AsyTO \
      --random_seed $seed \
      --data ETTh2 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh2.csv \
      --enc_in 7 \
      --cycle 24 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --cycle_rank 4 \
      --mode_rank 64 \
      --history_basis cest \
      --recent_len 96 \
      --batch_size 256 \
      --learning_rate 0.005 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 10 \
      "$@"
  done
done
