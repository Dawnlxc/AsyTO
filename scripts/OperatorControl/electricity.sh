#!/bin/bash
set -e
cd "$(dirname "$0")/../.."

for length in 96 336 720; do
  if [ $length -le 96 ]; then learning_rate=0.01; else learning_rate=0.005; fi
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model OperatorControl \
      --model_id asym \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/electricity/ \
      --data_path electricity.csv \
      --enc_in 321 \
      --cycle 168 \
      --seq_len $length \
      --pred_len $length \
      --use_revin 1 \
      --cycle_rank 8 \
      --operator asym \
      --mode_rank 32 \
      --batch_size 64 \
      --learning_rate $learning_rate \
      --lradj type3 \
      --train_epochs 30 \
      --patience 10 \
      "$@"
  done
done
