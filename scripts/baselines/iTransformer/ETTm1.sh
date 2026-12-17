#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model iTransformer \
      --model_id iTransformer \
      --random_seed $seed \
      --data ETTm1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTm1.csv \
      --enc_in 7 \
      --cycle 96 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --e_layers 2 \
      --n_heads 8 \
      --d_model 128 \
      --d_ff 128 \
      --dropout 0.1 \
      --batch_size 32 \
      --learning_rate 0.0001 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 5 \
      "$@"
  done
done
