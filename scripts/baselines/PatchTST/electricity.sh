#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model PatchTST \
      --model_id PatchTST \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/electricity/ \
      --data_path electricity.csv \
      --enc_in 321 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --e_layers 3 \
      --n_heads 16 \
      --d_model 128 \
      --d_ff 256 \
      --dropout 0.2 \
      --patch_len 16 \
      --stride 8 \
      --affine 0 \
      --batch_size 32 \
      --learning_rate 0.0001 \
      --lradj TST \
      --pct_start 0.3 \
      --train_epochs 30 \
      --patience 10 \
      "$@"
  done
done
