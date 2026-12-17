#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 12 24 48 96; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model PatchTST \
      --model_id PatchTST \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS08.npz \
      --enc_in 170 \
      --cycle 288 \
      --seq_len 96 \
      --pred_len $pred_len \
      --e_layers 3 \
      --n_heads 16 \
      --d_model 128 \
      --d_ff 256 \
      --dropout 0.2 \
      --patch_len 16 \
      --stride 8 \
      --affine 1 \
      --batch_size 32 \
      --learning_rate 0.0001 \
      --lradj TST \
      --pct_start 0.2 \
      --train_epochs 30 \
      --patience 5 \
      "$@"
  done
done
