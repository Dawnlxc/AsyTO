#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 12 24 48 96; do
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model PhaseFormer \
      --model_id PhaseFormer \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS03.npz \
      --enc_in 358 \
      --cycle 288 \
      --seq_len 96 \
      --pred_len $pred_len \
      --use_revin 0 \
      --period_len 12 \
      --latent_dim 8 \
      --phase_layers 2 \
      --phase_num_routers 8 \
      --phase_attn_heads 1 \
      --phase_attn_dropout 0.1 \
      --batch_size 16 \
      --learning_rate 0.001 \
      --lradj type3slow \
      --train_epochs 100 \
      --patience 25 \
      --loss huber \
      --huber_delta 1.0 \
      "$@"
  done
done
