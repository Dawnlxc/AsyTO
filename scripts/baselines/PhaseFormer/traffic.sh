#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  case $pred_len in
    96) latent_dim=32 phase_layers=2 phase_num_routers=1 phase_attn_heads=8 ;;
    192|336|720) latent_dim=128 phase_layers=1 phase_num_routers=4 phase_attn_heads=4 ;;
  esac
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model PhaseFormer \
      --model_id PhaseFormer \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/traffic/ \
      --data_path traffic.csv \
      --enc_in 862 \
      --cycle 168 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --period_len 24 \
      --latent_dim $latent_dim \
      --phase_layers $phase_layers \
      --phase_num_routers $phase_num_routers \
      --phase_attn_heads $phase_attn_heads \
      --phase_attn_dropout 0.1 \
      --batch_size 16 \
      --learning_rate 0.001 \
      --lradj constant \
      --train_epochs 30 \
      --patience 8 \
      --loss huber \
      --huber_delta 1.0 \
      "$@"
  done
done
