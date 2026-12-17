#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  case $pred_len in
    96) phase_layers=3 ;;
    192|336|720) phase_layers=2 ;;
  esac
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model PhaseFormer \
      --model_id PhaseFormer \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/weather/ \
      --data_path weather.csv \
      --enc_in 21 \
      --cycle 144 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --period_len 24 \
      --latent_dim 8 \
      --phase_layers $phase_layers \
      --phase_num_routers 8 \
      --phase_attn_heads 1 \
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
