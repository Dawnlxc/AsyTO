#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  case $pred_len in
    96|192|336) latent_dim=4 phase_num_routers=8 phase_attn_heads=1 phase_attn_dropout=0.1 learning_rate=0.001 train_epochs=30 patience=8 huber_delta=1.0 ;;
    720) latent_dim=32 phase_num_routers=16 phase_attn_heads=2 phase_attn_dropout=0.0 learning_rate=0.00015 train_epochs=70 patience=14 huber_delta=0.3 ;;
  esac
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model PhaseFormer \
      --model_id PhaseFormer \
      --random_seed $seed \
      --data ETTh1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --enc_in 7 \
      --cycle 24 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --period_len 24 \
      --latent_dim $latent_dim \
      --phase_layers 3 \
      --phase_num_routers $phase_num_routers \
      --phase_attn_heads $phase_attn_heads \
      --phase_attn_dropout $phase_attn_dropout \
      --batch_size 256 \
      --learning_rate $learning_rate \
      --lradj constant \
      --train_epochs $train_epochs \
      --patience $patience \
      --loss huber \
      --huber_delta $huber_delta \
      "$@"
  done
done
