#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 12 24 48 96; do
  case $pred_len in
    12) batch_size=128 learning_rate=0.02 lradj=type3 train_epochs=30 patience=5 ;;
    24|48|96) batch_size=16 learning_rate=0.003 lradj=type3slow train_epochs=100 patience=25 ;;
  esac
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model SparseTSF \
      --model_id SparseTSF \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS03.npz \
      --enc_in 358 \
      --cycle 288 \
      --seq_len 96 \
      --pred_len $pred_len \
      --use_revin 1 \
      --period_len 12 \
      --batch_size $batch_size \
      --learning_rate $learning_rate \
      --lradj $lradj \
      --train_epochs $train_epochs \
      --patience $patience \
      "$@"
  done
done
