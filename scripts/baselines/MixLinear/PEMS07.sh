#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 12 24 48 96; do
  case $pred_len in
    12|48|96) lradj=type3slow train_epochs=100 patience=25 ;;
    24) lradj=type3 train_epochs=30 patience=10 ;;
  esac
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model MixLinear \
      --model_id MixLinear \
      --random_seed $seed \
      --data PEMS \
      --root_path ./dataset/PEMS/ \
      --data_path PEMS07.npz \
      --enc_in 883 \
      --cycle 288 \
      --seq_len 96 \
      --pred_len $pred_len \
      --period_len 12 \
      --alpha 0.5 \
      --lpf 5 \
      --batch_size 32 \
      --learning_rate 0.03 \
      --lradj $lradj \
      --train_epochs $train_epochs \
      --patience $patience \
      "$@"
  done
done
