#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  case $pred_len in
    96|192|720) cut_freq=82 ;;
    336) cut_freq=58 ;;
  esac
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model FITS \
      --model_id FITS \
      --random_seed $seed \
      --data custom \
      --root_path ./dataset/weather/ \
      --data_path weather.csv \
      --enc_in 21 \
      --cycle 144 \
      --seq_len 720 \
      --pred_len $pred_len \
      --cut_freq $cut_freq \
      --individual 1 \
      --batch_size 64 \
      --learning_rate 0.0005 \
      --lradj fits \
      --train_epochs 100 \
      --patience 3 \
      "$@"
  done
done
