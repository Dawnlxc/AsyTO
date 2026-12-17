#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."

for pred_len in 96 192 336 720; do
  case $pred_len in
    96|192) d_model=256 d_ff=256 ;;
    336|720) d_model=512 d_ff=512 ;;
  esac
  for seed in 2024 2025 2026; do
    python -u run.py \
      --model iTransformer \
      --model_id iTransformer \
      --random_seed $seed \
      --data ETTh1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --enc_in 7 \
      --cycle 24 \
      --seq_len 720 \
      --pred_len $pred_len \
      --use_revin 1 \
      --e_layers 2 \
      --n_heads 8 \
      --d_model $d_model \
      --d_ff $d_ff \
      --dropout 0.1 \
      --batch_size 32 \
      --learning_rate 0.0001 \
      --lradj type3 \
      --train_epochs 30 \
      --patience 5 \
      "$@"
  done
done
