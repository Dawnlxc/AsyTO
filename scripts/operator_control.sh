#!/bin/bash
set -e
cd "$(dirname "$0")/.."
dataset=$1

bash scripts/OperatorControl/$dataset.sh --model_id asym --operator asym --mode_rank 32
bash scripts/OperatorControl/$dataset.sh --model_id sym --operator sym --mode_rank 32
bash scripts/OperatorControl/$dataset.sh --model_id sym_pa --operator sym --mode_rank 64
bash scripts/OperatorControl/$dataset.sh --model_id toeplitz --operator toeplitz
