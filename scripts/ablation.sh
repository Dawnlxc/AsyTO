#!/bin/bash
set -e
cd "$(dirname "$0")/.."
dataset=$1

bash scripts/AsyTO/$dataset.sh --model_id no_prototype --prototype none
bash scripts/AsyTO/$dataset.sh --model_id shared_prototype --prototype shared
bash scripts/AsyTO/$dataset.sh --model_id per_variable_prototype --prototype full

bash scripts/AsyTO/$dataset.sh --model_id no_ato --operator dense

bash scripts/AsyTO/$dataset.sh --model_id shared_response --response shared
bash scripts/AsyTO/$dataset.sh --model_id scalar_response --response scalar
bash scripts/AsyTO/$dataset.sh --model_id per_variable_response --response independent

bash scripts/AsyTO/$dataset.sh --model_id dense_history --history_basis dense
bash scripts/AsyTO/$dataset.sh --model_id dense_future --future_basis dense
bash scripts/AsyTO/$dataset.sh --model_id no_recent --recent_len 0
