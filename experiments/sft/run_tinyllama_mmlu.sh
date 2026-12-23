#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
DATA_DIR="${DATA_DIR:-./data}"
SUBJECTS=(sociology us_foreign_policy)
SEEDS=(42 123 7)
COMMON=(--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
        --max_steps 1000 --num_train_epochs 1 --eval_interval 200 --logging_steps 100 \
        --model_dtype float32 --device cuda)

for subject in "${SUBJECTS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    python main.py --method Regular --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python main.py --method GREATS --selection second_order --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python ghostmatch_main.py --method GhostMatch --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python opus_main.py --method OPUS --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python zeroorder_main.py --method ZeroOrder --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
  done
done

