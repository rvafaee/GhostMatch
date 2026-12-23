#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODEL="${MODEL:-meta-llama/Llama-2-7b-hf}"
DATA_DIR="${DATA_DIR:-./data}"
SUBJECTS=(sociology us_foreign_policy)
SEEDS=(42 123 7)
COMMON=(--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
        --max_steps 500 --num_train_epochs 1 --eval_interval 100 --logging_steps 50 \
        --model_dtype bfloat16 --device cuda --lora_r 128 --lora_alpha 1 \
        --lora_dropout 0.1 --lora_target_modules q_proj,k_proj,v_proj,o_proj \
        --learning_rate 2e-5 --max_seq_length 256)

for subject in "${SUBJECTS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    python main.py --method Regular --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python main.py --method GREATS --selection second_order --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python ghostmatch_main.py --method GhostMatch --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python opus_main.py --method OPUS --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
    python zeroorder_main.py --method ZeroOrder --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" --seed "$seed" "${COMMON[@]}"
  done
done

