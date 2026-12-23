#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODEL="${MODEL:-mistralai/Mistral-7B-v0.1}"
DATA_DIR="${DATA_DIR:-./data}"
SEEDS=(42 123)
COMMON=(--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
        --max_steps 300 --num_train_epochs 1 --eval_interval 60 --logging_steps 30 \
        --model_dtype bfloat16 --device cuda --lora_r 128 --lora_alpha 1 \
        --lora_dropout 0.1 --lora_target_modules q_proj,k_proj,v_proj,o_proj \
        --learning_rate 2e-5 --max_seq_length 256)

for seed in "${SEEDS[@]}"; do
  python main_tydiqa.py --method Regular --model_path "$MODEL" --data_dir "$DATA_DIR" --subject tydiqa_english --seed "$seed" "${COMMON[@]}"
  python main_tydiqa.py --method GREATS --selection second_order --model_path "$MODEL" --data_dir "$DATA_DIR" --subject tydiqa_english --seed "$seed" "${COMMON[@]}"
  python ghostmatch_main_tydiqa.py --method GhostMatch --model_path "$MODEL" --data_dir "$DATA_DIR" --subject tydiqa_english --seed "$seed" "${COMMON[@]}"
  python opus_main_tydiqa.py --method OPUS --model_path "$MODEL" --data_dir "$DATA_DIR" --subject tydiqa_english --seed "$seed" "${COMMON[@]}"
  python zeroorder_main_tydiqa.py --method ZeroOrder --model_path "$MODEL" --data_dir "$DATA_DIR" --subject tydiqa_english --seed "$seed" "${COMMON[@]}"
done

