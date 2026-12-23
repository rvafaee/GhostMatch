#!/usr/bin/env bash
# LLaMA-3-8B + Alpaca (train) + SamSum (eval) sweep -- all 5 methods, 2 seeds,
# 300 optimizer steps.

set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="meta-llama/Meta-Llama-3-8B"
SUBJECT="alpaca_samsum"
SEEDS=(42 123)
COMMON_ARGS="--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
    --max_steps 300 --num_train_epochs 1 --eval_interval 60 --logging_steps 30 \
    --model_dtype bfloat16 --device cuda \
    --lora_r 128 --lora_alpha 1 --lora_dropout 0.1 \
    --lora_target_modules q_proj,k_proj,v_proj,o_proj \
    --learning_rate 2e-5 --max_seq_length 256"

LOG_DIR="sweep_logs_llama3_samsum"
RESULTS_CSV="sweep_results_llama3_samsum.csv"
mkdir -p "$LOG_DIR"
echo "method,subject,seed,final_rouge1,final_rouge2,final_rougeL,result_json" > "$RESULTS_CSV"

run_one() {
    local method="$1" script="$2" seed="$3"
    local tag="${method}_${SUBJECT}_seed${seed}"
    local log="${LOG_DIR}/${tag}.log"
    echo "=== Running ${tag} (LLaMA-3-8B + Alpaca/SamSum) ==="
    local extra_args=""
    local method_tag="$method"
    if [ "$method" == "GREATS" ]; then
        extra_args="--selection second_order"
        method_tag="GREATS-second_order"
    fi
    python "$script" --method "$method" $extra_args \
        --model_path "$MODEL" --subject "$SUBJECT" \
        --seed "$seed" $COMMON_ARGS > "$log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "  [FAIL] ${tag} exited with code $rc -- see $log"
        echo "${method},${SUBJECT},${seed},FAIL,FAIL,FAIL,${log}" >> "$RESULTS_CSV"
        return
    fi
    local result_dir
    result_dir=$(find results -maxdepth 1 -type d -name "${method_tag}_${SUBJECT}_bs*_seed${seed}" | head -1)
    local json_path=""
    if [ -n "$result_dir" ]; then
        json_path=$(find "$result_dir" -maxdepth 1 -name "*samsum_rouge.json" | head -1)
    fi
    if [ -n "$json_path" ] && [ -f "$json_path" ]; then
        parsed=$(python -c "
import json
with open('$json_path') as f:
    rows = json.load(f)
last = rows[-1]
print(f\"{last['rouge1']:.4f},{last['rouge2']:.4f},{last['rougeL']:.4f}\")
")
        echo "${method},${SUBJECT},${seed},${parsed},${json_path}" >> "$RESULTS_CSV"
        echo "  [OK] ${tag} -> ROUGE(1,2,L)=${parsed}"
    else
        echo "  [WARN] ${tag} completed but no result json found"
        echo "${method},${SUBJECT},${seed},MISSING,MISSING,MISSING,${result_dir}" >> "$RESULTS_CSV"
    fi
}

for seed in "${SEEDS[@]}"; do
    run_one "Regular"    "main_alpaca.py"            "$seed"
    run_one "GREATS"     "main_alpaca.py"            "$seed"
    run_one "GhostMatch" "ghostmatch_main_alpaca.py" "$seed"
    run_one "OPUS"       "opus_main_alpaca.py"       "$seed"
    run_one "ZeroOrder"  "zeroorder_main_alpaca.py"  "$seed"
done

echo ""
echo "=== LLaMA-3+SamSum sweep complete. Summary: $RESULTS_CSV ==="
column -s, -t "$RESULTS_CSV"
