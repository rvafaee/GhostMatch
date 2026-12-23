#!/usr/bin/env bash
# TinyLlama 200-step ZeroOrder and OPUS comparison across the specified subjects.

set -uo pipefail

MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATA_DIR="${GHOSTMATCH_DATA_DIR:-./data}"
SEEDS=(42 123 7)
COMMON_ARGS="--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
    --max_steps 200 --num_train_epochs 1 --eval_interval 40 --logging_steps 40 \
    --model_dtype float32 --device cuda"

LOG_DIR="sweep_logs_remaining"
RESULTS_CSV="sweep_results_remaining.csv"
mkdir -p "$LOG_DIR"
echo "method,subject,seed,final_eval_ppl,final_test_ppl,final_test_acc,result_json" > "$RESULTS_CSV"

run_one() {
    local method="$1" script="$2" subject="$3" seed="$4"
    local tag="${method}_${subject}_seed${seed}"
    local log="${LOG_DIR}/${tag}.log"
    echo "=== Running ${tag} ==="
    local extra_args=""
    local method_tag="$method"
    if [ "$method" == "GREATS" ]; then
        extra_args="--selection second_order"
        method_tag="GREATS-second_order"
    fi
    python "$script" --method "$method" $extra_args \
        --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" \
        --seed "$seed" $COMMON_ARGS > "$log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "  [FAIL] ${tag} exited with code $rc -- see $log"
        echo "${method},${subject},${seed},FAIL,FAIL,FAIL,${log}" >> "$RESULTS_CSV"
        return
    fi
    local result_dir
    result_dir=$(find results -maxdepth 1 -type d -name "${method_tag}_${subject}_bs*_seed${seed}" | head -1)
    local json_path=""
    if [ -n "$result_dir" ]; then
        json_path=$(find "$result_dir" -maxdepth 1 -name "*.json" | head -1)
    fi
    if [ -n "$json_path" ] && [ -f "$json_path" ]; then
        parsed=$(python -c "
import json
with open('$json_path') as f:
    rows = json.load(f)
last = rows[-1]
print(f\"{last['eval_ppl']:.4f},{last['test_ppl']:.4f},{last['test_acc']:.4f}\")
")
        echo "${method},${subject},${seed},${parsed},${json_path}" >> "$RESULTS_CSV"
        echo "  [OK] ${tag} -> ${parsed}"
    else
        echo "  [WARN] ${tag} completed but no result dir/json found"
        echo "${method},${subject},${seed},MISSING,MISSING,MISSING,${result_dir}" >> "$RESULTS_CSV"
    fi
}

# --- Part 1: OPUS on us_foreign_policy (3 seeds) ---
for seed in "${SEEDS[@]}"; do
    run_one "OPUS" "opus_main.py" "us_foreign_policy" "$seed"
done

# --- Part 2: ZeroOrder replication on the 2 remaining TinyLlama subjects ---
for subject in "high_school_psychology" "moral_scenarios"; do
    for seed in "${SEEDS[@]}"; do
        run_one "ZeroOrder" "zeroorder_main.py" "$subject" "$seed"
    done
done

echo ""
echo "=== Remaining-experiments run complete. Summary: $RESULTS_CSV ==="
column -s, -t "$RESULTS_CSV"
