#!/usr/bin/env bash
# TinyLlama / MMLU OPUS runs at 1000 steps, two subjects and three seeds.

set -uo pipefail

MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATA_DIR="${GHOSTMATCH_DATA_DIR:-./data}"
SUBJECTS=("sociology" "us_foreign_policy")
SEEDS=(42 123 7)
COMMON_ARGS="--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
    --max_steps 1000 --num_train_epochs 1 --eval_interval 200 --logging_steps 100 \
    --model_dtype float32 --device cuda"

LOG_DIR="sweep_logs_opus_extended_gapfill"
RESULTS_CSV="sweep_results_opus_extended_gapfill.csv"
mkdir -p "$LOG_DIR"
echo "method,subject,seed,final_eval_ppl,final_test_ppl,final_test_acc,result_json" > "$RESULTS_CSV"

run_one() {
    local subject="$1" seed="$2"
    local tag="OPUS_${subject}_seed${seed}"
    local log="${LOG_DIR}/${tag}.log"
    echo "=== Running ${tag} (extended horizon) ==="
    python opus_main.py --method OPUS \
        --model_path "$MODEL" --data_dir "$DATA_DIR" --subject "$subject" \
        --seed "$seed" $COMMON_ARGS > "$log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "  [FAIL] ${tag} exited with code $rc -- see $log"
        echo "OPUS,${subject},${seed},FAIL,FAIL,FAIL,${log}" >> "$RESULTS_CSV"
        return
    fi
    local result_dir
    result_dir=$(find results -maxdepth 1 -type d -name "OPUS_${subject}_bs*_seed${seed}" | head -1)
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
        echo "OPUS,${subject},${seed},${parsed},${json_path}" >> "$RESULTS_CSV"
        echo "  [OK] ${tag} -> ${parsed}"
    else
        echo "  [WARN] ${tag} completed but no result dir/json found"
        echo "OPUS,${subject},${seed},MISSING,MISSING,MISSING,${result_dir}" >> "$RESULTS_CSV"
    fi
}

for subject in "${SUBJECTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_one "$subject" "$seed"
    done
done

echo ""
echo "=== OPUS extended-horizon gap-fill complete. Summary: $RESULTS_CSV ==="
column -s, -t "$RESULTS_CSV"
