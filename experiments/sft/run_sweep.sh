#!/usr/bin/env bash
# Multi-seed, multi-subject sweep: Regular vs GREATS vs GhostMatch on TinyLlama.
#
# Runs each (method, subject, seed) combination, saves full stdout to
# sweep_logs/<method>_<subject>_seed<seed>.log, and appends a one-line summary
# (final-step eval_ppl/test_ppl/test_acc, parsed from each run's own JSON
# results file) to sweep_results.csv.
#
# Usage: bash run_sweep.sh

set -uo pipefail  # NOTE: no -e -- a single failed run should not kill the sweep

MODEL="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATA_DIR="${GHOSTMATCH_DATA_DIR:-./data}"
if [ "${DRY_RUN:-0}" == "1" ]; then
    SUBJECTS=("sociology")
    SEEDS=(42)
    echo "[DRY_RUN=1] Running just 1 subject x 1 seed x methods to validate result-file discovery."
else
    SUBJECTS=("sociology" "us_foreign_policy")
    SEEDS=(42 123 7)
fi
COMMON_ARGS="--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
    --max_steps 1000 --num_train_epochs 1 --eval_interval 200 --logging_steps 100 \
    --model_dtype float32 --device cuda"

LOG_DIR="sweep_logs"
RESULTS_CSV="sweep_results.csv"
mkdir -p "$LOG_DIR"
echo "method,subject,seed,final_eval_ppl,final_test_ppl,final_test_acc,result_json" > "$RESULTS_CSV"

# result_dir is NOT a CLI flag -- config_file.py auto-derives it as
# results/<method_tag>_<subject>_bs<batch_size>_frac<fracinv>_lr<learning_rate>_seed<seed>/
# where method_tag is "GREATS-<selection>" for GREATS and just the method name
# otherwise. We reconstruct that same pattern here to locate each run's output
# rather than guessing a flag that doesn't exist.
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
    # Glob for the auto-derived result dir (learning_rate's exact string
    # formatting isn't worth hardcoding) and then for whatever JSON file it contains.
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
        echo "  [WARN] ${tag} completed but no result dir/json found (looked for results/${method_tag}_${subject}_bs*_seed${seed})"
        echo "${method},${subject},${seed},MISSING,MISSING,MISSING,${result_dir}" >> "$RESULTS_CSV"
    fi
}

for subject in "${SUBJECTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_one "Regular"    "main.py"           "$subject" "$seed"
        run_one "GREATS"     "main.py"           "$subject" "$seed"
        run_one "GhostMatch" "ghostmatch_main.py" "$subject" "$seed"
        run_one "ZeroOrder"  "zeroorder_main.py"  "$subject" "$seed"
    done
done

echo ""
echo "=== Sweep complete. Summary: $RESULTS_CSV ==="
column -s, -t "$RESULTS_CSV"
