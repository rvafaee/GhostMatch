#!/usr/bin/env bash
# LLaMA-2-7B four-way sweep: Regular vs GREATS vs GhostMatch vs ZeroOrder.
#
# Run the memory and timing smoke check (see below) before launching the sweep.
#
# LoRA recipe matches GREATS' train.sh / upstream base_training_args.sh:
#   r=128, alpha=1, dropout=0.1, target q_proj,k_proj,v_proj,o_proj,
#   lr=2e-5, bf16, max_seq_length=512.
#
# Usage: bash run_llama7b_sweep.sh

set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="meta-llama/Llama-2-7b-hf"
DATA_DIR="${GHOSTMATCH_DATA_DIR:-./data}"
SUBJECTS=("sociology" "us_foreign_policy")
SEEDS=(42 123 7)
COMMON_ARGS="--n_val 5 --n_test 50 --batch_size 4 --fracinv 2.0 --percentage 0.05 \
    --max_steps 500 --num_train_epochs 1 --eval_interval 100 --logging_steps 50 \
    --model_dtype bfloat16 --device cuda \
    --lora_r 128 --lora_alpha 1 --lora_dropout 0.1 \
    --lora_target_modules q_proj,k_proj,v_proj,o_proj \
    --learning_rate 2e-5 --max_seq_length 256"

LOG_DIR="sweep_logs_7b"
RESULTS_CSV="sweep_results_7b.csv"
mkdir -p "$LOG_DIR"
echo "method,subject,seed,final_eval_ppl,final_test_ppl,final_test_acc,result_json" > "$RESULTS_CSV"

run_one() {
    local method="$1" script="$2" subject="$3" seed="$4"
    local tag="${method}_${subject}_seed${seed}"
    local log="${LOG_DIR}/${tag}.log"
    echo "=== Running ${tag} (LLaMA-2-7B) ==="
    local extra_args=""
    local method_tag="$method"
    if [ "$method" == "GREATS" ]; then
        extra_args="--selection second_order"
        method_tag="GREATS-second_order"
    fi
    /usr/bin/time -v python "$script" --method "$method" $extra_args \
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

for subject in "${SUBJECTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_one "Regular"    "main.py"           "$subject" "$seed"
        run_one "GREATS"     "main.py"           "$subject" "$seed"
        run_one "GhostMatch" "ghostmatch_main.py" "$subject" "$seed"
        run_one "ZeroOrder"  "zeroorder_main.py"  "$subject" "$seed"
    done
done

echo ""
echo "=== 7B sweep complete. Summary: $RESULTS_CSV ==="
column -s, -t "$RESULTS_CSV"

# ---------------------------------------------------------------------------
# MEMORY/TIMING SMOKE CHECK -- run this BEFORE the full sweep above, on
# whatever strong GPU (H200 / A100-80GB) you land on:
#
#   python ghostmatch_main.py --method GhostMatch \
#       --model_path meta-llama/Llama-2-7b-hf \
#       --data_dir ./real_data/data --subject sociology \
#       --n_val 5 --n_test 20 --batch_size 4 --fracinv 2.0 --percentage 0.001 \
#       --max_steps 3 --num_train_epochs 1 \
#       --model_dtype bfloat16 --device cuda \
#       --lora_r 128 --lora_alpha 1 --lora_dropout 0.1 \
#       --lora_target_modules q_proj,k_proj,v_proj,o_proj \
#       --learning_rate 2e-5 --max_seq_length 512
#
# Watch: (1) does it OOM -- if so, drop batch_size/fracinv or max_seq_length;
#        (2) per-step wall time in the "step N/M | ... | X.XXXs" log lines --
#            multiply by the 200-step budget above (x2 methods x2 subjects
#            x2 seeds = 12 runs) to sanity check total sweep time fits your
#            remaining allocation before launching the real thing.
# ---------------------------------------------------------------------------
