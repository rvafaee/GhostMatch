#!/usr/bin/env python3
"""Benchmark ghost inner-product scoring with peak GPU memory measurements
over an extended range of candidate-pool sizes.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "sft"))


import argparse
import json
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from ghostmatch_scorer import GhostMatchScorer
from facility_location import facility_location_greedy, gram_to_similarity


def make_random_batch(tokenizer, n, seq_len, device):
    input_ids = torch.randint(low=0, high=tokenizer.vocab_size - 1, size=(n, seq_len), device=device)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="microsoft/phi-2")
    ap.add_argument("--candidate_sizes", default="8,16,24,32,48,64")
    ap.add_argument("--select_frac", type=float, default=0.5)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--n_trials", type=int, default=10)
    ap.add_argument("--lora_r", type=int, default=128)
    ap.add_argument("--lora_target_modules", type=str, default="q_proj,k_proj,v_proj,dense")
    ap.add_argument("--out", default="ghost_timing_v2.json")
    args = ap.parse_args()

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).to(device)

    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=512, lora_dropout=0.05,
        target_modules=[m.strip() for m in args.lora_target_modules.split(",")], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    scorer = GhostMatchScorer(model)

    sizes = [int(x) for x in args.candidate_sizes.split(",")]
    results = []
    for n in sizes:
        k = max(1, round(args.select_frac * n))
        scoring_times, selection_times = [], []
        torch.cuda.reset_peak_memory_stats(device)
        oom = False
        for trial in range(args.n_trials):
            batch = make_random_batch(tokenizer, n, args.seq_len, device)
            try:
                torch.cuda.synchronize()
                t0 = time.time()
                _per_sample_loss, K = scorer.score(
                    batch["input_ids"], batch["attention_mask"], batch["labels"], n_candidates=n
                )
                torch.cuda.synchronize()
                t1 = time.time()
                scoring_times.append(t1 - t0)

                t0 = time.time()
                _d, s, _m = gram_to_similarity(K)
                _selected = facility_location_greedy(s, k)
                t1 = time.time()
                selection_times.append(t1 - t0)
            except torch.cuda.OutOfMemoryError:
                oom = True
                torch.cuda.empty_cache()
                print(f"[N={n:4d}, k={k:3d}] OOM -- ghost scoring exceeds GPU memory")
                break
        if oom:
            results.append({"N": n, "k": k, "scoring_time_mean": None, "scoring_time_std": None,
                             "selection_time_mean": None, "selection_time_std": None,
                             "total_time_mean": None, "peak_mem_mb": None, "oom": True})
            with open(args.out, "w") as f:
                json.dump({"method": "GhostMatch (ghost inner product + facility location)",
                           "model": args.model_path, "results": results}, f, indent=2)
            continue
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        results.append({
            "N": n, "k": k,
            "scoring_time_mean": float(np.mean(scoring_times)), "scoring_time_std": float(np.std(scoring_times)),
            "selection_time_mean": float(np.mean(selection_times)), "selection_time_std": float(np.std(selection_times)),
            "total_time_mean": float(np.mean(scoring_times) + np.mean(selection_times)),
            "peak_mem_mb": float(peak_mem_mb),
        })
        print(f"[N={n:4d}, k={k:3d}] scoring {np.mean(scoring_times)*1000:.2f}ms "
              f"(+/-{np.std(scoring_times)*1000:.2f}) | selection {np.mean(selection_times)*1000:.2f}ms "
              f"(+/-{np.std(selection_times)*1000:.2f}) | peak mem {peak_mem_mb:.1f} MB")
        with open(args.out, "w") as f:
            json.dump({"method": "GhostMatch (ghost inner product + facility location)",
                       "model": args.model_path, "results": results}, f, indent=2)

    with open(args.out, "w") as f:
        json.dump({"method": "GhostMatch (ghost inner product + facility location)",
                   "model": args.model_path, "results": results}, f, indent=2)
    print(f"\n[done] Wrote {args.out}")


if __name__ == "__main__":
    main()
