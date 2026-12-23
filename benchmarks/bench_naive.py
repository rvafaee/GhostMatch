#!/usr/bin/env python3
"""Benchmark explicit per-sample LoRA gradient materialization and Gram-matrix
construction on Phi-2. Use the training environment described in the README.

Usage:
    python bench_naive.py --model_path microsoft/phi-2 \
        --candidate_sizes 8,16,32,64 --n_trials 5 --out naive_timing.json

Larger candidate-pool sizes require additional computation and GPU memory.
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


def make_random_batch(tokenizer, n, seq_len, device):
    input_ids = torch.randint(low=0, high=tokenizer.vocab_size - 1, size=(n, seq_len), device=device)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def per_sample_gradient_vector(model, input_ids, attention_mask, labels, trainable_params):
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids.unsqueeze(0), attention_mask=attention_mask.unsqueeze(0), labels=labels.unsqueeze(0))
    out.loss.backward()
    flat = torch.cat([p.grad.detach().flatten() for p in trainable_params if p.grad is not None])
    return flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="microsoft/phi-2")
    ap.add_argument("--candidate_sizes", default="8,16,32,64")
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--n_trials", type=int, default=5)
    ap.add_argument("--lora_r", type=int, default=128)
    ap.add_argument("--out", default="naive_timing.json")
    args = ap.parse_args()

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).to(device)

    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=512, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "dense"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    sizes = [int(x) for x in args.candidate_sizes.split(",")]
    results = []
    for n in sizes:
        scoring_times = []
        for trial in range(args.n_trials):
            batch = make_random_batch(tokenizer, n, args.seq_len, device)
            torch.cuda.synchronize()
            t0 = time.time()
            grads = torch.stack([
                per_sample_gradient_vector(model, batch["input_ids"][i], batch["attention_mask"][i],
                                            batch["labels"][i], trainable_params)
                for i in range(n)
            ])
            K = grads @ grads.T  # Gram matrix, fully materialized gradients
            torch.cuda.synchronize()
            t1 = time.time()
            scoring_times.append(t1 - t0)
            del grads, K

        results.append({
            "N": n,
            "scoring_time_mean": float(np.mean(scoring_times)),
            "scoring_time_std": float(np.std(scoring_times)),
        })
        print(f"[N={n:4d}] naive full-gradient scoring {np.mean(scoring_times)*1000:.2f}ms "
              f"(+/-{np.std(scoring_times)*1000:.2f})")

    with open(args.out, "w") as f:
        json.dump({"method": "Naive (per-sample backward + explicit Gram)",
                   "model": args.model_path, "results": results}, f, indent=2)
    print(f"\n[done] Wrote {args.out}")


if __name__ == "__main__":
    main()
