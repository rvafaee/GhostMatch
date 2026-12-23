"""Compare generated TyDiQA answers and F1 scores across two training seeds.

Runs Regular fine-tuning on Mistral-7B and reports per-example generated
answers and scores at a specified optimizer step.

Usage:
    python diagnose_tydiqa_seed_match.py \
        --model_path mistralai/Mistral-7B-v0.1 \
        --data_dir ./real_data/data \
        --max_steps 120 --n_show 5 --seeds 42,123
"""
import argparse
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from data_utils import load_instruction_samples, collate
from tydiqa_accuracy import load_tydiqa_examples, build_prompt, compute_f1


def train_regular(model_path, data_dir, max_steps, batch_size, fracinv,
                   percentage, max_seq_length, lr, seed, dtype, device):
    """Mirror of Regular's training loop (candidate_batch_size = N per step,
    full-pool update, matching training_loop.py's _regular_step semantics),
    trimmed to just what's needed for this diagnostic."""
    random.seed(seed)
    torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    lora_cfg = LoraConfig(
        r=128, lora_alpha=1, lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    train_files = [
        f"{data_dir}/train/processed/flan_v2/flan_v2_data.jsonl",
        f"{data_dir}/train/processed/cot/cot_data.jsonl",
        f"{data_dir}/train/processed/dolly/dolly_data.jsonl",
        f"{data_dir}/train/processed/oasst1/oasst1_data.jsonl",
    ]
    samples = load_instruction_samples(
        train_files, tok, max_seq_length=max_seq_length,
        percentage=percentage, seed=seed,
    )
    random.Random(seed).shuffle(samples)

    candidate_batch_size = round(fracinv * batch_size)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.0, total_iters=max_steps
    )

    idx = 0
    for step in range(max_steps):
        if idx + candidate_batch_size > len(samples):
            idx = 0
        batch_samples = samples[idx: idx + candidate_batch_size]
        idx += candidate_batch_size
        batch = collate(batch_samples, tok.pad_token_id, device)
        opt.zero_grad(set_to_none=True)
        out = model(**batch)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()
        sched.step()

    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--max_steps", type=int, default=120)
    ap.add_argument("--n_show", type=int, default=5)
    ap.add_argument("--seeds", type=str, default="42,123")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--fracinv", type=float, default=2.0)
    ap.add_argument("--percentage", type=float, default=0.05)
    ap.add_argument("--max_seq_length", type=int, default=256)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    dtype = torch.bfloat16

    results = {}
    for seed in seeds:
        print(f"\n{'='*70}\nTraining Regular, seed={seed}, {args.max_steps} steps\n{'='*70}")
        model, tok = train_regular(
            args.model_path, args.data_dir, args.max_steps,
            args.batch_size, args.fracinv, args.percentage,
            args.max_seq_length, args.learning_rate, seed, dtype, args.device,
        )
        model.eval()
        examples = load_tydiqa_examples(
            args.data_dir, "test", args.n_show + 10, offset=0
        )[: args.n_show]

        gens = []
        for ex in examples:
            prompt = build_prompt(ex["context"], ex["question"])
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(args.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=20, do_sample=False,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1]:]
            gen_text_raw = tok.decode(gen_ids, skip_special_tokens=False)
            gen_text_clean = tok.decode(gen_ids, skip_special_tokens=True).split("\n")[0].strip()
            f1 = compute_f1(gen_text_clean, ex["answer"])
            gens.append({
                "question": ex["question"][:80],
                "gold": ex["answer"],
                "gen_raw": gen_text_raw,
                "gen_clean": gen_text_clean,
                "f1": f1,
            })
        results[seed] = gens

        del model
        torch.cuda.empty_cache()

    print(f"\n\n{'#'*70}\nSIDE-BY-SIDE COMPARISON AT STEP {args.max_steps}\n{'#'*70}")
    n = args.n_show
    identical_count = 0
    for i in range(n):
        print(f"\n--- Example {i} ---")
        print(f"Question: {results[seeds[0]][i]['question']}")
        print(f"Gold answer: {results[seeds[0]][i]['gold']!r}")
        for seed in seeds:
            r = results[seed][i]
            print(f"  seed={seed}: raw={r['gen_raw']!r}")
            print(f"           clean={r['gen_clean']!r}  f1={r['f1']:.4f}")
        raws = [results[s][i]["gen_raw"] for s in seeds]
        cleans = [results[s][i]["gen_clean"] for s in seeds]
        if len(set(raws)) == 1:
            print("  -> RAW TEXT IDENTICAL across seeds")
            identical_count += 1
        elif len(set(cleans)) == 1:
            print("  -> CLEAN TEXT IDENTICAL but RAW differs (only special-token diff)")
        else:
            print("  -> TEXT DIFFERS across seeds")

    print(f"\n{identical_count}/{n} examples had identical raw generated text across seeds.")
    if identical_count == n:
        print("CONCLUSION: full agreement -> consistent with greedy-decoding "
              "discreteness (weights hadn't diverged enough to flip any argmax "
              "decision at this step).")
    elif identical_count == 0:
        print("CONCLUSION: no raw-text agreement, yet F1 matched at the CSV "
              "level in the reference run; inspect the per-example evaluation.")
    else:
        print("CONCLUSION: partial agreement -> mixed evidence, inspect "
              "individual examples above.")


if __name__ == "__main__":
    main()
