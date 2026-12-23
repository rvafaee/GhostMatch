#!/usr/bin/env python3
"""Entry point for Regular/GREATS on TyDiQA (English-only; see tydiqa_accuracy.py
for scope notes). Mirrors main.py's structure, but builds the validation pool
from TyDiQA dev data (tydiqa_accuracy.build_tydiqa_val_samples) instead of
MMLU, and evaluates via TyDiQA F1 instead of MMLU perplexity/accuracy.

--subject is used ONLY as a label for the result-directory name; pass e.g.
--subject tydiqa_english.

Usage:
    python main_tydiqa.py --method GREATS --selection second_order \\
        --model_path mistralai/Mistral-7B-v0.1 --data_dir <less-data-dir> \\
        --subject tydiqa_english --n_val 5 --batch_size 4 --fracinv 2.0 \\
        --max_steps 200 --seed 42

    python main_tydiqa.py --method Regular \\
        --model_path mistralai/Mistral-7B-v0.1 --data_dir <less-data-dir> \\
        --subject tydiqa_english --batch_size 4 --max_steps 200 --seed 42
"""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_THIS_DIR,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from config_file import parse_arguments, TrainingConfig
from data_utils import load_instruction_samples
from model_setup import load_tokenizer, load_model, build_optimizer_and_scheduler
from training_loop_tydiqa import GreatsTyDiQATrainer
from tydiqa_accuracy import build_tydiqa_val_samples


def main():
    args = parse_arguments()
    if args.method not in ("Regular", "GREATS"):
        raise ValueError(f"main_tydiqa.py handles --method Regular or GREATS (got {args.method!r}). "
                          "Use ghostmatch_main_tydiqa.py for GhostMatch.")
    config = TrainingConfig(args)
    torch.manual_seed(config.seed)
    device = config.device

    tokenizer = load_tokenizer(config)
    train_samples = load_instruction_samples(
        config.train_files, tokenizer, config.max_seq_length,
        percentage=config.percentage, seed=config.data_seed,
        max_train_samples=config.max_train_samples,
        read_limit_per_file=config.read_limit_per_file,
    )
    # GREATS' scoring step needs a real validation direction; Regular ignores
    # val_samples entirely but we build it either way to match main.py's
    # original always-load-val_samples structure.
    val_samples = build_tydiqa_val_samples(
        config.data_dir, tokenizer, config.n_val, config.max_seq_length
    )
    print(f"[INFO] Built {len(val_samples)} TyDiQA (english, dev split) validation examples.")

    # Both methods consume N candidates per step: Regular trains on N,
    # while GREATS scores N and trains on k.
    consume = config.candidate_batch_size
    steps_per_epoch = max(1, len(train_samples) // consume)
    total_steps = steps_per_epoch * config.num_train_epochs
    if config.max_steps and config.max_steps > 0:
        total_steps = min(total_steps, config.max_steps)
    print(f"[INFO] total optimizer steps: {total_steps} "
          f"({steps_per_epoch}/epoch x {config.num_train_epochs} epochs, consume={consume})")

    model = load_model(config, device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_steps)

    trainer = GreatsTyDiQATrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps, tydiqa_k=config.n_test,
    )
    trainer.train()


if __name__ == "__main__":
    main()
