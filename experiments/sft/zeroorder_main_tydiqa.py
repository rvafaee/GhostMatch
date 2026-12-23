#!/usr/bin/env python3
"""Entry point for ZeroOrder on TyDiQA -- no validation pool, matching
ghostmatch_main_tydiqa.py's structure.

Usage:
    python zeroorder_main_tydiqa.py --method ZeroOrder \\
        --model_path mistralai/Mistral-7B-v0.1 --data_dir <less-data-dir> \\
        --subject tydiqa_english --batch_size 4 --fracinv 2.0 --max_steps 300 --seed 42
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
from zeroorder_training_loop_tydiqa import ZeroOrderTyDiQATrainer


def main():
    args = parse_arguments()
    if args.method != "ZeroOrder":
        raise ValueError(f"zeroorder_main_tydiqa.py is dedicated to --method ZeroOrder (got {args.method!r}).")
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
    val_samples = []

    consume = config.candidate_batch_size
    steps_per_epoch = max(1, len(train_samples) // consume)
    total_steps = steps_per_epoch * config.num_train_epochs
    if config.max_steps and config.max_steps > 0:
        total_steps = min(total_steps, config.max_steps)
    print(f"[INFO] total optimizer steps: {total_steps} "
          f"({steps_per_epoch}/epoch x {config.num_train_epochs} epochs, consume={consume})")

    model = load_model(config, device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_steps)

    trainer = ZeroOrderTyDiQATrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps, tydiqa_k=config.n_test,
    )
    trainer.train()


if __name__ == "__main__":
    main()
