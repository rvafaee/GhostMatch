#!/usr/bin/env python3
"""Entry point for OPUS on TyDiQA. Uses build_tydiqa_val_samples (the same
disjoint, offset=0 validation pool GREATS uses) as OPUS's proxy pool.

Usage:
    python opus_main_tydiqa.py --method OPUS \\
        --model_path mistralai/Mistral-7B-v0.1 --data_dir <less-data-dir> \\
        --subject tydiqa_english --n_val 5 --batch_size 4 --fracinv 2.0 \\
        --max_steps 300 --seed 42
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
from opus_training_loop_tydiqa import OPUSTyDiQATrainer
from tydiqa_accuracy import build_tydiqa_val_samples


def main():
    args = parse_arguments()
    if args.method != "OPUS":
        raise ValueError(f"opus_main_tydiqa.py is dedicated to --method OPUS (got {args.method!r}).")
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
    val_samples = build_tydiqa_val_samples(
        config.data_dir, tokenizer, config.n_val, config.max_seq_length
    )
    print(f"[INFO] OPUS proxy pool: {len(val_samples)} TyDiQA (english) examples")

    consume = config.candidate_batch_size
    steps_per_epoch = max(1, len(train_samples) // consume)
    total_steps = steps_per_epoch * config.num_train_epochs
    if config.max_steps and config.max_steps > 0:
        total_steps = min(total_steps, config.max_steps)
    print(f"[INFO] total optimizer steps: {total_steps} "
          f"({steps_per_epoch}/epoch x {config.num_train_epochs} epochs, consume={consume})")

    model = load_model(config, device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_steps)

    trainer = OPUSTyDiQATrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps, tydiqa_k=config.n_test,
    )
    trainer.train()


if __name__ == "__main__":
    main()
