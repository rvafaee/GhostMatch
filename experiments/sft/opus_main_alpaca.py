#!/usr/bin/env python3
"""Entry point for OPUS on Alpaca (training) + SamSum (eval).

Usage:
    python opus_main_alpaca.py --method OPUS \\
        --model_path meta-llama/Meta-Llama-3-8B --subject alpaca_samsum \\
        --n_val 5 --batch_size 4 --fracinv 2.0 --max_steps 200 --seed 42
"""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_THIS_DIR,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from config_file import parse_arguments, TrainingConfig
from model_setup import load_tokenizer, load_model, build_optimizer_and_scheduler
from alpaca_data_utils import load_alpaca_samples
from opus_training_loop_alpaca import OPUSSamSumTrainer
from samsum_eval import build_samsum_val_samples


def main():
    args = parse_arguments()
    if args.method != "OPUS":
        raise ValueError(f"opus_main_alpaca.py is dedicated to --method OPUS (got {args.method!r}).")
    config = TrainingConfig(args)
    torch.manual_seed(config.seed)
    device = config.device

    tokenizer = load_tokenizer(config)
    train_samples = load_alpaca_samples(
        tokenizer, config.max_seq_length, percentage=config.percentage,
        seed=config.data_seed, max_train_samples=config.max_train_samples,
        read_limit=config.read_limit_per_file,
    )
    val_samples = build_samsum_val_samples(tokenizer, config.n_val, config.max_seq_length)
    print(f"[INFO] OPUS proxy pool: {len(val_samples)} SamSum examples")

    consume = config.candidate_batch_size
    steps_per_epoch = max(1, len(train_samples) // consume)
    total_steps = steps_per_epoch * config.num_train_epochs
    if config.max_steps and config.max_steps > 0:
        total_steps = min(total_steps, config.max_steps)
    print(f"[INFO] total optimizer steps: {total_steps} "
          f"({steps_per_epoch}/epoch x {config.num_train_epochs} epochs, consume={consume})")

    model = load_model(config, device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_steps)

    trainer = OPUSSamSumTrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps, samsum_k=config.n_test,
    )
    trainer.train()


if __name__ == "__main__":
    main()
