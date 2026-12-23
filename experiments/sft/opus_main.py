#!/usr/bin/env python3
"""Entry point for the scoped OPUS baseline (see opus_scorer.py's module
docstring for exactly what was simplified vs. the real OPUS paper/code, and
for the cross-validation against the authors' released implementation).

Usage mirrors ghostmatch_main.py / zeroorder_main.py:
    python opus_main.py --method OPUS --model_path <hf-id-or-path> \\
        --data_dir <less-data-dir> --subject sociology --batch_size 4 \\
        --fracinv 2.0 --max_steps 200 --seed 42
"""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS_DIR)))
for _p in (_THIS_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from config_file import parse_arguments, TrainingConfig
from data_utils import load_instruction_samples, build_mmlu_val
from model_setup import load_tokenizer, load_model, build_optimizer_and_scheduler
from opus_training_loop import OPUSSFTTrainer


def main():
    args = parse_arguments()
    if args.method != "OPUS":
        raise ValueError(f"opus_main.py is dedicated to --method OPUS (got {args.method!r}).")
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
    # This IS used for selection (as the OPUS proxy pool), unlike GhostMatch/
    # ZeroOrder's val_samples which are eval-only. OPUS is deliberately the
    # validation-directed comparison point.
    val_samples = build_mmlu_val(
        config.data_dir, tokenizer, config.subject, config.n_val, config.max_seq_length
    )

    consume = config.candidate_batch_size
    steps_per_epoch = max(1, len(train_samples) // consume)
    total_steps = steps_per_epoch * config.num_train_epochs
    if config.max_steps and config.max_steps > 0:
        total_steps = min(total_steps, config.max_steps)
    print(f"[INFO] total optimizer steps: {total_steps} "
          f"({steps_per_epoch}/epoch x {config.num_train_epochs} epochs, consume={consume})")

    model = load_model(config, device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_steps)

    trainer = OPUSSFTTrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps,
    )
    trainer.train()


if __name__ == "__main__":
    main()
