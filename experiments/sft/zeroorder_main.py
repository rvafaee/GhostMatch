#!/usr/bin/env python3
"""Entry point for the ZeroOrder ablation -- identical setup to ghostmatch_main.py
except it trains a ZeroOrderSFTTrainer (noisy zeroth-order scoring) instead of
GhostMatchSFTTrainer (exact ghost-computed scoring). Same data, same facility-
location selection, same weighted update, same MMLU evaluation -- the only
difference is how the Gram matrix used for selection is computed.

Usage mirrors ghostmatch_main.py:
    python zeroorder_main.py --method ZeroOrder --model_path <hf-id-or-path> \\
        --data_dir <less-data-dir> --subject sociology --batch_size 4 --fracinv 2.0 \\
        --max_steps 100 --seed 42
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
from zeroorder_training_loop import ZeroOrderSFTTrainer


def main():
    args = parse_arguments()
    if args.method != "ZeroOrder":
        raise ValueError(
            f"zeroorder_main.py is dedicated to --method ZeroOrder (got {args.method!r})."
        )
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

    trainer = ZeroOrderSFTTrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps,
    )
    trainer.train()


if __name__ == "__main__":
    main()
