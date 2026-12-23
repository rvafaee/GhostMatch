#!/usr/bin/env python3
"""Entry point for GhostMatch on TyDiQA (English-only, see tydiqa_accuracy.py
for scope notes). Mirrors ghostmatch_main.py but skips build_mmlu_val entirely
-- GhostMatch's selection never used val_samples anyway (validation-free by
design), and TyDiQA evaluation doesn't need an MMLU CSV at all.

--subject is used ONLY as a label for the result-directory name (matching
config_file.py's run_name construction); pass e.g. --subject tydiqa_english.

Usage:
    python ghostmatch_main_tydiqa.py --method GhostMatch \\
        --model_path mistralai/Mistral-7B-v0.1 --data_dir <less-data-dir> \\
        --subject tydiqa_english --batch_size 4 --fracinv 2.0 --max_steps 200 --seed 42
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
from data_utils import load_instruction_samples
from model_setup import load_tokenizer, load_model, build_optimizer_and_scheduler
from ghostmatch_training_loop_tydiqa import GhostMatchTyDiQATrainer


def main():
    args = parse_arguments()
    if args.method != "GhostMatch":
        raise ValueError(f"ghostmatch_main_tydiqa.py is dedicated to --method GhostMatch (got {args.method!r}).")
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
    # No MMLU val pool needed at all -- TyDiQA eval reads directly from
    # data_dir/eval/tydiqa/test at eval time (see tydiqa_accuracy.py).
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

    trainer = GhostMatchTyDiQATrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps, tydiqa_k=config.n_test,
    )
    trainer.train()


if __name__ == "__main__":
    main()
