#!/usr/bin/env python3
"""Entry point for the GhostMatch SFT (LoRA instruction tuning) example.

Validation-free online batch selection on a HF causal LM + peft LoRA, scored
with GhostMatchScorer (candidate-batch-only Gram matrix) and selected via
facility-location greedy (facility_location.ghostmatch_select). No validation
or proxy data is used in the selection step -- val_samples below is loaded
only so _evaluate() can report MMLU perplexity/accuracy for comparison against
the Regular/GREATS baselines in the same results directory layout.

Usage mirrors examples/greats/sft/main.py:
    python ghostmatch_main.py --model_path <hf-id-or-path> --data_dir <less-data-dir> \\
        --subject sociology --batch_size 4 --fracinv 2.0 --max_steps 50
"""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# sft -> greats -> examples -> repo root
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS_DIR)))
for _p in (_THIS_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from config_file import parse_arguments, TrainingConfig
from data_utils import load_instruction_samples, build_mmlu_val
from model_setup import load_tokenizer, load_model, build_optimizer_and_scheduler
from ghostmatch_training_loop import GhostMatchSFTTrainer


def main():
    args = parse_arguments()
    if args.method != "GhostMatch":
        raise ValueError(
            f"ghostmatch_main.py is dedicated to --method GhostMatch (got {args.method!r}). "
            "Use examples/greats/sft/main.py for Regular/GREATS runs."
        )
    config = TrainingConfig(args)
    torch.manual_seed(config.seed)

    device = config.device

    # Tokenizer first (needed to encode data), then data, then model/optimizer.
    tokenizer = load_tokenizer(config)

    train_samples = load_instruction_samples(
        config.train_files, tokenizer, config.max_seq_length,
        percentage=config.percentage, seed=config.data_seed,
        max_train_samples=config.max_train_samples,
        read_limit_per_file=config.read_limit_per_file,
    )
    # Loaded for evaluation ONLY (compute_mmlu_perplexity / compute_mmlu_accuracy
    # inside GhostMatchSFTTrainer._evaluate); GhostMatch's selection step never
    # reads val_samples or n_val -- there is no validation-directed scoring at all.
    val_samples = build_mmlu_val(
        config.data_dir, tokenizer, config.subject, config.n_val, config.max_seq_length
    )

    # GhostMatch draws a fresh candidate pool of size candidate_batch_size every
    # step, same as GREATS, so steps-per-epoch is computed the same way.
    consume = config.candidate_batch_size
    steps_per_epoch = max(1, len(train_samples) // consume)
    total_steps = steps_per_epoch * config.num_train_epochs
    if config.max_steps and config.max_steps > 0:
        total_steps = min(total_steps, config.max_steps)
    print(f"[INFO] total optimizer steps: {total_steps} "
          f"({steps_per_epoch}/epoch x {config.num_train_epochs} epochs, consume={consume})")

    model = load_model(config, device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_steps)

    trainer = GhostMatchSFTTrainer(
        model=model, optimizer=optimizer, scheduler=scheduler, tokenizer=tokenizer,
        config=config, device=device, train_samples=train_samples,
        val_samples=val_samples, total_steps=total_steps,
    )
    trainer.train()


if __name__ == "__main__":
    main()
