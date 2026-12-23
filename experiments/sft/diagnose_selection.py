#!/usr/bin/env python3
"""Evaluate facility-location selection on synthetic data containing duplicates.

Compare GhostMatch and random subsets using the fraction of selected
duplicate-template examples and within-subset mean pairwise similarity.
Generate the synthetic input with build_smoke_data.py --duplicate_frac > 0.

Usage:
    python diagnose_selection.py --model_path TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
        --data_dir ./smoke_data_dup --batch_size 8 --fracinv 2.0 \\
        --model_dtype float32 --device cuda --n_trials 2000
"""

import json
import random
import sys

import numpy as np
import torch

# --n_trials is diagnostic-only and not part of config_file.py's parser, so
# pull it out of argv BEFORE calling parse_arguments() (which would otherwise
# reject an unrecognized flag).
_N_TRIALS = 2000
if "--n_trials" in sys.argv:
    _i = sys.argv.index("--n_trials")
    _N_TRIALS = int(sys.argv[_i + 1])
    del sys.argv[_i:_i + 2]

from config_file import parse_arguments, TrainingConfig
from data_utils import encode_messages, collate
from model_setup import load_tokenizer, load_model
from ghostmatch_scorer import GhostMatchScorer
from facility_location import gram_to_similarity, facility_location_greedy


def load_raw_with_flags(train_files, read_limit_per_file=None):
    raw = []
    for path in train_files:
        with open(path) as f:
            for i, line in enumerate(f):
                if read_limit_per_file is not None and i >= read_limit_per_file:
                    break
                line = line.strip()
                if line:
                    raw.append(json.loads(line))
    return raw


def avg_pairwise_sim(idxs, sim):
    idxs = list(idxs)
    if len(idxs) < 2:
        return float("nan")
    sub = sim[np.ix_(idxs, idxs)]
    iu = np.triu_indices(len(idxs), k=1)
    return sub[iu].mean()


def main():
    args = parse_arguments()
    config = TrainingConfig(args)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)

    tokenizer = load_tokenizer(config)
    raw = load_raw_with_flags(config.train_files, read_limit_per_file=config.read_limit_per_file)
    n_dup_total = sum(bool(r.get("is_duplicate_template", False)) for r in raw)
    print(f"[INFO] Loaded {len(raw)} raw instruction rows "
          f"({n_dup_total} flagged as duplicate-template rows, "
          f"{n_dup_total / max(1, len(raw)):.3f} of pool).")
    if n_dup_total == 0:
        print("[WARN] No duplicate-template rows found -- did you build the data with "
              "--duplicate_frac > 0? This diagnostic needs redundancy to be meaningful.")

    N = config.candidate_batch_size
    k = config.batch_size
    if N > len(raw):
        raise ValueError(f"candidate_batch_size N={N} exceeds available raw rows ({len(raw)}).")
    idx = rng.sample(range(len(raw)), N)
    candidates_raw = [raw[i] for i in idx]
    dup_flags = np.array([bool(r.get("is_duplicate_template", False)) for r in candidates_raw])
    print(f"[INFO] Candidate pool: N={N}, k={k}, "
          f"{int(dup_flags.sum())} of {N} candidates are duplicate-template rows "
          f"({dup_flags.mean():.3f}).")

    encoded = []
    for r in candidates_raw:
        enc = encode_messages(r, tokenizer, config.max_seq_length)
        if enc is None:
            raise RuntimeError("encode_messages returned None for a candidate; check the smoke data.")
        encoded.append(enc)

    device = config.device
    model = load_model(config, device)
    scorer = GhostMatchScorer(model)

    batch = collate(encoded, tokenizer.pad_token_id, device)
    _, K = scorer.score(
        batch["input_ids"], batch["attention_mask"], batch["labels"], n_candidates=N
    )
    d, s, m = gram_to_similarity(K)

    selected = facility_location_greedy(s, k)
    selected_dup_frac = float(dup_flags[selected].mean())
    gm_avg_sim = avg_pairwise_sim(selected, s)
    print(f"\n[GhostMatch] selected {k} of {N}; duplicate-template fraction in selection: "
          f"{selected_dup_frac:.3f} (pool fraction: {dup_flags.mean():.3f})")
    print(f"[GhostMatch] average pairwise similarity within selected subset: {gm_avg_sim:.4f}")

    # Monte Carlo baseline: many random k-subsets of the same N candidates.
    rand_dup_fracs, rand_avg_sims = [], []
    mc_rng = random.Random(config.seed + 999)
    for _ in range(_N_TRIALS):
        r_idx = mc_rng.sample(range(N), k)
        rand_dup_fracs.append(dup_flags[r_idx].mean())
        rand_avg_sims.append(avg_pairwise_sim(r_idx, s))
    rand_dup_fracs = np.array(rand_dup_fracs)
    rand_avg_sims = np.array(rand_avg_sims)

    print(f"\n[Random baseline over {_N_TRIALS} trials]")
    print(f"  mean duplicate-template fraction in random subset: {rand_dup_fracs.mean():.3f} "
          f"(std {rand_dup_fracs.std():.3f})")
    print(f"  mean average pairwise similarity in random subset: {rand_avg_sims.mean():.4f} "
          f"(std {rand_avg_sims.std():.4f})")

    print("\n[Summary]")
    print(f"  GhostMatch duplicate fraction:  {selected_dup_frac:.3f}")
    print(f"  Random mean duplicate fraction: {rand_dup_fracs.mean():.3f}")
    print(f"  GhostMatch avg pairwise sim:    {gm_avg_sim:.4f}")
    print(f"  Random mean avg pairwise sim:   {rand_avg_sims.mean():.4f}")
    if selected_dup_frac < rand_dup_fracs.mean() and gm_avg_sim < rand_avg_sims.mean():
        print("  => GhostMatch selects a LESS redundant, MORE mutually diverse subset "
              "than random. (expected mechanism)")
    else:
        print("  => No clear diversity advantage observed in this single draw -- consider "
              "re-running with a different --seed or larger N/duplicate_frac before "
              "concluding anything.")


if __name__ == "__main__":
    main()
