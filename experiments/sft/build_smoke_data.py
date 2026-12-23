#!/usr/bin/env python3
"""Generate a tiny synthetic dataset matching the schema expected by
examples/greats/sft/data_utils.py, for fast plumbing smoke tests with NO
downloads and NO internet access required.

v2 adds --duplicate_frac: a fraction of each source file's rows are made into
EXACT duplicates of a small fixed set of "template" examples, interspersed
among otherwise-diverse rows. This lets you test the actual mechanism GhostMatch
is supposed to exploit -- avoiding redundant near-duplicate examples via
facility-location diversity -- rather than relying on noisy downstream loss
numbers on data that has no redundancy to avoid in the first place.

Creates, under --out_dir:
  train/processed/{flan_v2,cot,dolly,oasst1}/{name}_data.jsonl
  eval/mmlu/dev/{subject}_dev.csv
  eval/mmlu/test/{subject}_test.csv

Usage:
    python build_smoke_data.py --out_dir ./smoke_data --subject sociology \\
        --n_per_source 40 --n_dev 8 --n_test 30 --duplicate_frac 0.4
"""

import argparse
import json
import os
import random


TOPICS = [
    "photosynthesis", "the French Revolution", "supply and demand",
    "the water cycle", "Newton's laws of motion", "the Cold War",
    "cellular respiration", "the stock market", "plate tectonics",
    "the Renaissance", "DNA replication", "inflation", "the solar system",
    "the Industrial Revolution", "natural selection", "the Great Depression",
    "chemical bonding", "the Roman Empire", "climate change", "voting systems",
]

# A small fixed pool of "template" topics used to manufacture exact duplicates.
DUPLICATE_TEMPLATE_TOPICS = ["photosynthesis", "inflation", "the water cycle"]


def make_messages(topic, with_system):
    question = f"Can you briefly explain {topic}?"
    answer = (
        f"{topic.capitalize()} is a well-studied topic. In short, it involves a "
        f"sequence of cause-and-effect relationships that researchers have "
        f"documented extensively, with several well-known models describing it."
    )
    msgs = []
    if with_system:
        msgs.append({"role": "system", "content": "You are a helpful, concise assistant."})
    msgs.append({"role": "user", "content": question})
    msgs.append({"role": "assistant", "content": answer})
    return msgs


def write_jsonl(path, n, seed, duplicate_frac):
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Fixed templates (same messages every time they're used -> exact duplicates
    # once tokenized) are built once, with with_system=False for determinism.
    templates = [make_messages(t, with_system=False) for t in DUPLICATE_TEMPLATE_TOPICS]

    n_dup = int(round(n * duplicate_frac))
    n_unique = n - n_dup
    is_dup_row = [True] * n_dup + [False] * n_unique
    rng.shuffle(is_dup_row)

    n_true_dups = 0
    with open(path, "w") as f:
        for i, dup in enumerate(is_dup_row):
            if dup:
                msgs = rng.choice(templates)  # EXACT duplicate of one of the fixed templates
                n_true_dups += 1
            else:
                topic = rng.choice(TOPICS)
                with_system = (i % 3 == 0)
                msgs = make_messages(topic, with_system)
            example = {"messages": msgs, "id": f"smoke-{i}", "is_duplicate_template": dup}
            f.write(json.dumps(example) + "\n")
    print(f"[wrote] {path} ({n} lines, {n_true_dups} exact-duplicate rows "
          f"from {len(templates)} templates, duplicate_frac={duplicate_frac})")


def make_mmlu_row(rng):
    topic = rng.choice(TOPICS)
    correct_idx = rng.randrange(4)
    choices = [f"A plausible-sounding but incorrect statement about {topic} (#{j})"
               for j in range(4)]
    choices[correct_idx] = f"The correct, accurate statement about {topic}"
    question = f"Which of the following best describes {topic}?"
    answer_letter = "ABCD"[correct_idx]
    return [question] + choices + [answer_letter]


def write_mmlu_csv(path, n, seed):
    import csv
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        for _ in range(n):
            writer.writerow(make_mmlu_row(rng))
    print(f"[wrote] {path} ({n} rows)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--subject", type=str, default="sociology")
    p.add_argument("--n_per_source", type=int, default=40,
                   help="rows per instruction source file (flan_v2/cot/dolly/oasst1)")
    p.add_argument("--n_dev", type=int, default=8, help="MMLU dev rows (>= --n_val you'll pass)")
    p.add_argument("--n_test", type=int, default=30, help="MMLU test rows (>= --n_test you'll pass)")
    p.add_argument("--duplicate_frac", type=float, default=0.0,
                   help="fraction of rows per source file that are EXACT duplicates of a "
                        "small fixed template pool (0.0 = no duplicates)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    sources = ["flan_v2", "cot", "dolly", "oasst1"]
    for i, name in enumerate(sources):
        path = os.path.join(args.out_dir, "train", "processed", name, f"{name}_data.jsonl")
        write_jsonl(path, args.n_per_source, seed=args.seed + i, duplicate_frac=args.duplicate_frac)

    dev_path = os.path.join(args.out_dir, "eval", "mmlu", "dev", f"{args.subject}_dev.csv")
    test_path = os.path.join(args.out_dir, "eval", "mmlu", "test", f"{args.subject}_test.csv")
    write_mmlu_csv(dev_path, args.n_dev, seed=args.seed + 100)
    write_mmlu_csv(test_path, args.n_test, seed=args.seed + 200)

    print(f"\n[done] Synthetic smoke-test data ready under: {args.out_dir}")
    print(f"       Point --data_dir at this path and --subject {args.subject}")


if __name__ == "__main__":
    main()
