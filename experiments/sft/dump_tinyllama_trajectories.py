#!/usr/bin/env python3
"""Export TinyLlama result JSON files for sociology and us_foreign_policy
in a structured text format. The output preserves the recorded values.

Run from experiments/sft:

    python dump_tinyllama_trajectories.py > tinyllama_trajectories_dump.txt
"""
import glob
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.abspath(os.environ.get("GHOSTMATCH_RESULTS_DIR", os.path.join(BASE_DIR, "results")))


def main():
    if not os.path.isdir(RESULTS_DIR):
        print(f"ERROR: {RESULTS_DIR} does not exist. Run this script from "
              f"the experiments/sft directory")
        return

    all_dirs = sorted(os.listdir(RESULTS_DIR))
    target_dirs = [
        d for d in all_dirs
        if ("sociology" in d or "us_foreign_policy" in d)
        and "bs8" not in d
        and os.path.isdir(os.path.join(RESULTS_DIR, d))
    ]

    print(f"# Found {len(target_dirs)} matching directories "
          f"(excluding any bs8 variants)\n")

    for d in target_dirs:
        full_dir = os.path.join(RESULTS_DIR, d)
        print(f"=== {d} ===")
        json_files = sorted(glob.glob(os.path.join(full_dir, "*.json")))
        if not json_files:
            print("  (no .json files found in this directory)")
            continue
        for jf in json_files:
            print(f"--- {os.path.basename(jf)} ---")
            try:
                with open(jf) as f:
                    content = f.read()
                print(content)
            except Exception as e:
                print(f"  [ERROR reading file: {e}]")
            print()

    print(f"\n# END OF DUMP -- {len(target_dirs)} directories processed")


if __name__ == "__main__":
    main()
