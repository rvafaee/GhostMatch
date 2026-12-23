#!/usr/bin/env python3
"""Aggregate optimizer-step wall-clock times from training logs and
combine them with standalone scoring benchmark measurements.

Usage:
    python parse_efficiency.py \
        --tinyllama_logs sweep_logs --llama7b_logs sweep_logs_7b \
        --naive_json naive_timing.json --ghost_json ghost_timing.json \
        --colm_json colm_timing.json --out efficiency_table.md
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

STEP_LINE_RE = re.compile(r"step \d+/\d+ \| loss [\d.\-]+ \| lr [\deE.\-+]+ \| ([\d.]+)s")


def parse_log_file(path):
    """Return list of per-step wall-clock times (seconds) from one log file."""
    times = []
    with open(path, errors="ignore") as f:
        for line in f:
            m = STEP_LINE_RE.search(line)
            if m:
                times.append(float(m.group(1)))
    return times


def aggregate_logs(log_dir, model_label):
    """Group per-step times by method (parsed from filename: <Method>_<subject>_seed<seed>.log)."""
    per_method_times = defaultdict(list)
    for path in glob.glob(os.path.join(log_dir, "*.log")):
        fname = os.path.basename(path)
        # filenames are "<Method>_<subject>_seed<seed>.log" -- method is the first
        # underscore-delimited token that doesn't start with a digit-bearing subject;
        # since subjects themselves may contain underscores (e.g. us_foreign_policy),
        # we instead match against the KNOWN method names directly.
        method = None
        for candidate in ("GhostMatch", "GREATS", "ZeroOrder", "OPUS", "Regular"):
            if fname.startswith(candidate + "_"):
                method = candidate
                break
        if method is None:
            continue
        times = parse_log_file(path)
        per_method_times[method].extend(times)

    rows = []
    for method, times in per_method_times.items():
        if not times:
            continue
        mean_s = sum(times) / len(times)
        rows.append({
            "model": model_label, "method": method, "n_steps_observed": len(times),
            "mean_step_time_s": mean_s,
        })
    return rows


def load_scoring_bench(path, label):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return {"label": label, "data": data}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tinyllama_logs", default="sweep_logs")
    ap.add_argument("--llama7b_logs", default="sweep_logs_7b")
    ap.add_argument("--naive_json", default="naive_timing.json")
    ap.add_argument("--ghost_json", default="ghost_timing.json")
    ap.add_argument("--colm_json", default="colm_timing.json")
    ap.add_argument("--out", default="efficiency_table.md")
    args = ap.parse_args()

    rows = []
    if os.path.isdir(args.tinyllama_logs):
        rows.extend(aggregate_logs(args.tinyllama_logs, "TinyLlama-1.1B"))
    if os.path.isdir(args.llama7b_logs):
        rows.extend(aggregate_logs(args.llama7b_logs, "LLaMA-2-7B"))

    lines = []
    lines.append("# Efficiency Table (auto-generated from existing logs + benchmarks)\n")
    lines.append("## Part 1: End-to-end training step wall-clock (mean over all logged steps,\n"
                  "all subjects/seeds pooled per method/model)\n")
    lines.append("| Model | Method | Mean step time (s) | # steps observed |")
    lines.append("|---|---|---|---|")
    for r in sorted(rows, key=lambda x: (x["model"], x["method"])):
        lines.append(f"| {r['model']} | {r['method']} | {r['mean_step_time_s']:.4f} | {r['n_steps_observed']} |")

    lines.append("\n## Part 2: Scoring-step-only microbenchmark (Phi-2, from bench_*.py)\n")
    for path, label in [(args.naive_json, "Naive (full gradient)"),
                         (args.ghost_json, "GhostMatch (ghost inner product)"),
                         (args.colm_json, "CoLM (zeroth-order)")]:
        bench = load_scoring_bench(path, label)
        if bench is None:
            lines.append(f"*({label}: {path} not found -- skipped)*\n")
            continue
        lines.append(f"### {label}")
        lines.append("| N | k | scoring time (ms) | selection time (ms) |")
        lines.append("|---|---|---|---|")
        for r in bench["data"]["results"]:
            k = r.get("k", "-")
            if r.get("oom") or r.get("scoring_time_mean") is None:
                lines.append(f"| {r['N']} | {k} | OOM | OOM |")
                continue
            lines.append(f"| {r['N']} | {k} | {r['scoring_time_mean']*1000:.2f} | "
                         f"{r.get('selection_time_mean', 0)*1000:.2f} |")
        lines.append("")

    output = "\n".join(lines)
    with open(args.out, "w") as f:
        f.write(output)
    print(output)
    print(f"\n[done] Wrote {args.out}")


if __name__ == "__main__":
    main()
