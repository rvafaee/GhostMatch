#!/usr/bin/env python3
"""Generate the paired exactness comparison (Figure 2).

TinyLlama trajectories are read from tinyllama_trajectories_dump.txt.
Mistral trajectories are read from results/*_tydiqa_english_*/*_tydiqa_f1.json.
The panels compare matched GhostMatch and ZeroOrder evaluation checkpoints.
"""
import glob
import json
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR_GHOSTMATCH = "#168C83"  # matches COLORS["GhostMatch"] in make_result_figures.py
GRAY = "#B7B7B7"


def parse_dump(path):
    with open(path) as f:
        content = f.read()
    blocks = re.split(r"=== (.+?) ===\n", content)[1:]
    parsed = {}
    decoder = json.JSONDecoder()
    for i in range(0, len(blocks), 2):
        dirname = blocks[i]
        body = blocks[i + 1]
        files = re.split(r"--- (.+?) ---\n", body)[1:]
        parsed[dirname] = {}
        for j in range(0, len(files), 2):
            fname = files[j]
            raw = files[j + 1].strip()
            data, _ = decoder.raw_decode(raw)
            parsed[dirname][fname] = data
    return parsed


def make_tinyllama_panel(ax, dump):
    """5 checkpoints (200,400,600,800,1000) x 2 subjects x 3 seeds = 30
    matched (config, checkpoint) pairs, gap = ZeroOrder PPL - GhostMatch PPL
    (positive favors GhostMatch)."""
    subjects = ["sociology", "us_foreign_policy"]
    seeds = [42, 123, 7]
    checkpoints = [200, 400, 600, 800, 1000]

    thin_curves = []  # one per (subject, seed)
    for subject in subjects:
        for seed in seeds:
            gm_key = f"GhostMatch_{subject}_bs4_frac2.0_lr2e-05_seed{seed}"
            zo_key = f"ZeroOrder_{subject}_bs4_frac2.0_lr2e-05_seed{seed}"
            gm_data = {e["step"]: e["test_ppl"] for e in dump[gm_key]["GhostMatch_test_acc.json"]}
            zo_data = {e["step"]: e["test_ppl"] for e in dump[zo_key]["ZeroOrder_test_acc.json"]}
            gaps = [zo_data[s] - gm_data[s] for s in checkpoints]
            thin_curves.append(gaps)

    thin_curves = np.array(thin_curves)  # [6, 5]
    mean_curve = thin_curves.mean(axis=0)
    n_favorable = int((thin_curves > 0).sum())
    n_total = thin_curves.size

    for row in thin_curves:
        ax.plot(checkpoints, row, color=GRAY, linewidth=1.0, marker="o", markersize=4, alpha=0.85, zorder=2)
    ax.plot(checkpoints, mean_curve, color=COLOR_GHOSTMATCH, linewidth=1.6, marker="o", markersize=6,
             label="Mean paired gap", zorder=3)
    ax.axhline(0, color="#333333", linewidth=1.0, linestyle="--", zorder=1)
    ymin, ymax = ax.get_ylim()
    ax.text(checkpoints[-1], 0 + 0.035 * (ymax - ymin), "positive favors GhostMatch",
            ha="right", va="bottom", fontsize=7, color="#666666")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("ZeroOrder PPL $-$ GhostMatch PPL")
    ax.set_title(f"TinyLlama-1.1B / MMLU ({n_favorable}/{n_total} favorable)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")


def make_mistral_panel(ax):
    """5 checkpoints x 2 seeds = 10 matched pairs, gap = GhostMatch F1 -
    ZeroOrder F1 (positive favors GhostMatch), from the
    tydiqa_english (300-step) result JSONs."""
    seeds = [42, 123]
    checkpoints = [60, 120, 180, 240, 300]

    thin_curves = []
    for seed in seeds:
        gm_files = glob.glob(f"results/GhostMatch_tydiqa_english_bs4_frac2.0_lr2e-05_seed{seed}/*tydiqa_f1.json")
        zo_files = glob.glob(f"results/ZeroOrder_tydiqa_english_bs4_frac2.0_lr2e-05_seed{seed}/*tydiqa_f1.json")
        gm_data = {e["step"]: e["f1"] for e in json.load(open(gm_files[0]))}
        zo_data = {e["step"]: e["f1"] for e in json.load(open(zo_files[0]))}
        gaps = [gm_data[s] - zo_data[s] for s in checkpoints]
        thin_curves.append(gaps)

    thin_curves = np.array(thin_curves)  # [2, 5]
    mean_curve = thin_curves.mean(axis=0)
    n_favorable = int((thin_curves > 0).sum())
    n_total = thin_curves.size

    for row in thin_curves:
        ax.plot(checkpoints, row, color=GRAY, linewidth=1.0, marker="o", markersize=4, alpha=0.85, zorder=2)
    ax.plot(checkpoints, mean_curve, color=COLOR_GHOSTMATCH, linewidth=1.6, marker="o", markersize=6,
             label="Mean paired gap", zorder=3)
    ax.axhline(0, color="#333333", linewidth=1.0, linestyle="--", zorder=1)
    ymin, ymax = ax.get_ylim()
    ax.text(checkpoints[-1], 0 + 0.035 * (ymax - ymin), "positive favors GhostMatch",
            ha="right", va="bottom", fontsize=7, color="#666666")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("GhostMatch F1 $-$ ZeroOrder F1")
    ax.set_title(f"Mistral-7B / TyDiQA ({n_favorable}/{n_total} favorable)", fontsize=10)
    ax.legend(fontsize=7, loc="upper right")


def make_combined_figure(dump):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    make_tinyllama_panel(axes[0], dump)
    make_mistral_panel(axes[1])
    fig.tight_layout()
    fig.savefig("figureA2_exactness_combined.pdf", bbox_inches="tight")
    fig.savefig("figureA2_exactness_combined.png", bbox_inches="tight", dpi=200)
    print("[done] figureA2_exactness_combined.pdf/.png")


if __name__ == "__main__":
    dump = parse_dump("tinyllama_trajectories_dump.txt")
    make_combined_figure(dump)
