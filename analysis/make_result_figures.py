#!/usr/bin/env python3
"""Generate extended-horizon comparisons for MMLU, TyDiQA, and SamSum
(Figures 3–6). Curves show the mean and variation across matched seeds.
"""
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "Regular": "#7A7A7A", "GREATS": "#D95F4A", "GhostMatch": "#168C83",
    "OPUS": "#3D6FA8", "ZeroOrder": "#D9A62E",
}
METHOD_ORDER = ["Regular", "GREATS", "GhostMatch", "OPUS", "ZeroOrder"]
METHOD_TAG = {"GREATS": "GREATS-second_order"}
SEEDS = [42, 123, 7]

RESULTS_DIR = "results"


def load_metric(method, subject, lr, seed, json_suffix):
    tag = METHOD_TAG.get(method, method)
    d = f"{RESULTS_DIR}/{tag}_{subject}_bs4_frac2.0_lr{lr}_seed{seed}"
    files = glob.glob(f"{d}/*{json_suffix}.json")
    if not files:
        raise FileNotFoundError(f"no {json_suffix} json in {d}")
    with open(files[0]) as f:
        return json.load(f)


def stack_seeds(method, subject, lr, key, json_suffix):
    """Return (steps, mean, std) across SEEDS, aligned by step index."""
    all_steps, all_vals = None, []
    for seed in SEEDS:
        data = load_metric(method, subject, lr, seed, json_suffix)
        steps = [e["step"] for e in data]
        vals = [e[key] for e in data]
        if all_steps is None:
            all_steps = steps
        elif all_steps != steps:
            raise ValueError(f"Checkpoint mismatch for {method}, {subject}, {lr}, seed {seed}")
        all_vals.append(vals)
    arr = np.array(all_vals)  # [n_seeds, n_steps]
    return np.array(all_steps), arr.mean(axis=0), arr.std(axis=0)


def plot_panel(ax, subject, lr, key, json_suffix, title):
    for method in METHOD_ORDER:
        steps, mean, std = stack_seeds(method, subject, lr, key, json_suffix)
        ax.plot(steps, mean, label=method, color=COLORS[method], linewidth=1.6)
        ax.fill_between(steps, mean - std, mean + std, color=COLORS[method], alpha=0.15)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Steps")


def make_figure2():
    """4-panel MMLU: Eval/Test perplexity x sociology/us_foreign_policy, lr=2e-5."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
    plot_panel(axes[0], "sociology", "2e-05", "eval_ppl", "test_acc", "Eval Perplexity, LESS-MMLU (sociology)")
    plot_panel(axes[1], "sociology", "2e-05", "test_ppl", "test_acc", "Test Perplexity, LESS-MMLU (sociology)")
    plot_panel(axes[2], "us_foreign_policy", "2e-05", "eval_ppl", "test_acc", "Eval Perplexity, LESS-MMLU (us_foreign_policy)")
    plot_panel(axes[3], "us_foreign_policy", "2e-05", "test_ppl", "test_acc", "Test Perplexity, LESS-MMLU (us_foreign_policy)")
    for ax in axes:
        ax.set_ylabel("Perplexity")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig("figure2_mmlu.pdf", bbox_inches="tight")
    fig.savefig("figure2_mmlu.png", bbox_inches="tight", dpi=200)
    print("[done] figure2_mmlu.pdf/.png")


def make_figure10():
    """Same as Figure 2, lr=4e-5."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.2))
    plot_panel(axes[0], "sociology", "4e-05", "eval_ppl", "test_acc", "Eval Perplexity, LESS-MMLU (sociology), LR=4e-05")
    plot_panel(axes[1], "sociology", "4e-05", "test_ppl", "test_acc", "Test Perplexity, LESS-MMLU (sociology), LR=4e-05")
    plot_panel(axes[2], "us_foreign_policy", "4e-05", "eval_ppl", "test_acc", "Eval Perplexity, LESS-MMLU (us_foreign_policy), LR=4e-05")
    plot_panel(axes[3], "us_foreign_policy", "4e-05", "test_ppl", "test_acc", "Test Perplexity, LESS-MMLU (us_foreign_policy), LR=4e-05")
    for ax in axes:
        ax.set_ylabel("Perplexity")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig("figure10_mmlu_lr4e5.pdf", bbox_inches="tight")
    fig.savefig("figure10_mmlu_lr4e5.png", bbox_inches="tight", dpi=200)
    print("[done] figure10_mmlu_lr4e5.pdf/.png")


def make_figure4():
    """2-panel TyDiQA F1 (only one metric available: f1)."""
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    for method in METHOD_ORDER:
        steps, mean, std = stack_seeds(method, "sociology", "2e-05", "f1", "tydiqa_f1")
        ax.plot(steps, mean, label=method, color=COLORS[method], linewidth=1.6)
        ax.fill_between(steps, mean - std, mean + std, color=COLORS[method], alpha=0.15)
    ax.set_title("TyDiQA F1, Mistral-7B", fontsize=10)
    ax.set_xlabel("Steps")
    ax.set_ylabel("F1")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig("figure4_tydiqa.pdf", bbox_inches="tight")
    fig.savefig("figure4_tydiqa.png", bbox_inches="tight", dpi=200)
    print("[done] figure4_tydiqa.pdf/.png")


def make_figure9():
    """SamSum ROUGE-1, Llama-3-8B."""
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    for method in METHOD_ORDER:
        steps, mean, std = stack_seeds(method, "sociology", "2e-05", "rouge1", "samsum_rouge")
        ax.plot(steps, mean, label=method, color=COLORS[method], linewidth=1.6)
        ax.fill_between(steps, mean - std, mean + std, color=COLORS[method], alpha=0.15)
    ax.set_title("SamSum ROUGE-1, Llama-3-8B", fontsize=10)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("ROUGE-1")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig("figure9_samsum.pdf", bbox_inches="tight")
    fig.savefig("figure9_samsum.png", bbox_inches="tight", dpi=200)
    print("[done] figure9_samsum.pdf/.png")


if __name__ == "__main__":
    make_figure2()
    make_figure10()
    make_figure4()
    make_figure9()
