"""Recompute the manuscript's four main results from frozen, run-level CSVs."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
METHODS = ("Regular", "GREATS", "GhostMatch", "OPUS", "ZeroOrder")
SUBJECTS = {"sociology", "us_foreign_policy"}
SPECS = [
    ("TinyLlama-1.1B / MMLU", ["sweep_results.csv","sweep_results_opus_extended_gapfill.csv"],"final_test_ppl",6,SUBJECTS),
    ("Llama-2-7B / MMLU", ["sweep_results_7b.csv","sweep_results_7b_opus_gapfill.csv"],"final_test_ppl",6,SUBJECTS),
    ("Mistral-7B / TyDiQA", ["sweep_results_mistral_tydiqa.csv"],"final_f1",2,None),
    ("Llama-3-8B / SamSum", ["sweep_results_llama3_samsum.csv"],"final_rouge1",2,None),
]

def summarize():
    summary = []
    for label, files, key, expected, subjects in SPECS:
        rows = {}
        for file in files:
            with (ART / file).open(newline="") as f:
                for r in csv.DictReader(f):
                    if subjects and r["subject"] not in subjects:
                        continue
                    try:
                        val = float(r[key])
                    except ValueError:
                        continue  # failed jobs are not included
                    rows[r["method"],r["subject"],r["seed"]] = val
        for method in METHODS:
            vals = [v for k,v in rows.items() if k[0] == method]
            if len(vals) != expected:
                raise ValueError(f"{label} {method}: expected {expected} runs, found {len(vals)}")
            summary.append((label, method, len(vals), mean(vals), stdev(vals)))
    return summary

if __name__ == "__main__":
    writer = csv.writer(__import__("sys").stdout)
    writer.writerow(["configuration","method","n","mean","sample_std"])
    for label,method,n,m,s in summarize():
        writer.writerow([label,method,n,f"{m:.6f}",f"{s:.6f}"])
