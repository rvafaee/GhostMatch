# Reproducibility

The repository contains the implementation, experimental measurements, and analysis scripts accompanying the [GhostMatch paper (arXiv:2612.35943)](https://arxiv.org/abs/2612.35943).

## Reproduce the reported results

Follow the CPU setup in the [README](../README.md) and run these commands from the repository root:

```bash
python analysis/summarize_paper.py
python -m unittest discover -s tests -v
python analysis/reproduce_figures.py
```

These commands require neither model checkpoints nor training datasets. The first command reports the mean and sample standard deviation for each method and configuration. The tests verify selection and weighting invariants and the numerical results. The figure-generation command saves the six reconstructed figures in `reproduced/figures/`.

## Experimental artifacts

| Result | Data source |
|---|---|
| Main fine-tuning comparisons | Run-level `artifacts/sweep_results*.csv` files, selected by `analysis/summarize_paper.py` |
| TinyLlama exactness comparison | `artifacts/tinyllama_trajectories_dump.txt` |
| Mistral exactness comparison | `artifacts/results/*_tydiqa_english_*/*_tydiqa_f1.json` |
| Extended-horizon comparisons | `artifacts/results/` and the configuration manifests in `experiments/configurations/` |
| Phi-2 scoring benchmarks | `artifacts/naive_timing.json`, `artifacts/ghost_timing.json`, and `artifacts/zeroorder_phi2.csv` |
| End-to-end training-step duration | `artifacts/end_to_end_step_times.csv` |

For the main comparisons, the run-level CSVs are the reference for the reported short-horizon results. Their `result_json` fields identify experiment outputs and may not resolve to the corresponding short-horizon files in the archive. The trajectory data distinguish short-horizon and extended-horizon experiments.

The exactness comparisons pair GhostMatch and ZeroOrder at matching seeds, tasks, and non-initialization checkpoints. The paired comparisons favor GhostMatch at 29 of 30 checkpoints for TinyLlama and 10 of 10 for Mistral.

The additional timing files with the `_v2` and `_r512` suffixes contain separate benchmark configurations. Use the data sources listed above to reproduce the paper's efficiency comparison.

## Independent experiments

The [experiment protocol](EXPERIMENTS.md) specifies the data sources, model checkpoints, training configurations, and extended-horizon runs. Use separate output directories for new experiments to preserve the distributed reference measurements.

The analysis scripts and CPU tests have been verified against the included artifacts. The scope of end-to-end reproducibility is as follows:

- The exact processed LESS/GREATS data revision and checksum are not recorded. Independent training requires the corresponding instruction-tuning data mixture.
- The CoLM-style benchmark is represented by measured timing summaries; its benchmark implementation and raw timing JSON are not distributed.
- Independent installation and end-to-end GPU training runs have not been verified from this repository.

For third-party software attribution and licensing, see [NOTICE.md](../NOTICE.md).
