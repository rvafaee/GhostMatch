<div align="center">

# GhostMatch

**Validation-Free Online Batch Selection for LLM Training via Submodular Gradient Matching**

Reza Vafaee and Usman A. Khan  
Department of Computer Science, Boston College

[![arXiv](https://img.shields.io/badge/arXiv-2612.35943-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.35943)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[Reproducibility](docs/REPRODUCIBILITY.md) · [Experiment protocol](docs/EXPERIMENTS.md) · [Paper figures](figures/)

</div>

## Overview

GhostMatch is a validation-free online batch selection method for LLM training. At each training step, it selects a weighted subset of the current candidate batch that represents the gradient geometry of the full batch, without requiring a held-out validation set to guide selection.

The method formulates gradient matching as a facility-location problem using exact pairwise gradient inner products computed without materializing per-example gradients. The resulting objective is monotone submodular, so greedy selection achieves the classical `1 - 1/e` approximation guarantee for the selection objective. The paper also establishes a nonconvex convergence bound that relates the optimization error to the quality of gradient representation.

The repository provides the GhostMatch implementation, baseline training pipelines, experimental measurements, and scripts for reconstructing the reported results.

## Main results

We evaluate GhostMatch on four LLM fine-tuning configurations, spanning models from 1.1B to 8B parameters. The main experiments select four examples from a candidate pool of eight; Regular trains on all eight.

| Method | TinyLlama-1.1B (MMLU PPL) ↓ | Llama-2-7B (MMLU PPL) ↓ | Mistral-7B (TyDiQA F1) ↑ | Llama-3-8B (SamSum R-1) ↑ |
|---|---:|---:|---:|---:|
| Regular | 6.48 ± 0.82 | 9.51 ± 0.59 | 0.507 ± 0.000 | **0.174 ± 0.004** |
| GREATS | **4.98 ± 0.20** | 9.63 ± 0.46 | **0.648 ± 0.005** | 0.132 ± 0.001 |
| **GhostMatch** | 5.99 ± 0.62 | 9.73 ± 0.55 | 0.609 ± 0.026 | 0.090 ± 0.006 |
| OPUS | 5.12 ± 0.15 | **9.38 ± 0.56** | 0.572 ± 0.004 | 0.156 ± 0.008 |
| ZeroOrder | 6.15 ± 0.74 | 9.95 ± 0.46 | 0.585 ± 0.007 | 0.036 ± 0.009 |

*Mean ± sample standard deviation across the reported runs (six for each MMLU configuration and two each for TyDiQA and SamSum). Bold numerical values indicate the best result in each column.*

Without validation-directed selection, GhostMatch outperforms the OPUS adaptation on TyDiQA and the approximate-gradient ZeroOrder ablation across all four main configurations. Results vary by task; in particular, all four selection methods underperform Regular on SamSum at the main 300-step horizon. The [extended-horizon results](figures/) provide additional comparisons.

**Baselines.** Regular uses the full candidate batch; GREATS uses a validation-directed Taylor utility; OPUS is the proxy-directed, redundancy-aware adaptation using an identity preconditioner and greedy top-k selection; ZeroOrder uses the GhostMatch selection objective with approximate gradient geometry. GhostMatch and ZeroOrder do not use validation examples for selection, though evaluation uses held-out task examples.

## Getting started

### Reconstruct reported results (CPU)

The main results and six manuscript figures can be reconstructed from the included experimental artifacts without GPUs, model checkpoints, or training datasets.


```bash
git clone https://github.com/rvafaee/GhostMatch.git
cd GhostMatch

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt

python analysis/summarize_paper.py
python -m unittest discover -s tests -v
python analysis/reproduce_figures.py
```

The regenerated PDFs are saved to `reproduced/figures/`. The original manuscript figures in [`figures/`](figures/) and recorded measurements in [`artifacts/`](artifacts/) remain unchanged.

### Train models (GPU)

The original experiments used Python 3.12, PyTorch 2.11.0, and CUDA 12.8. Use a CUDA-capable Linux system with access to the relevant model checkpoints and data.

From the repository root, configure the training environment:


```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[training,analysis]'
```

Prepare the instruction-tuning data and evaluation datasets according to the [experiment protocol](docs/EXPERIMENTS.md). Set the local data directory and run the desired comparison:


```bash
export DATA_DIR=/absolute/path/to/data
export RUN_ROOT="$PWD/runs"
cd experiments/sft

# TinyLlama-1.1B / MMLU
GHOSTMATCH_RESULTS_DIR="$RUN_ROOT/tinyllama" bash run_tinyllama_mmlu.sh

# Llama-2-7B / MMLU
GHOSTMATCH_RESULTS_DIR="$RUN_ROOT/llama2" bash run_llama2_mmlu.sh

# Mistral-7B / TyDiQA
GHOSTMATCH_RESULTS_DIR="$RUN_ROOT/mistral" bash run_mistral_tydiqa.sh

# Llama-3-8B / SamSum
GHOSTMATCH_RESULTS_DIR="$RUN_ROOT/llama3" bash run_llama3_samsum.sh
```

### Extended-horizon experiments

The recorded 90-run configuration manifest and memory-constrained retry manifests are in [`experiments/configurations/`](experiments/configurations/). To inspect an individual job, run the following from the repository root (with `DATA_DIR` set as above):


```bash
python experiments/run_manifest.py --manifest job_list.json --index 0 \
    --data-dir "$DATA_DIR" --dry-run
```

Remove `--dry-run` to launch the selected experiment. See the [experiment protocol](docs/EXPERIMENTS.md) for seeds, configuration details, and retry settings.

### Efficiency benchmarks

From the repository root, run the Phi-2 scoring benchmarks on a GPU at the candidate sizes reported in the paper:


```bash
mkdir -p runs
python benchmarks/bench_naive.py --candidate_sizes 8,16,24 --out runs/naive_timing.json
python benchmarks/bench_ghost.py --candidate_sizes 8,16,24 --out runs/ghost_timing.json
```

## Repository guide

| Component | Contents |
|---|---|
| [`experiments/sft/facility_location.py`](experiments/sft/facility_location.py) | Facility-location selection and representative weights |
| [`experiments/sft/ghostmatch_scorer.py`](experiments/sft/ghostmatch_scorer.py) | Exact gradient geometry for GhostMatch |
| [`ghostEngines/`](ghostEngines/) | Ghost inner-product engine from GhostSuite |
| [`experiments/`](experiments/) | Training pipelines, baselines, evaluation, and recorded configurations |
| [`benchmarks/`](benchmarks/) | Naive and ghost inner-product scoring benchmarks |
| [`analysis/`](analysis/) | Result aggregation and figure generation |
| [`artifacts/`](artifacts/) | Archived measurements, trajectories, and timing summaries |
| [`figures/`](figures/) | Six figures from the paper |
| [`tests/`](tests/) | CPU-side selection and reproducibility tests |
| [`docs/`](docs/) | Data preparation and reproducibility guides |

## Reproducibility

The included analysis scripts reproduce the main results, exactness comparisons, and six paper figures from the experimental artifacts. The [reproducibility guide](docs/REPRODUCIBILITY.md) describes the underlying measurements, verification checks, and requirements for independent training runs.

## Citation

If you use GhostMatch in your research, please cite the paper:

```bibtex
@misc{vafaee2026ghostmatch,
  title = {{GhostMatch}: Validation-Free Online Batch Selection for {LLM} Training via Submodular Gradient Matching},
  author = {Vafaee, Reza and Khan, Usman A.},
  year = {2026},
  eprint = {2612.35943},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.35943}
}
```

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff).

## License and acknowledgments

GhostMatch software is released under the [MIT License](LICENSE). The gradient engine is based on [GhostSuite](https://github.com/Jiachen-T-Wang/GhostSuite), whose original MIT license and attribution are preserved. See [`NOTICE.md`](NOTICE.md) for third-party attribution and the scope of the software license.
