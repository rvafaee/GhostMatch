# Experiment protocol

## Data

The code expects the processed instruction-tuning mixture used by LESS/GREATS. See the original [LESS](https://github.com/princeton-nlp/LESS) and [GREATS](https://github.com/Jiachen-T-Wang/GREATS) projects for their data preparation and licensing instructions. Use the same processed data revision/mix as the original experiments; no dataset archive is distributed here. The original processed data bundle's checksum and preparation revision are not recorded in the available experiment artifacts, so exact end-to-end replication requires identifying the matching data bundle.

Expected directory structure as read by the implementation:

```text
DATA_DIR/
  train/processed/flan_v2/flan_v2_data.jsonl
  train/processed/cot/cot_data.jsonl
  train/processed/dolly/dolly_data.jsonl
  train/processed/oasst1/oasst1_data.jsonl
  eval/mmlu/dev/<subject>_dev.csv
  eval/mmlu/test/<subject>_test.csv
  eval/tydiqa/test/tydiqa-goldp-v1.1-dev.json
```

The MMLU subjects are sociology and us_foreign_policy. For TyDiQA the original code reads the GoldP dev JSON through the specified `test` directory; validation and test examples are separated by offsets in `tydiqa_accuracy.py`. Alpaca and SamSum are loaded by the Hugging Face `datasets` API using `tatsu-lab/alpaca` and `knkarthick/samsum`. See the corresponding loader code for seeds and sampling. The model checkpoints are `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, `meta-llama/Llama-2-7b-hf`, `mistralai/Mistral-7B-v0.1`, and `meta-llama/Meta-Llama-3-8B`; gated models require the applicable license/access.

## Main paper configurations

| Model | Training / evaluation | Optimizer steps | Checkpoint interval | Seeds |
|---|---|---:|---:|---|
| TinyLlama-1.1B | LESS / MMLU | 1000 | 200 | 42, 123, 7 |
| Llama-2-7B | LESS / MMLU | 500 | 100 | 42, 123, 7 |
| Mistral-7B | LESS / TyDiQA | 300 | 60 | 42, 123 |
| Llama-3-8B | Alpaca / SamSum | 300 | 60 | 42, 123 |

The four main launch scripts in [the README](../README.md#train-models-gpu) implement the five-method comparisons reported in the paper. Experiment parameters are specified in the launch scripts and `experiments/sft/config_file.py`. For main experiments `n_val=5`, `n_test=50`, subset size 4, candidate pool multiplier 2.0, learning rate 2e-5. All main-result summaries use sample standard deviations.

## Extended horizons

`experiments/configurations/job_list.json` records the full 90-run array; use the portable launcher with the manifest index. The manifest tags correspond to the figures in the paper as follows.

| Manifest tag | Paper figure | Model/task | Learning rate | Steps |
|---|---|---|---|---:|
| fig2 | 3 | TinyLlama / MMLU | 2e-5 | 3000 |
| fig10 | 4 | TinyLlama / MMLU | 4e-5 | 3000 |
| fig4 | 5 | Mistral / TyDiQA | 2e-5 | 3000 |
| fig9 | 6 | Llama-3 / SamSum | 2e-5 | 1000 |

All full extended configurations use three seeds and checkpoint interval 25. The configuration manifests specify validation-pool sizes 5 for MMLU, 10 for TyDiQA, and 16 for SamSum. These are evaluation/proxy-pool settings, not a validation dependence for GhostMatch/ZeroOrder selection. Memory-constrained configurations use shorter sequence lengths and, in some cases, smaller proxy pools: TyDiQA GREATS uses 10 and OPUS 5 with length 256; for SamSum, Regular/GREATS/GhostMatch uses 16 with length 256, and OPUS uses 8 with length 128. These configuration differences should be accounted for when interpreting the extended-horizon comparisons.

To reproduce the extended-horizon experiments, run the base manifest followed by the applicable memory-constrained configurations. Use the short-horizon trajectory dump and run-level CSVs for the main TinyLlama comparisons and keep new runs separate from the reference artifacts.
