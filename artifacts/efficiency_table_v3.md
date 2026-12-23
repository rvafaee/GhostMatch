# Efficiency Table (auto-generated from existing logs + benchmarks)

## Part 1: End-to-end training step wall-clock (mean over all logged steps,
all subjects/seeds pooled per method/model)

| Model | Method | Mean step time (s) | # steps observed |
|---|---|---|---|
| LLaMA-2-7B | GREATS | 1.0552 | 60 |
| LLaMA-2-7B | GhostMatch | 0.9950 | 60 |
| LLaMA-2-7B | OPUS | 1.5784 | 60 |
| LLaMA-2-7B | Regular | 0.4276 | 60 |
| LLaMA-2-7B | ZeroOrder | 0.7994 | 60 |
| TinyLlama-1.1B | GREATS | 1.1252 | 90 |
| TinyLlama-1.1B | GhostMatch | 0.9608 | 90 |
| TinyLlama-1.1B | OPUS | 1.3503 | 45 |
| TinyLlama-1.1B | Regular | 0.6323 | 90 |
| TinyLlama-1.1B | ZeroOrder | 0.8969 | 90 |

## Part 2: Scoring-step-only microbenchmark (Phi-2, from bench_*.py)

### Naive (full gradient)
| N | k | scoring time (ms) | selection time (ms) |
|---|---|---|---|
| 8 | - | 783.30 | 0.00 |
| 16 | - | 950.49 | 0.00 |
| 24 | - | 1452.05 | 0.00 |
| 32 | - | 2407.89 | 0.00 |
| 48 | - | 2895.09 | 0.00 |
| 64 | - | OOM | OOM |

### GhostMatch (ghost inner product)
| N | k | scoring time (ms) | selection time (ms) |
|---|---|---|---|
| 8 | 4 | 523.25 | 2.22 |
| 16 | 8 | 584.37 | 0.59 |
| 24 | 12 | 894.59 | 0.65 |
| 32 | 16 | OOM | OOM |
| 48 | 24 | OOM | OOM |
| 64 | 32 | OOM | OOM |

### CoLM (zeroth-order)
| N | k | scoring time (ms) | selection time (ms) |
|---|---|---|---|
| 8 | 4 | 113.14 | 0.41 |
| 16 | 8 | 221.10 | 0.44 |
| 32 | 16 | 435.32 | 0.76 |
| 64 | 32 | 938.36 | 1.60 |
