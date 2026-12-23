# Efficiency Table (auto-generated from existing logs + benchmarks)

## Part 1: End-to-end training step wall-clock (mean over all logged steps,
all subjects/seeds pooled per method/model)

| Model | Method | Mean step time (s) | # steps observed |
|---|---|---|---|
| LLaMA-2-7B | GREATS | 1.4948 | 30 |
| LLaMA-2-7B | GhostMatch | 1.3692 | 40 |
| LLaMA-2-7B | Regular | 0.4569 | 40 |
| TinyLlama-1.1B | GREATS | 1.1143 | 60 |
| TinyLlama-1.1B | GhostMatch | 0.9750 | 60 |
| TinyLlama-1.1B | Regular | 0.6412 | 60 |

## Part 2: Scoring-step-only microbenchmark (Phi-2, from bench_*.py)

### Naive (full gradient)
| N | k | scoring time (ms) | selection time (ms) |
|---|---|---|---|
| 8 | - | 512.58 | 0.00 |
| 16 | - | 944.90 | 0.00 |
| 24 | - | 1413.52 | 0.00 |

### GhostMatch (ghost inner product)
| N | k | scoring time (ms) | selection time (ms) |
|---|---|---|---|
| 8 | 4 | 293.24 | 0.50 |
| 16 | 8 | 583.95 | 0.41 |
| 24 | 12 | 897.97 | 0.54 |

### CoLM (zeroth-order)
| N | k | scoring time (ms) | selection time (ms) |
|---|---|---|---|
| 8 | 4 | 113.14 | 0.41 |
| 16 | 8 | 221.10 | 0.44 |
| 32 | 16 | 435.32 | 0.76 |
| 64 | 32 | 938.36 | 1.60 |
