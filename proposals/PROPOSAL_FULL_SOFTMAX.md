# Track A experiment proposal — Full-vocabulary softmax throughout training

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does training against all 32,768 vocabulary classes from the first update lower frozen CE at exactly 2,999,910,400 next-token targets?
- **Hypothesis and mechanism** — The full denominator gives each update gradients against every alternative. The `pr360` control uses restricted candidate sets before cooldown and switches to full vocabulary at cooldown. Changing `--sampled-softmax` to `off` tests whether the earlier exact gradients improve final generalization. Both runs use the same MuonAdamW optimizer and ordinary next-token labels.
- **Metric and falsification** — Use frozen CE from `scripts/evaluate_loss.py` under the [common protocol](PROPOSAL.md#team-and-common-protocol). For this retrospective audit, a candidate-minus-control difference ≤ −0.010 nats is practically favorable, ≥ +0.010 is a deterioration, and values between those bounds are inconclusive. The historical target is reported separately.
- **Control and treatment** — The downloaded H100 `baseline` uses PR360 before cooldown. `full_softmax` uses all vocabulary classes for every update. Both log the same H100 class, seed, corpus fingerprint, linear WSD, optimizer peaks, batch geometry, BF16, FlashAttention and Liger with 2,048-token CE chunks. Both have activation checkpointing off.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, with zero auxiliary parameters. Active parameter use follows the same dense decoder and PLE lookup. The training head scores more classes before cooldown. No quantitative VRAM prediction was recorded. The ledger reports logged allocated peaks.
- **Start / data / budget** — Random weights, seed 1337, zero inherited targets. Shared `data/ultrafineweb_3b`, full-budget curriculum, validation grid and frozen hashes are in the [master proposal](PROPOSAL.md#data-provenance). No deliberate re-exposure or resume appears in either run.
- **GPU allocation and cost** — Both runs used **one NVIDIA H100 80GB HBM3 GPU per run via Modal** (`modal_run.py`, persistent volumes `/vol/data/ultrafineweb_3b` and `/vol/runs`), maintaining single-GPU matched-hardware controls (`2.01642` trainer GPU-hours for `baseline`, `2.08300` for `full_softmax`). Per-run USD billing, preprocessing time, and physical GPU UUIDs were not separately logged for this exploratory screen.
- **Pilot, correctness and ablation** — The candidate's logged updates show the full 32,768 classes. The [frozen evaluator tests](../tests/test_evaluate_loss.py) passed. A training-specific fused-Liger shifted-target CE/gradient equivalence check remains open for any claim about that path. The exploratory result uses existing full runs.
- **Stopping and saving** — Stop at update 18,310 and save `final_l3_mix.pt`. Preserve any nonfinite-loss or OOM attempt in the ledger. The two H100 runs completed.
- **Final evaluation and held-out plan** — Both H100 finals have batch-20 frozen CE, position buckets and unlimited zero-shot suites.
- **References and code** — Objective dispatch in [train.py](../miniple/train.py), restricted candidates in [sampled_softmax.py](../miniple/sampled_softmax.py), and the full-softmax switch from Git revision `d7aa0e448eadf75abf858b1a42daffd0983acc52`.
- **Risks and decision** — Full softmax produced a small numerical gain (−0.002472 nats) in the matched H100 pair, which is inconclusive under ±0.010 nats. Preserve the negative screen and use PR360 in the reference recipe. Plot training objectives separately by candidate count.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/metrics.jsonl) · ReLU² / NoPE / PR360 / linear control | [3.007856965](../submission/runs/baseline/validation_check.json) (20) | 20.243970 | 2,999,910,400 | 2.01642 | 19.30 | 422,537 |
| [full_softmax](../submission/runs/full_softmax/metrics.jsonl) · Full softmax throughout | [3.005384572](../submission/runs/full_softmax/validation_check.json) (20) | 20.193981 | 2,999,910,400 | 2.08300 | 19.29 | 429,976 |

The full-vocabulary treatment logs all **32,768** candidates throughout. It was below the PR360 arm at **68 of 74** checks. The large early gap (**3.615719 vs 3.689929** at step 1,500) narrowed around the cooldown transition, and final CE is **−0.002472** nats lower. The measured improvement is below the practical threshold. The benchmark average was **43.949% vs 44.192%**, so retain PR360 as the reference recipe.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 74 | 3.689929 | 3.188957 | 3.156509 | 3.008138 | 3.007857 |
| `full_softmax` | 74 | 3.615719 | 3.163500 | 3.157952 | 3.005535 | 3.005385 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/position_bucket_ce.json) | 3.216363 | 3.017374 | 2.977498 | 2.968530 | 2.978070 |
| [full_softmax](../submission/runs/full_softmax/position_bucket_ce.json) | 3.214317 | 3.012896 | 2.974198 | 2.966867 | 2.975537 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/evaluation.json) | 29.606 / 33.091 | 64.581 / 63.547 | 52.988 / 47.896 | 23.294 / 26.109 | 44.192 |
| [full_softmax](../submission/runs/full_softmax/evaluation.json) | 29.765 / 33.001 | 63.874 / 63.275 | 53.493 / 46.801 | 22.355 / 25.427 | 43.949 |

### Status and scope

This exploratory screen is finalized (PR360 retained). The standalone bounded pilot and transition-point ablation were omitted since the full-budget comparison was inconclusive, and a training-specific fused-Liger gradient check would only be needed if full-softmax training were selected as the main modification.

## Reproduction

The [launcher](../modal_run.py) exposes the objectives used by both H100 runs. These examples use fresh output directories:

```bash
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_pr360 --sampled-softmax pr360 --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_full_softmax --sampled-softmax off --seed 1337
```
