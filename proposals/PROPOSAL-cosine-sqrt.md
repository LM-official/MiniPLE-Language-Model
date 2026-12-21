# Track A experiment proposal — Cosine and square-root cooldown

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A. Both branches inherit a scratch-trained common stem.
- **Research question** — Does changing only the learning-rate decay shape during the last 5,493 updates lower frozen full-vocabulary CE?
- **Hypothesis and mechanism** — Cosine holds the peak longer early in cooldown and approaches zero smoothly late. Square-root lowers the learning rate sooner. With zero-based update `i` and `f=(i−12817)/(5493−1)`, the multipliers are `1−f`, `0.5*(1+cos(pi*f))`, and `1−sqrt(f)` for linear, cosine and square-root respectively.
- **Metric and falsification** — Compare final frozen CE at update 18,310 to the linear parent trajectory. A Δ ≤ −0.010 supports a treatment and Δ ≥ +0.010 is a practical deterioration. Both H100 deltas fall between those values.
- **Control and treatment** — The downloaded H100 `baseline` is the linear parent. Both branches start from its `stage1_end.pt` checkpoint and use the same logged configuration apart from the decay shape.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, with zero auxiliary parameters. Active computation is unchanged for a given objective phase. Expected memory is comparable by design. Actual allocated peaks are in the ledger.
- **Starting lineage / data** — The H100 branches inherit 2,099,937,280 targets from a seed-1337 scratch stem at update 12,817 and each adds 899,973,120. Their shared starting checkpoint belongs to `track_a_control_h100`.
- **Budget and evaluation grid** — 2,999,910,400 targets at final including the stem. Validate every 250 updates and at final. Both optimizer groups keep baseline peaks and decay shape is the only proposed difference. PR360 switches to full CE at cooldown.
- **GPU allocation and cost** — Each run used **one NVIDIA H100 80GB HBM3 GPU via Modal** (`modal_run.py`, persistent volumes `/vol/data/ultrafineweb_3b` and `/vol/runs`), maintaining single-GPU matched-hardware controls. Branch hours exclude the shared stem.
- **Correctness and ablation** — [Decay tests](../tests/test_decay_shape.py) passed for linear parity, endpoints, monotonicity and equality before cooldown. The downloaded linear parent provides the primary comparison.
- **Stopping and saving** — The three H100 checkpoints all reached update 18,310.
- **Final evaluation** — The downloaded H100 linear, cosine and square-root runs all have frozen CE, position buckets and unlimited zero-shot suites.
- **References and code** — `wsd_lr` in [train.py](../miniple/train.py) and the [branch launcher](../scripts/train_branch.sh).
- **Risks and decision** — Square-root is slightly better and cosine slightly worse than the H100 parent on frozen CE. Both results are inconclusive. The linear parent is the reference for the current report.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns report the logged branch totals and exclude the inherited stem for each branch. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/metrics.jsonl) · ReLU² / NoPE / PR360 / linear control | [3.007856965](../submission/runs/baseline/validation_check.json) (20) | 20.243970 | 2,999,910,400 | 2.01642 | 19.30 | 422,537 |
| [cooldown_cosine](../submission/runs/cooldown_cosine/metrics.jsonl) · Cosine cooldown | [3.012314565](../submission/runs/cooldown_cosine/validation_check.json) (20) | 20.334411 | 899,973,120 | 0.66176 | 19.29 | 423,204 |
| [cooldown_sqrt](../submission/runs/cooldown_sqrt/metrics.jsonl) · Square-root cooldown | [3.006476246](../submission/runs/cooldown_sqrt/validation_check.json) (20) | 20.216038 | 899,973,120 | 0.64917 | 19.29 | 435,336 |

Both branches record `/vol/runs/track_a_control_h100/stage1_end.pt` as the step-12,817 starting checkpoint and inherit **2,099,937,280** targets. Each logs **899,973,120** new targets. The linear baseline is the completed parent trajectory; this is an exploratory comparison based on the logged starting checkpoint.

Square-root stayed below linear at **all 23** common evaluations and ends **−0.001381** nats lower. Cosine finishes **+0.004458** nats higher after briefly passing linear during cooldown. Both differences fall inside the inconclusive range. The blank pre-cooldown cells in the CSV reflect the branches' start at step 12,817.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 13,000 | 16,000 | 18,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 74 | 3.156509 | 3.067666 | 3.012208 | 3.008138 | 3.007857 |
| `cooldown_cosine` | 23 | 3.159042 | 3.065084 | 3.012955 | 3.012389 | 3.012315 |
| `cooldown_sqrt` | 23 | 3.142939 | 3.042346 | 3.008610 | 3.006551 | 3.006476 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/position_bucket_ce.json) | 3.216363 | 3.017374 | 2.977498 | 2.968530 | 2.978070 |
| [cooldown_cosine](../submission/runs/cooldown_cosine/position_bucket_ce.json) | 3.220817 | 3.022272 | 2.981835 | 2.972939 | 2.982528 |
| [cooldown_sqrt](../submission/runs/cooldown_sqrt/position_bucket_ce.json) | 3.214560 | 3.015845 | 2.976617 | 2.967043 | 2.976750 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/evaluation.json) | 29.606 / 33.091 | 64.581 / 63.547 | 52.988 / 47.896 | 23.294 / 26.109 | 44.192 |
| [cooldown_cosine](../submission/runs/cooldown_cosine/evaluation.json) | 29.506 / 32.693 | 63.983 / 63.765 | 53.072 / 48.232 | 22.867 / 26.536 | 44.071 |
| [cooldown_sqrt](../submission/runs/cooldown_sqrt/evaluation.json) | 29.715 / 32.962 | 64.472 / 63.874 | 52.988 / 47.854 | 23.549 / 26.451 | 44.218 |

## Reproduction

The branch logs supply effective arguments and the shared input path. These [launcher](../modal_run.py) examples use fresh Modal output directories.

```bash
root=/vol/runs/track_a_control_h100/stage1_end.pt
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_cosine --decay-shape cosine --resume "$root"
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_sqrt --decay-shape sqrt --resume "$root"
```
