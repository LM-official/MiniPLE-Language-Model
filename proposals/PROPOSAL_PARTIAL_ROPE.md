# Track A experiment proposal — Partial RoPE on global layers

**Status:** the H100 experiments reported below were completed in the original repository. The code in the reorganized repository is a port based on a later starter; its correctness and numerical equivalence to the historical implementation must be verified separately.

- **Team / authors** — [Track A team, original proposal](https://github.com/giamm025/FDS-Project/blob/bb02657/proposals/PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does rotating 32 of 64 query/key dimensions in the six global attention layers lower final frozen cross entropy, with gains concentrated at positions 256–2047?
- **Hypothesis and mechanism** — Apply interleaved relative rotations to the first 16 pairs in each global head, leaving the other half unrotated. Keep full 64-dimensional RoPE in the 12 local layers, a 256-token local window, the same six global layers and learned sinks. Improved position-sensitive matching is a hypothesis for this MiniPLE experiment.
- **Metric and falsification** — At 2,999,910,400 next-token targets, compare frozen full-vocabulary CE against the matched NoPE control. A candidate-minus-control difference ≤ −0.010 nats together with a consistent gain at positions 256–2047 supports the proposal; a difference ≥ +0.010 or absence of that bucket gain counts against it. Smaller differences are inconclusive. The position bucket is a diagnostic proxy for access to longer context.
- **Control and treatment** — The historical H100 `baseline` uses NoPE in global layers. The historical H100 `partial_rope50` treatment sets the global rotary fraction to 0.5. Both logs record the same corpus fingerprint, seed, batch geometry, FFN, PLE, optimizer, PR360/WSD recipe and H100 class.
- **Parameters and memory** — Both historical configurations report 146,496,016 total, trainable and deployed parameters, with no auxiliary heads. RoPE caches are nonlearned. The candidate and control each logged 19.30 GiB peak allocated memory on H100.
- **Start, data and budget** — Both retained runs start from random weights with seed 1337 and reach update 18,310. They log data fingerprint `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`. The newer starter's prepared corpus must not be assumed identical. [Original data provenance](https://github.com/giamm025/FDS-Project/blob/bb02657/proposals/PROPOSAL.md#data-provenance).
- **GPU and cost** — Each retained full run used one NVIDIA H100 80 GB GPU via Modal. The trainer GPU-hours below describe the historical executions, not a new run of the port.
- **Correctness and ablation** — Rotation, causality, CPU cache consistency, gradients, resume guards and position buckets were checked in the [original repository's unit-test log](https://github.com/giamm025/FDS-Project/blob/bb02657/submission/evidence/checks/unittest.log). The reorganized branch has its own [tests](../tests/test_partial_rope.py); these must be adapted and executed before their result is reported. A 100% global RoPE arm would test the contribution of the unrotated subspace.
- **Stopping and saving** — The historical full runs stopped at 18,310 updates and saved `final_l3_mix.pt`. Preserve failures and use only a configuration-compatible checkpoint for any resume.
- **Final evaluation and held-out plan** — Both historical H100 finals have batch-20 frozen CE, position-bucket diagnostics and unlimited four-task zero-shot reports. Instructor-held-out evaluation awaits the split.
- **Implementation** — [Model](../miniple/model.py) · [Position diagnostic](../evaluation/position_bucket_ce.py) · [Original Partial RoPE commit](https://github.com/giamm025/FDS-Project/commit/dd5182a9150bf8e84dc35d63458a761f137b08d1).
- **Decision** — The historical CE difference favors Partial RoPE but does not reach the 0.010-nat practical threshold. The zero-shot average is lower. The result remains exploratory.

## Historical experiment ledger

Each row uses seed 1337, one H100 and the same logged data fingerprint. Target counts describe the retained trajectories; trainer GPU-hours cover the observed segments. The checkpoint hashes and original run paths are recorded in the [original artifact index](https://github.com/giamm025/FDS-Project/blob/bb02657/proposals/PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/metrics.jsonl) · ReLU² / NoPE / PR360 / linear control | [3.007856965](../submission/runs/baseline/validation_check.json) (20) | 20.243970 | 2,999,910,400 | 2.01642 | 19.30 | 422,537 |
| [partial_rope50](../submission/runs/partial_rope50/metrics.jsonl) · 50% global RoPE | [3.000301622](../submission/runs/partial_rope50/validation_check.json) (20) | 20.091596 | 2,999,910,400 | 2.12244 | 19.30 | 425,731 |

The recorded candidate is `track_a_partial_rope50_h100_retry1`. Its retained log starts from scratch and completes without a resume. A possible preceding attempt requires its original Modal record; its status and cost are not established by the retained retry.

Partial RoPE is below the H100 NoPE baseline at all 74 logged validation checks and ends **−0.007555 nats** lower. Positions 256–2047 improve by **0.007828 nats**, with the largest bucket gain at 256–511 (**0.012291**). The final CE change is smaller than the practical threshold. The four-task benchmark average falls from **44.192% to 43.707%**.

### Validation curves

These are trainer validation values at microbatch 20. The cooldown boundary is update 12,817, at 2,099,937,280 targets. [Original comparison CSV](https://github.com/giamm025/FDS-Project/blob/bb02657/evaluate/output/comparison.csv) · [Original full curves](https://github.com/giamm025/FDS-Project/blob/bb02657/evaluate/output/comparison.png).

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 74 | 3.689929 | 3.188957 | 3.156509 | 3.008138 | 3.007857 |
| `partial_rope50` | 74 | 3.685359 | 3.181477 | 3.148858 | 3.000552 | 3.000302 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/position_bucket_ce.json) | 3.216363 | 3.017374 | 2.977498 | 2.968530 | 2.978070 |
| [partial_rope50](../submission/runs/partial_rope50/position_bucket_ce.json) | 3.210714 | 3.005083 | 2.967139 | 2.963084 | 2.970243 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc` and ARC-Challenge `acc_norm`. The linked JSON reports include raw and normalized accuracy, task revisions, sample counts and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/evaluation.json) | 29.606 / 33.091 | 64.581 / 63.547 | 52.988 / 47.896 | 23.294 / 26.109 | 44.192 |
| [partial_rope50](../submission/runs/partial_rope50/evaluation.json) | 29.506 / 33.041 | 63.493 / 62.840 | 52.441 / 46.801 | 23.549 / 25.853 | 43.707 |

## Reproduction and limits

The reorganized branch's trainer accepts `--global-rope-fraction`; its shell launcher selects the value through `GLOBAL_ROPE_FRACTION`, with `0.0` as the default. A resume must use the same fraction as the checkpoint and satisfy the existing model, optimizer and data-fingerprint checks.

The retained logs record effective arguments; exact original launch records remain open. The [original Modal launcher](https://github.com/giamm025/FDS-Project/blob/ebe227526730a1f17c2a6a80bfc2bafafcdb64fa/modal_run.py) and the examples below document the historical workflow. They cannot be run as written from this branch, which does not include that launcher or the checkpoints:

```bash
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_nope --global-rope-fraction 0.0 --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_rope50 --global-rope-fraction 0.5 --seed 1337
```

The public validation set was used for development decisions, and the original audit documented training overlap for the audited AdamW/control trajectories. This limits generalization claims; do not attribute an overlap count to this candidate without a corresponding audit. [Original corpus audit](https://github.com/giamm025/FDS-Project/blob/bb02657/submission/evidence/corpus/CORPUS_AUDIT.md).

The retained H100 NoPE versus 50% global RoPE comparison is complete. A 100% global RoPE ablation is not included in the reported result.
