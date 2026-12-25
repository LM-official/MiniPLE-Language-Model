# Track A experiment proposal — Static PLE scale

**Status:** the H100 experiments below were completed in the original repository. The files in this branch are a port based on the later starter, not the source revision that produced those results. Verify the port separately before claiming numerical or checkpoint equivalence.

## Question and hypothesis

Can scaling the static PLE lookup by √`ple_dim` (8 for `ple_dim=64`) or √`d_model` (about 25.30 for `d_model=640`) before the low-precision cast improve final next-token cross entropy compared with the unscaled control?

The hypothesis is that the static embedding and contextual projection have different initial scales, so the static contribution can be diminished by BF16 rounding. Scaling may improve its representation; its effect on training and generalization must be measured. Trained static/contextual RMS and effective optimizer step ratios remain unmeasured, so the historical outcomes do not by themselves establish the mechanism.

The primary metric is full-vocabulary ordinary next-token CE on the frozen 128 × 2,048 validation targets. Compare each candidate with the `ple_scale_none` family control. A candidate-minus-control difference ≤ −0.010 nats with stable gradients supports a practical improvement; a difference ≥ +0.010 or persistent instability counts against it. Sampled-softmax training losses are not the primary CE.

## Design and provenance

- **Track:** A; all three retained runs start from random weights with seed 1337 and no inherited checkpoint targets.
- **Control:** `ple_scale_none`, scale 1. [Metrics](../submission/runs/ple_scale_none/metrics.jsonl) · [CE](../submission/runs/ple_scale_none/validation_check.json).
- **Candidate:** `ablation_a2_ple_scale_ple_dim`, scale √64 = 8. [Metrics](../submission/runs/ablation_a2_ple_scale_ple_dim/metrics.jsonl) · [CE](../submission/runs/ablation_a2_ple_scale_ple_dim/validation_check.json).
- **Exploratory arm:** `ple_scale_d_model`, scale √640. [Metrics](../submission/runs/ple_scale_d_model/metrics.jsonl) · [CE](../submission/runs/ple_scale_d_model/validation_check.json).
- **Size:** 146,496,016 total, trainable and deployed parameters in each historical configuration; no auxiliary heads. The historical accounting reports 87,736,320 Muon and 58,759,696 AdamW parameters, and 108,748,432 active scalars per token under the stated convention. The new port's count should be checked independently.
- **Token schedule:** the planned checkpoint trajectory is 18,310 updates and 2,999,910,400 targets, with seed 1337 and validation every 250 updates plus the final checkpoint. The `d_model` execution has additional replayed exposure, detailed below.
- **Data:** the three logs identify the same historical corpus fingerprint `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`. Do not assume the newer starter's data matches those bytes; verify provenance and hashes for any new comparison. [Original data provenance](https://github.com/giamm025/FDS-Project/blob/bb02657/proposals/PROPOSAL.md#data-provenance).
- **Hardware:** one NVIDIA H100 80 GB GPU per retained historical run via Modal. Reported trainer GPU-hours are measurements of those runs, not of this port or a 3090.
- **Code:** [model](../miniple/model.py) · [trainer](../miniple/train.py) · [launcher](../scripts/train.sh) · [tests](../tests/test_ple_static_scale.py) · [original implementation commit](https://github.com/giamm025/FDS-Project/commit/39c762ec14ddf901676d3d6f595de5e396eea41d).

## Historical experiment ledger

CE values below are batch-20 frozen full-vocabulary validation measurements. The checkpoint position is 2,999,910,400 targets for each final checkpoint; observed exposure additionally includes recorded replay where indicated. GPU-hours describe retained trainer segments.

| Run | Scale | Seed | Observed targets | Trainer GPU-h | Final CE | Δ versus control | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ple_scale_none` | 1 | 1337 | 2,999,910,400 | 2.41558 | 3.009510323 | — | 19.29 |
| `ablation_a2_ple_scale_ple_dim` | 8 | 1337 | 2,999,910,400 | 2.18410 | 2.999326475 | −0.010184 | 19.29 |
| `ple_scale_d_model` | √640 | 1337 | ≥3,268,608,000 | ≥2.27124 | 2.995970488 | −0.013540 | 19.29 |

The `ple_dim` arm reaches the practical CE threshold relative to its own control at the recorded equal exposure. The `d_model` arm includes at least **268,697,600 replayed targets** after interruptions; its lower final CE is not an equal-exposure result. Its recorded cost and replay are lower bounds because some interruption details are missing. Preserve the observed segments and do not infer missing work. [Historical attempts](https://github.com/giamm025/FDS-Project/blob/bb02657/submission/evidence/historical_attempts.md) · [Original experiment ledger](https://github.com/giamm025/FDS-Project/blob/bb02657/submission/evidence/experiment_ledger.csv).

Checkpoint SHA256 recorded in the historical ledger:

| Run | Checkpoint SHA256 |
|---|---|
| `ple_scale_none` | `f5c36abad36cb0d80077621b4fa1f757c19b524b2ed8833aafcdbffb07ed18e2` |
| `ablation_a2_ple_scale_ple_dim` | `cd78cd950536356e6bd4b0a770f175416d4b7be9fca7a36ea968ea0db8200db9` |
| `ple_scale_d_model` | `e35290cb00ab0bc3bf92813091ebd143d74a0f7ad424a880777c92c82c9369a5` |

Checkpoint files are not included here. Verify trusted files and their recorded lineage before loading; never edit a data fingerprint or model configuration to bypass compatibility checks.

### Validation and position diagnostics

The values are trainer validation at microbatch 20. Both scaled arms were below the family control at all 74 retained validation points; step-indexed curves do not account for the additional replay of `d_model`. [Original comparison CSV](https://github.com/giamm025/FDS-Project/blob/bb02657/evaluate/output/comparison.csv) · [Original curves](https://github.com/giamm025/FDS-Project/blob/bb02657/evaluate/output/comparison.png).

| Run | Points | Step 1,500 | Step 12,750 | Step 13,000 | Step 18,250 | Step 18,310 |
|---|---:|---:|---:|---:|---:|---:|
| `ple_scale_none` | 74 | 3.690084 | 3.191069 | 3.157749 | 3.009661 | 3.009510 |
| `ablation_a2_ple_scale_ple_dim` | 74 | 3.679375 | 3.180801 | 3.145412 | 2.999571 | 2.999326 |
| `ple_scale_d_model` | 74 | 3.676177 | 3.172958 | 3.142234 | 2.996241 | 2.995970 |

| Run | Positions 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
|---|---:|---:|---:|---:|---:|
| [ple_scale_none](../submission/runs/ple_scale_none/position_bucket_ce.json) | 3.220392 | 3.015897 | 2.978799 | 2.970549 | 2.979384 |
| [ablation_a2_ple_scale_ple_dim](../submission/runs/ablation_a2_ple_scale_ple_dim/position_bucket_ce.json) | 3.200735 | 2.999154 | 2.971144 | 2.963109 | 2.970554 |
| [ple_scale_d_model](../submission/runs/ple_scale_d_model/position_bucket_ce.json) | 3.202775 | 2.994983 | 2.965850 | 2.959576 | 2.966427 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. The reports retain raw and normalized accuracy, task revisions, sample counts and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
|---|---:|---:|---:|---:|---:|
| [ple_scale_none](../submission/runs/ple_scale_none/evaluation.json) | 29.367 / 33.240 | 63.928 / 62.840 | 54.377 / 46.633 | 21.587 / 26.109 | 44.414 |
| [ablation_a2_ple_scale_ple_dim](../submission/runs/ablation_a2_ple_scale_ple_dim/evaluation.json) | 29.884 / 33.161 | 64.581 / 63.330 | 53.577 / 46.044 | 22.782 / 25.597 | 44.229 |
| [ple_scale_d_model](../submission/runs/ple_scale_d_model/evaluation.json) | 29.944 / 33.469 | 63.711 / 63.384 | 53.872 / 45.497 | 24.659 / 25.853 | 44.226 |

The `ple_dim` and `d_model` benchmark averages are lower than the family control despite lower frozen CE. The single seed, the public development set, the interrupted `d_model` run and unresolved source overlap limit generalization. The original audit confirmed training/validation overlap for the audited AdamW/control trajectories; do not assign its exact overlap count to these runs without a corresponding audit. [Original corpus audit](https://github.com/giamm025/FDS-Project/blob/bb02657/submission/evidence/corpus/CORPUS_AUDIT.md).

## Checks and reproducibility

The trainer accepts `--ple-static-scale` with `none`, `ple_dim` or `d_model`; the shell launcher selects it using `PLE_STATIC_SCALE`, defaulting to `none`. Resume requires the same scale as the checkpoint. The launcher continues to accept only its existing resume arguments; no other direct launcher CLI flags are implied.

The original implementation's tests were recorded in the [original unit-test log](https://github.com/giamm025/FDS-Project/blob/bb02657/submission/evidence/checks/unittest.log). The branch test file checks configuration and resume guards, parameter counts, baseline parity, scaling before cast, causality, gradients, checkpoint equivalence and launcher forwarding. Report a pass for this port only after actually running it.

Before a new training run, verify the frozen assets, prepared data hashes, actual parameter count, correctness checks and approved GPU allocation. A matched unchanged control is needed if the training corpus differs from the historical one. CPU checks and pilots are distinct from a full run; no new training is asserted here. For a trusted historical checkpoint, verify its hash and configuration and compare logits or frozen CE against the original implementation before claiming port equivalence.

The [historical Modal launcher](https://github.com/giamm025/FDS-Project/blob/ebe227526730a1f17c2a6a80bfc2bafafcdb64fa/modal_run.py) and [original proposal](https://github.com/giamm025/FDS-Project/blob/bb02657/proposals/PROPOSAL_PLE_STATIC_SCALE.md) document the original workflow. That launcher and the historical checkpoints are not included in this branch.
