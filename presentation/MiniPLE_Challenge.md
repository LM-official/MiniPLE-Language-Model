# MiniPLE Challenge

**Small language models. Controlled experiments.**

Student project introduction

---

## The experimental setting

- **146.5M** parameters in each reference model
- **1 × RTX 3090**, 24 GB of GPU memory

**3B and 50B describe training tokens**

*[Image: an NVIDIA RTX 3090 graphics card]*

---

## What students receive

- **Code:** Default training starts from random weights and uses a 3B-token recipe.
- **References:** 3B and 50B checkpoints, loss curves, benchmark results.
- **Guidance:** Study material, proposal/report templates, and AGENTS.md.

**Students reconstruct training data with the supplied code.**

---

## The 3B run establishes a loss reference

*[Chart: validation cross-entropy (y-axis, 2.8–5.6) against training tokens in billions (x-axis, 0.0–3.0). The loss starts at about 5.4, falls steeply to about 3.8 by 0.2B tokens, then declines gradually to about 3.0 at 3B tokens.]*

- **3.008161**: final validation CE
- **20.25**: perplexity

Historical run. Full vocabulary, fixed validation set.

---

## Longer pretraining improved all four scores

| Benchmark and metric | 3B tokens | 50B tokens |
|---|---:|---:|
| HellaSwag (acc_norm) | 32.95% | 39.23% |
| PIQA (acc) | 64.15% | 67.95% |
| ARC-Easy (acc) | 54.59% | 58.38% |
| ARC-Challenge (acc_norm) | 26.88% | 27.65% |

**50B validation CE: 2.799718**

Historical results. Same architecture, different training budgets.

---

## Three ways to improve pretraining

| Track | What stays fixed | Primary result |
|---|---|---|
| A Quality | Training-token budget | Lower validation CE |
| B Token efficiency | Target validation CE | Fewer tokens to target |
| C Training speed | Target CE and one 3090 | Less time to target |

**Each project chooses one primary objective.**

---

## A common loss measurement

**128 × 2048**: 262,144 fixed next-token targets

Full vocabulary. Same tokenizer. Same causal context.

**B / C target: CE ≤ 3.008161…**

Training objectives and auxiliary losses stay separate.

---

## Comparable size and honest token counts

**131.85M–161.15M**: total model parameters, including every expert and learned table

**2,999,910,400**: exact token budget for A and upper cap for B / C

Repeated exposures count. Extra prediction heads also cost compute.

---

## Candidate mechanisms

- **Architecture:** Depth, width, attention, MoE, causal n-gram features.
- **Optimization:** Learning rates, warmup, cooldown, initialization.
- **Systems:** Batching, kernels, compilation, memory movement.
- **Objectives:** Multi-token prediction, including Soft-MTP.

**One mechanism, a matched control, and a correctness check.**

---

## D. Data mixtures

**Which examples make learning more effective?**

- **Change:** Mixture proportions, filtering, curriculum, or ordering.
- **Control:** The model recipe and held-out evaluation distribution.
- **Report:** Source provenance, token exposure, and preparation cost.

---

## E. Instruction tuning

**50B-token base weights**: a new supervised fine-tuning stage

- **Implement:** Chat formatting, assistant masks, and a new schedule.
- **Evaluate:** Instruction following, held-out responses, and base-skill retention.

Demonstrations support systematic evaluation.

---

## F. An Italian model

**Adapt the 50B-token base model to Italian**

- **Italian quality:** Held-out Italian text and fixed Italian benchmark tasks.
- **Retention:** English validation and the original base benchmarks.

**Scratch training and Italian SFT require separate controls.**

---

## Training speed means time to useful quality

**Training-process launch**

Setup, compilation, training, validation, checkpoint writes

**Qualifying validation + saved checkpoint**

Reference and candidate use the same 3090 and timing policy.

---

## The reconstructed corpus needs a fresh control

| Historical model | Student experiment |
|---|---|
| Original training slices | Rebuilt corpus |
| Supplied curves and scores | Unchanged control and candidate |

**Architecture comparisons use identical training data.**

Frozen tokenizer and validation keep scoring consistent.

---

## A controlled experiment

1. **Hypothesis:** One changed variable and a measurable prediction.
2. **Correctness:** A small test that can reveal an implementation error.
3. **Experiment:** Pilot, matched control/candidate, then an ablation.
4. **Interpretation:** Effect size, uncertainty, failure cases, and cost.

---

## What a convincing submission contains

- **Reproduction:** Code, commands, environment, data and model hashes.
- **Evidence:** Raw logs, evaluations, curves, and a usable checkpoint.
- **Explanation:** Hypothesis, control, ablation, limitations, and compute cost.

**A well-explained negative result is a valid research outcome.**

---

## Where to rent a GPU

### Vast.ai

[cloud.vast.ai/create](https://cloud.vast.ai/create)

Marketplace offers with host-specific prices and machine configurations.

Filter: RTX 3090, 1 GPU. Inspect reliability and rental duration.

### Runpod

[runpod.io/pricing](https://www.runpod.io/pricing)

GPU Pods with an RTX 3090 option. Check live availability and total price.

Use a persistent `/workspace` volume for data and checkpoints.

**Track C: the same RTX 3090 configuration for both runs.**

Provider information checked 8 November 2026. Prices and availability change.

---

## A rental session and its budget

- **Before renting:** Check Linux/CUDA compatibility, CPU/RAM, disk space and the complete hourly charge.
- **During the run:** Use on-demand for timing runs. Reconstruct data, run a short check, then log and checkpoint training.
- **At the end:** Export results before deleting. Stopped instances can still incur storage charges.

**Illustrative compute cost**

**11 h × $0.30/h = $3.30 per 3B run**

Assumed rate. Add setup, storage, transfers and reruns. Runtime varies.

---

## Getting started

**Read the track brief and comparison protocol.**

```bash
python3 scripts/check_starter.py
```

Preparation command and environment: `docs/SETUP.md`

```bash
GPU_ID=0 OUT_DIR=runs/my_baseline_3b \
bash scripts/train.sh
```

The launcher prepares missing data, then starts training.

---

## Your first proposal

**Which track will you pursue?**

- What will change, and what will stay fixed?
- How will you measure success?
- What result would reject your hypothesis?

---

## Reference architecture and schedule

| Component | Reference setting |
|---|---|
| Model | 18 layers, width 640, FFN 3072, PLE 64 |
| Context / vocabulary | 2048 tokens / 32,768 tokens |
| Attention | Local RoPE (window 256), global NoPE |
| Update batch | 20 × 2048 × 4 = 163,840 tokens |
| Data mixing | Near 1.5B: L2 / QA / style = 75 / 12.5 / 12.5 |
| Cooldown | Near 2.1B: full softmax, 50 / 25 / 25 mixture |

Optional technical detail. Exact rounded boundaries are in `BASELINE.md`.

---

## Soft-MTP as an advanced experiment

**Next-token prediction, hard MTP, and Soft-MTP**

- **Alignment:** Future targets, causal masks, and valid-token scaling.
- **Correctness:** A tiny full-softmax gradient-equivalence check.
- **Accounting:** All prediction heads count. Score the next-token head.

---

## Reading and source material

- **The assignment:** `README.md`, `docs/TRACKS.md`, `docs/PROTOCOL.md`
- **Training-speed ideas:** [KellerJordan / modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)
- **Multi-token prediction:** [Multi-Token Prediction Done Right (2026)](https://arxiv.org/abs/2610.38331v1)
- **Data and small models:** [SmolLM2 report](https://arxiv.org/abs/2502.02737)
- **Instruction evaluation:** [IFEval](https://arxiv.org/abs/2311.07911)
- **Italian evaluation:** [ItaEval and Evalita-LLM](https://aclanthology.org/2024.clicit-1.6/)
