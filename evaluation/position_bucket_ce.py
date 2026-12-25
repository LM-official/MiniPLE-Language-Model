"""Per-position validation CE bucket diagnostic for Experiment 2 (Partial RoPE).

Evaluates a trusted MiniPLE checkpoint on the exact frozen 128 x 2048 validation
protocol (`baselines/validation/val_l2.bin`) and breaks down full-vocabulary
next-token cross-entropy (in nats) across token-position buckets:
  - 0-255     (inside the 256-token local sliding window)
  - 256-511
  - 512-1023
  - 1024-2047
  - 256-2047  (aggregate long-range outside local window)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_loss
from miniple.model import MiniPLE, MiniPLEConfig
from miniple.train import (
    MemmapTokenLoader,
    autocast_context,
    choose_device,
    choose_dtype,
    sha256_file,
)
from miniple.validation_reference import TOKENIZER_SHA256

DEFAULT_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-255", 0, 256),
    ("256-511", 256, 512),
    ("512-1023", 512, 1024),
    ("1024-2047", 1024, 2048),
)


@torch.no_grad()
def compute_position_bucket_ce(
    model: MiniPLE,
    loader: MemmapTokenLoader,
    sequences: int,
    device: torch.device,
    dtype: torch.dtype,
    buckets: tuple[tuple[str, int, int], ...] = DEFAULT_BUCKETS,
    pos_chunk_size: int = 256,
) -> dict:
    """Compute exact overall and per-position-bucket full-vocabulary CE."""
    if sequences <= 0:
        raise ValueError("sequences must be positive")
    seq_len = loader.seq_len
    if sequences * seq_len + 1 > len(loader.tokens):
        raise ValueError("Validation file is too short for requested sequences")

    was_training = model.training
    model.eval()
    old_state = loader.state_dict()
    loader.reset(0)

    pos_loss_sum = torch.zeros(seq_len, device="cpu", dtype=torch.float64)
    seen = 0
    remaining = sequences
    weight = model.token_embedding.weight
    try:
        while remaining > 0:
            take = min(remaining, loader.batch_size)
            x, y = loader.next_batch(batch_size=take)
            with autocast_context(device, dtype):
                hidden = model._decoder(x)
                w = weight.to(hidden.dtype) if hidden.dtype in {torch.float16, torch.bfloat16} else weight
                for start in range(0, seq_len, pos_chunk_size):
                    end = min(start + pos_chunk_size, seq_len)
                    logits = F.linear(hidden[:, start:end], w).float()
                    loss_bt = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        y[:, start:end].reshape(-1),
                        reduction="none",
                    ).view(take, end - start)
                    pos_loss_sum[start:end] += loss_bt.sum(dim=0).double().cpu()
            seen += take
            remaining -= take
    finally:
        loader.load_state_dict(old_state)
        model.train(was_training)

    pos_mean = pos_loss_sum / seen
    overall_ce = float(pos_mean.mean().item())

    bucket_results: dict[str, dict[str, float | int]] = {}
    for label, start, end in buckets:
        hi = min(end, seq_len)
        if start >= hi:
            continue
        ce = float(pos_mean[start:hi].mean().item())
        bucket_results[label] = {
            "start_pos": start,
            "end_pos_inclusive": hi - 1,
            "positions": hi - start,
            "targets": (hi - start) * seen,
            "loss": ce,
            "perplexity": math.exp(min(ce, 20.0)),
        }

    if seq_len > 256:
        long_ce = float(pos_mean[256:].mean().item())
        bucket_results["256-2047_agg"] = {
            "start_pos": 256,
            "end_pos_inclusive": seq_len - 1,
            "positions": seq_len - 256,
            "targets": (seq_len - 256) * seen,
            "loss": long_ce,
            "perplexity": math.exp(min(long_ce, 20.0)),
        }

    return {
        "overall_loss": overall_ce,
        "overall_perplexity": math.exp(min(overall_ce, 20.0)),
        "sequences": seen,
        "sequence_length": seq_len,
        "validation_tokens": seen * seq_len,
        "buckets": bucket_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--out", type=Path, default=Path("runs/position_bucket_ce.json"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    val_path, val_sha = evaluate_loss.validation_files(args.data_dir)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cpu" and dtype != torch.float32:
        parser.error("CPU evaluation supports --dtype auto or fp32")

    torch.set_float32_matmul_precision("high")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    if cfg.vocab_size != 32768 or cfg.max_seq_len != evaluate_loss.SEQ_LEN:
        raise ValueError("Course scoring requires vocabulary 32768 and context 2048")
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "chunked"
    cfg.gradient_checkpointing = False

    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    completed_steps = int(state["step"]) + 1
    tokens_per_step = int(state["schedule"]["tokens_per_step"])
    del state

    model.to(device).eval()
    batch_size = min(args.batch_size, evaluate_loss.SEQUENCES)
    loader = MemmapTokenLoader(val_path, batch_size, evaluate_loss.SEQ_LEN, device, seed=1387)
    metrics = compute_position_bucket_ce(model, loader, evaluate_loss.SEQUENCES, device, dtype)

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "step": completed_steps,
        "training_tokens": completed_steps * tokens_per_step,
        "global_rope_fraction": cfg.global_rope_fraction,
        "global_rotary_dim": cfg.global_rotary_dim(),
        "local_window": cfg.local_window,
        "d_ff": cfg.d_ff,
        "full_vocabulary": True,
        "validation_sha256": val_sha,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "batch_size": batch_size,
        "device": str(device),
        "dtype": str(dtype),
        "torch_version": torch.__version__,
        "attention_backend": cfg.attn_backend,
        **metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
