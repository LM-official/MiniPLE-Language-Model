"""Exercise both original evaluators on a CUDA machine with a tiny checkpoint."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("hellaswag", "piqa", "arc_easy", "arc_challenge")


def write_checkpoint(path):
    import torch
    from miniple.model import MiniPLE, MiniPLEConfig

    torch.manual_seed(1337)
    config = MiniPLEConfig(
        n_layers=2,
        d_model=128,
        d_ff=256,
        n_heads=2,
        n_kv_heads=1,
        head_dim=64,
        attention_pattern="GL",
        ple_dim=16,
    )

    torch.save({
        "model_config": asdict(config),
        "model": MiniPLE(config).state_dict(),
        "step": 0,
        "schedule": {"tokens_per_step": 0},
    }, path)


def run(script, *args):
    print(f"Running {script}", flush=True)
    subprocess.run([sys.executable, "-u", script, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Trusted checkpoint to use instead of the synthetic fixture")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "evaluation" / "output" / "smoke")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")

    sys.path.insert(0, str(ROOT))
    import torch
    from miniple.attention_sinks import FLASH_ATTN_AVAILABLE
    from miniple.model import _LIGER_AVAILABLE

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("The smoke test requires a CUDA GPU with native BF16 support.")
    if not FLASH_ATTN_AVAILABLE or not _LIGER_AVAILABLE:
        raise SystemExit("The original CUDA evaluators require compatible FlashAttention and Liger installations.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}", flush=True)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="miniple-smoke-") as temp:
        if checkpoint is None:
            checkpoint = Path(temp) / "synthetic_smoke.pt"
            write_checkpoint(checkpoint)
        loss_out = Path(temp) / "smoke_validation_check.json"
        bench_out = Path(temp) / "smoke_evaluation.json"
        run("scripts/evaluate_loss.py", "--checkpoint", checkpoint,
            "--batch-size", "8", "--out", loss_out)
        run("scripts/evaluate.py", "--checkpoint", checkpoint, "--data-dir", "baselines/validation",
            "--batch-size", "8", "--tasks", *TASKS, "--limit", "2", "--out", bench_out)

        loss = json.loads(loss_out.read_text(encoding="utf-8"))
        bench = json.loads(bench_out.read_text(encoding="utf-8"))
        if loss["validation_tokens"] != 128 * 2048 or not math.isfinite(loss["loss"]):
            raise SystemExit("Smoke test did not produce a finite frozen validation loss.")
        if bench["limit"] != 2 or not set(TASKS).issubset(bench["results"]):
            raise SystemExit("Smoke test did not produce results for all four benchmark tasks.")
        for report in (loss_out, bench_out):
            (out_dir / report.name).write_bytes(report.read_bytes())
    print(f"PASS: both evaluators completed. Smoke-test reports: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
