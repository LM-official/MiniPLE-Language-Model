"""Run frozen validation loss and the four-task benchmark for selected runs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


# List directory names under runs/, for example "track_a_control".
RUN_NAMES: list[str] = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("evaluation/output"))
    parser.add_argument("--run-names", nargs="+", help="Override RUN_NAMES for this batch")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    output_dir = args.out_dir
    run_names = RUN_NAMES if args.run_names is None else args.run_names
    if not run_names:
        print("Set RUN_NAMES in evaluation/evaluate.py to select runs.", file=sys.stderr)
        return 1

    if any(name in {".", ".."} or Path(name).name != name for name in run_names):
        parser.error("Run names must be individual directory names.")

    checkpoints = [args.runs_dir / run_name / "final_l3_mix.pt" for run_name in run_names]
    for checkpoint in checkpoints:
        if not (project_dir / checkpoint).is_file():
            print(f"Checkpoint not found: {checkpoint.as_posix()}", file=sys.stderr)
            return 1

    (project_dir / output_dir).mkdir(parents=True, exist_ok=True)
    loss_batch_size = os.environ.get("BATCH_SIZE") or "20"
    for checkpoint in checkpoints:
        run_name = checkpoint.parent.name
        commands = (
            ["scripts/evaluate_loss.py", "--checkpoint", str(checkpoint),
             "--batch-size", loss_batch_size,
             "--out", str(output_dir / f"{run_name}_validation_check.json")],
            ["scripts/evaluate.py", "--checkpoint", str(checkpoint),
             "--data-dir", "baselines/validation", "--batch-size", "8",
             "--out", str(output_dir / f"{run_name}_evaluation.json")],
        )
        for command in commands:
            print(f"{run_name}: {command[0]}", flush=True)
            result = subprocess.run([sys.executable, "-u", *command], cwd=project_dir)
            if result.returncode:
                return result.returncode if result.returncode > 0 else 128 - result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
