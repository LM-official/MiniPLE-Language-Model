"""Run the MiniPLE smoke test or a full evaluation batch on Modal.

From the repository root:
    modal run evaluation/modal_evaluate.py
    modal run --detach evaluation/modal_evaluate.py::full_evaluation

The smoke test uses a synthetic checkpoint by default. For full evaluation,
place the final checkpoints in runs/<run_name>/final_l3_mix.pt on miniple-storage.
"""

from pathlib import Path
import subprocess
import sys

import modal


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = "/workspace"
VOL_MOUNT = "/vol"
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)

app = modal.App("miniple-evaluation")
volume = modal.Volume.from_name("miniple-storage", create_if_missing=True, version=2)

# Match the CUDA stack in modal_run.py. Install dependencies before mounting source.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install("packaging", "ninja", "psutil", "einops==0.8.2")
    .run_commands(
        "pip install --no-deps --index-url https://pypi.org/simple liger-kernel==0.8.4",
        f"pip install --no-deps '{FLASH_ATTN_WHEEL}'",
    )
    .pip_install_from_requirements(str(ROOT / "requirements-eval.txt"))
    .env({"OMP_NUM_THREADS": "2", "HF_HOME": f"{VOL_MOUNT}/cache/hf"})
    .add_local_dir(ROOT / "baselines/validation", remote_path=f"{WORKSPACE}/baselines/validation")
)

image = image.add_local_dir(
    ROOT / "miniple",
    remote_path=f"{WORKSPACE}/miniple",
)

for source in (
    "scripts/evaluate.py",
    "scripts/evaluate_loss.py",
    "evaluation/smoke_evaluate_test.py",
):
    image = image.add_local_file(
        ROOT / source,
        remote_path=f"{WORKSPACE}/{source}",
    )


full_image = image.add_local_file(
    ROOT / "evaluation/evaluate.py", remote_path=f"{WORKSPACE}/evaluation/evaluate.py"
)


@app.function(image=image, gpu="L4", cpu=2, memory=4096, timeout=1800, volumes={VOL_MOUNT: volume})
def smoke_test(checkpoint: str = "") -> None:
    """Exercise both evaluators with the synthetic fixture or a trusted volume checkpoint."""
    out_dir = f"{VOL_MOUNT}/smoke/{modal.current_function_call_id()}"
    cmd = [sys.executable, "-u", "evaluation/smoke_evaluate_test.py", "--out-dir", out_dir]
    if checkpoint:
        cmd.extend(["--checkpoint", checkpoint])
    subprocess.run(cmd, cwd=WORKSPACE, check=True)
    volume.commit()


@app.local_entrypoint()
def main(checkpoint: str = "") -> None:
    """Run the smoke test, optionally with a trusted checkpoint on the volume."""
    smoke_test.remote(checkpoint=checkpoint)


@app.function(image=full_image, gpu="L4", cpu=2, memory=4096, timeout=43200, volumes={VOL_MOUNT: volume})
def full_evaluation(run_names: str = "") -> None:
    """Evaluate RUN_NAMES in one GPU job, or pass a space-separated list of runs."""
    reports = Path(VOL_MOUNT) / "evaluation" / modal.current_function_call_id()
    reports.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", "evaluation/evaluate.py",
        "--runs-dir", f"{VOL_MOUNT}/runs", "--out-dir", str(reports),
    ]
    if run_names:
        cmd.extend(["--run-names", *run_names.split()])

    log_path = reports / "evaluation.log"
    print(f"Reports and log: miniple-storage:/evaluation/{reports.name}/", flush=True)
    try:
        with log_path.open("a", encoding="utf-8") as log, subprocess.Popen(
            cmd, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, cmd)
    finally:
        volume.commit()
