# Evaluation on Modal

Run these commands from the repository root in a terminal signed in to Modal.

## Smoke test

The synthetic smoke test passed on an L4 in the original repository and environment. The reorganized evaluation workflow has not yet been verified. After changes, run the smoke test and check for `PASS: both evaluators completed`.


```bash
modal run evaluation/modal_smoke.py
```

## Current runs

The current list is `cooldown_cosine`, `cooldown_sqrt`, `pilot_5070ti`, `track_a_control`, and `track_a_full_softmax`. I’ll stage each selected `final_l3_mix.pt` in the `miniple-storage` Modal Volume at `runs/<run_name>/final_l3_mix.pt`. I’ll reuse matching checkpoints already on the volume. For example, I’ll check `track_a_control` and upload its final checkpoint if it’s missing.

```bash
modal volume ls miniple-storage runs/track_a_control
modal volume put miniple-storage runs/track_a_control/final_l3_mix.pt runs/track_a_control/final_l3_mix.pt
```

I’ll launch one detached job with a 12-hour timeout and wait for it to start before closing the terminal.

```bash
modal run --detach evaluation/modal_evaluate.py::full_evaluation
```

The job evaluates the five checkpoints in `RUN_NAMES` sequentially on one L4. For each checkpoint, it measures full-vocabulary next-token loss on the 128 frozen sequences of 2,048 tokens and runs the full four-task zero-shot benchmark. [Evaluation protocol](../docs/PROTOCOL.md)

## Future runs and outputs

I’ll use the same command with `--run-names` and a quoted, space-separated list of new run names. Each batch saves `evaluation.log` and two JSON reports per run, `<run_name>_validation_check.json` and `<run_name>_evaluation.json`, under `evaluation/<call_id>/` on `miniple-storage`.

I’ll use the Modal browser dashboard to download the results and check for both reports per run, as described in step 5 below. If the batch stops on an error, I’ll use the log to diagnose it and select only the unfinished runs for the next job.

## Why split the work this way?

The smoke test validates the environment and scoring pipeline with a small synthetic checkpoint. Full evaluation produces comparable scores for the actual checkpoints. Processing one checkpoint at a time keeps GPU memory tied to a single model while one detached job handles the whole overnight batch. Per-run reports make it easy to compare results and retry selected checkpoints.

## TL;DR

1. Edit `RUN_NAMES` in [evaluate.py](evaluate.py) with the folder names under `runs/` you want to score, 30% and 100% runs are handled identically. List each selected run’s folder so the job loads its own `final_l3_mix.pt`.
2. Run this upload loop from the repository root. Remove any run names whose matching final checkpoints are already on the volume. Wait for all uploads to succeed before launching the job.

   ```bash
   for run in cooldown_cosine cooldown_sqrt pilot_5070ti track_a_control track_a_full_softmax; do
     checkpoint="runs/$run/final_l3_mix.pt"
     modal volume put miniple-storage "$checkpoint" "$checkpoint" || break
   done
   ```
3. Once all selected checkpoints are on the volume, launch the overnight job from the repository root.

   ```bash
   modal run --detach evaluation/modal_evaluate.py::full_evaluation
   ```
4. Wait until Modal logs the first `RUN_NAME: scripts/evaluate_loss.py` line. The detached job is running on Modal, so you can close the terminal and turn off your PC.
5. After the job finishes, use the Modal dashboard in your browser:
   - Check the app’s **Function Calls** or **Logs** for the job’s final status and the `CALL_ID` printed in its reports path.
   - Open **Storage**, select the `miniple-storage` volume, then open **Files** → `evaluation` → `CALL_ID`. This is the volume’s file browser, not the function’s **Files** tab.
   - Download `evaluation.log` and both JSON reports for each selected run individually, then verify them locally.
   - To free space after verifying the results, run the command below in your terminal for each uploaded checkpoint you no longer need, replacing `RUN_NAME` with its folder name. This removes only the Modal copy; your local checkpoint remains in `runs/`.

     ```bash
     modal volume rm miniple-storage runs/RUN_NAME/final_l3_mix.pt
     ```
