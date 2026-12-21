import csv, json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
RUNS = {path.parent.name: path.parent for path in sorted(RUNS_DIR.glob("*/metrics.jsonl"))
        if not path.parent.name.startswith("pilot_")}
STAGE1, TOTAL, TOK_PER_STEP = 12817, 18310, 163840
EXPECTED = {"linear": (0.75, 0.50, 0.25), "cosine": (0.854, 0.50, 0.146), "sqrt": (0.50, 0.293, 0.134)}

def load(path):
    rows = []
    log_path = Path(path) / "metrics.jsonl"
    with log_path.open("rb") as stream:
        for line in stream:
            try:
                rows.append(json.loads(line.decode("utf-8")))
            except json.JSONDecodeError:
                continue
            except UnicodeDecodeError:
                if not rows or rows[-1]["event"] != "complete":
                    raise
                print(f"{log_path}: ignored non-UTF-8 data after the completion event",
                      file=sys.stderr)
                break
    return rows

curves = {}
for name, path in RUNS.items():
    rows = load(path)
    starts = [r for r in rows if r["event"] == "start"]
    if not starts:
        print(f"Skipping {path}: missing start event")
        continue
    args = starts[-1]["args"]
    # A resumed run may log a step twice; keep the last validation.
    curves[name] = {r["step"]: r["loss"] for r in rows if r["event"] == "validation"}
    if not curves[name]:
        print(f"Skipping {path}: no validation events")
        del curves[name]
        continue
    if starts[-1]["schedule"]["tokens_per_step"] != TOK_PER_STEP:
        raise ValueError(f"{path}: tokens per step are incompatible with this comparison")
    print(f"\n=== {name} ({path}) ===")
    print("start events:", len(starts), "(>1 = resumed run)")
    print("resumed from:", starts[-1].get("resume"), "| started at step:", starts[-1]["step"])
    print("decay_shape:", args.get("decay_shape", "(absent = original linear schedule)"))
    print("micro-batch x accumulation:", args["micro_batch"], "x", args["grad_accum"])
    print("completed:", any(r["event"] == "complete" for r in rows))
    print("first/last validation step:", min(curves[name]), "/", max(curves[name]))
    train = [r for r in rows if r["event"] == "train" and r["step"] >= STAGE1]
    if train:
        peak = args["lr"]
        out = []
        for f in (0.25, 0.5, 0.75):
            target = STAGE1 + f * (TOTAL - STAGE1)
            r = min(train, key=lambda x: abs(x["step"] - target))
            out.append(round(r["lr"] / peak, 3))
        print("LR/peak at 25%, 50%, 75% of cooldown:", out)
print("\nExpected: linear 0.75/0.5/0.25 | cosine 0.854/0.5/0.146 | sqrt 0.5/0.293/0.134")

# Comparison table
names = list(curves)
if not names:
    raise SystemExit(f"No validation curves found in {RUNS_DIR}")
steps = sorted(s for s in set().union(*(set(c) for c in curves.values()))
               if s >= STAGE1 and (s % 1000 == 0 or s == TOTAL))
print("\nstep   | " + " | ".join(names))
for s in steps:
    vals = [f"{curves[n][s]:.4f}" if s in curves[n] else "—" for n in names]
    print(f"{s:6d} | " + " | ".join(vals))

# Complete CSV and plot
all_steps = sorted(set().union(*[set(c) for c in curves.values()]))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
with (OUTPUT_DIR / "comparison.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "tokens"] + names)
    for s in all_steps:
        w.writerow([s, s * TOK_PER_STEP] + [curves[n].get(s, "") for n in names])

group_count = min(3, len(names))
group_size, extra_runs = divmod(len(names), group_count)
groups = []
start = 0
for index in range(group_count):
    stop = start + group_size + (index < extra_runs)
    groups.append(names[start:stop])
    start = stop
fig, axes = plt.subplots(len(groups), 2, figsize=(13, 4.5 * len(groups)),
                         layout="constrained", squeeze=False)
for group, row in zip(groups, axes):
    for ax, zoom in zip(row, (False, True)):
        for n in group:
            pts = [(s, l) for s, l in sorted(curves[n].items()) if not zoom or s >= STAGE1]
            ax.plot([s * TOK_PER_STEP / 1e9 for s, _ in pts], [l for _, l in pts], marker=".", linewidth=1, label=n)
        if zoom:
            final_values = [(curves[n][TOTAL], n) for n in group if TOTAL in curves[n]]
            if final_values:
                loss, _ = min(final_values)
                ax.annotate(f"{loss:.2f} nats",
                            xy=(TOTAL * TOK_PER_STEP / 1e9, loss),
                            xytext=(8, 0), textcoords="offset points", ha="left",
                            va="center", annotation_clip=False)
        ax.axvline(STAGE1 * TOK_PER_STEP / 1e9, color="gray", linestyle="--", alpha=.6)
        ax.set(xlabel="Tokens (billions)", ylabel="Validation CE (nats)",
               title="Full curve" if not zoom else "Cooldown zoom")
        ax.grid(alpha=.25)
        ax.legend()
fig.savefig(OUTPUT_DIR / "comparison.png", dpi=150)
print(f"\nSaved {OUTPUT_DIR / 'comparison.csv'} and {OUTPUT_DIR / 'comparison.png'}")
