# Phase 2, step 3: compare A, B and C.
#
#   results/bits_per_char.png   bits per character on the three test texts, while training
#   + a table: before training and at the end
#
# Run from scripts/5, after copying results/ back from the pod:  python -X utf8 3_plot.py

import matplotlib.pyplot as plt
import pandas as pd

RUNS = {"A": ("A: original", "grey"), "B": ("B: frequency 4k", "#257de0"), "C": ("C: morphology 16k", "#f47230")}
TESTS = {
    "bpc_fineweb_lt": "Lithuanian web text (FineWeb-2)",
    "bpc_flores_lt": "Lithuanian sentences (FLORES)",
    "bpc_flores_en": "English sentences (FLORES)",
}
SHARES = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]

results = pd.concat([pd.read_csv(f"results/{run}.csv") for run in RUNS])

# %% 1. Figure: bits per character against the share of the training text read
# (before training, B and C are much worse - their new tokens are untrained - so step 0 is in the table only)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (column, title) in zip(axes, TESTS.items()):
    for run, (label, color) in RUNS.items():
        part = results[(results.run == run) & (results.step > 0)]
        ax.plot(part.text_read, part[column], marker="o", color=color, label=label)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(SHARES, ["1/16", "1/8", "1/4", "1/2", "all"])
    ax.set_title(title)
    ax.set_xlabel("training text read")
    ax.set_ylabel("bits per character (lower = better)")
    ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout()
plt.savefig("results/bits_per_char.png", dpi=150)

# %% 2. Table: before training and at the end
columns = ["run", "tokens_read", "train_hours"] + list(TESTS)
print("before training:")
print(results[results.step == 0][["run"] + list(TESTS)].round(3).to_string(index=False))
print("\nat the end:")
print(results.groupby("run").last().reset_index()[columns].round(3).to_string(index=False))
