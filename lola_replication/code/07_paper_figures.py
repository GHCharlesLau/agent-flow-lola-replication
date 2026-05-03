"""
07_paper_figures.py — Generate additional figures for the paper.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
setup = import_module("00_setup")
OUTPUT_FIGURES = setup.OUTPUT_FIGURES
OUTPUT_TABLES = setup.OUTPUT_TABLES
DATA_PROCESSED = setup.DATA_PROCESSED

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

PAPER_FIGURES = os.path.join(OUTPUT_FIGURES, "paper")

# ═══════════════════════════════════════════════════════════════════
# Figure 1: LOLA Advantage Trend (% improvement vs tau)
# ═══════════════════════════════════════════════════════════════════
with open(os.path.join(DATA_PROCESSED, "phase5_results.json")) as f:
    p5 = json.load(f)

tau_vals = [r["tau"] for r in p5["table7"]]
vs_ucb = [float(r["LOLA_vs_ucb"].replace("%", "").replace("*", "")) for r in p5["table7"]]
vs_llm = [float(r["LOLA_vs_pure_llm"].replace("%", "").replace("*", "")) for r in p5["table7"]]
vs_ec = [float(r["LOLA_vs_ec"].replace("%", "").replace("*", "")) for r in p5["table7"]]

paper_ucb = [r["paper_vs_ucb"] for r in p5["table7"]]
paper_ec = [r["paper_vs_ec"] for r in p5["table7"]]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(tau_vals, vs_ucb, "o-", color="#e74c3c", linewidth=2, markersize=6, label="LOLA vs UCB (ours)")
ax.plot(tau_vals, vs_ec, "s-", color="#f39c12", linewidth=2, markersize=6, label="LOLA vs E&C (ours)")
ax.plot(tau_vals, vs_llm, "^-", color="#3498db", linewidth=2, markersize=6, label="LOLA vs Pure LLM (ours)")
ax.plot(tau_vals, paper_ucb, "o--", color="#e74c3c", linewidth=1, alpha=0.5, label="LOLA vs UCB (paper)")
ax.plot(tau_vals, paper_ec, "s--", color="#f39c12", linewidth=1, alpha=0.5, label="LOLA vs E&C (paper)")

ax.set_xlabel("Budget per arm (τ)", fontsize=12)
ax.set_ylabel("LOLA Improvement (%)", fontsize=12)
ax.set_title("LOLA Improvement over Baselines by Budget Level", fontsize=13)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xticks(tau_vals)

plt.tight_layout()
fig.savefig(os.path.join(PAPER_FIGURES, "lola_advantage_trend.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: lola_advantage_trend.png")


# ═══════════════════════════════════════════════════════════════════
# Figure 2: Hyperparameter Heatmap (alpha x n_max)
# ═══════════════════════════════════════════════════════════════════
hp_df = pd.read_csv(os.path.join(OUTPUT_TABLES, "hyperparameter_tuning.csv"))
print(f"HP tuning data: {len(hp_df)} rows, columns: {list(hp_df.columns)}")

# Check for the right columns
print(hp_df.head())

# Try to create heatmap from the tuning results
# Group by (alpha, n_max) and average reward
if "alpha" in hp_df.columns and "n_max" in hp_df.columns:
    pivot = hp_df.groupby(["alpha", "n_max"]).agg(
        avg_reward=("avg_reward", "mean")
    ).reset_index()
    pivot_pivot = pivot.pivot(index="alpha", columns="n_max", values="avg_reward")

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot_pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot_pivot.columns)))
    ax.set_xticklabels(pivot_pivot.columns)
    ax.set_yticks(range(len(pivot_pivot.index)))
    ax.set_yticklabels(pivot_pivot.index)
    ax.set_xlabel("n_max (pseudo-samples)", fontsize=12)
    ax.set_ylabel("α (exploration)", fontsize=12)
    ax.set_title("LOLA Reward: α × n_max Hyperparameter Grid (τ=200)", fontsize=13)
    plt.colorbar(im, ax=ax, label="Average Reward")

    # Annotate cells
    for i in range(len(pivot_pivot.index)):
        for j in range(len(pivot_pivot.columns)):
            val = pivot_pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(PAPER_FIGURES, "hyperparameter_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: hyperparameter_heatmap.png")
else:
    print("Cannot create heatmap: missing alpha/n_max columns")

print("\nDone. All paper figures generated.")
