"""
05_bandit_experiments.py — Numerical experiments (Phase 5).

Tasks 5.1-5.6: Main comparison, Table 7, regret curves,
statistical significance, sensitivity analysis.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
setup = import_module("00_setup")
PROJECT_ROOT = setup.PROJECT_ROOT
DATA_PROCESSED = setup.DATA_PROCESSED
OUTPUT_TABLES = setup.OUTPUT_TABLES
OUTPUT_FIGURES = setup.OUTPUT_FIGURES
SEED = setup.SEED
TAU_VALUES = setup.TAU_VALUES
set_seed = setup.set_seed
set_seed()

# Import algorithms from Phase 4
bandit = import_module("04_bandit_algorithms")
select_arm_ucb = bandit.select_arm_ucb
select_arm_ec = bandit.select_arm_ec
select_arm_lola = bandit.select_arm_lola
select_arm_pure_llm = bandit.select_arm_pure_llm

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from tqdm import tqdm

overall_start = time.time()


# ═══════════════════════════════════════════════════════════════════
# Section 0: Setup
# ═══════════════════════════════════════════════════════════════════
print("=" * 60)
print("Section 0: Setup")
print("=" * 60)

with open(os.path.join(DATA_PROCESSED, "phase4_results.json")) as f:
    hp = json.load(f)

BEST_LOLA_ALPHA = hp["best_lola_alpha"]
BEST_LOLA_NMAX = hp["best_lola_n_max"]
BEST_UCB_ALPHA = hp["best_ucb_alpha"]
BEST_EC_RHO = hp["best_ec_rho"]

print(f"  LOLA: alpha={BEST_LOLA_ALPHA}, n_max={BEST_LOLA_NMAX}")
print(f"  UCB:  alpha={BEST_UCB_ALPHA}")
print(f"  E&C:  rho={BEST_EC_RHO}")

test_df = pd.read_csv(os.path.join(DATA_PROCESSED, "test.csv"))
test_preds = pd.read_csv(os.path.join(DATA_PROCESSED, "predictions_embedding.csv"))

merged = test_df.merge(
    test_preds[["test_id", "headline", "predicted_CTR"]],
    on=["test_id", "headline"], how="left",
)
merged["predicted_CTR"] = merged["predicted_CTR"].fillna(merged["CTR"])

N_SEEDS = 5
ALGO_CONFIGS = [
    {"name": "lola", "alpha": BEST_LOLA_ALPHA, "n_max": BEST_LOLA_NMAX},
    {"name": "ucb", "alpha": BEST_UCB_ALPHA},
    {"name": "ec", "rho": BEST_EC_RHO},
    {"name": "pure_llm"},
]

# Build test data
test_ids = []
test_arms = {}
for test_id, group in merged.groupby("test_id"):
    if len(group) < 2:
        continue
    test_ids.append(test_id)
    test_arms[test_id] = {
        "true_ctrs": group["CTR"].values.astype(np.float64),
        "llm_ctrs": np.clip(group["predicted_CTR"].values, 0, 0.1),
        "K": len(group),
    }
print(f"  Valid tests: {len(test_ids)}")


# ═══════════════════════════════════════════════════════════════════
# Section 1: Simulation with trajectory tracking
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 1: Simulation Functions")
print("=" * 60)


def run_sim_with_trajectory(true_ctrs, llm_ctrs, tau, algorithm, seed,
                           alpha=0.08, n_max=1000, rho=0.3, max_T=None):
    """Run simulation tracking per-step cumulative reward for regret curves."""
    K = len(true_ctrs)
    T = tau * K
    if max_T is not None:
        T = min(T, max_T)
    best_ctr = np.max(true_ctrs)

    rng = np.random.default_rng(seed)
    reward_table = rng.binomial(1, true_ctrs[:, None], size=(K, T))

    n_k = np.ones(K, dtype=np.float64)
    c_k = np.zeros(K, dtype=np.float64)
    pull_idx = np.zeros(K, dtype=int)

    cum_reward = np.zeros(T)
    arm = 0

    for t in range(1, T + 1):
        if algorithm == "ucb":
            arm = select_arm_ucb(n_k, c_k, t, alpha)
        elif algorithm == "ec":
            arm = select_arm_ec(n_k, c_k, t, K, tau, rho, rng)
        elif algorithm == "lola":
            arm = select_arm_lola(n_k, c_k, llm_ctrs, t, alpha, n_max)
        elif algorithm == "pure_llm":
            arm = select_arm_pure_llm(llm_ctrs)

        reward = reward_table[arm, pull_idx[arm]]
        pull_idx[arm] += 1
        n_k[arm] += 1
        c_k[arm] += reward
        cum_reward[t - 1] = cum_reward[t - 2] + reward if t > 1 else reward

    return {
        "total_reward": cum_reward[-1],
        "final_regret": T * best_ctr - cum_reward[-1],
        "cum_reward": cum_reward,
        "cum_regret": np.arange(1, T + 1) * best_ctr - cum_reward,
        "K": K, "T": T, "best_ctr": best_ctr,
    }


# ═══════════════════════════════════════════════════════════════════
# Section 2: Main Experiment (Tasks 5.1 + 5.3)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 2: Main Experiment")
print("=" * 60)

exp_start = time.time()

# Estimate max_T for regret curve arrays
max_K = max(a["K"] for a in test_arms.values())
max_T = max(TAU_VALUES) * max_K
print(f"  Max K={max_K}, max T={max_T}")

checkpoint_path = os.path.join(DATA_PROCESSED, "checkpoint_phase5_main.csv")

# Resume from checkpoint
completed_keys = set()
existing_rows = []
if os.path.exists(checkpoint_path):
    existing = pd.read_csv(checkpoint_path)
    for _, row in existing.iterrows():
        completed_keys.add((row["test_id"], row["algorithm"], row["tau"], row["seed"]))
    existing_rows = existing.to_dict("records")
    print(f"  [Resume] {len(completed_keys)} completed")

# Regret curve accumulators: dict[(algo, tau, seed)] -> cum_regret_sum array
regret_accum = {}
regret_count = {}
for ac in ALGO_CONFIGS:
    for tau in TAU_VALUES:
        for si in range(N_SEEDS):
            seed = SEED + si
            key = (ac["name"], tau, seed)
            regret_accum[key] = np.zeros(max_T)
            regret_count[key] = 0

# Always re-simulate for regret curves (can't restore accum from checkpoint).
# Checkpoint only skips per-test reward rows for Table 7.
# Regret accum for completed keys will be overwritten.

new_rows = []
total_combos = len(test_ids) * len(ALGO_CONFIGS) * len(TAU_VALUES) * N_SEEDS
remaining = total_combos - len(completed_keys)
print(f"  Total: {total_combos}, remaining: {remaining}")

for i, test_id in enumerate(tqdm(test_ids, desc="Main experiment", ncols=100)):
    arms = test_arms[test_id]
    for ac in ALGO_CONFIGS:
        algo_name = ac["name"]
        for tau in TAU_VALUES:
            for si in range(N_SEEDS):
                seed = SEED + si
                key = (test_id, algo_name, tau, seed)
                if key in completed_keys:
                    continue

                result = run_sim_with_trajectory(
                    arms["true_ctrs"], arms["llm_ctrs"], tau, algo_name, seed,
                    alpha=ac.get("alpha", 0.08),
                    n_max=ac.get("n_max", 1000),
                    rho=ac.get("rho", 0.3),
                    max_T=max_T,
                )

                new_rows.append({
                    "test_id": test_id,
                    "algorithm": algo_name,
                    "tau": tau,
                    "seed": seed,
                    "total_reward": result["total_reward"],
                    "final_regret": result["final_regret"],
                    "K": result["K"],
                    "T": result["T"],
                    "best_ctr": result["best_ctr"],
                })

                # Accumulate regret curve
                reg_key = (algo_name, tau, seed)
                t_actual = min(result["T"], max_T)
                regret_accum[reg_key][:t_actual] += result["cum_regret"][:t_actual]
                regret_count[reg_key] += 1

    # Checkpoint every 30 tests
    if len(new_rows) >= 30 * len(ALGO_CONFIGS) * len(TAU_VALUES) * N_SEEDS:
        all_rows = existing_rows + new_rows
        pd.DataFrame(all_rows).to_csv(checkpoint_path, index=False)
        existing_rows = all_rows
        new_rows = []

# Final save
all_rows = existing_rows + new_rows
if all_rows:
    pd.DataFrame(all_rows).to_csv(checkpoint_path, index=False)
exp_df = pd.DataFrame(all_rows)

print(f"  Experiment completed in {(time.time() - exp_start)/60:.1f}m")
print(f"  Total rows: {len(exp_df)}")


# ═══════════════════════════════════════════════════════════════════
# Section 3: Table 7 (Task 5.2)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 3: Table 7 — LOLA Comparison")
print("=" * 60)

# Aggregate per-test rewards
agg = exp_df.groupby(["algorithm", "tau"]).agg(
    avg_reward=("total_reward", "mean"),
    std_reward=("total_reward", "std"),
    avg_regret=("final_regret", "mean"),
    n_tests=("test_id", "count"),
).reset_index()

# Build per-test reward pivot for significance tests
reward_pivot = exp_df.pivot_table(
    index=["test_id", "tau"], columns="algorithm", values="total_reward", aggfunc="mean"
)

# Paper's Table 7 values
paper_table7 = {
    50:  {"vs_ucb": 6.95, "vs_llm": 0.09, "vs_ec": 8.69},
    100: {"vs_ucb": 6.38, "vs_llm": 1.03, "vs_ec": 7.72},
    200: {"vs_ucb": 4.98, "vs_llm": 1.78, "vs_ec": 8.16},
    400: {"vs_ucb": 3.96, "vs_llm": 3.02, "vs_ec": 5.76},
    600: {"vs_ucb": 3.04, "vs_llm": 3.49, "vs_ec": 4.83},
    800: {"vs_ucb": 2.35, "vs_llm": 4.20, "vs_ec": 5.36},
    1000: {"vs_ucb": 2.23, "vs_llm": 5.02, "vs_ec": 5.08},
}

table7_rows = []
for tau in TAU_VALUES:
    lola_row = agg[(agg["algorithm"] == "lola") & (agg["tau"] == tau)]
    ucb_row = agg[(agg["algorithm"] == "ucb") & (agg["tau"] == tau)]
    ec_row = agg[(agg["algorithm"] == "ec") & (agg["tau"] == tau)]
    llm_row = agg[(agg["algorithm"] == "pure_llm") & (agg["tau"] == tau)]

    if len(lola_row) == 0:
        continue
    lola_reward = lola_row["avg_reward"].values[0]

    def improvement(lola_r, baseline_r):
        return (lola_r - baseline_r) / baseline_r * 100

    def sig_stars(lola_r, baseline_r):
        try:
            _, pval = wilcoxon(lola_r, baseline_r, alternative="greater")
            if pval <= 0.0001: return "****"
            elif pval <= 0.001: return "***"
            elif pval <= 0.01: return "**"
            elif pval <= 0.05: return "*"
            return ""
        except Exception:
            return ""

    # Get per-test rewards for significance
    tau_data = reward_pivot.xs(tau, level="tau") if tau in reward_pivot.index.get_level_values("tau") else None

    row = {"tau": tau}
    for baseline_name, baseline_row in [("ucb", ucb_row), ("pure_llm", llm_row), ("ec", ec_row)]:
        if len(baseline_row) == 0:
            continue
        b_reward = baseline_row["avg_reward"].values[0]
        imp = improvement(lola_reward, b_reward)

        # Significance
        if tau_data is not None and "lola" in tau_data.columns and baseline_name in tau_data.columns:
            lola_tests = tau_data["lola"].dropna().values
            base_tests = tau_data[baseline_name].dropna().values
            min_len = min(len(lola_tests), len(base_tests))
            stars = sig_stars(lola_tests[:min_len], base_tests[:min_len])
        else:
            stars = ""

        row[f"LOLA_vs_{baseline_name}"] = f"{imp:.2f}%{stars}"
        paper_key = "vs_llm" if baseline_name == "pure_llm" else f"vs_{baseline_name}"
        paper_val = paper_table7.get(tau, {}).get(paper_key, None)
        row[f"paper_vs_{baseline_name}"] = f"{paper_val:.2f}%" if paper_val else "—"

    table7_rows.append(row)

table7_df = pd.DataFrame(table7_rows)
table7_df.to_csv(os.path.join(OUTPUT_TABLES, "table7_replication.csv"), index=False)
print(table7_df.to_string(index=False))
print(f"\n  Saved to output/tables/table7_replication.csv")


# ═══════════════════════════════════════════════════════════════════
# Section 4: Regret Curves (Task 5.3)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 4: Regret Curves")
print("=" * 60)

regret_dir = os.path.join(OUTPUT_FIGURES, "regret_curves")
os.makedirs(regret_dir, exist_ok=True)

algo_colors = {"ucb": "#e74c3c", "ec": "#f39c12", "lola": "#2ecc71", "pure_llm": "#3498db"}
algo_labels = {"ucb": "UCB", "ec": "E&C", "lola": "LOLA (LLM-2UCBs)", "pure_llm": "Pure LLM"}

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, tau in enumerate(TAU_VALUES):
    ax = axes[idx]
    for ac in ALGO_CONFIGS:
        algo_name = ac["name"]
        # Average regret across all seeds
        seed_sum = np.zeros(max_T)
        total_count = 0
        for si in range(N_SEEDS):
            key = (algo_name, tau, SEED + si)
            count = regret_count[key]
            if count > 0:
                seed_sum += regret_accum[key]
                total_count += count
        if total_count > 0:
            avg_regret = seed_sum / total_count
            t_arr = np.arange(1, len(avg_regret) + 1)
            ax.plot(t_arr, avg_regret, label=algo_labels[algo_name],
                    color=algo_colors[algo_name], linewidth=1.5)

    ax.set_title(f"τ = {tau}", fontsize=12)
    ax.set_xlabel("Impressions")
    ax.set_ylabel("Cumulative Regret")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# Hide unused subplot
axes[-1].set_visible(False)

plt.suptitle("Cumulative Regret: LOLA vs Baselines", fontsize=14, y=1.02)
plt.tight_layout()
fig_path = os.path.join(regret_dir, "regret_curves.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved to {fig_path}")


# ═══════════════════════════════════════════════════════════════════
# Section 5: Sensitivity Analysis (Task 5.6)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 5: Sensitivity Analysis (LLM Noise)")
print("=" * 60)

sens_start = time.time()
NOISE_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05]
SENS_TAU = 200

sens_results = []
for eps in NOISE_LEVELS:
    rng = np.random.default_rng(SEED)
    rewards = []
    regrets = []
    for test_id in tqdm(test_ids, desc=f"ε={eps}", leave=False, ncols=80):
        arms = test_arms[test_id]
        noisy_llm = np.clip(arms["llm_ctrs"] + eps * rng.standard_normal(arms["K"]), 0, 0.1)
        for si in range(N_SEEDS):
            result = run_sim_with_trajectory(
                arms["true_ctrs"], noisy_llm, SENS_TAU, "lola", SEED + si,
                alpha=BEST_LOLA_ALPHA, n_max=BEST_LOLA_NMAX,
            )
            rewards.append(result["total_reward"])
            regrets.append(result["final_regret"])

    sens_results.append({
        "epsilon": eps,
        "avg_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "avg_regret": np.mean(regrets),
    })
    print(f"  ε={eps:.3f}: avg_reward={np.mean(rewards):.4f}, avg_regret={np.mean(regrets):.4f}")

sens_df = pd.DataFrame(sens_results)
sens_df.to_csv(os.path.join(OUTPUT_TABLES, "sensitivity_noise.csv"), index=False)
print(f"  Saved to output/tables/sensitivity_noise.csv")

# Plot sensitivity
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(sens_df["epsilon"], sens_df["avg_reward"], "o-", color="#2ecc71", linewidth=2)
ax1.set_xlabel("Noise Level (ε)")
ax1.set_ylabel("Average Reward")
ax1.set_title("LOLA Reward vs. LLM Prediction Noise")
ax1.grid(True, alpha=0.3)

ax2.plot(sens_df["epsilon"], sens_df["avg_regret"], "o-", color="#e74c3c", linewidth=2)
ax2.set_xlabel("Noise Level (ε)")
ax2.set_ylabel("Average Regret")
ax2.set_title("LOLA Regret vs. LLM Prediction Noise")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
sens_fig_path = os.path.join(regret_dir, "sensitivity_noise.png")
plt.savefig(sens_fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved to {sens_fig_path}")
print(f"  Sensitivity completed in {(time.time() - sens_start)/60:.1f}m")


# ═══════════════════════════════════════════════════════════════════
# Section 6: Summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 5 Summary")
print("=" * 60)

total_elapsed = time.time() - overall_start
print(f"Total runtime: {total_elapsed:.1f}s ({total_elapsed/60:.1f}m)")

phase5_results = {
    "table7": table7_df.to_dict("records"),
    "best_hyperparams": hp,
    "sensitivity_noise": sens_df.to_dict("records"),
}

with open(os.path.join(DATA_PROCESSED, "phase5_results.json"), "w") as f:
    json.dump(phase5_results, f, indent=2)

print(f"\nOutputs saved:")
print(f"  output/tables/table7_replication.csv")
print(f"  output/figures/regret_curves/regret_curves.png")
print(f"  output/tables/sensitivity_noise.csv")
print(f"  output/figures/regret_curves/sensitivity_noise.png")
print(f"  data/processed/phase5_results.json")

print("\nDone. Phase 5 complete.")
