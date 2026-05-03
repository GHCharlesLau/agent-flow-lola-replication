"""
04_bandit_algorithms.py — Bandit algorithms and simulation framework.

Phase 4: Implements UCB, Explore-and-Commit, LLM-2UCBs (LOLA), and Pure LLM.
Includes simulation engine and hyperparameter tuning on validation set.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
setup = import_module("00_setup")
PROJECT_ROOT = setup.PROJECT_ROOT
DATA_PROCESSED = setup.DATA_PROCESSED
OUTPUT_TABLES = setup.OUTPUT_TABLES
SEED = setup.SEED
set_seed = setup.set_seed
ALPHA_GRID = setup.ALPHA_GRID
N_MAX_GRID = setup.N_MAX_GRID
EC_RHO_GRID = setup.EC_RHO_GRID
ALPHA_DEFAULT = setup.ALPHA_DEFAULT
N_MAX_DEFAULT = setup.N_MAX_DEFAULT
EC_RHO_DEFAULT = setup.EC_RHO_DEFAULT
set_seed()

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from joblib import Parallel, delayed

overall_start = time.time()


# ═══════════════════════════════════════════════════════════════════
# Section 0: Generate validation set predictions (if missing)
# ═══════════════════════════════════════════════════════════════════
print("=" * 60)
print("Section 0: Validation Set Predictions")
print("=" * 60)

val_pred_path = os.path.join(DATA_PROCESSED, "predictions_embedding_val.csv")

if os.path.exists(val_pred_path):
    print(f"  Found existing: {val_pred_path}")
else:
    print("  Generating embedding predictions for validation set...")
    print("  (Retraining Ridge model on training data)")

    emb_path = os.path.join(DATA_PROCESSED, "embeddings_text_embedding_3_large_256d.npy")
    train_df = pd.read_csv(os.path.join(DATA_PROCESSED, "train.csv"))
    val_df_full = pd.read_csv(os.path.join(DATA_PROCESSED, "val.csv"))

    all_headlines = pd.concat([train_df["headline"], val_df_full["headline"]]).unique()
    all_embeddings = np.load(emb_path)
    headline_to_emb = {h: all_embeddings[i] for i, h in enumerate(all_headlines)}

    train_emb = np.array([headline_to_emb.get(h, np.zeros(256)) for h in train_df["headline"]])
    train_ctr = train_df["CTR"].values
    val_emb = np.array([headline_to_emb.get(h, np.zeros(256)) for h in val_df_full["headline"]])

    scaler = StandardScaler()
    train_emb_scaled = scaler.fit_transform(train_emb)
    val_emb_scaled = scaler.transform(val_emb)

    best_alpha = ALPHA_DEFAULT
    best_val_acc = 0
    test_df_for_tune = pd.read_csv(os.path.join(DATA_PROCESSED, "test.csv"))
    test_emb = np.array([headline_to_emb.get(h, np.zeros(256)) for h in test_df_for_tune["headline"]])
    test_emb_scaled = scaler.transform(test_emb)

    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        m = Ridge(alpha=alpha)
        m.fit(train_emb_scaled, train_ctr)
        val_pred_check = m.predict(val_emb_scaled)
        val_check = val_df_full.copy()
        val_check["predicted_CTR"] = val_pred_check
        acc = 0
        tot = 0
        for tid, g in val_check.groupby("test_id"):
            if len(g) < 2:
                continue
            if g.loc[g["CTR"].idxmax(), "headline"] == g.loc[g["predicted_CTR"].idxmax(), "headline"]:
                acc += 1
            tot += 1
        if tot > 0 and acc / tot > best_val_acc:
            best_val_acc = acc / tot
            best_alpha = alpha

    print(f"  Best Ridge alpha: {best_alpha}")

    final_model = Ridge(alpha=best_alpha)
    final_model.fit(train_emb_scaled, train_ctr)
    val_pred = final_model.predict(val_emb_scaled)
    val_out = val_df_full.copy()
    val_out["predicted_CTR"] = val_pred
    val_out.to_csv(val_pred_path, index=False)
    print(f"  Saved: {val_pred_path}")


# ═══════════════════════════════════════════════════════════════════
# Section 1: Algorithm Functions
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 1: Algorithm Functions")
print("=" * 60)


def select_arm_ucb(n_k, c_k, t, alpha):
    """Standard UCB1: U_k = p_bar_k + alpha * sqrt(log(t) / n_k)."""
    p_bar = c_k / n_k
    ucb_values = p_bar + alpha * np.sqrt(np.log(t) / n_k)
    return int(np.argmax(ucb_values))


def select_arm_ec(n_k, c_k, t, K, tau, rho, rng):
    """Explore-and-Commit: random exploration then commit to best."""
    budget = int(rho * K * tau)
    if t <= budget:
        return int(rng.integers(0, K))
    p_bar = c_k / n_k
    return int(np.argmax(p_bar))


def select_arm_lola(n_k, c_k, llm_ctrs, t, alpha, n_max):
    """LLM-2UCBs (Algorithm 1): min{U_k^1, U_k^2}."""
    p_bar_emp = c_k / n_k

    # UCB1: standard
    u_k_1 = p_bar_emp + alpha * np.sqrt(np.log(t) / n_k)

    # UCB2: LLM-augmented (LLM prediction as n_max pseudo-samples)
    p_bar_llm = (c_k + llm_ctrs * n_max) / (n_k + n_max)
    u_k_2 = p_bar_llm + alpha * np.sqrt(np.log(t) / (n_k + n_max))

    # Conservative selection
    return int(np.argmax(np.minimum(u_k_1, u_k_2)))


def select_arm_pure_llm(llm_ctrs):
    """Pure LLM: always pick highest predicted CTR."""
    return int(np.argmax(llm_ctrs))


ALGORITHM_REGISTRY = {
    "ucb": select_arm_ucb,
    "ec": select_arm_ec,
    "lola": select_arm_lola,
    "pure_llm": select_arm_pure_llm,
}


# ═══════════════════════════════════════════════════════════════════
# Section 2: Simulation Engine
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 2: Simulation Engine")
print("=" * 60)


def run_single_simulation(true_ctrs, llm_ctrs, tau, algorithm, seed,
                          alpha=0.08, n_max=1000, rho=0.3):
    """Run one bandit simulation on a single test.

    Args:
        true_ctrs: np.ndarray shape (K,) — ground truth reward probabilities
        llm_ctrs: np.ndarray shape (K,) — LLM predicted CTRs
        tau: int — impressions per arm, total steps T = tau * K
        algorithm: str — 'ucb', 'ec', 'lola', 'pure_llm'
        seed: int — random seed for reproducibility

    Returns:
        dict with total_reward, final_regret, arm_counts, K, T, best_ctr
    """
    K = len(true_ctrs)
    T = tau * K
    best_ctr = np.max(true_ctrs)

    rng = np.random.default_rng(seed)

    # Pre-generate Bernoulli rewards: shape (K, T) (arm could be pulled up to T times)
    reward_table = rng.binomial(1, true_ctrs[:, None], size=(K, T))

    # State
    n_k = np.ones(K, dtype=np.float64)
    c_k = np.zeros(K, dtype=np.float64)
    pull_idx = np.zeros(K, dtype=int)  # how many times each arm pulled

    total_reward = 0.0

    select_fn = ALGORITHM_REGISTRY[algorithm]

    for t in range(1, T + 1):
        # Select arm
        if algorithm == "ucb":
            arm = select_fn(n_k, c_k, t, alpha)
        elif algorithm == "ec":
            arm = select_fn(n_k, c_k, t, K, tau, rho, rng)
        elif algorithm == "lola":
            arm = select_fn(n_k, c_k, llm_ctrs, t, alpha, n_max)
        elif algorithm == "pure_llm":
            arm = select_fn(llm_ctrs)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        # Observe reward
        reward = reward_table[arm, pull_idx[arm]]
        pull_idx[arm] += 1
        n_k[arm] += 1
        c_k[arm] += reward
        total_reward += reward

    return {
        "total_reward": total_reward,
        "final_regret": T * best_ctr - total_reward,
        "arm_counts": n_k.tolist(),
        "K": K,
        "T": T,
        "best_ctr": best_ctr,
    }


def run_experiment(split_df, predictions_df, algorithms, tau_values, n_seeds=1,
                   checkpoint_path=None, min_arms=2):
    """Run full experiment: all algorithms x tau values x tests x seeds.

    Args:
        split_df: DataFrame with test data (val.csv or test.csv)
        predictions_df: DataFrame with predicted_CTR column, mergeable on test_id+headline
        algorithms: list of dicts, e.g. [{'name': 'ucb', 'alpha': 0.08}, ...]
        tau_values: list of int
        n_seeds: int
        checkpoint_path: str or None
        min_arms: int, skip tests with fewer arms

    Returns:
        DataFrame with results
    """
    # Merge predictions
    merged = split_df.merge(
        predictions_df[["test_id", "headline", "predicted_CTR"]],
        on=["test_id", "headline"],
        how="left",
        suffixes=("", "_pred"),
    )
    # Fill missing predictions with empirical CTR
    if "predicted_CTR" not in merged.columns:
        merged["predicted_CTR"] = merged["CTR"]
    merged["predicted_CTR"] = merged["predicted_CTR"].fillna(merged["CTR"])

    # Build test list
    test_ids = []
    test_arms_data = {}
    for test_id, group in merged.groupby("test_id"):
        if len(group) < min_arms:
            continue
        test_ids.append(test_id)
        test_arms_data[test_id] = {
            "true_ctrs": group["CTR"].values.astype(np.float64),
            "llm_ctrs": np.clip(group["predicted_CTR"].values, 0, 0.1),
            "K": len(group),
        }

    print(f"  Valid tests: {len(test_ids)}")

    # Resume from checkpoint
    completed_keys = set()
    existing_rows = []
    if checkpoint_path and os.path.exists(checkpoint_path):
        existing = pd.read_csv(checkpoint_path)
        existing_rows = existing.to_dict("records")
        for _, row in existing.iterrows():
            completed_keys.add((row["test_id"], row["algorithm"], row["tau"], row["seed"]))

    # Compute remaining work
    total_combos = len(test_ids) * len(algorithms) * len(tau_values) * n_seeds
    print(f"  Total combos: {total_combos}, completed: {len(completed_keys)}, "
          f"remaining: {total_combos - len(completed_keys)}")

    new_rows = []
    start_time = time.time()

    for i, test_id in enumerate(tqdm(test_ids, desc="Experiments", ncols=100)):
        arms = test_arms_data[test_id]
        for algo_config in algorithms:
            algo_name = algo_config["name"]
            for tau in tau_values:
                for seed_idx in range(n_seeds):
                    seed = SEED + seed_idx
                    key = (test_id, algo_name, tau, seed)
                    if key in completed_keys:
                        continue

                    result = run_single_simulation(
                        true_ctrs=arms["true_ctrs"],
                        llm_ctrs=arms["llm_ctrs"],
                        tau=tau,
                        algorithm=algo_name,
                        seed=seed,
                        alpha=algo_config.get("alpha", ALPHA_DEFAULT),
                        n_max=algo_config.get("n_max", N_MAX_DEFAULT),
                        rho=algo_config.get("rho", EC_RHO_DEFAULT),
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
                        "alpha": algo_config.get("alpha", ALPHA_DEFAULT),
                        "n_max": algo_config.get("n_max", N_MAX_DEFAULT),
                        "rho": algo_config.get("rho", EC_RHO_DEFAULT),
                    })

        # Checkpoint every 20 tests
        if len(new_rows) >= 20 * len(algorithms) * len(tau_values) * n_seeds:
            all_rows = existing_rows + new_rows
            pd.DataFrame(all_rows).to_csv(checkpoint_path, index=False)
            existing_rows = all_rows
            new_rows = []

        elapsed = time.time() - start_time
        if elapsed > 0 and (i + 1) > 0:
            avg = elapsed / (i + 1)
            eta = avg * (len(test_ids) - i - 1)

    # Final save
    if new_rows:
        all_rows = existing_rows + new_rows
    else:
        all_rows = existing_rows
    if checkpoint_path and all_rows:
        pd.DataFrame(all_rows).to_csv(checkpoint_path, index=False)

    return pd.DataFrame(all_rows)


# ═══════════════════════════════════════════════════════════════════
# Section 3: Hyperparameter Tuning (Task 4.4)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 3: Hyperparameter Tuning")
print("=" * 60)

tune_start = time.time()

# Load data
print("Loading data...")
val_df = pd.read_csv(os.path.join(DATA_PROCESSED, "val.csv"))
val_preds = pd.read_csv(val_pred_path)
test_df = pd.read_csv(os.path.join(DATA_PROCESSED, "test.csv"))
test_preds = pd.read_csv(os.path.join(DATA_PROCESSED, "predictions_embedding.csv"))

TUNE_TAU = 200
N_SEEDS_TUNE = 5

# Build algorithm configs for tuning
lola_configs = []
for alpha in ALPHA_GRID:
    for n_max in N_MAX_GRID:
        lola_configs.append({"name": "lola", "alpha": alpha, "n_max": n_max})

ucb_configs = [{"name": "ucb", "alpha": a} for a in ALPHA_GRID]
ec_configs = [{"name": "ec", "rho": r} for r in EC_RHO_GRID]

all_tune_configs = lola_configs + ucb_configs + ec_configs
print(f"  LOLA configs: {len(lola_configs)} (alpha x n_max)")
print(f"  UCB configs: {len(ucb_configs)}")
print(f"  E&C configs: {len(ec_configs)}")
print(f"  Total: {len(all_tune_configs)}")
print(f"  Tune tau={TUNE_TAU}, seeds={N_SEEDS_TUNE}")

checkpoint_tune = os.path.join(DATA_PROCESSED, "checkpoint_hyperparam_tuning.csv")
tune_results = run_experiment(
    val_df, val_preds, all_tune_configs, [TUNE_TAU],
    n_seeds=N_SEEDS_TUNE,
    checkpoint_path=checkpoint_tune,
)

# Aggregate results: mean reward/std per config
print("\nAggregating tuning results...")
tune_summary = tune_results.groupby(
    ["algorithm", "alpha", "n_max", "rho"]
).agg(
    avg_reward=("total_reward", "mean"),
    std_reward=("total_reward", "std"),
    avg_regret=("final_regret", "mean"),
    n_tests=("test_id", "count"),
).reset_index()

tune_summary = tune_summary.sort_values("avg_reward", ascending=False)

# Save
tune_summary.to_csv(os.path.join(OUTPUT_TABLES, "hyperparameter_tuning.csv"), index=False)
print(f"  Saved to output/tables/hyperparameter_tuning.csv")

# Select best hyperparameters
best_lola = tune_summary[tune_summary["algorithm"] == "lola"].iloc[0]
best_ucb = tune_summary[tune_summary["algorithm"] == "ucb"].iloc[0]
best_ec = tune_summary[tune_summary["algorithm"] == "ec"].iloc[0]

print(f"\n  Best LOLA: alpha={best_lola['alpha']}, n_max={int(best_lola['n_max'])}, "
      f"avg_reward={best_lola['avg_reward']:.4f}")
print(f"  Best UCB:  alpha={best_ucb['alpha']}, "
      f"avg_reward={best_ucb['avg_reward']:.4f}")
print(f"  Best E&C:  rho={best_ec['rho']}, "
      f"avg_reward={best_ec['avg_reward']:.4f}")

print(f"  Tuning completed in {time.time() - tune_start:.1f}s ({(time.time() - tune_start)/60:.1f}m)")


# ═══════════════════════════════════════════════════════════════════
# Section 4: Sanity Check
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 4: Sanity Check")
print("=" * 60)

# Pick one test from test set
merged_test = test_df.merge(
    test_preds[["test_id", "headline", "predicted_CTR"]],
    on=["test_id", "headline"],
    how="left",
)
merged_test["predicted_CTR"] = merged_test["predicted_CTR"].fillna(merged_test["CTR"])

sample_test_id = merged_test["test_id"].value_counts().index[0]
sample_group = merged_test[merged_test["test_id"] == sample_test_id]
true_ctrs = sample_group["CTR"].values
llm_ctrs = np.clip(sample_group["predicted_CTR"].values, 0, 0.1)
K = len(true_ctrs)
best_arm = int(np.argmax(true_ctrs))

print(f"  Test ID: {sample_test_id}, K={K} arms")
print(f"  True CTRs: {np.round(true_ctrs, 5)}")
print(f"  LLM CTRs:  {np.round(llm_ctrs, 5)}")
print(f"  Best arm:  {best_arm} (CTR={true_ctrs[best_arm]:.5f})")

best_alpha_lola = best_lola["alpha"]
best_n_max = int(best_lola["n_max"])
best_alpha_ucb = best_ucb["alpha"]
best_rho_ec = best_ec["rho"]

for algo_name, params in [
    ("ucb", {"alpha": best_alpha_ucb}),
    ("ec", {"rho": best_rho_ec}),
    ("lola", {"alpha": best_alpha_lola, "n_max": best_n_max}),
    ("pure_llm", {}),
]:
    result = run_single_simulation(
        true_ctrs=true_ctrs, llm_ctrs=llm_ctrs,
        tau=200, algorithm=algo_name, seed=SEED, **params,
    )
    print(f"  {algo_name:12s}: reward={result['total_reward']:.2f}, "
          f"regret={result['final_regret']:.2f}, "
          f"arm_counts={np.round(np.array(result['arm_counts']) / result['T'] * 100, 1)}%")


# ═══════════════════════════════════════════════════════════════════
# Section 5: Quick Test-Set Comparison (single tau, for preview)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 5: Quick Test-Set Preview (tau=200)")
print("=" * 60)

preview_configs = [
    {"name": "ucb", "alpha": best_alpha_ucb},
    {"name": "ec", "rho": best_rho_ec},
    {"name": "lola", "alpha": best_alpha_lola, "n_max": best_n_max},
    {"name": "pure_llm"},
]

checkpoint_preview = os.path.join(DATA_PROCESSED, "checkpoint_test_preview.csv")
preview_results = run_experiment(
    test_df, test_preds, preview_configs, [TUNE_TAU],
    n_seeds=N_SEEDS_TUNE,
    checkpoint_path=checkpoint_preview,
)

preview_summary = preview_results.groupby("algorithm").agg(
    avg_reward=("total_reward", "mean"),
    std_reward=("total_reward", "std"),
    avg_regret=("final_regret", "mean"),
).reset_index()

print("\n  Algorithm comparison on test set (tau=200):")
print(preview_summary.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 4 Summary")
print("=" * 60)

total_elapsed = time.time() - overall_start
print(f"Total runtime: {total_elapsed:.1f}s ({total_elapsed/60:.1f}m)")

phase4_results = {
    "best_lola_alpha": float(best_alpha_lola),
    "best_lola_n_max": int(best_n_max),
    "best_ucb_alpha": float(best_alpha_ucb),
    "best_ec_rho": float(best_rho_ec),
    "tune_tau": TUNE_TAU,
    "tune_seeds": N_SEEDS_TUNE,
}

with open(os.path.join(DATA_PROCESSED, "phase4_results.json"), "w") as f:
    json.dump(phase4_results, f, indent=2)

print(f"\nBest hyperparameters:")
print(f"  LOLA: alpha={phase4_results['best_lola_alpha']}, n_max={phase4_results['best_lola_n_max']}")
print(f"  UCB:  alpha={phase4_results['best_ucb_alpha']}")
print(f"  E&C:  rho={phase4_results['best_ec_rho']}")

print(f"\nSaved results to:")
print(f"  {os.path.join(OUTPUT_TABLES, 'hyperparameter_tuning.csv')}")
print(f"  {os.path.join(DATA_PROCESSED, 'phase4_results.json')}")

print("\nDone. Phase 4 complete.")
