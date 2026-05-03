"""
06_extensions.py — Extensions (Phase 6).

Tasks 6.1-6.4: Thompson Sampling, Best Arm Identification,
Contextual Bandits, and comprehensive comparison table.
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

bandit = import_module("04_bandit_algorithms")
select_arm_ucb = bandit.select_arm_ucb
select_arm_ec = bandit.select_arm_ec
select_arm_lola = bandit.select_arm_lola
select_arm_pure_llm = bandit.select_arm_pure_llm

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from tqdm import tqdm
from collections import defaultdict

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

# Build test data structures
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

# Embedding lookup for contextual bandits
print("  Loading embeddings for contextual bandits...")
emb_path = os.path.join(DATA_PROCESSED, "embeddings_text_embedding_3_large_256d.npy")
all_embeddings = np.load(emb_path)

# Reconstruct headline -> embedding mapping (same logic as 04)
train_df = pd.read_csv(os.path.join(DATA_PROCESSED, "train.csv"))
val_df = pd.read_csv(os.path.join(DATA_PROCESSED, "val.csv"))
all_headlines = pd.concat([train_df["headline"], val_df["headline"],
                           test_df["headline"]]).unique()
headline_to_emb = {}
for i, h in enumerate(all_headlines):
    if i < len(all_embeddings):
        headline_to_emb[h] = all_embeddings[i]

# Build per-test embedding arrays
EMB_DIM = 256
for tid in test_ids:
    arms = test_arms[tid]
    group = merged[merged["test_id"] == tid]
    embs = np.array([headline_to_emb.get(h, np.zeros(EMB_DIM)) for h in group["headline"]])
    test_arms[tid]["embeddings"] = embs

has_embeddings = all(
    np.any(test_arms[tid]["embeddings"] != 0) for tid in test_ids[:10]
)
print(f"  Embeddings loaded: {EMB_DIM}d, has valid data: {has_embeddings}")


# ═══════════════════════════════════════════════════════════════════
# Section 1: Thompson Sampling with LLM Priors (Task 6.1)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 1: Thompson Sampling with LLM Priors")
print("=" * 60)


def select_arm_thompson(n_k, c_k, rng):
    """Standard Thompson Sampling with Beta(1,1) priors."""
    K = len(n_k)
    samples = rng.beta(1 + c_k, 1 + n_k - c_k)
    return int(np.argmax(samples))


def select_arm_thompson_llm(n_k, c_k, llm_ctrs, n_max, rng):
    """Thompson Sampling with LLM-informed Beta priors.

    Prior: Beta(alpha_prior, beta_prior) where the prior mean = llm_ctr.
    We set alpha_prior + beta_prior = n_max (pseudo-sample budget),
    so alpha_prior = llm_ctr * n_max, beta_prior = (1 - llm_ctr) * n_max.
    """
    alpha_prior = np.clip(llm_ctrs * n_max, 1, None)
    beta_prior = np.clip((1 - llm_ctrs) * n_max, 1, None)
    alpha_post = alpha_prior + c_k
    beta_post = beta_prior + n_k - c_k
    samples = rng.beta(alpha_post, beta_post)
    return int(np.argmax(samples))


def run_sim_generic(true_ctrs, llm_ctrs, tau, select_fn, seed, max_T=None):
    """Generic simulation driver for arbitrary arm-selection functions."""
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
    total_reward = 0.0

    for t in range(1, T + 1):
        arm = select_fn(n_k, c_k, t, rng, llm_ctrs)
        reward = reward_table[arm, pull_idx[arm]]
        pull_idx[arm] += 1
        n_k[arm] += 1
        c_k[arm] += reward
        total_reward += reward

    return {
        "total_reward": total_reward,
        "final_regret": T * best_ctr - total_reward,
        "K": K, "T": T, "best_ctr": best_ctr,
    }


def make_ts_select(alpha_ts=1.0, beta_ts=1.0):
    """Factory for standard TS selector."""
    def sel(n_k, c_k, t, rng, llm_ctrs=None):
        samples = rng.beta(alpha_ts + c_k, beta_ts + n_k - c_k)
        return int(np.argmax(samples))
    return sel


def make_ts_llm_select(n_max=BEST_LOLA_NMAX):
    """Factory for LLM-prior TS selector."""
    def sel(n_k, c_k, t, rng, llm_ctrs):
        alpha_prior = np.clip(llm_ctrs * n_max, 1, None)
        beta_prior = np.clip((1 - llm_ctrs) * n_max, 1, None)
        alpha_post = alpha_prior + c_k
        beta_post = beta_prior + n_k - c_k
        samples = rng.beta(alpha_post, beta_post)
        return int(np.argmax(samples))
    return sel


# ═══════════════════════════════════════════════════════════════════
# Section 2: Best Arm Identification (Task 6.2)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 2: Best Arm Identification")
print("=" * 60)


def run_bai_uniform(true_ctrs, delta, rng):
    """Standard uniform sampling BAI.

    Sample each arm equally for n rounds, then select the arm with
    highest observed mean.
    Returns: (correct, total_samples, selected_arm)
    """
    K = len(true_ctrs)
    # Chernoff bound: n >= (2/eps^2) * log(K/delta), eps ~ gap
    # Use fixed budget: n = ceil(log(1/delta) * 2 / (min_gap^2))
    # Simpler: adaptive doubling
    n_per_arm = 1
    total_samples = 0
    while True:
        total_samples = n_per_arm * K
        # Check confidence interval overlap
        successes = np.zeros(K)
        for _ in range(n_per_arm):
            arm = int(rng.integers(0, K))
            reward = int(rng.binomial(1, true_ctrs[arm]))
            successes[arm] += reward
        means = successes / n_per_arm
        stds = np.sqrt(means * (1 - means) / n_per_arm + 1e-12)

        # Gap-based stopping: if best arm CI doesn't overlap with second best
        sorted_idx = np.argsort(-means)
        best, second = sorted_idx[0], sorted_idx[1]
        gap = means[best] - means[second]
        ci_width = 1.96 * (stds[best] + stds[second])

        if ci_width < gap and n_per_arm >= 5:
            break

        n_per_arm *= 2
        if n_per_arm > 10000:
            break

    best_arm_idx = int(np.argmax(true_ctrs))
    selected = int(np.argmax(means))
    return selected == best_arm_idx, total_samples, selected


def run_bai_lola(true_ctrs, llm_ctrs, delta, n_max, rng):
    """LOLA-BAI: use LLM predictions to reduce candidate set, then
    apply uniform sampling on the reduced set.

    1. Rank arms by LLM prediction
    2. Keep top-M arms as candidates (M based on LLM confidence)
    3. Uniform sample within candidates until confident
    """
    K = len(true_ctrs)

    # Adaptive M: include arms within a margin of the top LLM prediction
    ranked = np.argsort(-llm_ctrs)
    top_pred = llm_ctrs[ranked[0]]
    ctr_range = np.ptp(llm_ctrs) + 1e-10
    threshold = top_pred - 0.5 * ctr_range
    candidates = [i for i in range(K) if llm_ctrs[i] >= threshold]
    M = len(candidates)

    # Ensure at least 2 candidates
    if M < 2:
        candidates = list(range(min(K, 2)))
        M = len(candidates)

    n_per_arm = 1
    total_samples = 0
    while True:
        total_samples = n_per_arm * M
        successes = np.zeros(K)
        for _ in range(n_per_arm):
            arm = candidates[int(rng.integers(0, M))]
            reward = int(rng.binomial(1, true_ctrs[arm]))
            successes[arm] += reward

        cand_means = np.array([successes[c] / n_per_arm for c in candidates])
        cand_stds = np.sqrt(np.maximum(cand_means * (1 - cand_means) / n_per_arm, 1e-12))

        if M >= 2:
            sorted_local = np.argsort(-cand_means)
            gap = cand_means[sorted_local[0]] - cand_means[sorted_local[1]]
            ci_width = 1.96 * (cand_stds[sorted_local[0]] + cand_stds[sorted_local[1]])
            if ci_width < gap and n_per_arm >= 5:
                break

        n_per_arm *= 2
        if n_per_arm > 10000:
            break

    selected = candidates[int(np.argmax(cand_means))]
    best_arm_idx = int(np.argmax(true_ctrs))
    return selected == best_arm_idx, total_samples, selected


# ═══════════════════════════════════════════════════════════════════
# Section 3: Contextual Bandits (Task 6.3)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 3: Contextual Bandits")
print("=" * 60)


def select_arm_linucb(contexts, n_k, c_k, t, alpha):
    """LinUCB with contextual exploration using cosine similarity.

    Since text-embedding-3-large produces L2-normalized vectors (norm ≈ 1.0),
    using ||x|| as a bonus doesn't differentiate arms. Instead, we use
    the cosine similarity between each arm's embedding and the weighted
    centroid of previously pulled arms' embeddings (weighted by reward).
    Arms more similar to high-reward contexts get a bonus.
    """
    K, d = contexts.shape
    p_bar = c_k / n_k

    # Build reward-weighted context centroid from observed pulls
    total_pulls = int(np.sum(n_k - 1))  # subtract initial pseudo-pulls
    if total_pulls > 0:
        weights = np.maximum(c_k, 0.01)
        weight_sum = np.sum(weights)
        centroid = np.sum(contexts * weights[:, None], axis=0) / weight_sum
        centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
        # Cosine similarity of each arm to reward-weighted centroid
        cos_sim = contexts @ centroid_norm
        cos_sim = (cos_sim - cos_sim.min()) / (cos_sim.max() - cos_sim.min() + 1e-10)
    else:
        cos_sim = np.ones(K) * 0.5

    ucb_values = p_bar + alpha * np.sqrt(np.log(t) / n_k) * (0.5 + cos_sim)
    return int(np.argmax(ucb_values))


def select_arm_lola_contextual(contexts, n_k, c_k, t, alpha, n_max, llm_ctrs):
    """LOLA-Contextual: combine LLM predictions with contextual bonus.

    Uses LOLA's min{UCB1, UCB2} framework but replaces the exploration
    bonus in UCB2 with a cosine-similarity-based contextual bonus.
    """
    K = len(n_k)
    p_bar_emp = c_k / n_k

    # UCB1 (standard)
    u_k_1 = p_bar_emp + alpha * np.sqrt(np.log(t) / n_k)

    # UCB2 (LLM-augmented with contextual bonus)
    p_bar_llm = (c_k + llm_ctrs * n_max) / (n_k + n_max)
    u_k_2 = p_bar_llm + alpha * np.sqrt(np.log(t) / (n_k + n_max))

    # Contextual bonus: cosine similarity to reward-weighted centroid
    total_pulls = int(np.sum(n_k - 1))
    if total_pulls > 0:
        weights = np.maximum(c_k, 0.01)
        weight_sum = np.sum(weights)
        centroid = np.sum(contexts * weights[:, None], axis=0) / weight_sum
        centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
        cos_sim = contexts @ centroid_norm
        cos_sim = (cos_sim - cos_sim.min()) / (cos_sim.max() - cos_sim.min() + 1e-10)
    else:
        cos_sim = np.ones(K) * 0.5

    u_k_2 = p_bar_llm + alpha * np.sqrt(np.log(t) / (n_k + n_max)) * (0.5 + cos_sim)

    return int(np.argmax(np.minimum(u_k_1, u_k_2)))


def run_sim_contextual(true_ctrs, llm_ctrs, embeddings, tau, select_fn, seed,
                       alpha=0.08, n_max=1000):
    """Simulation for contextual bandit algorithms."""
    K = len(true_ctrs)
    T = tau * K
    best_ctr = np.max(true_ctrs)

    rng = np.random.default_rng(seed)
    reward_table = rng.binomial(1, true_ctrs[:, None], size=(K, T))

    n_k = np.ones(K, dtype=np.float64)
    c_k = np.zeros(K, dtype=np.float64)
    pull_idx = np.zeros(K, dtype=int)
    total_reward = 0.0

    for t in range(1, T + 1):
        arm = select_fn(embeddings, n_k, c_k, t, llm_ctrs, alpha, n_max)
        reward = reward_table[arm, pull_idx[arm]]
        pull_idx[arm] += 1
        n_k[arm] += 1
        c_k[arm] += reward
        total_reward += reward

    return {
        "total_reward": total_reward,
        "final_regret": T * best_ctr - total_reward,
        "K": K, "T": T, "best_ctr": best_ctr,
    }


# ═══════════════════════════════════════════════════════════════════
# Section 4: Run All Experiments
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 4: Running Extension Experiments")
print("=" * 60)

exp_start = time.time()

EXT_TAU_VALUES = [100, 500, 1000]  # From Task 6.4 specification
DELTA = 0.05  # BAI confidence parameter

ALGO_CONFIGS_EXT = [
    # Original baselines (from Phase 5)
    {"name": "ucb", "type": "original",
     "alpha": BEST_UCB_ALPHA},
    {"name": "ec", "type": "original",
     "rho": BEST_EC_RHO},
    {"name": "pure_llm", "type": "original"},
    {"name": "lola", "type": "original",
     "alpha": BEST_LOLA_ALPHA, "n_max": BEST_LOLA_NMAX},
    # Extension: Thompson Sampling
    {"name": "thompson", "type": "thompson"},
    {"name": "lola_thompson", "type": "thompson_llm",
     "n_max": BEST_LOLA_NMAX},
    # Extension: Contextual
    {"name": "linucb", "type": "contextual",
     "alpha": BEST_UCB_ALPHA},
    {"name": "lola_contextual", "type": "contextual_lola",
     "alpha": BEST_LOLA_ALPHA, "n_max": BEST_LOLA_NMAX},
]

# BAI algorithms (no tau parameter — separate loop)
BAI_CONFIGS = [
    {"name": "bai_uniform"},
    {"name": "bai_lola"},
]

checkpoint_path = os.path.join(DATA_PROCESSED, "checkpoint_phase6_ext.csv")

# Resume from checkpoint
completed_keys = set()
existing_rows = []
if os.path.exists(checkpoint_path):
    existing = pd.read_csv(checkpoint_path)
    for _, row in existing.iterrows():
        completed_keys.add((row["test_id"], row["algorithm"], row["tau"], row["seed"]))
    existing_rows = existing.to_dict("records")
    print(f"  [Resume] {len(completed_keys)} completed")

# BAI checkpoint
bai_checkpoint_path = os.path.join(DATA_PROCESSED, "checkpoint_phase6_bai.csv")
completed_bai_keys = set()
existing_bai_rows = []
if os.path.exists(bai_checkpoint_path):
    existing_bai = pd.read_csv(bai_checkpoint_path)
    for _, row in existing_bai.iterrows():
        completed_bai_keys.add((row["test_id"], row["algorithm"], row["seed"]))
    existing_bai_rows = existing_bai.to_dict("records")
    print(f"  [Resume] BAI: {len(completed_bai_keys)} completed")

new_rows = []
new_bai_rows = []

# Delete old contextual checkpoints to force re-run with fixed algorithm
for ac in ALGO_CONFIGS_EXT:
    if ac["type"] in ("contextual", "contextual_lola"):
        if os.path.exists(checkpoint_path):
            existing_df = pd.DataFrame(existing_rows)
            if not existing_df.empty:
                existing_df = existing_df[existing_df["algorithm"] != ac["name"]]
                existing_rows = existing_df.to_dict("records")
                completed_keys = {
                    (r["test_id"], r["algorithm"], r["tau"], r["seed"])
                    for r in existing_rows
                }

total_combos = len(test_ids) * len(ALGO_CONFIGS_EXT) * len(EXT_TAU_VALUES) * N_SEEDS
remaining = total_combos - len(completed_keys)
print(f"  Bandit total: {total_combos}, remaining: {remaining}")
print(f"  BAI total: {len(test_ids) * len(BAI_CONFIGS) * N_SEEDS}")

# Build selector factories
def get_selector(ac):
    name = ac["name"]
    if name == "ucb":
        def sel(n_k, c_k, t, rng, llm_ctrs=None):
            return select_arm_ucb(n_k, c_k, t, ac["alpha"])
        return sel
    elif name == "ec":
        def sel(n_k, c_k, t, rng, llm_ctrs=None, _rho=ac["rho"]):
            K = len(n_k)
            tau_est = max(1, int(t / K))
            return select_arm_ec(n_k, c_k, t, K, tau_est, _rho, rng)
        return sel
    elif name == "pure_llm":
        def sel(n_k, c_k, t, rng, llm_ctrs=None):
            return select_arm_pure_llm(llm_ctrs)
        return sel
    elif name == "lola":
        def sel(n_k, c_k, t, rng, llm_ctrs=None):
            return select_arm_lola(n_k, c_k, llm_ctrs, t, ac["alpha"], ac["n_max"])
        return sel
    elif name == "thompson":
        return make_ts_select()
    elif name == "lola_thompson":
        return make_ts_llm_select(ac["n_max"])
    elif name == "linucb":
        return None  # handled separately (contextual)
    elif name == "lola_contextual":
        return None  # handled separately (contextual)
    return None

for i, test_id in enumerate(tqdm(test_ids, desc="Bandit experiments", ncols=100)):
    arms = test_arms[test_id]
    K = arms["K"]

    for ac in ALGO_CONFIGS_EXT:
        algo_name = ac["name"]

        for tau in EXT_TAU_VALUES:
            for si in range(N_SEEDS):
                seed = SEED + si
                key = (test_id, algo_name, tau, seed)
                if key in completed_keys:
                    continue

                # Contextual algorithms
                if ac["type"] in ("contextual", "contextual_lola"):
                    if ac["name"] == "linucb":
                        def sel_fn(ctxs, n_k, c_k, t, llm_ctrs, alpha, n_max,
                                   _alpha=ac["alpha"]):
                            return select_arm_linucb(ctxs, n_k, c_k, t, _alpha)
                    else:
                        def sel_fn(ctxs, n_k, c_k, t, llm_ctrs, alpha, n_max,
                                   _alpha=ac["alpha"], _nmax=ac["n_max"]):
                            return select_arm_lola_contextual(
                                ctxs, n_k, c_k, t, _alpha, _nmax, llm_ctrs)
                    result = run_sim_contextual(
                        arms["true_ctrs"], arms["llm_ctrs"],
                        arms["embeddings"], tau, sel_fn, seed,
                        alpha=ac.get("alpha", 0.08), n_max=ac.get("n_max", 1000))
                else:
                    selector = get_selector(ac)
                    result = run_sim_generic(
                        arms["true_ctrs"], arms["llm_ctrs"], tau,
                        selector, seed)

                new_rows.append({
                    "test_id": test_id, "algorithm": algo_name, "tau": tau,
                    "seed": seed, "total_reward": result["total_reward"],
                    "final_regret": result["final_regret"],
                    "K": result["K"], "T": result["T"], "best_ctr": result["best_ctr"],
                })

    # Checkpoint every 50 tests
    if len(new_rows) >= 50 * len(ALGO_CONFIGS_EXT) * len(EXT_TAU_VALUES) * N_SEEDS:
        all_rows = existing_rows + new_rows
        pd.DataFrame(all_rows).to_csv(checkpoint_path, index=False)
        existing_rows = all_rows
        new_rows = []

# BAI experiments (separate loop — no tau parameter)
print("\n  Running BAI experiments...")
for test_id in tqdm(test_ids, desc="BAI experiments", ncols=100):
    arms = test_arms[test_id]
    K = arms["K"]
    for bc in BAI_CONFIGS:
        for si in range(N_SEEDS):
            seed = SEED + si
            bai_key = (test_id, bc["name"], seed)
            if bai_key in completed_bai_keys:
                continue
            rng = np.random.default_rng(seed)
            if bc["name"] == "bai_uniform":
                correct, n_samples, _ = run_bai_uniform(arms["true_ctrs"], DELTA, rng)
            else:
                correct, n_samples, _ = run_bai_lola(
                    arms["true_ctrs"], arms["llm_ctrs"], DELTA, BEST_LOLA_NMAX, rng)
            new_bai_rows.append({
                "test_id": test_id, "algorithm": bc["name"], "seed": seed,
                "correct": int(correct), "total_samples": n_samples, "K": K,
            })

    if len(new_bai_rows) >= 50 * len(BAI_CONFIGS) * N_SEEDS:
        all_bai = existing_bai_rows + new_bai_rows
        pd.DataFrame(all_bai).to_csv(bai_checkpoint_path, index=False)
        existing_bai_rows = all_bai
        new_bai_rows = []

    # Checkpoint every 50 tests
    if len(new_rows) >= 50 * len(ALGO_CONFIGS_EXT) * len(EXT_TAU_VALUES) * N_SEEDS:
        all_rows = existing_rows + new_rows
        pd.DataFrame(all_rows).to_csv(checkpoint_path, index=False)
        existing_rows = all_rows
        new_rows = []
        if new_bai_rows:
            all_bai = existing_bai_rows + new_bai_rows
            pd.DataFrame(all_bai).to_csv(bai_checkpoint_path, index=False)
            existing_bai_rows = all_bai
            new_bai_rows = []

# Final save
all_rows = existing_rows + new_rows
if all_rows:
    pd.DataFrame(all_rows).to_csv(checkpoint_path, index=False)
exp_df = pd.DataFrame(all_rows)

all_bai_rows = existing_bai_rows + new_bai_rows
if all_bai_rows:
    pd.DataFrame(all_bai_rows).to_csv(bai_checkpoint_path, index=False)
bai_df = pd.DataFrame(all_bai_rows) if all_bai_rows else pd.DataFrame()

print(f"  Bandit experiments completed in {(time.time() - exp_start)/60:.1f}m")
print(f"  Bandit rows: {len(exp_df)}")
if not bai_df.empty:
    print(f"  BAI rows: {len(bai_df)}")


# ═══════════════════════════════════════════════════════════════════
# Section 5: Compile Results (Task 6.4)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 5: Extension Results")
print("=" * 60)

# Bandit results
agg = exp_df.groupby(["algorithm", "tau"]).agg(
    avg_reward=("total_reward", "mean"),
    std_reward=("total_reward", "std"),
    avg_regret=("final_regret", "mean"),
    n_tests=("test_id", "count"),
).reset_index()

algo_display_order = [
    "ucb", "ec", "pure_llm", "lola",
    "thompson", "lola_thompson",
    "linucb", "lola_contextual",
]
algo_display_names = {
    "ucb": "UCB", "ec": "E&C (ρ=0.3)", "pure_llm": "Pure LLM",
    "lola": "LOLA-UCB", "thompson": "Thompson Sampling",
    "lola_thompson": "LOLA-Thompson", "linucb": "LinUCB",
    "lola_contextual": "LOLA-Contextual",
}

# Build extension comparison table
print("\n--- Bandit Comparison (avg reward ± std) ---")
ext_rows = []
for tau in EXT_TAU_VALUES:
    row = {"tau": tau}
    print(f"\n  τ = {tau}:")
    for algo_name in algo_display_order:
        sub = agg[(agg["algorithm"] == algo_name) & (agg["tau"] == tau)]
        if len(sub) == 0:
            row[algo_display_names[algo_name]] = "—"
            print(f"    {algo_display_names[algo_name]:25s}: —")
            continue
        avg_r = sub["avg_reward"].values[0]
        std_r = sub["std_reward"].values[0]
        row[algo_display_names[algo_name]] = f"{avg_r:.2f} ± {std_r:.2f}"
        print(f"    {algo_display_names[algo_name]:25s}: {avg_r:.2f} ± {std_r:.2f}")
    ext_rows.append(row)

ext_df = pd.DataFrame(ext_rows)
ext_df.to_csv(os.path.join(OUTPUT_TABLES, "extension_results.csv"), index=False)
print(f"\n  Saved to output/tables/extension_results.csv")

# BAI results
if not bai_df.empty:
    print("\n--- Best Arm Identification ---")
    bai_agg = bai_df.groupby("algorithm").agg(
        accuracy=("correct", "mean"),
        avg_samples=("total_samples", "mean"),
        std_samples=("total_samples", "std"),
        n_tests=("test_id", "count"),
    ).reset_index()
    for _, row in bai_agg.iterrows():
        print(f"  {row['algorithm']:15s}: accuracy={row['accuracy']:.4f}, "
              f"avg_samples={row['avg_samples']:.1f} ± {row['std_samples']:.1f}")
    bai_agg.to_csv(os.path.join(OUTPUT_TABLES, "bai_results.csv"), index=False)

# Statistical significance: LOLA-UCB vs each extension
print("\n--- Statistical Significance (LOLA-UCB vs extensions) ---")
reward_pivot = exp_df.pivot_table(
    index=["test_id", "tau"], columns="algorithm", values="total_reward", aggfunc="mean"
)

for tau in EXT_TAU_VALUES:
    print(f"\n  τ = {tau}:")
    tau_data = reward_pivot.xs(tau, level="tau") if tau in reward_pivot.index.get_level_values("tau") else None
    if tau_data is None or "lola" not in tau_data.columns:
        continue
    lola_tests = tau_data["lola"].dropna().values
    for algo_name in ["thompson", "lola_thompson", "linucb", "lola_contextual"]:
        if algo_name not in tau_data.columns:
            continue
        base_tests = tau_data[algo_name].dropna().values
        min_len = min(len(lola_tests), len(base_tests))
        try:
            stat, pval = wilcoxon(lola_tests[:min_len], base_tests[:min_len], alternative="greater")
            stars = ""
            if pval <= 0.0001: stars = "****"
            elif pval <= 0.001: stars = "***"
            elif pval <= 0.01: stars = "**"
            elif pval <= 0.05: stars = "*"
            diff = np.mean(lola_tests[:min_len]) - np.mean(base_tests[:min_len])
            print(f"    LOLA vs {algo_display_names.get(algo_name, algo_name):20s}: "
                  f"Δ={diff:+.3f}, p={pval:.4f}{stars}")
        except Exception as e:
            print(f"    LOLA vs {algo_display_names.get(algo_name, algo_name):20s}: test failed ({e})")


# ═══════════════════════════════════════════════════════════════════
# Section 6: Extension Plots
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Section 6: Extension Plots")
print("=" * 60)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Plot 1: Algorithm comparison bar chart
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
plot_algos = ["ucb", "ec", "pure_llm", "lola", "thompson", "lola_thompson",
              "linucb", "lola_contextual"]
colors = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#9b59b6",
          "#1abc9c", "#e67e22", "#c0392b"]

for idx, tau in enumerate(EXT_TAU_VALUES):
    ax = axes[idx]
    vals = []
    labels = []
    bar_colors = []
    for algo_name in plot_algos:
        sub = agg[(agg["algorithm"] == algo_name) & (agg["tau"] == tau)]
        if len(sub) == 0:
            continue
        vals.append(sub["avg_reward"].values[0])
        labels.append(algo_display_names[algo_name])
        bar_colors.append(colors[plot_algos.index(algo_name)])

    bars = ax.bar(range(len(vals)), vals, color=bar_colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"τ = {tau}", fontsize=12)
    ax.set_ylabel("Average Reward")
    ax.grid(True, alpha=0.3, axis="y")

plt.suptitle("Extension Algorithms: Average Reward Comparison", fontsize=14)
plt.tight_layout()
fig_path = os.path.join(OUTPUT_FIGURES, "extension_comparison.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: {fig_path}")

# Plot 2: BAI accuracy comparison
if not bai_df.empty:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bai_acc = bai_agg.set_index("algorithm")["accuracy"]
    bai_acc.plot(kind="bar", ax=ax1, color=["#3498db", "#2ecc71"])
    ax1.set_ylabel("Best Arm Identification Accuracy")
    ax1.set_title("BAI Accuracy: Uniform vs LOLA-BAI")
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
    ax1.grid(True, alpha=0.3, axis="y")

    bai_samples = bai_agg.set_index("algorithm")["avg_samples"]
    bai_samples.plot(kind="bar", ax=ax2, color=["#3498db", "#2ecc71"])
    ax2.set_ylabel("Average Samples Required")
    ax2.set_title("BAI Sample Complexity: Uniform vs LOLA-BAI")
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    bai_fig_path = os.path.join(OUTPUT_FIGURES, "bai_comparison.png")
    plt.savefig(bai_fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {bai_fig_path}")


# ═══════════════════════════════════════════════════════════════════
# Section 7: Summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Phase 6 Summary")
print("=" * 60)

total_elapsed = time.time() - overall_start
print(f"Total runtime: {total_elapsed:.1f}s ({total_elapsed/60:.1f}m)")

phase6_results = {
    "extension_results": ext_df.to_dict("records"),
}
if not bai_df.empty:
    phase6_results["bai_results"] = bai_agg.to_dict("records")

with open(os.path.join(DATA_PROCESSED, "phase6_results.json"), "w") as f:
    json.dump(phase6_results, f, indent=2, default=str)

print(f"\nOutputs saved:")
print(f"  output/tables/extension_results.csv")
if not bai_df.empty:
    print(f"  output/tables/bai_results.csv")
print(f"  output/figures/extension_comparison.png")
if not bai_df.empty:
    print(f"  output/figures/bai_comparison.png")
print(f"  data/processed/phase6_results.json")

print("\nDone. Phase 6 complete.")
