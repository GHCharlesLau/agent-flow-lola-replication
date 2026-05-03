"""
01_data_preprocessing.py — Load, clean, filter, split, and explore Upworthy data.

Replicates the LOLA paper's data pipeline:
1. Combine confirmatory + exploratory + holdout CSVs
2. Filter: remove (test_id, eyecatcher_id) groups with only 1 unique headline
3. Compute CTR, drop duplicates, assign new_test_id
4. Train/val/test split via GroupShuffleSplit + headline leakage removal
5. Also produce chronological split for robustness check
6. Replicate Table 2 summary statistics
7. Exploratory figures
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
setup = import_module("00_setup")
PROJECT_ROOT = setup.PROJECT_ROOT
DATA_RAW = setup.DATA_RAW
DATA_PROCESSED = setup.DATA_PROCESSED
OUTPUT_TABLES = setup.OUTPUT_TABLES
OUTPUT_FIGURES = setup.OUTPUT_FIGURES
NOTES_DIR = setup.NOTES_DIR
LOGS_DIR = setup.LOGS_DIR
SEED = setup.SEED
set_seed = setup.set_seed
set_seed()

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load data ───────────────────────────────────────────────────
print("Loading raw data...")
confirmatory = pd.read_csv(
    os.path.join(DATA_RAW, "upworthy-archive-confirmatory-packages-03.12.2020.csv"),
    low_memory=False,
)
exploratory = pd.read_csv(
    os.path.join(DATA_RAW, "upworthy-archive-exploratory-packages-03.12.2020.csv"),
    low_memory=False,
)
holdout = pd.read_csv(
    os.path.join(DATA_RAW, "upworthy-archive-holdout-packages-03.12.2020.csv"),
    low_memory=False,
)

print(f"  Confirmatory: {len(confirmatory):,} packages, {confirmatory['clickability_test_id'].nunique():,} tests")
print(f"  Exploratory:  {len(exploratory):,} packages, {exploratory['clickability_test_id'].nunique():,} tests")
print(f"  Holdout:       {len(holdout):,} packages, {holdout['clickability_test_id'].nunique():,} tests")

df = pd.concat([confirmatory, exploratory, holdout], ignore_index=True)
print(f"  Combined:      {len(df):,} packages, {df['clickability_test_id'].nunique():,} tests")

# ── 2. Filter ──────────────────────────────────────────────────────
# Remove (test_id, eyecatcher_id) groups with only 1 unique headline
# (these are not true headline A/B tests — same headline with different images)
print("\nFiltering...")
before_n = len(df)
before_tests = df["clickability_test_id"].nunique()

def filter_single_headline_groups(group):
    if group["headline"].nunique() <= 1:
        return pd.DataFrame()
    return group

# Filter: keep (test_id, eyecatcher_id) groups with >1 unique headline
headline_count_per_group = df.groupby(["clickability_test_id", "eyecatcher_id"])["headline"].nunique()
valid_groups = headline_count_per_group[headline_count_per_group > 1].index
mask = df.set_index(["clickability_test_id", "eyecatcher_id"]).index.isin(valid_groups)
filtered = df[mask].copy().reset_index(drop=True)

# Drop columns not needed
keep_cols = ["clickability_test_id", "eyecatcher_id", "created_at",
             "headline", "impressions", "clicks"]
filtered = filtered[keep_cols].copy()

# Parse dates
filtered["created_at"] = pd.to_datetime(filtered["created_at"], format="mixed")

# Compute CTR
filtered["CTR"] = filtered["clicks"] / filtered["impressions"]

# Assign new_test_id per (clickability_test_id, eyecatcher_id) group
filtered = filtered.sort_values(["clickability_test_id", "eyecatcher_id"])
filtered["test_id"] = filtered.groupby(
    ["clickability_test_id", "eyecatcher_id"]
).ngroup() + 1

# Final column order
filtered = filtered[["test_id", "clickability_test_id", "eyecatcher_id",
                     "created_at", "headline", "impressions", "clicks", "CTR"]]

print(f"  Before filter: {before_n:,} packages, {before_tests:,} tests")
print(f"  After filter:  {len(filtered):,} packages, {filtered['test_id'].nunique():,} tests")

# ── 3. Replicate Table 2 ───────────────────────────────────────────
print("\n=== Table 2: Data Summary Statistics ===")
table2 = {
    "Number of headline tests": [filtered["test_id"].nunique()],
    "Number of headline packages": [len(filtered)],
    "Total impressions (test)": [filtered["impressions"].sum()],
    "Total clicks": [filtered["clicks"].sum()],
    "Average headlines per test": [
        filtered.groupby("test_id").size().mean()
    ],
    "Date range": [f"{filtered['created_at'].min().date()} to {filtered['created_at'].max().date()}"],
}
for k, v in table2.items():
    val = v[0]
    if isinstance(val, float):
        print(f"  {k:40s} {val:,.2f}")
    elif isinstance(val, (int, np.integer)):
        print(f"  {k:40s} {val:,}")
    else:
        print(f"  {k:40s} {val}")

# Save Table 2
table2_df = pd.DataFrame({
    "Statistic": list(table2.keys()),
    "This replication": [str(v[0]) for v in table2.values()],
    "Paper (Table 2)": [
        "17,681", "77,245", "277,338,713", "3,741,517", "4.37", "2013–2015"
    ],
})
os.makedirs(OUTPUT_TABLES, exist_ok=True)
table2_df.to_csv(os.path.join(OUTPUT_TABLES, "table2_replication.csv"), index=False)
print(f"\nSaved {os.path.join(OUTPUT_TABLES, 'table2_replication.csv')}")

# Check paper's "total impressions including non-test"
print("\nNote: 'Total impressions (including non-test)' requires the full Upworthy")
print("archive, which is not available in the confirmatory/exploratory/holdout files.")

# ── 4. Train / Validation / Test Split (Random, paper default) ─────
print("\nSplitting data (random GroupShuffleSplit + headline leakage removal)...")
from sklearn.model_selection import GroupShuffleSplit

# Step 1: 70/30 split by test_id group
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
train_idx, temp_idx = next(gss1.split(filtered, groups=filtered["test_id"]))
train_df = filtered.iloc[train_idx].copy()
temp_df = filtered.iloc[temp_idx].copy()

# Step 2: split remaining 30% into 10% val / 20% test
gss2 = GroupShuffleSplit(n_splits=1, test_size=2/3, random_state=SEED)
val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["test_id"]))
val_df = temp_df.iloc[val_idx].copy()
test_df = temp_df.iloc[test_idx].copy()

# Step 3: remove headline leakage (val/test must not share headlines with train)
train_headlines = set(train_df["headline"].unique())
val_before = len(val_df)
test_before = len(test_df)
val_df = val_df[~val_df["headline"].isin(train_headlines)].copy()
test_df = test_df[~test_df["headline"].isin(train_headlines)].copy()
# Also remove val headlines from test
val_headlines = set(val_df["headline"].unique())
test_df = test_df[~test_df["headline"].isin(val_headlines)].copy()

print(f"  Train: {train_df['test_id'].nunique():,} tests, {len(train_df):,} packages")
print(f"  Val:   {val_df['test_id'].nunique():,} tests, {len(val_df):,} packages (removed {val_before - len(val_df)} leakage)")
print(f"  Test:  {test_df['test_id'].nunique():,} tests, {len(test_df):,} packages (removed {test_before - len(test_df)} leakage)")

# Save splits
os.makedirs(DATA_PROCESSED, exist_ok=True)
for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    path = os.path.join(DATA_PROCESSED, f"{name}.csv")
    split_df.to_csv(path, index=False)
    print(f"  Saved {path}")

# ── 5. Chronological Split (robustness check) ─────────────────────
print("\nCreating chronological split (robustness check)...")
df_chrono = filtered.sort_values("created_at").copy()
n_total = len(df_chrono)
train_end = int(n_total * 0.7)
test_start = int(n_total * 0.8)

# Group-level chronological: split by test_id based on earliest date
test_dates = df_chrono.groupby("test_id")["created_at"].min().sort_values()
all_test_ids = test_dates.index.tolist()
n_train = int(len(all_test_ids) * 0.7)
n_val = int(len(all_test_ids) * 0.1)
chrono_train_ids = all_test_ids[:n_train]
chrono_val_ids = all_test_ids[n_train:n_train + n_val]
chrono_test_ids = all_test_ids[n_train + n_val:]

chrono_train = df_chrono[df_chrono["test_id"].isin(chrono_train_ids)].copy()
chrono_val = df_chrono[df_chrono["test_id"].isin(chrono_val_ids)].copy()
chrono_test = df_chrono[df_chrono["test_id"].isin(chrono_test_ids)].copy()

print(f"  Train: {chrono_train['test_id'].nunique():,} tests, "
      f"{chrono_train['created_at'].min().date()} to {chrono_train['created_at'].max().date()}")
print(f"  Val:   {chrono_val['test_id'].nunique():,} tests, "
      f"{chrono_val['created_at'].min().date()} to {chrono_val['created_at'].max().date()}")
print(f"  Test:  {chrono_test['test_id'].nunique():,} tests, "
      f"{chrono_test['created_at'].min().date()} to {chrono_test['created_at'].max().date()}")

for name, split_df in [("train_chrono", chrono_train), ("val_chrono", chrono_val),
                        ("test_chrono", chrono_test)]:
    path = os.path.join(DATA_PROCESSED, f"{name}.csv")
    split_df.to_csv(path, index=False)

# ── 6. Exploratory Figures ─────────────────────────────────────────
print("\nGenerating exploratory figures...")
sns.set_style("whitegrid")
fig_dir = os.path.join(OUTPUT_FIGURES, "exploratory")
os.makedirs(fig_dir, exist_ok=True)

# 6a. CTR distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(filtered["CTR"] * 100, bins=100, edgecolor="none", alpha=0.8)
ax.set_xlabel("CTR (%)")
ax.set_ylabel("Count")
ax.set_title("Distribution of Click-Through Rates")
ax.axvline(filtered["CTR"].mean() * 100, color="red", linestyle="--",
           label=f"Mean = {filtered['CTR'].mean()*100:.2f}%")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "ctr_distribution.png"), dpi=150)
plt.close(fig)

# 6b. Log CTR distribution (better visibility)
fig, ax = plt.subplots(figsize=(8, 4))
log_ctr = np.log10(filtered["CTR"][filtered["CTR"] > 0] * 100)
ax.hist(log_ctr, bins=80, edgecolor="none", alpha=0.8, color="steelblue")
ax.set_xlabel("log10(CTR %)")
ax.set_ylabel("Count")
ax.set_title("Distribution of CTR (log scale)")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "ctr_distribution_log.png"), dpi=150)
plt.close(fig)

# 6c. Headlines per test
pkgs_per_test = filtered.groupby("test_id").size()
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(pkgs_per_test, bins=pkgs_per_test.max(), edgecolor="none", alpha=0.8)
ax.set_xlabel("Number of headlines (arms K)")
ax.set_ylabel("Count")
ax.set_title(f"Distribution of Arms per Test (mean={pkgs_per_test.mean():.2f})")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "arms_per_test.png"), dpi=150)
plt.close(fig)

# 6d. Impressions per package
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(filtered["impressions"], bins=100, edgecolor="none", alpha=0.8, color="green")
ax.set_xlabel("Impressions per package")
ax.set_ylabel("Count")
ax.set_title(f"Distribution of Impressions per Package")
ax.set_xscale("log")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "impressions_per_package.png"), dpi=150)
plt.close(fig)

# 6e. CTR over time (monthly)
filtered["month"] = filtered["created_at"].dt.to_period("M")
monthly_ctr = filtered.groupby("month")["CTR"].mean() * 100
fig, ax = plt.subplots(figsize=(10, 4))
monthly_ctr.plot(ax=ax, marker="o", markersize=3, linewidth=1)
ax.set_xlabel("Month")
ax.set_ylabel("Average CTR (%)")
ax.set_title("Average CTR Over Time")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "ctr_over_time.png"), dpi=150)
plt.close(fig)

print(f"  Saved figures to {fig_dir}/")

# ── 7. Feature engineering (save processed dataset for downstream) ─
print("\nFeature engineering...")
# Clean headline text
for split_df in [train_df, val_df, test_df]:
    split_df["headline_clean"] = split_df["headline"].str.strip().str.lower()

# Save feature-engineered versions
for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    path = os.path.join(DATA_PROCESSED, f"{name}_features.csv")
    split_df.to_csv(path, index=False)

print(f"\nDone. All outputs saved to {PROJECT_ROOT}/")
print(f"  Data splits: {DATA_PROCESSED}/")
print(f"  Tables:      {OUTPUT_TABLES}/")
print(f"  Figures:     {fig_dir}/")
