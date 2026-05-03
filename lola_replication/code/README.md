# Code Scripts

Numbered scripts (00-03) run in sequence. All scripts import `00_setup.py` on startup to initialize paths, seeds, and directory structure.

| Script | Purpose | Resource | Runtime |
|--------|---------|----------|---------|
| `00_setup.py` | Paths, constants, seed initialization | CPU | Seconds |
| `01_data_preprocessing.py` | Load, clean, split Upworthy dataset | CPU | Minutes |
| `02_pure_llm_prediction.py` | Random baseline, prompt-based & embedding-based CTR prediction | CPU (API) | Hours |
| `03_pure_llm_finetune.py` | LoRA fine-tune DeepSeek-7B for CTR prediction | GPU (24GB) | Hours |
| `04_bandit_algorithms.py` | Bandit algorithms (UCB, E&C, LOLA) + hyperparameter tuning | CPU | ~60 min |
| `05_bandit_experiments.py` | Main experiments: Table 7, regret curves, sensitivity | CPU | ~2-3 hrs |
| `06_extensions.py` | Thompson Sampling, BAI, contextual bandits | CPU | ~1-1.5 hrs |
| `07_paper_figures.py` | Additional paper figures (trend plot, heatmap) | CPU | Seconds |
| `utils.py` | Shared helpers (simulation, evaluation, stats) | CPU | N/A |

---

## `00_setup.py`

Central configuration imported by all scripts. Defines path constants (`PROJECT_ROOT`, `DATA_PROCESSED`, `OUTPUT_TABLES`, etc.), creates required directories, and exposes `set_seed()` for reproducibility.

**No inputs.** Creates the directory tree under `lola_replication/` on first import.

---

## `01_data_preprocessing.py`

Loads the three Upworthy Research Archive CSVs (confirmatory, exploratory, holdout), filters to valid multi-headline A/B tests, computes CTR, removes headline leakage between splits, and produces train/val/test CSVs plus Table 2.

**Input:** `data/raw/upworthy-archive-*.csv` (3 files)

**Output:**
- `data/processed/{train,val,test}.csv` — main 70/10/20 split
- `data/processed/{train,val,test}_chrono.csv` — chronological robustness split
- `data/processed/*_features.csv` — cleaned headline features
- `output/tables/table2_replication.csv`
- `output/figures/explatory/*.png` — 5 exploratory plots

```bash
conda run -n env-lola python lola_replication/code/01_data_preprocessing.py
# or on the cluster:
srun -c 4 -I conda run -n env-lola python lola_replication/code/01_data_preprocessing.py
```

---

## `02_pure_llm_prediction.py`

Tasks 3.1-3.3: evaluates pure LLM methods for best-arm identification accuracy (Table 6, partial).

- **Task 3.1** — Random baseline accuracy averaged over 100 trials
- **Task 3.2** — Prompt-based CTR prediction via GPT-4o / GPT-4o-mini (zero-shot, 2-demo, 5-demo)
- **Task 3.3** — Embedding-based CTR prediction (`text-embedding-3-large`, 256d, Ridge regression)

All long-running API calls support **checkpoint/resume** — predictions and embeddings are saved incrementally. On restart the script detects existing checkpoints and skips completed work.

**Env vars:** `N1N_API_KEY`, `N1N_BASE_URL`

**Input:** `data/processed/{train,val,test}.csv`

**Output:**
- `data/processed/predictions_prompt_{0shot_gpt4o_mini,0shot_gpt4o,2demo_gpt4o_mini,5demo_gpt4o_mini}.csv`
- `data/processed/predictions_embedding.csv`
- `data/processed/embeddings_text_embedding_3_large_256d.npy` — cached embeddings
- `data/processed/checkpoint_prompt_*.csv` — prompt prediction checkpoints
- `data/processed/phase3_results.json`
- `output/tables/table6_partial.csv`

```bash
# Interactive (see tqdm progress in real time)
srun -c 4 -I conda run -n env-lola python lola_replication/code/02_pure_llm_prediction.py

# Detached
sbatch -c 4 -o lola_replication/logs/02_pure_llm.log --wrap="conda run -n env-lola python lola_replication/code/02_pure_llm_prediction.py"
```

---

## `03_pure_llm_finetune.py`

Task 3.4: fine-tunes `deepseek-ai/deepseek-llm-7b-chat` with QLoRA (4-bit, r=4, dropout=0.3, W_Q + W_V) for CTR prediction. Supports **checkpoint/resume** for both training (auto-detects HuggingFace Trainer checkpoints) and inference (saves predictions incrementally every 20 rows).

**Env vars:** `HF_TOKEN`

**Input:** `data/processed/{train,val,test}.csv`

**Output:**
- `models/deepseek_lora_ctr/` — LoRA adapter weights and Trainer checkpoints
- `data/processed/predictions_finetune.csv`
- `data/processed/checkpoint_finetune_test_preds.csv` — inference checkpoint
- `data/processed/phase3_results.json` — appends fine-tuning result

```bash
# Interactive — RTX 3090 24GB
srun -c 4 --mem=24G -I -p gpu --gpus-per-task=rtx3090 \
  conda run -n env-lola python lola_replication/code/03_pure_llm_finetune.py

# Detached
sbatch -p gpu --gpus-per-task=rtx3090 --mem=24G -c 4 \
  -o lola_replication/logs/03_finetune.log \
  --wrap="conda run -n env-lola python lola_replication/code/03_pure_llm_finetune.py"
```

---

## `04_bandit_algorithms.py`

Phase 4: Implements bandit algorithms and simulation framework for the LOLA replication.

**Algorithms:**
- **Standard UCB** — `U_k = p_bar_k + alpha * sqrt(log(t) / n_k)`
- **Explore-and-Commit** — random exploration for `rho * K * tau` steps, then commit to best
- **LLM-2UCBs (LOLA)** — conservative min{UCB_empirical, UCB_LLM_augmented}
- **Pure LLM** — always select highest predicted CTR, no online learning

**Sections:**
1. Generate validation set embedding predictions (if not already present)
2. Algorithm functions (vectorized with numpy)
3. Simulation engine with pre-generated Bernoulli rewards and checkpoint/resume
4. Hyperparameter tuning on validation set (35 configs x 1,552 tests x 5 seeds)
5. Sanity check on a sample test
6. Quick test-set preview at tau=200

**Input:** `data/processed/{train,val,test}.csv`, `predictions_embedding.csv`

**Output:**
- `data/processed/predictions_embedding_val.csv` — validation LLM predictions
- `output/tables/hyperparameter_tuning.csv` — full tuning grid results
- `data/processed/phase4_results.json` — best hyperparameters
- `data/processed/checkpoint_hyperparam_tuning.csv` — tuning checkpoint
- `data/processed/checkpoint_test_preview.csv` — test preview checkpoint

```bash
conda run -n env-lola python lola_replication/code/04_bandit_algorithms.py
```

**Tuned hyperparameters (from validation set, tau=200):**
- LOLA: alpha=0.08, n_max=1400
- UCB: alpha=0.06
- E&C: rho=0.3

---

## `utils.py`

Shared utility functions used by bandit simulation and evaluation scripts.

| Function | Purpose |
|----------|---------|
| `bernoulli_reward(ctr)` | Draw binary reward from Bernoulli(CTR) |
| `compute_ctr(clicks, impressions)` | Compute click-through rate |
| `cumulative_regret(rewards, best_ctr)` | Cumulative regret over time |
| `paired_test(rewards_a, rewards_b, test)` | Wilcoxon signed-rank or paired t-test |
| `significance_stars(pval)` | Convert p-value to `*` / `**` notation |

---

## `05_bandit_experiments.py`

Phase 5: Main numerical experiments replicating Table 7 and generating regret curves.

Runs all 4 algorithms (UCB, E&C, Pure LLM, LOLA) across 7 tau values {50, 100, 200, 400, 600, 800, 1000} on 3,019 test cases with 5 random seeds each. Produces Table 7 with Wilcoxon significance tests, cumulative regret curves, and sensitivity analysis.

**Input:** `data/processed/test.csv`, `predictions_embedding.csv`, `phase4_results.json`

**Output:**
- `output/tables/table7_replication.csv` — Table 7 with significance stars
- `output/figures/regret_curves/regret_curves.png` — 7-subplot regret figure
- `output/tables/sensitivity_noise.csv` — noise sensitivity results
- `output/figures/regret_curves/sensitivity_noise.png` — sensitivity plot
- `data/processed/phase5_results.json`

```bash
conda run -n env-lola python lola_replication/code/05_bandit_experiments.py
```

---

## `06_extensions.py`

Phase 6: Extension experiments (Thompson Sampling, BAI, contextual bandits).

Tests 8 algorithms (UCB, E&C, Pure LLM, LOLA-UCB, Thompson, LOLA-Thompson, LinUCB, LOLA-Contextual) at tau in {100, 500, 1000}. Also runs Best Arm Identification (uniform vs LOLA-BAI).

**Input:** Same as Phase 5, plus embedding vectors for contextual bandits.

**Output:**
- `output/tables/extension_results.csv` — all-algorithm comparison
- `output/tables/bai_results.csv` — BAI accuracy and sample complexity
- `output/figures/extension_comparison.png` — bar chart
- `output/figures/bai_comparison.png` — BAI comparison
- `data/processed/phase6_results.json`

```bash
conda run -n env-lola python lola_replication/code/06_extensions.py
```

---

## `07_paper_figures.py`

Generates additional figures for the paper: LOLA advantage trend plot and hyperparameter heatmap.

**Output:**
- `output/figures/paper/lola_advantage_trend.png`
- `output/figures/paper/hyperparameter_heatmap.png`

```bash
conda run -n env-lola python lola_replication/code/07_paper_figures.py
```

---

## Checkpoint / Resume

Scripts 02, 03, 04, 05, and 06 save intermediate progress to `data/processed/checkpoint_*.csv`. If a job is interrupted (timeout, manual kill, error), simply **re-run the same command**. The script will print `[Resume]` messages showing what was recovered and continue from where it stopped.

To force a clean restart, delete the checkpoint files:

```bash
rm lola_replication/data/processed/checkpoint_*
```
