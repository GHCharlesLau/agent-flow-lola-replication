# LOLA Replication: LLM-Assisted Online Learning for Content Experiments

Replication and extension of Ye, Yoganarasimhan, & Zheng (2025) — "LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments." Uses the Upworthy Research Archive dataset to evaluate whether LLM predictions can improve multi-armed bandit algorithms for headline A/B testing.

## Project Overview

The LOLA framework combines LLM-predicted CTRs with multi-armed bandit algorithms via LLM-2UCBs, which treats LLM predictions as pseudo-samples and uses a conservative `min{UCB_empirical, UCB_LLM_augmented}` selection rule.

**Our contributions:**
- Independent replication with different LLM backends (GPT-4o, DeepSeek-7B, text-embedding-3-large)
- Three extensions: LOLA-Thompson Sampling, LOLA-BAI, LOLA-Contextual bandits
- Sensitivity analysis showing graceful degradation under LLM noise

## Results Summary

| Metric | Our Value | Paper |
|--------|-----------|-------|
| Embedding best-arm accuracy | 44.05% | 46.28% |
| LOLA vs UCB improvement (τ=200) | 4.26%**** | 4.98% |
| LOLA-BAI sample reduction | 45% | — |
| LOLA-BAI accuracy | 60.0% | — |

Significance: * p≤0.05, ** p≤0.01, *** p≤0.001, **** p≤0.0001

## Quick Start

### 1. Set Up Environment

```bash
conda create -n env-lola python=3.11 -y
conda activate env-lola
pip install -r requirements.txt
```

### 2. Download Data

Download the Upworthy Research Archive and place CSVs in `data/raw/`:
- `upworthy-archive-confirmatory-packages-03.12.2020.csv`
- `upworthy-archive-exploratory-packages-03.12.2020.csv`
- `upworthy-archive-holdout-packages-03.12.2020.csv`

Source: [The Upworthy Research Archive](https://osf.io/jd64p/overview)

### 3. Configure API Keys

Create `lola_replication/.env`:
```
N1N_API_KEY=your_openai_api_key
N1N_BASE_URL=https://api.openai.com/v1
HF_TOKEN=your_huggingface_token
```

### 4. Run Pipeline

Scripts must run in sequence. Each supports checkpoint/resume.

```bash
# Phase 1-2: Data preprocessing
conda run -n env-lola python lola_replication/code/01_data_preprocessing.py

# Phase 3: LLM prediction (hours — requires API key)
conda run -n env-lola python lola_replication/code/02_pure_llm_prediction.py

# Phase 3: LoRA fine-tuning (hours — requires GPU)
srun -c 4 --mem=24G -I -p gpu --gpus-per-task=rtx3090 \
  conda run -n env-lola python lola_replication/code/03_pure_llm_finetune.py

# Phase 4: Bandit algorithms + hyperparameter tuning (~60 min)
conda run -n env-lola python lola_replication/code/04_bandit_algorithms.py

# Phase 5: Main experiments (~2-3 hours)
conda run -n env-lola python lola_replication/code/05_bandit_experiments.py

# Phase 6: Extensions (~1-1.5 hours)
conda run -n env-lola python lola_replication/code/06_extensions.py

# Phase 7: Paper figures
conda run -n env-lola python lola_replication/code/07_paper_figures.py
```

## Computing Requirements

| Phase | Resource | Notes |
|-------|----------|-------|
| 01 Data preprocessing | 4 CPU | Minutes |
| 02 Prompt prediction | 4 CPU + API | Hours (rate-limited) |
| 03 LoRA fine-tuning | RTX 3090 24GB | Hours (A100 optional) |
| 04 Hyperparameter tuning | 4 CPU | ~60 min |
| 05 Main experiments | 4 CPU | ~2-3 hours |
| 06 Extensions | 4 CPU | ~1-1.5 hours |
| 07 Paper figures | 4 CPU | Seconds |

**Total compute:** ~5-8 hours on a single node with GPU access for Phase 3.

## File Structure

```
lola_replication/
├── .env                          # API keys (not committed)
├── requirements.txt              # Python dependencies
├── code/
│   ├── 00_setup.py               # Paths, constants, seeds
│   ├── 01_data_preprocessing.py  # Data loading and splitting
│   ├── 02_pure_llm_prediction.py  # Prompt & embedding prediction
│   ├── 03_pure_llm_finetune.py   # LoRA fine-tuning
│   ├── 04_bandit_algorithms.py   # Algorithms + hyperparameter tuning
│   ├── 05_bandit_experiments.py  # Table 7, regret curves, sensitivity
│   ├── 06_extensions.py          # Thompson, BAI, contextual bandits
│   ├── 07_paper_figures.py      # Additional paper figures
│   └── utils.py                  # Shared helpers
├── data/
│   ├── raw/                      # Upworthy CSVs (download required)
│   └── processed/                # Clean data, predictions, checkpoints
├── models/
│   └── deepseek_lora_ctr/        # LoRA adapter weights
├── notes/
│   ├── literature_review.md      # Verified citations (22 papers)
│   ├── original_paper_summary.md # Paper summary
│   ├── extension_rationale.md    # Extension motivations
│   └── original_data_review.md   # Data documentation
├── output/
│   ├── tables/                   # CSV result tables
│   ├── figures/                  # PNG figures
│   └── paper/
│       ├── paper.tex             # LaTeX source
│       ├── paper.pdf             # Compiled paper (15 pages)
│       ├── sections/            # .tex files per section
│       ├── tables/               # LaTeX table files
│       └── figures/              # Figures for the paper
└── logs/                         # SLURM job logs
```

## Outputs

### Tables
- `output/tables/table2_replication.csv` — Dataset statistics
- `output/tables/table6_replication.csv` — Pure LLM best-arm accuracy
- `output/tables/table7_replication.csv` — LOLA vs baselines (all τ)
- `output/tables/extension_results.csv` — 8-algorithm comparison
- `output/tables/bai_results.csv` — Best arm identification
- `output/tables/sensitivity_noise.csv` — LLM noise sensitivity
- `output/tables/hyperparameter_tuning.csv` — Tuning grid results

### Figures
- `output/figures/exploratory/` — 5 exploratory plots
- `output/figures/regret_curves/regret_curves.png` — Main regret analysis
- `output/figures/regret_curves/sensitivity_noise.png` — Noise sensitivity
- `output/figures/extension_comparison.png` — Algorithm comparison
- `output/figures/bai_comparison.png` — BAI comparison
- `output/figures/paper/lola_advantage_trend.png` — LOLA improvement trend
- `output/figures/paper/hyperparameter_heatmap.png` — Tuning heatmap

### Paper
- `output/paper/paper.pdf` — Complete 15-page research paper

## Paper Being Replicated

Ye, Z., Yoganarasimhan, H., & Zheng, Y. (2025). "LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments." Marketing Science.
