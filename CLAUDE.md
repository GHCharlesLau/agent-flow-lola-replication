# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Replication and extension of **Ye, Yoganarasimhan, & Zheng (2025)** — "LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments." The project replicates the LOLA framework (LLM-2UCBs algorithm) using the Upworthy Research Archive dataset and extends it with Thompson Sampling, Best Arm Identification, and contextual bandits.

The full step-by-step instructions are in `INSTRUCTIONS.md` — always refer to it for the authoritative workflow, phase order, and checkpoint requirements.

## Repository Structure

```
agent-flow-lola-replication/
├── INSTRUCTIONS.md              # Master instructions (9 phases, 8 checkpoints)
├── CLAUDE.md                    # This file
├── original/                    # Original paper materials (read-only)
│   ├── paper/                   # Source PDF
│   ├── code/                    # Original code samples
│   └── data/raw/                # Original raw data download
└── lola_replication/            # Working directory (all code/output goes here)
    ├── requirements.txt
    ├── code/                    # Analysis scripts (numbered 00-09)
    ├── data/{raw,processed,extension}/
    ├── models/                  # Saved LLM weights / LoRA checkpoints
    ├── notes/                   # Paper summary, literature review, data docs
    ├── output/{tables,figures,paper}/
    └── logs/
```

## Key Technical Context

- **Algorithm**: LLM-2UCBs — extends standard UCB by treating LLM CTR predictions as pseudo-samples (parameterized by `n_max`), takes `min{U_k^1, U_k^2}` for conservative selection
- **Default hyperparameters**: alpha=0.08, n_max=1000; tuning grid alpha in {0.02..0.10}, n_max in {600..1400}
- **Data**: Upworthy Research Archive — 17,681 headline A/B tests, 77,245 packages, 277M impressions (2013-2015)
- **Split**: 70/10/20 chronological (train/validation/test), NOT random
- **Simulation**: Actual CTRs as ground-truth reward probabilities; clicks drawn from Bernoulli(CTR)
- **llama-3-8B for LoRA fine-tuning** — use QLoRA (4-bit) if GPU is limited; document any model deviation

## Workflow Rules

- Follow phases 0 through 8 in order. Each phase ends with a mandatory checkpoint — **stop and present results for human approval** before proceeding.
- Tables to replicate: Table 2 (data summary), Table 6 (Pure LLM accuracy), Table 7 (LOLA vs baselines).
- Key comparison algorithms: UCB, Explore-and-Commit (rho=0.3), Pure LLM, LOLA-UCB.
- Variants of tau to test: {50, 100, 200, 400, 600, 800, 1000}.
- All citations must be verified to exist before including — no hallucinated references.
- API keys (OpenAI, etc.) must come from environment variables, never hardcoded.

## Dependencies

Core: Python 3.10+, pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, tqdm
LLM: openai (GPT API), transformers, peft, torch (LoRA fine-tuning)
Embeddings: openai or sentence-transformers

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline end-to-end
python -m code.00_setup
python -m code.01_data_preprocessing
python -m code.02_pure_llm_prompt
python -m code.03_pure_llm_embedding
python -m code.04_pure_llm_finetune
python -m code.05_bandit_algorithms
python -m code.06_experiments
python -m code.07_extensions
python -m code.08_figures
python -m code.09_tables

# Run a single experiment (example)
python -m code.06_experiments --tau 200 --algorithm lola
```

## Coding Conventions

- All work happens inside `lola_replication/`. `original/` is read-only reference material.
- Numbered script files (00-09) in `lola_replication/code/` must run in sequence.
- Shared utilities go in `lola_replication/code/utils.py` (simulation helpers, evaluation metrics).
- `lola_replication/code/00_setup.py` owns all package imports, path constants, and random seed initialization; `PROJECT_ROOT` resolves to `lola_replication/`.
- Output paths are relative to `PROJECT_ROOT` — no hardcoded absolute paths.
- Use `numpy` random state for reproducibility; set seeds at the start of every script.
- Use conda env `env-lola`: run scripts via `conda run -n env-lola python <script>` or `srun -c 4 -I conda run -n env-lola python <script>`
