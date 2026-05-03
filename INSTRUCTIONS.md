# AI-Generated Academic Paper: Replicating and Extending "LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments"

## Project Overview

You are tasked with producing a complete academic paper by replicating and extending Ye, Yoganarasimhan, and Zheng (2025). The original paper proposes LOLA (LLM-assisted Online Learning Algorithm), a two-step framework that combines LLM-based CTR predictions with online learning algorithms for multi-armed bandit problems in content experimentation. The key innovation is the **LLM-2UCBs** algorithm, which augments standard UCB with LLM predictions treated as pseudo-samples, and the paper demonstrates consistent improvement over standard bandit algorithms and pure LLM approaches using real-world A/B testing data from Upworthy.

**Your task**:

1. Replicate the original findings using the Upworthy Research Archive data
2. Implement all Pure LLM methods (prompt-based, embedding-based, LoRA fine-tuning) and the LOLA algorithm (LLM-2UCBs)
3. Replicate the numerical experiments comparing LOLA against UCB, Explore-and-Commit, and Pure LLM approaches
4. Extend the analysis with additional bandit algorithms (Thompson Sampling, Best Arm Identification) and explore contextual bandits

**Original paper**: Ye, Z., Yoganarasimhan, H., & Zheng, Y. (2025). "LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments."
**Data source**: Upworthy Research Archive — https://osf.io/jd64p/overview

---

## IMPORTANT: Stop-and-Check Points

Throughout this project, there are mandatory **STOP AND CHECK** points marked with 🛑. At each of these points, you must:

1. Summarize what you have completed
2. Present key outputs for review
3. List any issues or concerns
4. **Wait for human approval before proceeding**

Do not proceed past a 🛑 checkpoint without explicit approval.

---

## PHASE 0: Project Setup and Original Materials

### Task 0.1: Create Project Structure

Create the following directory structure:

```
lola_replication/
├── README.md
├── INSTRUCTIONS.md
├── requirements.txt
├── original/                    # Original paper materials
│   ├── code/
│   ├── data/
│   │   ├── raw/
│   │   └── modified/
│   └── paper/
├── code/                        # Your analysis code
├── data/
│   ├── raw/                     # Downloaded data
│   ├── processed/               # Cleaned datasets
│   └── extension/               # Extension experiment data
├── models/                      # Saved LLM models/weights
├── notes/                       # Documentation
├── output/
│   ├── tables/
│   ├── figures/
│   └── paper/
└── logs/
```

### Task 0.2: Download Original Data

Download the Upworthy Research Archive dataset. This dataset contains A/B tests of news headlines conducted by Upworthy.

**Primary source**: https://osf.io/jd64p

The dataset typically includes:

- **Headline test metadata**: Test IDs, creation dates, number of headlines per test
- **Impression and click data**: Number of impressions and clicks per headline
- **Headline text**: The actual headline text for each variant

Save raw data files to `data/raw/`.

### Task 0.3: Examine Original Data

Carefully review the dataset:

1. **Identify the main data files**: What format (CSV, JSON)? How many files?
2. **Understand the data structure**: Examine column names, data types, sample rows
3. **Document variable definitions**: What is each variable and how is it constructed?
4. **Check data quality**: Missing values, duplicates, date ranges

Create `notes/original_data_review.md` documenting:

- File inventory (what's in each file)
- Data dimensions (rows × columns)
- Key variable definitions
- Data quality assessment
- Any data cleaning steps needed

### Task 0.4: Set Up Computing Environment

The LOLA paper uses multiple approaches requiring different tools:

| Component         | Tool                           | Purpose                            |
| ----------------- | ------------------------------ | ---------------------------------- |
| Core analysis     | Python 3.10+                   | All numerical experiments          |
| Data manipulation | pandas, numpy                  | Data preprocessing                 |
| ML models         | scikit-learn                   | Regression for embedding-based CTR |
| LLM API           | openai (GPT-3.5/GPT-4)         | Prompt-based predictions           |
| Embeddings        | openai / sentence-transformers | Text embeddings                    |
| LLM fine-tuning   | transformers, peft, torch      | LoRA fine-tuning of Llama          |
| Bandit algorithms | Custom implementation          | UCB, LLM-2UCBs, Thompson Sampling  |
| Visualization     | matplotlib, seaborn            | Regret curves, comparison plots    |

Install all dependencies and document in `requirements.txt`.

**Note on LoRA fine-tuning**: The original paper fine-tunes Llama-3-8B. If compute resources are limited, consider using a smaller model (e.g., Llama-3-8B with QLoRA, or a smaller open-source model) and document this as a deviation.

---

## 🛑 CHECKPOINT 0: Project Setup Complete

**Before proceeding, confirm:**

- [ ] Project directory structure created
- [ ] Upworthy dataset downloaded
- [ ] Original data reviewed and documented
- [ ] Data files inventory complete
- [ ] Computing environment set up with all dependencies

**Present for review:**

1. Contents of `notes/original_data_review.md`
2. List of data files and their dimensions (rows × columns)
3. `requirements.txt`
4. Any issues accessing the data or environment setup

**STOP and wait for approval to proceed to Phase 1.**

---

## PHASE 1: Literature Review and Background Research

### Task 1.1: Summarize the Original Paper

Read the original paper carefully. Create `notes/original_paper_summary.md` containing:

**1. Research Question**

- How can LLM predictions be combined with online learning algorithms to improve content experimentation?
- Can treating LLM predictions as pseudo-samples reduce exploration cost in multi-armed bandits?
- What is the practical value of LOLA in real-world A/B testing scenarios?

**2. Method: Two-Step Framework**
The LOLA framework consists of:

- **Step 1**: Train an LLM-based model M(x) to predict CTRs using historical data
- **Step 2**: Use the LLM predictions within an online learning algorithm (LLM-2UCBs)

**3. Data**

- **Source**: Upworthy Research Archive
- **Content**: 17,681 headline A/B tests with 77,245 headline packages
- **Scale**: 277,338,713 impressions, 3,741,517 clicks (including 2.35B total impressions)
- **Period**: 2013–2015
- **Average headlines per test**: 4.37
- **Train/validation/test split**: 70/10/20 by time (chronological)

**4. Key Algorithms**

*Standard UCB:*

```
a_t = argmax_k [ p̂_k^t + α * sqrt(log(t) / n_k^t) ]
```

*Algorithm 1: LLM-2UCBs:*

```
Input: K headlines (arms), LLM predictions p̄_k = M(x_k), hyperparameters α, n_max
Initialize: n_k ← 1, c_k^0 ← 0 for all k

for t = 1 to T do:
  U_k^1 = p̄_k + α * sqrt(log(t) / n_k)           # Standard UCB
  U_k^2 = (c_k^t + p̄_k * n_max) / (n_k + n_max)   # LLM-augmented
          + α * sqrt(log(t) / (n_k + n_max))
  a_t = argmax_k min{U_k^1, U_k^2}                  # Take min of two UCBs
  Observe payoff r_{a_t}
  Update: n_{a_t} ← n_{a_t} + 1
          c_{a_t} ← c_{a_t} + r_{a_t}
          p̄_{a_t} ← c_{a_t} / n_{a_t}
end for
```

**5. Key Results — Pure LLM Methods (Table 6)**

| Method                           | CTR Prediction Accuracy (MAE) |
| -------------------------------- | ----------------------------- |
| Random guess                     | 33.02%                        |
| Human respondents                | ~random (4,571 responses)     |
| Prompt-based (GPT-4)             | 39.96%                        |
| Embedding (OpenAI-256E + Linear) | 46.28%                        |
| LoRA fine-tuning (Llama-3-8B)    | 46.86%                        |

**6. Key Results — LOLA vs. Baselines (Table 7)**

Percentage improvement in reward over various τ (impressions per headline):

| τ   | LOLA vs UCB | LOLA vs Pure LLM | LOLA vs E&C |
| ---- | ----------- | ---------------- | ----------- |
| 50   | 6.95%****   | 0.09%            | 8.69%****   |
| 100  | 6.38%****   | 1.03%**          | 7.72%****   |
| 200  | 4.98%****   | 1.78%****        | 8.16%****   |
| 400  | 3.96%****   | 3.02%****        | 5.76%****   |
| 600  | 3.04%****   | 3.49%****        | 4.83%****   |
| 800  | 2.35%****   | 4.20%****        | 5.36%****   |
| 1000 | 2.23%****   | 5.02%****        | 5.08%****   |

Note: **** p<0.0001, *** p<0.001, ** p<0.01, * p<0.05

**7. Robustness and Extensions**

- Thompson Sampling variant
- Best Arm Identification (BAI) objective
- Contextual bandits with user features (linear bandits, FALCON algorithm)

### Task 1.2: Literature Review

Search for and summarize the relevant literature. For **each paper you cite**, you must:

1. Search for the paper to verify it exists
2. Find the actual publication details (journal, year, volume, pages)
3. Read at least the abstract and results

**Required papers to find and summarize:**

*Multi-armed bandits — foundational:*

- Auer, Cesa-Bianchi, and Fischer (2002) — Finite-time analysis of multi-armed bandits
- Auer, Cesa-Bianchi, and Gentile (2002) — UCB1 and UCB2 algorithms
- Thompson (1933) — Thompson Sampling
- Agrawal and Goyal (2012) — Analysis of Thompson Sampling
- Kaufmann, Korda, and Munos (2012) — Thompson Sampling: asymptotically optimal

*Content experimentation and bandit applications:*

- Agarwal et al. (2009) — Multi-armed bandit for online advertising
- Li et al. (2010) — A contextual bandit approach to personalized news recommendation
- Scott (2010) — A modern Bayesian look at the multi-armed bandit

*LLMs for prediction and decision-making:*

- Brown et al. (2020) — GPT-3 language models
- OpenAI (2023) — GPT-4 technical report
- Hu et al. (2022) — LoRA: Low-Rank Adaptation of Large Language Models
- Touvron et al. (2023) — Llama 2 / Llama 3 open foundation models
- Wei et al. (2022) — Chain-of-thought prompting

*Online learning with side information:*

- Abbasi-Yadkori, Pál, and Szepesvári (2011) — Improved algorithms for linear stochastic bandits
- Agrawal et al. (2016) — Thompson Sampling for contextual bandits with linear payoffs

Create `notes/literature_review.md` with a summary table:

| Authors | Year | Journal/Venue | Topic | Key Finding | Verified? |
| ------- | ---- | ------------- | ----- | ----------- | --------- |
| ...     | ...  | ...           | ...   | ...         | Yes/No    |

**CRITICAL**: Mark each paper as "Verified" only if you confirmed it exists. If you cannot verify a paper, do not include it.

### Task 1.3: Document the Extension Rationale

Create `notes/extension_rationale.md` explaining:

1. **Why extend LOLA?**

   - The paper's extensions section mentions Thompson Sampling, BAI, and contextual bandits but does not fully develop them
   - Newer LLMs (GPT-4o, Claude, Llama-3+) may improve the LLM prediction component
   - The interaction between LLM prediction accuracy and bandit performance deserves deeper analysis
2. **Proposed extensions:**

   - **Thompson Sampling with LLM priors**: Use LLM predictions as informative priors for Thompson Sampling instead of UCB
   - **Best Arm Identification (BAI)**: Adapt LOLA to the fixed-confidence best arm identification setting
   - **Contextual bandits**: Extend to settings with user-level features
   - **Varying LLM quality**: How does LOLA perform when the LLM prediction is less accurate?
3. **Research questions for the extension:**

   - Does LOLA- Thompson Sampling outperform LOLA-UCB?
   - Can LLM predictions be used as priors in Thompson Sampling?
   - How sensitive is LOLA to the quality of LLM predictions?
   - Does contextual information improve headline selection?
4. **Limitations to acknowledge:**

   - LoRA fine-tuning may require significant compute resources
   - The Upworthy data is from 2013–2015; content patterns may have changed
   - Prompt-based approaches depend on API availability and cost

---

## 🛑 CHECKPOINT 1: Literature Review Complete

**Before proceeding, confirm:**

- [ ] Original paper thoroughly summarized with all key algorithms
- [ ] Literature review completed with verified citations
- [ ] Extension rationale documented
- [ ] All papers cited have been verified to exist

**Present for review:**

1. Contents of `notes/original_paper_summary.md`
2. Literature review table with verification status
3. Extension rationale summary

**STOP and wait for approval to proceed to Phase 2.**

---

## PHASE 2: Data Preprocessing

### Task 2.1: Load and Examine Upworthy Data

Load the raw Upworthy dataset. For each data file:

1. Print dimensions (rows × columns)
2. List all variable names
3. Show summary statistics
4. Check for missing values
5. Verify the data matches what the paper describes (Table 2)

### Task 2.2: Replicate Table 2 (Data Summary)

Reproduce the data summary statistics from the paper:

| Statistic                              | Value         |
| -------------------------------------- | ------------- |
| Number of headline tests               | 17,681        |
| Number of headline packages            | 77,245        |
| Total impressions (test)               | 277,338,713   |
| Total clicks                           | 3,741,517     |
| Total impressions (including non-test) | 2,351,171,402 |
| Average headlines per test             | 4.37          |

Save results to `output/tables/table2_replication.csv`

If your numbers differ, document the discrepancies in `notes/data_discrepancies.md`.

### Task 2.3: Compute Click-Through Rates

For each headline in each test, compute:

```python
# CTR = clicks / impressions
ctr = headline_clicks / headline_impressions
```

Create exploratory plots:

- Distribution of CTRs across all headlines
- Distribution of number of headlines per test
- Distribution of impressions per test
- CTR over time (monthly)

Save figures to `output/figures/exploratory/`.

### Task 2.4: Train/Validation/Test Split

Split the data **chronologically** (by time):

```python
# Sort by test creation date
# Train: first 70% of tests (by time)
# Validation: next 10%
# Test: last 20%
```

**Important**: The split must be chronological, not random. This prevents data leakage and mirrors how the algorithm would work in practice.

Save splits to:

- `data/processed/train.csv`
- `data/processed/val.csv`
- `data/processed/test.csv`

### Task 2.5: Feature Engineering

For each headline, extract:

1. **Headline text** (cleaned, lowercased)
2. **Test metadata** (number of arms, creation date, total impressions)
3. **Target variable**: CTR (continuous) or binary click indicator

Create `notes/data_preprocessing_log.md` documenting all cleaning and transformation steps.

---

## 🛑 CHECKPOINT 2: Data Preprocessing Complete

**Before proceeding, confirm:**

- [ ] Data loaded and examined
- [ ] Table 2 summary statistics replicated (or discrepancies documented)
- [ ] CTRs computed
- [ ] Train/validation/test split done chronologically (70/10/20)
- [ ] Feature engineering complete

**Present for review:**

1. Data summary table
2. Exploratory figures (CTR distributions)
3. Split sizes and date ranges for each set
4. Any data quality issues

**STOP and wait for approval to proceed to Phase 3.**

---

## PHASE 3: Replicate Pure LLM Approaches

Before implementing the LOLA algorithm, first replicate the Pure LLM approaches. These serve as both the LLM prediction component for LOLA and as comparison baselines.

### Task 3.1: Random Baseline

Implement a random CTR prediction baseline:

```python
# Predict CTR as mean CTR of training data + random noise
random_prediction = mean_train_ctr + uniform_noise
```

This establishes a floor for LLM-based approaches.

### Task 3.2: Prompt-Based Prediction

Replicate the prompt-based CTR prediction using GPT models.

**Zero-shot prompting:**

```
Prompt: "Predict the click-through rate (CTR) for the following news headline on a scale of 0 to 1.
Headline: '{headline_text}'
Provide only a numeric prediction between 0 and 1."
```

**In-context learning (few-shot):**

```
Prompt: "Predict the click-through rate for each headline. Here are some examples:

Headline: '{example_1_text}'
CTR: {example_1_ctr}

Headline: '{example_2_text}'
CTR: {example_2_ctr}

...

Now predict:
Headline: '{target_headline}'
CTR:"
```

**Implementation notes:**

- Use the training set to select few-shot examples
- Test with both GPT-3.5-turbo and GPT-4o (if budget allows)
- Evaluate prediction accuracy on the validation and test sets
- Metrics: MAE, RMSE, R² between predicted and actual CTRs

### Task 3.3: Embedding-Based Prediction

Replicate the embedding-based approach:

1. **Generate embeddings**: Use OpenAI's text-embedding model (or sentence-transformers as an alternative) to embed each headline

   ```python
   # OpenAI embeddings
   embedding = openai.embeddings.create(
       model="text-embedding-ada-002",  # or current model
       input=headline_text
   )
   ```
2. **Train regression models** on training data:

   - Linear regression: `CTR ~ embedding_vector`
   - Ridge regression with tuning
   - Random Forest regressor (optional extension)
3. **Evaluate** on validation and test sets (MAE, RMSE, R²)

**Paper specification**: The paper uses OpenAI-256-dimensional embeddings + linear regression achieving 46.28% accuracy.

### Task 3.4: LoRA Fine-Tuning (Llama-3-8B)

Replicate the LoRA fine-tuning approach:

1. **Model setup**:

   ```python
   from transformers import AutoModelForCausalLM, AutoTokenizer
   from peft import LoraConfig, get_peft_model, TaskType

   model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B")
   lora_config = LoraConfig(
       task_type=TaskType.CAUSAL_LM,
       r=16,           # LoRA rank
       lora_alpha=32,
       lora_dropout=0.1,
       target_modules=["q_proj", "v_proj"]
   )
   model = get_peft_model(model, lora_config)
   ```
2. **Training data format**: Fine-tune the model to predict CTR given a headline:

   ```
   Input:  "Headline: '{headline_text}' Predicted CTR:"
   Output: "{ctr_value}"
   ```
3. **Training procedure**:

   - Use training set only
   - Monitor validation loss
   - Save best checkpoint based on validation MAE
4. **Evaluate** on test set

**Paper specification**: LoRA fine-tuning of Llama-3-8B achieves 46.86% accuracy — the best Pure LLM method.

**Note**: If compute resources are insufficient for Llama-3-8B, document the deviation (e.g., using a smaller model like Llama-3-8B with 4-bit QLoRA, or a smaller open model).

### Task 3.5: Replicate Table 6 (Pure LLM Performance)

Compile results from all Pure LLM approaches:

| Method                           | Prediction Metric | Value   |
| -------------------------------- | ----------------- | ------- |
| Random guess                     | —                | 33.02%  |
| Human respondents                | —                | ~random |
| Prompt-based (GPT-4)             | MAE               | 39.96%  |
| Embedding (OpenAI-256E + Linear) | MAE               | 46.28%  |
| LoRA fine-tuning (Llama-3-8B)    | MAE               | 46.86%  |

Save results to `output/tables/table6_replication.csv`

**CRITICAL**: Clarify the exact metric used (the paper reports prediction accuracy percentages — determine whether this is R², directional accuracy, or another metric by carefully re-reading Section 4.3).

---

## 🛑 CHECKPOINT 3: Pure LLM Approaches Complete

**Before proceeding, confirm:**

- [ ] Random baseline implemented
- [ ] Prompt-based prediction tested (zero-shot and in-context learning)
- [ ] Embedding-based prediction trained and evaluated
- [ ] LoRA fine-tuning completed (or deviation documented)
- [ ] Table 6 replicated with your results

**Present for review:**

1. Table 6 replication — your results vs. paper's results
2. Comparison of methods' prediction accuracy
3. Best-performing LLM approach selected for LOLA
4. Any compute limitations encountered

**STOP and wait for approval to proceed to Phase 4.**

---

## PHASE 4: Implement LOLA Algorithm

This is the core phase. Implement the LOLA (LLM-2UCBs) algorithm and standard baselines.

### Task 4.1: Implement Standard UCB

Implement the standard Upper Confidence Bound algorithm:

```python
def ucb(arm_stats, t, alpha):
    """
    arm_stats: dict mapping arm_id -> {n_k, c_k, p_bar_k}
    t: current time step
    alpha: exploration parameter
    """
    ucb_values = {}
    for k, stats in arm_stats.items():
        ucb_values[k] = stats['p_bar_k'] + alpha * np.sqrt(np.log(t) / stats['n_k'])
    return max(ucb_values, key=ucb_values.get)
```

**Default hyperparameters**: α = 0.08

### Task 4.2: Implement Explore-and-Commit (E&C)

Implement the standard A/B testing baseline:

```python
def explore_and_commit(arm_stats, t, tau, rho):
    """
    tau: total impressions per headline (test length)
    rho: exploration proportion (fraction of budget spent on random exploration)
    exploration_budget = int(rho * K * tau)
    """
    if t <= exploration_budget:
        return random.choice(list(arm_stats.keys()))  # Random exploration
    else:
        return max(arm_stats, key=lambda k: arm_stats[k]['p_bar_k'])  # Commit to best
```

**Exploration proportions to test**: ρ ∈ {0.1, 0.2, 0.3, 0.4, 0.5}
**Paper default**: ρ = 0.3

### Task 4.3: Implement LLM-2UCBs (Algorithm 1)

This is the core LOLA algorithm:

```python
def lola_llm_2ucbs(arm_stats, t, alpha, n_max):
    """
    Algorithm 1: LLM-2UCBs
    arm_stats: dict mapping arm_id -> {n_k, c_k, p_bar_k_llm, p_bar_k_emp}
                - p_bar_k_llm: LLM prediction (offline, fixed)
                - p_bar_k_emp: empirical mean from online observations
    t: current time step
    alpha: exploration parameter
    n_max: auxiliary sample size (pseudo-observation count)
    """
    ucb_values = {}
    for k, stats in arm_stats.items():
        # UCB 1: Standard UCB using empirical mean
        U_k_1 = stats['p_bar_k_emp'] + alpha * np.sqrt(np.log(t) / stats['n_k'])

        # UCB 2: LLM-augmented UCB (treats LLM prediction as n_max pseudo-samples)
        numerator = stats['c_k'] + stats['p_bar_k_llm'] * n_max
        denominator = stats['n_k'] + n_max
        U_k_2 = (numerator / denominator) + alpha * np.sqrt(np.log(t) / denominator)

        # Take the minimum of two UCBs (conservative approach)
        ucb_values[k] = min(U_k_1, U_k_2)

    return max(ucb_values, key=ucb_values.get)
```

**Initialization** (per the paper):

- `n_k ← 1` for all arms (start with 1 pseudo-observation)
- `c_k^0 ← 0` for all arms
- `p̄_k_llm ← M(x_k)` — LLM prediction for arm k's headline (from Phase 3)
- `p̄_k_emp ← 0` — empirical CTR starts at 0

**Update rule** after observing reward r for selected arm a_t:

```python
arm_stats[a_t]['n_k'] += 1
arm_stats[a_t]['c_k'] += r
arm_stats[a_t]['p_bar_k_emp'] = arm_stats[a_t]['c_k'] / arm_stats[a_t]['n_k']
```

### Task 4.4: Hyperparameter Tuning

Use the **validation set** to tune hyperparameters:

| Hyperparameter             | Search Space                   | Paper Default |
| -------------------------- | ------------------------------ | ------------- |
| α (UCB exploration)       | {0.02, 0.04, 0.06, 0.08, 0.10} | 0.08          |
| n_max (pseudo-sample size) | {600, 800, 1000, 1200, 1400}   | 1000          |

**Tuning procedure**:

1. For each (α, n_max) combination, run LLM-2UCBs on validation set tests
2. Select the combination that maximizes cumulative reward averaged across tests
3. Report the full grid of results

Save tuning results to `output/tables/hyperparameter_tuning.csv`

### Task 4.5: Implement Pure LLM Baseline

Implement the Pure LLM baseline for comparison:

```python
def pure_llm(arm_stats, llm_predictions):
    """
    Always select the arm with the highest LLM-predicted CTR.
    No online learning / no exploration.
    """
    return max(llm_predictions, key=llm_predictions.get)
```

This represents the approach where you trust the LLM prediction completely and never explore.

### Task 4.6: Implement Simulation Framework

Create a general simulation framework that can run any bandit algorithm on a given test:

```python
def run_bandit_test(test_data, algorithm, tau, **kwargs):
    """
    Simulate a bandit algorithm on one headline A/B test.

    test_data: DataFrame with columns [headline, clicks, impressions]
    algorithm: function that selects next arm given current state
    tau: total impressions (budget) per headline
    Returns: cumulative_reward, per_step_rewards, arm_counts
    """
    # For each headline, use its actual CTR as the true reward distribution
    # Simulate draws from Bernoulli(CTR) for each impression
    # Track cumulative regret vs. the best arm's CTR
    ...
```

**Key design decisions**:

- Use actual CTRs as ground-truth reward probabilities
- Simulate click events as Bernoulli draws: `reward ~ Bernoulli(true_ctr)`
- Set random seed for reproducibility
- Track: cumulative reward, cumulative regret, arm selection counts

---

## 🛑 CHECKPOINT 4: LOLA Algorithm Complete

**Before proceeding, confirm:**

- [ ] Standard UCB implemented and tested
- [ ] Explore-and-Commit implemented
- [ ] LLM-2UCBs (Algorithm 1) implemented with correct initialization and update rules
- [ ] Hyperparameter tuning completed on validation set
- [ ] Pure LLM baseline implemented
- [ ] Simulation framework working correctly

**Present for review:**

1. Code for Algorithm 1 (LLM-2UCBs)
2. Hyperparameter tuning results (best α, n_max)
3. Sanity check: run one test and show algorithm output
4. Any implementation issues or deviations from the paper

**STOP and wait for approval to proceed to Phase 5.**

---

## PHASE 5: Numerical Experiments

### Task 5.1: Main Comparison Experiment

Run all algorithms on the **test set** and compare:

**Algorithms to compare:**

1. LOLA (LLM-2UCBs) — your implementation
2. Standard UCB
3. Explore-and-Commit (ρ = 0.3)
4. Pure LLM (use best LLM method from Phase 3)

**Parameter settings:**

- τ (impressions per headline): {50, 100, 200, 400, 600, 800, 1000}
- For each τ, run all algorithms on all test set A/B tests
- Average results across tests

### Task 5.2: Replicate Table 7 (LOLA Comparison)

Compute percentage improvement in reward:

```python
# For each τ:
improvement_vs_ucb = (reward_lola - reward_ucb) / reward_ucb * 100
improvement_vs_llm = (reward_lola - reward_llm) / reward_llm * 100
improvement_vs_ec  = (reward_lola - reward_ec)  / reward_ec  * 100
```

Target replication (from paper):

| τ   | LOLA vs UCB | LOLA vs Pure LLM | LOLA vs E&C |
| ---- | ----------- | ---------------- | ----------- |
| 50   | 6.95%****   | 0.09%            | 8.69%****   |
| 100  | 6.38%****   | 1.03%**          | 7.72%****   |
| 200  | 4.98%****   | 1.78%****        | 8.16%****   |
| 400  | 3.96%****   | 3.02%****        | 5.76%****   |
| 600  | 3.04%****   | 3.49%****        | 4.83%****   |
| 800  | 2.35%****   | 4.20%****        | 5.36%****   |
| 1000 | 2.23%****   | 5.02%****        | 5.08%****   |

Save results to `output/tables/table7_replication.csv`

### Task 5.3: Cumulative Regret Curves

Plot cumulative regret over time for all algorithms:

```python
# For each algorithm, for each τ:
# regret_t = t * CTR_best - cumulative_reward_t
# Plot: x = t (impressions), y = cumulative regret
# One figure per τ, or one figure with subplots
```

Create figures showing:

- Cumulative regret curves for all algorithms
- 95% confidence bands (from multiple simulation runs)
- Clear legend identifying each algorithm

Save to `output/figures/regret_curves/`

### Task 5.4: Statistical Significance Testing

Perform paired tests to assess statistical significance:

```python
# For each test in the test set, compute reward for LOLA and each baseline
# Use paired t-test or Wilcoxon signed-rank test across tests
from scipy.stats import ttest_rel, wilcoxon

# Significance levels: **** p<0.01, ** p<0.05, * p<0.1
```

Report significance levels matching the paper's format.

### Task 5.5: Exploration vs. Exploitation Analysis

Analyze how LOLA balances exploration and exploitation:

1. **Arm selection frequency**: Plot how often each arm is selected over time
2. **Comparison to UCB**: Does LOLA explore less than standard UCB? (It should, because LLM predictions reduce exploration need)
3. **Convergence speed**: How quickly does LOLA identify the best arm compared to UCB?

### Task 5.6: Sensitivity Analysis

Test LOLA's sensitivity to:

1. **LLM prediction quality**: What happens if you add noise to the LLM predictions?

   ```python
   noisy_prediction = true_prediction + epsilon * Normal(0, 1)
   # Vary epsilon to simulate different LLM quality levels
   ```
2. **Number of arms K**: Does LOLA's advantage change with more/fewer headlines per test?
3. **Varying τ**: Already covered in Table 7, but analyze the trend — LOLA's advantage over UCB decreases with more impressions (more time to explore), while its advantage over Pure LLM increases (more time to correct LLM errors).

---

## 🛑 CHECKPOINT 5: Numerical Experiments Complete

**Before proceeding, confirm:**

- [ ] All algorithms compared across all τ values
- [ ] Table 7 replicated
- [ ] Cumulative regret curves generated
- [ ] Statistical significance testing completed
- [ ] Sensitivity analysis done

**Present for review:**

1. Table 7 replication — your results vs. paper's results
2. Regret curve figures
3. Statistical significance summary
4. Sensitivity analysis findings
5. Any discrepancies with the paper

**STOP and wait for approval to proceed to Phase 6.**

---

## PHASE 6: Extensions

### Task 6.1: Thompson Sampling

Implement Thompson Sampling with LLM priors:

```python
def thompson_sampling_llm(arm_stats, llm_predictions, alpha=1, beta=1):
    """
    Standard Thompson Sampling with Beta priors.
    Extension: use LLM predictions to set informative priors.
    """
    samples = {}
    for k, stats in arm_stats.items():
        # Standard: Beta(alpha, beta) with alpha=1, beta=1 (uniform prior)
        # Extended: set prior mean to LLM prediction
        # e.g., if p_llm = 0.05, set alpha_prior / (alpha_prior + beta_prior) = 0.05
        alpha_post = stats['alpha_prior'] + stats['successes']
        beta_post = stats['beta_prior'] + stats['failures']
        samples[k] = np.random.beta(alpha_post, beta_post)
    return max(samples, key=samples.get)
```

Compare LOLA- Thompson Sampling with LOLA- UCB.

### Task 6.2: Best Arm Identification (BAI)

Adapt LOLA to the Best Arm Identification setting:

- **Objective**: Identify the arm with the highest CTR with probability at least 1-δ, using as few samples as possible
- **Algorithm**: Uniform sampling with LLM-informed stopping rule
- **LOLA-BAI variant**: Use LLM predictions to reduce the candidate set early, focusing sampling budget on uncertain arms

Compare:

- Sample complexity of LOLA-BAI vs. standard uniform sampling
- Accuracy of best arm identification

### Task 6.3: Contextual Bandits

Extend to contextual bandit settings:

1. **Linear contextual bandit**:

   ```python
   # Each headline has features x_k (embedding vector)
   # Expected reward: E[r | x] = x^T θ
   # LinUCB: select arm k = argmax_k [ x_k^T θ̂ + α ||x_k||_A^{-1} ]
   ```

   Use headline embeddings as context features.
2. **LOLA-contextual**: Combine LLM predictions with LinUCB's confidence bounds.
3. **Evaluation**: Compare standard LinUCB vs. LOLA-contextual on test set.

**Note**: This extension requires modifying the simulation framework to handle contextual features.

### Task 6.4: Compile Extension Results

Create a comprehensive comparison table:

| Algorithm           | τ=100 | τ=500 | τ=1000 |
| ------------------- | ------ | ------ | ------- |
| UCB                 | ...    | ...    | ...     |
| E&C (ρ=0.3)        | ...    | ...    | ...     |
| Pure LLM            | ...    | ...    | ...     |
| LOLA-UCB (original) | ...    | ...    | ...     |
| LOLA-Thompson       | ...    | ...    | ...     |
| LOLA-BAI            | ...    | ...    | ...     |
| LOLA-Contextual     | ...    | ...    | ...     |

Save to `output/tables/extension_results.csv`

---

## 🛑 CHECKPOINT 6: Extensions Complete

**Before proceeding, confirm:**

- [ ] Thompson Sampling implemented and compared
- [ ] Best Arm Identification implemented and compared
- [ ] Contextual bandits implemented (if feasible)
- [ ] Extension results compiled

**Present for review:**

1. Extension comparison table
2. Key findings from each extension
3. Any practical limitations encountered

**STOP and wait for approval to proceed to Phase 7.**

---

## PHASE 7: Paper Writing and Final Deliverables

### Task 7.1: Abstract (150-200 words)

Write an abstract that:

- States the research question (how to combine LLMs with online learning for content experimentation)
- Describes the data and method (Upworthy data, LOLA framework, LLM-2UCBs algorithm)
- Summarizes findings (LOLA outperforms standard bandits and pure LLM approaches)
- Notes extensions (Thompson Sampling, BAI, contextual bandits)
- Highlights contributions and limitations

### Task 7.2: Introduction (~1500 words)

Structure:

1. **Hook**: Importance of content experimentation in digital media, scale of A/B testing
2. **Research question**: Can LLMs improve online learning for content experiments?
3. **Approach**: Replicate Ye et al. (2025), propose extensions
4. **Findings**: Preview your results
5. **Contribution**: Replication, validation, extensions
6. **Roadmap**: Paper structure

### Task 7.3: Background (~1500 words)

Cover:

1. **Content experimentation**: How A/B testing works in digital media, the Upworthy case
2. **Multi-armed bandits**: Formal setup, UCB, Thompson Sampling, Explore-and-Commit
3. **LLMs for prediction**: Zero-shot prompting, in-context learning, fine-tuning, embeddings
4. **Gap**: How to bridge LLM predictions with online learning

### Task 7.4: Data (~1000 words)

Describe:

1. **Upworthy Research Archive**: Source, scale, contents
2. **Data structure**: Headline tests, impressions, clicks, CTRs
3. **Preprocessing**: Cleaning, train/validation/test split (70/10/20 chronological)
4. **Summary statistics**: Reference Table 2
5. **Variable definitions**: CTR, number of arms K, budget τ

### Task 7.5: Methodology (~2000 words)

Explain:

1. **Problem formulation**: Multi-armed bandit setup, regret definition
2. **LOLA framework**: Two-step approach (offline LLM + online learning)
3. **Algorithm 1 (LLM-2UCBs)**: Full algorithm with mathematical notation
4. **Pure LLM approaches**: Prompt-based, embedding-based, LoRA fine-tuning
5. **Baseline algorithms**: UCB, Explore-and-Commit, Pure LLM
6. **Extensions**: Thompson Sampling with LLM priors, BAI, contextual bandits

**Key formulas to include:**

*Regret definition:*

```
R(T) = T × μ* − Σ_{t=1}^{T} μ_{a_t}
```

where μ* = max_k μ_k (best arm's CTR), and μ_{a_t} is the CTR of the arm selected at time t.

*Standard UCB:*

```
a_t = argmax_k [ p̂_k^t + α × sqrt(log(t) / n_k^t) ]
```

*LLM-2UCBs:*

```
U_k^1 = p̄_k + α × sqrt(log(t) / n_k)
U_k^2 = (c_k + p̄_k × n_max) / (n_k + n_max) + α × sqrt(log(t) / (n_k + n_max))
a_t = argmax_k min{U_k^1, U_k^2}
```

### Task 7.6: Results (~2500 words)

Present:

1. **Pure LLM prediction results** (Table 6 replication)
2. **Main comparison** (Table 7 replication): LOLA vs. UCB, E&C, Pure LLM
3. **Cumulative regret analysis**: Regret curves, convergence speed
4. **Hyperparameter sensitivity**: α and n_max tuning results
5. **Exploration vs. exploitation**: Arm selection analysis
6. **Extension results**: Thompson Sampling, BAI, contextual bandits
7. **Sensitivity to LLM quality**: Noisy prediction experiments

For each result:

- State the metric and values
- Compare to the original paper
- Interpret the magnitude and practical significance

### Task 7.7: Discussion and Conclusion (~1000 words)

Address:

1. **Summary**: What did you find? Does LOLA work as claimed?
2. **Replication assessment**: How well do your results match the original?
3. **Extension insights**: Which extensions add value?
4. **Practical implications**: When should practitioners use LOLA?
5. **Limitations**: Compute costs, data period, API dependencies
6. **Future work**: Newer LLMs, different content domains, large-scale deployment
7. **Conclusion**: Bottom line message

### Task 7.8: Tables and Figures

**Required tables:**

1. Table 2 — Data summary statistics
2. Table 6 — Pure LLM prediction performance
3. Table 7 — LOLA comparison across τ values
4. Extension comparison table (all algorithms)

**Required figures:**

1. CTR distribution (exploratory)
2. Cumulative regret curves (one per τ, or combined)
3. LOLA advantage trend over τ (line plot showing % improvement vs. τ)
4. Hyperparameter heatmaps (α × n_max grid)
5. Sensitivity to LLM prediction quality
6. Extension comparison bar chart

### Task 7.9: References

Create bibliography with **only verified citations**.

Use consistent format (e.g., APA style):

```
Ye, Z., Yoganarasimhan, H., & Zheng, Y. (2025). "LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments."
```

Include all papers cited in the literature review (Phase 1).

---

## 🛑 CHECKPOINT 7: Paper Draft Complete

**Before proceeding, confirm:**

- [ ] All sections written
- [ ] Tables and figures created
- [ ] References verified
- [ ] Paper is coherent and complete

**Present for review:**

1. Complete paper draft
2. All tables and figures
3. Bibliography

**STOP and wait for approval to proceed to final deliverables.**

---

## PHASE 8: Code Organization and Final Deliverables

### Task 8.1: Organize Analysis Code

Structure code files:

```
code/
├── 00_setup.py              # Package imports, paths, random seeds
├── 01_data_preprocessing.py # Load, clean, split Upworthy data
├── 02_pure_llm_prompt.py    # Prompt-based CTR prediction
├── 03_pure_llm_embedding.py # Embedding-based CTR prediction
├── 04_pure_llm_finetune.py  # LoRA fine-tuning for CTR prediction
├── 05_bandit_algorithms.py  # UCB, E&C, LLM-2UCBs, Pure LLM
├── 06_experiments.py        # Main numerical experiments
├── 07_extensions.py         # Thompson Sampling, BAI, contextual bandits
├── 08_figures.py            # Create all figures
├── 09_tables.py             # Format and export tables
└── utils.py                 # Helper functions (simulation, evaluation)
```

### Task 8.2: Create Requirements File

```
# requirements.txt
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
scipy>=1.9.0
openai>=1.0.0              # For GPT API calls
scikit-learn>=1.2.0         # For regression models
transformers>=4.36.0        # For LLM fine-tuning
peft>=0.7.0                 # For LoRA
torch>=2.1.0                # For training
sentence-transformers>=2.2.0 # Alternative embeddings
tqdm>=4.65.0                # Progress bars
```

### Task 8.3: Documentation

Create `README.md` explaining:

- Project overview and paper being replicated
- How to reproduce results (step-by-step)
- Data sources and download instructions
- Computing requirements (especially for LoRA fine-tuning)
- File structure and description
- API keys needed (OpenAI, etc.)

### Task 8.4: Final Validation

Run the full pipeline from scratch:

1. Start with raw Upworthy data
2. Preprocess data and create splits
3. Train all Pure LLM models (or load cached results)
4. Run all bandit experiments
5. Generate all tables and figures
6. Verify outputs match what's in the paper

**Reproducibility checklist:**

- [ ] All random seeds set and documented
- [ ] No hardcoded paths (use relative paths or config)
- [ ] API keys loaded from environment variables (not hardcoded)
- [ ] Code runs end-to-end without manual intervention
- [ ] Output files are reproducible

---

## 🛑 FINAL CHECKPOINT: Project Complete

**Confirm all deliverables:**

- [ ] Complete paper (Markdown or PDF)
- [ ] All analysis code organized and documented
- [ ] All data files (or download instructions)
- [ ] All tables and figures
- [ ] `requirements.txt`
- [ ] `README.md`
- [ ] `notes/` with all documentation files

**Present final deliverables for review.**

---

## Appendix: Original Paper Key Results (Reference)

### Algorithm 1: LLM-2UCBs (Pseudocode)

```
Input: K arms (headlines), LLM predictions p̄_k, hyperparameters α, n_max
Initialize: n_k ← 1, c_k ← 0 for all k ∈ {1,...,K}

for t = 1, 2, ..., T do:
    for k = 1, 2, ..., K do:
        U_k^1 = p̄_k + α × sqrt(log(t) / n_k)
        U_k^2 = (c_k + p̄_k × n_max) / (n_k + n_max) + α × sqrt(log(t) / (n_k + n_max))
    end for
    a_t = argmax_k min{U_k^1, U_k^2}
    Observe reward r_{a_t} ∈ {0, 1}
    n_{a_t} ← n_{a_t} + 1
    c_{a_t} ← c_{a_t} + r_{a_t}
    p̄_{a_t} ← c_{a_t} / n_{a_t}
end for
```

### Table 2: Data Summary Statistics

| Statistic                   | Value         |
| --------------------------- | ------------- |
| Number of headline tests    | 17,681        |
| Number of headline packages | 77,245        |
| Total impressions (test)    | 277,338,713   |
| Total clicks                | 3,741,517     |
| Total impressions (all)     | 2,351,171,402 |
| Average headlines per test  | 4.37          |
| Time period                 | 2013–2015    |

### Table 6: Pure LLM Method Performance

| Method                           | Accuracy |
| -------------------------------- | -------- |
| Random guess                     | 33.02%   |
| Human respondents                | ~random  |
| Prompt (GPT-4)                   | 39.96%   |
| Embedding (OpenAI-256E + Linear) | 46.28%   |
| LoRA fine-tuning (Llama-3-8B)    | 46.86%   |

### Table 7: Percentage Improvement in Reward (LOLA vs. Baselines)

| τ   | LOLA vs UCB | LOLA vs Pure LLM | LOLA vs E&C |
| ---- | ----------- | ---------------- | ----------- |
| 50   | 6.95%****   | 0.09%            | 8.69%****   |
| 100  | 6.38%****   | 1.03%**          | 7.72%****   |
| 200  | 4.98%****   | 1.78%****        | 8.16%****   |
| 400  | 3.96%****   | 3.02%****        | 5.76%****   |
| 600  | 3.04%****   | 3.49%****        | 4.83%****   |
| 800  | 2.35%****   | 4.20%****        | 5.36%****   |
| 1000 | 2.23%****   | 5.02%****        | 5.08%****   |

Note: **** p<0.01, ** p<0.05, * p<0.1

---

## Quality Standards Reminder

### Statistical Standards

- Report point estimates with standard errors AND confidence intervals
- Use paired statistical tests for comparing algorithms (paired t-test or Wilcoxon)
- Interpret null results correctly ("cannot reject null" ≠ "no effect")
- Set random seeds and report them for reproducibility

### Writing Standards

- Clear, active prose
- Define all variables and acronyms (CTR, UCB, LLM, etc.)
- Present mathematical notation consistently
- Appropriate hedging on causal claims (bandit results are observational simulations)

### Reproducibility Standards

- All results reproducible from code
- No manual steps in the pipeline
- Seeds set for all stochastic elements
- API keys from environment variables, never hardcoded

### Citation Standards

- Every cited paper must be verified to exist
- No hallucinated citations
- Consistent citation format (APA recommended)
- Include DOIs or URLs where available
