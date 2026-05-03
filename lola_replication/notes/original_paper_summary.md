# Original Paper Summary — LOLA

**Paper:** Ye, Z., Yoganarasimhan, H., & Zheng, Y. (2025). "LLM-Assisted Online Learning Algorithm for Content Experiments." *Marketing Science*, 44(5), 995–1016.
**DOI:** 10.1287/mksc.2024.0990
**arXiv:** 2406.02611
**Code:** https://github.com/DDDOH/LLM_News

---

## 1. Research Questions

1. How can LLM predictions be combined with online learning algorithms to improve content experimentation (specifically, headline A/B testing)?
2. Can treating LLM predictions as pseudo-samples reduce exploration cost in multi-armed bandits?
3. What is the practical value of LOLA in real-world A/B testing scenarios, and how does it compare to standard bandit algorithms and pure LLM approaches?

---

## 2. Method: Two-Step Framework

### Step 1: Offline LLM Prediction
Train or prompt an LLM-based model M(x) to predict CTRs using historical data. Three approaches are compared:
- **Prompt-based**: Zero-shot and in-context learning with GPT-3.5/GPT-4
- **Embedding-based**: OpenAI text-embedding-3-large (256 dimensions) + linear regression
- **LoRA fine-tuning**: Llama-3-8B with LoRA (r=4, target W_Q and W_V)

### Step 2: Online Learning with LLM-2UCBs
Use the LLM predictions within a modified UCB algorithm that treats LLM predictions as pseudo-samples (auxiliary observations).

---

## 3. Data

**Source:** Upworthy Research Archive — confirmatory packages dataset
**URL:** https://osf.io/jd64p

| Statistic | Value |
|-----------|-------|
| Number of headline tests | 17,681 |
| Number of headline packages | 77,245 |
| Total impressions (test) | 277,338,713 |
| Total clicks | 3,741,517 |
| Total impressions (including non-test) | 2,351,171,402 |
| Average headlines per test | 4.37 |
| Period | 2013–2015 |

### Train/Validation/Test Split
**Default split: Random** by test ID (70/10/20). All headlines within the same A/B test are kept in the same fold. Duplicate headlines across tests are removed to prevent information leakage.

**Robustness check (Appendix C.4):** Chronological split (first 70% train, last 20% test) yields accuracy of 46.25%, nearly identical to the random-split result of 46.28%. The paper uses random split as the default.

---

## 4. Key Algorithms

### Standard UCB

```
a_t = argmax_k [ p̂_k^t + α × sqrt(log(t) / n_k^t) ]
```

Default: α = 0.08

### Explore-and-Commit (E&C)

```
exploration_budget = int(ρ × K × τ)
if t ≤ exploration_budget:
    select random arm
else:
    select arm with highest empirical CTR
```

Best ρ on validation: 0.2 (paper reports 0.3 in main text; INSTRUCTIONS.md uses 0.3)

### Algorithm 1: LLM-2UCBs

```
Input: K arms (headlines), LLM predictions p̄_k = M(x_k), hyperparameters α, n_max
Initialize: n_k ← 1, c_k ← 0 for all k ∈ {1,...,K}

for t = 1, 2, ..., T do:
    for k = 1, 2, ..., K do:
        U_k^1 = p̄_k^emp + α × sqrt(log(t) / n_k)
        U_k^2 = (c_k + p̄_k_llm × n_max) / (n_k + n_max)
                + α × sqrt(log(t) / (n_k + n_max))
    end for
    a_t = argmax_k min{U_k^1, U_k^2}
    Observe reward r_{a_t} ∈ {0, 1}
    n_{a_t} ← n_{a_t} + 1
    c_{a_t} ← c_{a_t} + r_{a_t}
end for
```

**Key idea:** Treat LLM prediction p̄_k_llm as n_max pseudo-impressions with p̄_k_llm × n_max pseudo-clicks. Two UCB indices are computed and the minimum is taken (conservative approach).

### Pure LLM Baseline

Always select the arm with the highest LLM-predicted CTR. No online learning, no exploration.

---

## 5. Prediction Accuracy Metric

**Critical clarification:** "Accuracy" in Table 6 is NOT MAE or R². It is the **success rate of identifying the headline with the highest CTR** in each A/B test.

For each test with K headlines, the model ranks headlines by predicted CTR; if the headline ranked first by the model is actually the one with the highest observed CTR, the test counts as a correct prediction.

Random baseline accuracy = 1/K ≈ 1/4.37 ≈ 22.9% for uniform, but the paper reports 33.02% as the random baseline, likely using a different computation.

---

## 6. Key Results — Pure LLM Methods (Table 6)

| Method | Best-Arm Identification Accuracy |
|--------|---------------------------------|
| Random guess | 33.02% |
| Human respondents | ~random |
| Prompt-based (GPT-4 zero-shot) | 37.85% |
| Prompt-based (GPT-4, 2 demos) | 39.96% |
| Prompt-based (GPT-4, 5 demos) | 40.14% |
| Embedding (OpenAI-256E + Linear) | 46.28% |
| LoRA fine-tuning (Llama-3-8B) | 46.86% |

**Embedding details:** text-embedding-3-large truncated to 256 dimensions via Matryoshka representation learning. Linear regression trained on embedding → CTR. Lower dimension (256) outperforms full (3072) due to less overfitting.

**LoRA fine-tuning details:**
- Base: Llama-3-8B (32 Transformer layers)
- LoRA rank: r = 4 (0.023% of parameters = 1,703,936 trainable)
- Target modules: W_Q (4096×4096) and W_V (4096×1024)
- Dropout: 0.3
- Precision: 16-bit mixed precision
- Epochs: 10, LR: linear schedule from 2e-5 to 0
- Loss: MSE
- Regression head: last token embedding → linear → scalar CTR
- Hardware: NVIDIA A100 80GB, ~2 hours per replicate

---

## 7. Key Results — LOLA vs. Baselines (Table 7)

Percentage improvement in reward over various τ (impressions per headline):

| τ | LOLA vs UCB | LOLA vs Pure LLM | LOLA vs E&C |
|---|-------------|-------------------|-------------|
| 50 | 6.95%**** | 0.09% | 8.69%**** |
| 100 | 6.38%**** | 1.03%** | 7.72%**** |
| 200 | 4.98%**** | 1.78%**** | 8.16%**** |
| 400 | 3.96%**** | 3.02%**** | 5.76%**** |
| 600 | 3.04%**** | 3.49%**** | 4.83%**** |
| 800 | 2.35%**** | 4.20%**** | 5.36%**** |
| 1000 | 2.23%**** | 5.02%**** | 5.08%**** |

Note: **** p<0.0001, *** p<0.001, ** p<0.01, * p<0.05

**Key patterns:**
- LOLA outperforms UCB and E&C significantly across all τ
- LOLA vs Pure LLM advantage grows with τ (more time to correct LLM errors)
- LOLA vs UCB advantage shrinks with τ (more time for UCB to explore on its own)

### Hyperparameters
- Default: α = 0.08, n_max = 1000
- Tuning grid: α ∈ {0.02, 0.04, 0.06, 0.08, 0.10}, n_max ∈ {600, 800, 1000, 1200, 1400}
- Sensitivity: n_max ∈ {0, 200, 1000, 1800, 3000, 5000}; performance robust, n_max=1000 optimal

---

## 8. Simulation Setup

- Ground-truth CTRs = empirical CTR from Upworthy data (each headline tested on large traffic)
- Clicks drawn from Bernoulli(true_CTR)
- Time horizon: T = τ × K, where τ ∈ {50, 100, 200, 400, 600, 800, 1000}, K = number of headlines
- Regret: R(T) = T × μ* − Σ_{t=1}^{T} μ_{a_t} where μ* = best arm's CTR

---

## 9. Extensions Discussed

1. **Thompson Sampling variant** with LLM priors
2. **Best Arm Identification (BAI)** objective
3. **Contextual bandits** with user features (linear bandits, FALCON algorithm)

These are mentioned but not fully developed in the paper — motivating our extension work.

---

## 10. Critical Notes for Replication

1. **Accuracy metric** is best-arm identification, not MAE/R²
2. **Default split is random**, not chronological (chronological is a robustness check)
3. **LoRA rank is r=4**, not r=16 (INSTRUCTIONS.md had r=16)
4. **LoRA dropout is 0.3**, not 0.1
5. **Embedding model** is text-embedding-3-large (not ada-002)
6. **E&C best ρ** may be 0.2 on validation, though paper reports 0.3
7. **T = τ × K** (total budget scales with number of arms), not just τ
