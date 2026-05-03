# Extension Rationale

## 1. Why Extend LOLA?

### 1.1 Incomplete Extensions in Original Paper
The original paper (Ye et al., 2025) briefly discusses Thompson Sampling, Best Arm Identification (BAI), and contextual bandits in its extensions section but does not fully develop them. There is significant room to:
- Formalize and empirically evaluate Thompson Sampling with LLM priors
- Design and test LOLA-style Best Arm Identification algorithms
- Explore contextual bandit formulations with headline embeddings

### 1.2 Theoretical Gap
The LLM-as-prior framework is demonstrated only with UCB. The paper does not investigate whether LLM predictions can serve as informative priors in other bandit frameworks, particularly Thompson Sampling, where the Bayesian interpretation is more natural.

### 1.3 Practical Value
- **Thompson Sampling** is widely used in industry (Microsoft, Netflix, Uber) and often outperforms UCB in practice. Demonstrating LOLA-Thompson Sampling would broaden the practical applicability.
- **Best Arm Identification** is relevant when the goal is to select a single winning headline rather than maximize cumulative clicks. Many A/B testing platforms operate in this regime.
- **Contextual bandits** extend LOLA to settings where user or content features influence CTR, enabling personalization.

### 1.4 LLM Quality Sensitivity
The paper uses Llama-3-8B and GPT-4. Understanding how LOLA degrades with lower-quality predictions (simulated via noise injection) is critical for practitioners deciding whether the added complexity of LLM integration is worthwhile.

---

## 2. Proposed Extensions

### 2.1 Thompson Sampling with LLM Priors (LOLA-TS)

**Core idea:** Instead of UCB confidence bounds, use LLM predictions to set informative Beta priors in Thompson Sampling.

**Algorithm:**
```
For each arm k:
  α_k^(prior), β_k^(prior) ← set from LLM prediction p̄_k
  e.g., α_k^(prior) = p̄_k × n_prior, β_k^(prior) = (1 - p̄_k) × n_prior

At each step t:
  For each arm k:
    θ_k ~ Beta(α_k^(prior) + successes_k, β_k^(prior) + failures_k)
  Select arm with highest θ_k
  Observe reward and update successes/failures
```

**Research questions:**
- Does LOLA-TS outperform LOLA-UCB (LLM-2UCBs)?
- How sensitive is LOLA-TS to the prior strength (n_prior)?
- Is LOLA-TS more robust to hyperparameter choice than LOLA-UCB?

### 2.2 Best Arm Identification with LLM Guidance (LOLA-BAI)

**Core idea:** Use LLM predictions to reduce the candidate set early, focusing the sampling budget on uncertain arms.

**Algorithm variants to test:**
1. **LOLA-BAI-Elimination:** Use LLM predictions to eliminate arms with very low predicted CTRs; run successive elimination on remaining arms
2. **LOLA-BAI-Sampling:** Allocate more samples to arms where LLM prediction disagrees with empirical CTR (high uncertainty)
3. **LOLA-BAI-Threshold:** Stop exploring an arm once the confidence interval around its CTR is sufficiently separated from the best arm

**Evaluation metrics:**
- Probability of correct identification (PCI) as a function of sample budget
- Sample complexity to achieve target PCI (e.g., 95%)
- Comparison to uniform sampling and standard successive elimination

### 2.3 Contextual Bandits (LOLA-LinUCB)

**Core idea:** Extend to settings where headlines have observable features (embeddings), using the LinUCB framework with LLM-predicted priors.

**Algorithm:**
```
Context: x_k ∈ R^d (headline embedding)
Expected reward: E[r | x_k] = x_k^T θ

LOLA-LinUCB:
  θ̂ ← Ridge regression on observed (x, r) pairs
  V ← regularized design matrix
  a_t = argmax_k [ x_k^T θ̂ + α × ||x_k||_{V^{-1}} ]

  LLM prior integration:
  Initialize V with n_max × Σ_prior (covariance from LLM predictions)
  Initialize b with n_max × X^T p̄_llm (weighted by LLM predictions)
```

**Evaluation:** Compare standard LinUCB vs. LOLA-LinUCB on the test set.

### 2.4 LLM Quality Sensitivity Analysis

**Core idea:** Systematically degrade LLM prediction quality to understand LOLA's robustness.

**Method:** Add Gaussian noise to LLM predictions:
```
p̄_k_noisy = clip(p̄_k + ε × N(0, σ_train), 0, 1)
```
where ε controls noise level and σ_train is the standard deviation of training CTRs.

**Metrics:** Plot LOLA performance advantage over UCB as a function of LLM prediction accuracy (best-arm identification accuracy).

---

## 3. Research Questions

1. Does LOLA-Thompson Sampling outperform LOLA-UCB? Under what conditions?
2. Can LLM predictions reduce sample complexity in Best Arm Identification?
3. Does contextual information (headline embeddings) improve headline selection beyond non-contextual bandits?
4. How sensitive is LOLA's advantage to the quality of LLM predictions? At what accuracy level does LOLA become indistinguishable from standard UCB?
5. How do the extensions interact? Does combining LLM priors with contextual features yield additive benefits?

---

## 4. Limitations to Acknowledge

### 4.1 Data Limitations
- The Upworthy data is from 2013–2015; content consumption patterns and headline writing conventions have evolved
- The data is from a single publisher (Upworthy) focused on viral/social news; generalizability to other content domains is uncertain
- A/B tests are conducted on headlines within the same article (intra-article comparison), not cross-article selection

### 4.2 Computational Limitations
- LoRA fine-tuning of Llama-3-8B requires GPU resources (originally A100 80GB); our RTX 3090 24GB can run QLoRA (4-bit) but with potential quality degradation
- Prompt-based methods depend on OpenAI API availability and cost; not fully reproducible without API access

### 4.3 Methodological Limitations
- Simulation uses actual CTRs as ground truth; real-world CTRs have additional noise from position effects, time-of-day effects, etc.
- The train/test split is random, not chronological (though the paper shows chronological results are similar)
- LLM predictions are offline (fixed before bandit simulation); a fully online approach where the LLM is updated during the experiment is not explored

### 4.4 Scope Limitations
- This replication does not implement the FALCON algorithm mentioned in the paper's extensions
- Contextual bandits assume static context (headline embeddings); dynamic user features are not modeled
- No comparison with more recent bandit algorithms (e.g., neural bandits, deep contextual bandits)
