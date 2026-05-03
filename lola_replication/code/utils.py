"""
utils.py — Shared helper functions for simulation, evaluation, and metrics.
"""
import numpy as np


def bernoulli_reward(ctr: float) -> int:
    """Draw a binary reward from Bernoulli(ctr)."""
    return int(np.random.random() < ctr)


def compute_ctr(clicks: int, impressions: int) -> float:
    """Compute click-through rate."""
    return clicks / impressions if impressions > 0 else 0.0


def cumulative_regret(rewards: list, best_ctr: float) -> list:
    """Compute cumulative regret at each step.

    regret_t = t * best_ctr - sum(rewards[:t])
    """
    cum_rewards = np.cumsum(rewards)
    t = np.arange(1, len(rewards) + 1)
    return t * best_ctr - cum_rewards


def paired_test(rewards_a: list, rewards_b: list, test="wilcoxon"):
    """Run paired statistical test between two sets of per-test rewards."""
    from scipy.stats import ttest_rel, wilcoxon
    if test == "wilcoxon":
        stat, pval = wilcoxon(rewards_a, rewards_b, alternative="two-sided")
    else:
        stat, pval = ttest_rel(rewards_a, rewards_b)
    return stat, pval


def significance_stars(pval: float) -> str:
    """Convert p-value to significance stars."""
    if pval < 0.01:
        return "****"
    elif pval < 0.05:
        return "***"
    elif pval < 0.1:
        return "**"
    elif pval < 0.15:
        return "*"
    return ""
