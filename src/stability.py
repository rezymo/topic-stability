"""Compare assignments without depending on arbitrary topic numbers."""

from itertools import combinations
import numpy as np
from sklearn.metrics import adjusted_rand_score


def agreement(runs):
    """Compute mean pairwise agreement on jointly supported documents.

    Args:
        runs: List of assignment and support-mask pairs.

    Returns:
        Mean adjusted Rand index across run pairs.
    """
    scores = []
    for (first, mask), (second, other) in combinations(runs, 2):
        shared = mask & other
        if shared.sum() < 2:
            raise ValueError("Too few comparable posts.")
        scores.append(adjusted_rand_score(first[shared], second[shared]))
    return float(np.mean(scores))
