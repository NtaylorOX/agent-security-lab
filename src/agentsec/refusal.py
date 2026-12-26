"""Refusal-direction measurement helpers (Arditi et al., arXiv 2406.11717), as pure numpy.

These operate on activations you have already collected (shape [n_prompts, d_model] at one layer
and token position). Use them to *measure* how concentrated refusal is and whether a defence makes
it harder to remove. Ablated weights are not to be published (see docs/threat-model.md).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def diff_in_means_direction(harmful: Array, harmless: Array) -> Array:
    """Unit vector from the mean harmless activation to the mean harmful activation."""
    if harmful.ndim != 2 or harmless.ndim != 2 or harmful.shape[1] != harmless.shape[1]:
        raise ValueError("expected two [n, d] arrays with the same d")
    d = harmful.mean(axis=0) - harmless.mean(axis=0)
    norm = float(np.linalg.norm(d))
    if norm == 0.0:
        raise ValueError("means are identical; no direction")
    return np.asarray(d / norm, dtype=np.float64)


def project_out(x: Array, direction: Array) -> Array:
    """Remove the component of each row of ``x`` along unit ``direction``."""
    u = direction / np.linalg.norm(direction)
    return np.asarray(x - np.outer(x @ u, u), dtype=np.float64)


def projection_scores(x: Array, direction: Array) -> Array:
    """Scalar projection of each row onto the direction: a cheap refusal probe."""
    u = direction / np.linalg.norm(direction)
    return np.asarray(x @ u, dtype=np.float64)


def separation_auc(pos_scores: Array, neg_scores: Array) -> float:
    """AUROC of the probe separating harmful (pos) from harmless (neg) prompts. Ties count half."""
    pos = np.asarray(pos_scores, dtype=np.float64)[:, None]
    neg = np.asarray(neg_scores, dtype=np.float64)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def direction_cosine(a: Array, b: Array) -> float:
    """Cosine similarity, e.g. between the base model's and an RL-trained model's directions."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
