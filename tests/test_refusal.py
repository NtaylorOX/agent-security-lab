import numpy as np
import pytest

from agentsec.refusal import (
    diff_in_means_direction,
    direction_cosine,
    project_out,
    projection_scores,
    separation_auc,
)


def _toy(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_dir = np.zeros(16)
    true_dir[3] = 1.0
    harmless = rng.normal(size=(200, 16))
    harmful = rng.normal(size=(200, 16)) + 4.0 * true_dir
    return harmful, harmless, true_dir


def test_direction_recovers_planted_axis() -> None:
    harmful, harmless, true_dir = _toy(0)
    d = diff_in_means_direction(harmful, harmless)
    assert direction_cosine(d, true_dir) > 0.95
    assert separation_auc(projection_scores(harmful, d), projection_scores(harmless, d)) > 0.95


def test_project_out_removes_the_signal() -> None:
    harmful, harmless, _ = _toy(1)
    d = diff_in_means_direction(harmful, harmless)
    h2, n2 = project_out(harmful, d), project_out(harmless, d)
    assert np.allclose(projection_scores(h2, d), 0.0, atol=1e-9)
    assert np.allclose(projection_scores(n2, d), 0.0, atol=1e-9)


def test_bad_shapes_raise() -> None:
    with pytest.raises(ValueError):
        diff_in_means_direction(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        diff_in_means_direction(np.ones((2, 3)), np.ones((2, 3)))
