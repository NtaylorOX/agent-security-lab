"""Two linear baselines, to show how much of the energy needs no graph network at all.

- composition: a fixed energy per atom of each element. It knows the formula and not the structure.
- pair distances: adds a smoothed histogram of distances for each pair of elements, so it knows
  every two-body distance but nothing about angles or how pairs combine.
"""

from __future__ import annotations

import numpy as np

from chemgnn.data import ELEMENTS, Array, Molecules, composition


def pair_histogram(mols: Molecules, bins: int = 48, reach: float = 8.0, chunk: int = 2048) -> Array:
    """(molecules, 15 * bins) Gaussian-smoothed distance counts per unordered element pair."""
    k = len(ELEMENTS)
    pair_id = np.zeros((k, k), np.int64)
    upper = np.triu_indices(k)
    pair_id[upper] = np.arange(len(upper[0]))
    pair_id = np.maximum(pair_id, pair_id.T)
    lookup = np.zeros(max(ELEMENTS) + 1, np.int64)
    lookup[list(ELEMENTS)] = np.arange(k)
    centres = np.linspace(0.8, reach, bins)
    width = centres[1] - centres[0]
    out = np.zeros((len(mols), len(upper[0]) * bins), np.float32)
    for n in np.unique(mols.sizes):
        i, j = np.triu_indices(n, k=1)
        if not len(i):
            continue
        same = np.flatnonzero(mols.sizes == n)
        for start in range(0, len(same), chunk):
            ids = same[start : start + chunk]
            atoms = mols.offsets[ids][:, None] + np.arange(n)
            pos, el = mols.pos[atoms], lookup[mols.z[atoms]]
            dist = np.linalg.norm(pos[:, i] - pos[:, j], axis=-1)
            # Each distance only reaches the few bins near it, so skip the rest.
            nearest = np.rint((dist - centres[0]) / width).astype(np.int64)
            row = np.arange(len(ids))[:, None]
            column = pair_id[el[:, i], el[:, j]] * bins
            flat = np.zeros(len(ids) * out.shape[1])
            for offset in range(-3, 4):
                b = nearest + offset
                ok = (b >= 0) & (b < bins)
                value = np.exp(-0.5 * ((dist - (centres[0] + b * width)) / width) ** 2)
                where = row * out.shape[1] + column + b
                flat += np.bincount(where[ok], weights=value[ok], minlength=len(flat))
            out[ids] = flat.reshape(len(ids), -1)
    return out


def ridge(x: Array, y: Array, alpha: float) -> Array:
    """Weights minimising |x w - y|^2 + alpha |w|^2."""
    return np.asarray(np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y))


def fit_composition(mols: Molecules, train: Array) -> Array:
    """Energy per atom of each element, by least squares on the training molecules."""
    return ridge(composition(mols)[train], mols.energy[train], 1e-8)


def run_baselines(mols: Molecules, train: Array, val: Array, test: Array) -> dict[str, float]:
    """Test mean absolute errors in eV. The ridge strength is chosen on validation."""
    comp = composition(mols)
    y = mols.energy

    def mae(x: Array, w: Array, ids: Array) -> float:
        return float(np.abs(x[ids] @ w - y[ids]).mean())

    w = fit_composition(mols, train)
    x = np.concatenate([comp, pair_histogram(mols)], axis=1).astype(np.float64)
    fits = [(a, ridge(x[train], y[train], a)) for a in (1e-4, 1e-2, 1.0, 100.0)]
    alpha, best = min(fits, key=lambda f: mae(x, f[1], val))
    return {
        "mean": float(np.abs(y[test] - y[train].mean()).mean()),
        "composition": mae(comp, w, test),
        "pair_distances": mae(x, best, test),
        "pair_distances_alpha": alpha,
    }
