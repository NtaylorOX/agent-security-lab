import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
import jax
import jax.numpy as jnp
from flax import nnx

from chemgnn import checkpoint, data
from chemgnn.baselines import pair_histogram, run_baselines
from chemgnn.train import Config, Trainer, make_model

METHANE = """5
gdb 1\t157\t157\t157\t0.\t13.2\t-0.38\t0.11\t0.5\t35.3\t0.04\t-40.47893\t-40.4\t-40.4\t-40.4\t6.4
C\t-0.0126981359\t 1.0858041578\t 0.0080009958\t-0.535689
H\t 0.002150416\t-6.0313176*^-3\t 0.0019761204\t 0.133921
H\t 1.0117308433\t 1.4637511618\t 0.0002765748\t 0.133922
H\t-0.540815069\t 1.4475266138\t-0.8766437152\t 0.133923
H\t-0.5238136345\t 1.4379326443\t 0.9063972942\t 0.133923
1341.307\t1341.3284
C\tC
InChI=1S/CH4/h1H4\tInChI=1S/CH4/h1H4
"""
SMALL = Config(n_train=64, n_val=16, width=16, layers=2, batch_size=16, epochs=30, warmup_steps=5)


def toy(n: int, seed: int) -> data.Molecules:
    """Random clusters whose energy depends on both composition and distances."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, 9, n)
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3), -1).reshape(-1, 3) * 1.4
    z, pos, energy = [], [], []
    for size in sizes:
        zi = rng.choice(data.ELEMENTS, size)
        p = grid[rng.permutation(27)[:size]] + rng.normal(0, 0.1, (size, 3))
        dist = np.linalg.norm(p[:, None] - p[None], axis=-1)[np.triu_indices(size, 1)]
        z.append(zi)
        pos.append(p)
        energy.append(-0.5 * zi.sum() - np.exp(-dist).sum())
    return data.Molecules(
        z=np.concatenate(z).astype(np.int32),
        pos=np.concatenate(pos).astype(np.float32),
        offsets=np.concatenate([[0], np.cumsum(sizes)]),
        energy=np.array(energy),
        index=np.arange(1, n + 1),
    )


def test_parse_xyz_reads_u0_and_mathematica_exponents():
    index, z, pos, u0 = data.parse_xyz(METHANE)
    assert (index, z, u0) == (1, [6, 1, 1, 1, 1], -40.47893)
    assert pos[1][1] == pytest.approx(-0.0060313176)


def test_methane_atomisation_energy():
    ref = data.parse_atomref("   H     0.0  -0.500273  -0.4\n   C     0.0  -37.846772  -37.8\n")
    _, z, _, u0 = data.parse_xyz(METHANE)
    ev = (u0 - sum(ref[a] for a in z)) * data.HARTREE_TO_EV
    assert ev == pytest.approx(-17.17, abs=0.01)


def test_uncharacterised_indices_skip_the_header():
    text = "===\n#  Index  SMILES\n===\n     58    NC(=N)C#N  x\n 133866  C1C2  y\n===\n"
    assert data.parse_uncharacterised(text) == {58, 133866}


def test_split_is_disjoint_complete_and_seeded():
    parts = data.split(100, 60, 20, seed=1)
    assert sorted(np.concatenate(parts)) == list(range(100))
    assert all(np.array_equal(a, b) for a, b in zip(parts, data.split(100, 60, 20, 1), strict=True))
    assert not np.array_equal(parts[0], data.split(100, 60, 20, 2)[0])


def test_neighbours_match_brute_force():
    mols = toy(30, 0)
    edges = data.neighbours(mols, 2.5)
    for i in range(len(mols)):
        p = mols.pos[mols.offsets[i] : mols.offsets[i + 1]]
        want = {
            (a, b)
            for a in range(len(p))
            for b in range(len(p))
            if a != b and np.linalg.norm(p[a] - p[b]) < 2.5
        }
        part = slice(edges.offsets[i], edges.offsets[i + 1])
        assert set(zip(edges.src[part], edges.dst[part], strict=True)) == want


def _energies(mols: data.Molecules, ids: np.ndarray, nodes: int = 200, pairs: int = 2048):
    batch = data.collate(mols, data.neighbours(mols, 5.0), ids, len(ids) + 2, nodes, pairs)
    return np.asarray(make_model(SMALL)(jax.tree.map(jnp.asarray, batch)))[: len(ids)]


def test_prediction_ignores_padding_and_batch_mates():
    mols = toy(12, 1)
    together = _energies(mols, np.arange(12))
    alone = np.concatenate([_energies(mols, np.array([i]), 20, 128) for i in range(12)])
    np.testing.assert_allclose(together, alone, rtol=1e-4, atol=1e-4)


def test_prediction_is_invariant_to_rotation_reflection_translation_and_order():
    mols = toy(12, 2)
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    base = _energies(mols, np.arange(12))
    for sign in (1, -1):
        moved = data.Molecules(
            mols.z, (mols.pos @ (sign * q) + 3.0).astype(np.float32), *list(vars(mols).values())[2:]
        )
        np.testing.assert_allclose(_energies(moved, np.arange(12)), base, rtol=1e-3, atol=1e-3)
    order = np.concatenate(
        [
            rng.permutation(np.arange(a, b))
            for a, b in zip(mols.offsets, mols.offsets[1:], strict=False)
        ]
    )
    shuffled = data.Molecules(mols.z[order], mols.pos[order], *list(vars(mols).values())[2:])
    np.testing.assert_allclose(_energies(shuffled, np.arange(12)), base, rtol=1e-3, atol=1e-3)
    # and the check has teeth: changing a distance does change the energy
    stretched = data.Molecules(mols.z, mols.pos * 1.1, *list(vars(mols).values())[2:])
    assert np.abs(_energies(stretched, np.arange(12)) - base).max() > 1e-2


def test_training_learns_and_checkpoint_round_trips(tmp_path: Path):
    mols = toy(128, 3)
    train, val, test = data.split(len(mols), SMALL.n_train, SMALL.n_val, 0)
    t = Trainer(SMALL, mols, train)
    before = t.mae(train, t.params)
    for epoch in range(SMALL.epochs):
        t.epoch(epoch)
    assert t.mae(train, t.params) < 0.6 * before

    path = tmp_path / "m.safetensors"
    digest = checkpoint.save(path, checkpoint.flatten(t.params), {"scale": t.scale})
    arrays, meta = checkpoint.load(path)
    assert len(digest) == 64 and json.dumps(meta) == json.dumps({"scale": t.scale})
    fresh = nnx.split(make_model(Config(**{**vars(SMALL), "seed": 9})), nnx.Param)[1]
    restored = checkpoint.unflatten(fresh, arrays)
    np.testing.assert_array_equal(t.predict(test, restored), t.predict(test, t.params))
    with pytest.raises(ValueError, match="does not match"):
        checkpoint.unflatten(fresh, dict(list(arrays.items())[1:]))


def test_predictions_keep_their_order_with_a_short_last_batch():
    mols = toy(40, 4)
    t = Trainer(SMALL, mols, np.arange(30))
    ids = np.random.default_rng(0).permutation(40)[:37]
    one_by_one = np.concatenate([t.predict(ids[i : i + 1]) for i in range(len(ids))])
    np.testing.assert_allclose(t.predict(ids), one_by_one, atol=1e-3)


def test_pair_baseline_beats_composition_when_distances_matter():
    mols = toy(1200, 5)
    parts = data.split(len(mols), 1000, 100, 0)
    scores = run_baselines(mols, *parts)
    assert pair_histogram(mols, bins=8).shape == (1200, 120)
    assert scores["pair_distances"] < scores["composition"] < scores["mean"]
