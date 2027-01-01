"""PaiNN (Schütt et al. 2021, arXiv 2102.03150) in Flax NNX.

Every atom carries scalar features, which do not change when the molecule is rotated, and vector
features, which rotate with it. Only scalars, vector lengths and dot products reach the output, so
the predicted energy is exactly invariant to rotation, reflection, translation and atom order.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from chemgnn.data import Batch

MAX_Z = 10


def radial_basis(dist: jax.Array, n_rbf: int, cutoff: float) -> jax.Array:
    """sin(n pi r / cutoff) / r for n = 1..n_rbf."""
    n = jnp.arange(1, n_rbf + 1)
    return jnp.sin(n * jnp.pi * dist[..., None] / cutoff) / dist[..., None]


def cosine_cutoff(dist: jax.Array, cutoff: float) -> jax.Array:
    """Falls smoothly to zero at the cutoff, so an atom crossing it causes no jump in energy."""
    return jnp.where(dist < cutoff, 0.5 * (jnp.cos(jnp.pi * dist / cutoff) + 1), 0.0)


class Message(nnx.Module):
    def __init__(self, width: int, n_rbf: int, rngs: nnx.Rngs):
        self.hidden = nnx.Linear(width, width, rngs=rngs)
        self.out = nnx.Linear(width, 3 * width, rngs=rngs)
        self.radial = nnx.Linear(n_rbf, 3 * width, rngs=rngs)

    def __call__(
        self,
        s: jax.Array,
        v: jax.Array,
        batch: Batch,
        rbf: jax.Array,
        envelope: jax.Array,
        unit: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        per_atom = self.out(nnx.silu(self.hidden(s)))
        weights = per_atom[batch.src] * self.radial(rbf) * envelope[:, None]
        scalar, keep, point = jnp.split(weights, 3, axis=-1)
        vector = v[batch.src] * keep[:, None, :] + unit[:, :, None] * point[:, None, :]
        n = s.shape[0]
        return (
            jax.ops.segment_sum(scalar, batch.dst, n),
            jax.ops.segment_sum(vector, batch.dst, n),
        )


class Update(nnx.Module):
    def __init__(self, width: int, rngs: nnx.Rngs):
        # No bias on vector features: a constant vector would pick out a direction in space.
        self.u = nnx.Linear(width, width, use_bias=False, rngs=rngs)
        self.w = nnx.Linear(width, width, use_bias=False, rngs=rngs)
        self.hidden = nnx.Linear(2 * width, width, rngs=rngs)
        self.out = nnx.Linear(width, 3 * width, rngs=rngs)

    def __call__(self, s: jax.Array, v: jax.Array) -> tuple[jax.Array, jax.Array]:
        uv, wv = self.u(v), self.w(v)
        length = jnp.sqrt(jnp.sum(wv**2, axis=1) + 1e-8)  # epsilon keeps the gradient finite at 0
        gates = self.out(nnx.silu(self.hidden(jnp.concatenate([s, length], axis=-1))))
        a, b, c = jnp.split(gates, 3, axis=-1)
        return a + b * jnp.sum(uv * wv, axis=1), c[:, None, :] * uv


class PaiNN(nnx.Module):
    """One padded batch of molecules -> one number per molecule."""

    def __init__(self, width: int, layers: int, n_rbf: int, cutoff: float, *, rngs: nnx.Rngs):
        self.width, self.n_rbf, self.cutoff = width, n_rbf, cutoff
        self.embed = nnx.Embed(MAX_Z, width, rngs=rngs)
        self.messages = nnx.List([Message(width, n_rbf, rngs) for _ in range(layers)])
        self.updates = nnx.List([Update(width, rngs) for _ in range(layers)])
        self.hidden = nnx.Linear(width, width // 2, rngs=rngs)
        self.out = nnx.Linear(width // 2, 1, rngs=rngs)

    def __call__(self, batch: Batch) -> jax.Array:
        delta = batch.pos[batch.src] - batch.pos[batch.dst]
        # Padding edges have length 0; give them length 1 and let edge_mask remove them.
        dist = jnp.sqrt(jnp.sum(delta**2, axis=-1) + (1.0 - batch.edge_mask))
        unit = delta / dist[:, None]
        rbf = radial_basis(dist, self.n_rbf, self.cutoff)
        envelope = cosine_cutoff(dist, self.cutoff) * batch.edge_mask
        s = self.embed(batch.z)
        v = jnp.zeros((s.shape[0], 3, self.width), s.dtype)
        for message, update in zip(self.messages, self.updates, strict=True):
            ds, dv = message(s, v, batch, rbf, envelope, unit)
            s, v = s + ds, v + dv
            ds, dv = update(s, v)
            s, v = s + ds, v + dv
        per_atom = self.out(nnx.silu(self.hidden(s)))[:, 0]
        return jax.ops.segment_sum(per_atom, batch.mol, batch.energy.shape[0])
