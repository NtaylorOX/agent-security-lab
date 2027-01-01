"""Train PaiNN on QM9 atomisation energies, on however many devices JAX can see.

    python -m chemgnn.train --data data/qm9 --out results/raw/qm9 --epochs 2 --n-train 2000

Data parallelism is one line of sharding: a batch has a leading axis with one shard per device, the
loss maps over that axis, and the compiler places each shard on its own device and adds the
gradient all-reduce. The same program runs on a CPU, two GPUs or eight TPU cores.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from chemgnn import data
from chemgnn.baselines import fit_composition, run_baselines
from chemgnn.checkpoint import flatten, save
from chemgnn.data import Array, Batch, Batcher, Molecules
from chemgnn.model import PaiNN


@dataclass(frozen=True)
class Config:
    n_train: int = 110_000
    n_val: int = 10_000
    split_seed: int = 0
    seed: int = 0
    width: int = 128
    layers: int = 3
    n_rbf: int = 20
    cutoff: float = 5.0
    batch_size: int = 128  # over all devices
    epochs: int = 300
    lr: float = 5e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    clip: float = 10.0
    ema: float = 0.999


def make_model(cfg: Config) -> PaiNN:
    return PaiNN(cfg.width, cfg.layers, cfg.n_rbf, cfg.cutoff, rngs=nnx.Rngs(cfg.seed))


def prefetch(make: Callable[[Array], Batch], ids: Iterator[Array], workers: int = 4) -> Any:
    """Build batches on threads, in order, staying a few ahead of the device."""
    with ThreadPoolExecutor(workers) as pool:
        queue: deque[Future[Batch]] = deque()
        for item in ids:
            queue.append(pool.submit(make, item))
            if len(queue) > 3 * workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


class Trainer:
    def __init__(self, cfg: Config, mols: Molecules, train: Array):
        self.cfg, self.mols, self.train_ids = cfg, mols, train
        devices = jax.devices()
        if cfg.batch_size % len(devices):
            raise ValueError(f"batch size must divide by the {len(devices)} devices")
        mesh = Mesh(np.array(devices), ("shard",))
        self.by_shard = NamedSharding(mesh, P("shard"))  # type: ignore[no-untyped-call]
        self.replicated = NamedSharding(mesh, P())  # type: ignore[no-untyped-call]
        edges = data.neighbours(mols, cfg.cutoff)
        self.batcher = Batcher(mols, edges, len(devices), cfg.batch_size // len(devices))

        # The network learns what is left after a per-element linear fit, in units of its spread.
        self.per_element = fit_composition(mols, train)
        self.offset = data.composition(mols) @ self.per_element
        self.scale = float(np.std(mols.energy[train] - self.offset[train]))

        self.graph, params = nnx.split(make_model(cfg), nnx.Param)
        self.params = jax.device_put(params, self.replicated)
        self.ema = self.params
        self.steps_per_epoch = len(train) // cfg.batch_size
        total = cfg.epochs * self.steps_per_epoch
        self.schedule = optax.warmup_cosine_decay_schedule(
            0.0, cfg.lr, min(cfg.warmup_steps, total // 10 + 1), total, cfg.lr * 1e-3
        )
        self.tx = optax.chain(
            optax.clip_by_global_norm(cfg.clip),
            optax.adamw(self.schedule, weight_decay=cfg.weight_decay),
        )
        self.opt = jax.device_put(self.tx.init(self.params), self.replicated)
        self._step = jax.jit(self._train_step)
        self._forward = jax.jit(self._predict)

    def _predict(self, params: Any, batch: Batch) -> jax.Array:
        out: jax.Array = jax.vmap(nnx.merge(self.graph, params))(batch)
        return out

    def _train_step(self, params: Any, ema: Any, opt: Any, batch: Batch) -> tuple[Any, ...]:
        def loss_fn(p: Any) -> jax.Array:
            error = jnp.abs(self._predict(p, batch) - batch.energy) * batch.mol_mask
            mean: jax.Array = error.sum() / batch.mol_mask.sum()
            return mean

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt = self.tx.update(grads, opt, params)
        params = optax.apply_updates(params, updates)
        ema = optax.incremental_update(params, ema, 1 - self.cfg.ema)
        return params, ema, opt, loss

    def _put(self, ids: Array) -> Batch:
        # Residuals are taken in float64 first: energies near -100 eV keep few digits in float32.
        batch = self.batcher(ids)
        target = np.zeros_like(batch.energy)
        for s in range(self.batcher.shards):
            part = ids[s :: self.batcher.shards]
            target[s, : len(part)] = (self.mols.energy[part] - self.offset[part]) / self.scale
        placed: Batch = jax.device_put(batch._replace(energy=target), self.by_shard)
        return placed

    def epoch(self, number: int) -> float:
        """One pass over the training set; returns the mean training error in eV."""
        losses = []
        seed = self.cfg.seed * 100_003 + number
        for batch in prefetch(self._put, self.batcher.epoch(self.train_ids, seed)):
            self.params, self.ema, self.opt, loss = self._step(
                self.params, self.ema, self.opt, batch
            )
            losses.append(loss)
        return float(jnp.stack(losses).mean()) * self.scale

    def predict(self, ids: Array, params: Any = None) -> Array:
        """Atomisation energies in eV, in the order of `ids`, from the averaged weights."""
        params = self.ema if params is None else params
        out = np.zeros(len(ids))
        done, size = 0, self.batcher.shards
        for batch in prefetch(self._put, self.batcher.epoch(ids)):
            pred = np.asarray(self._forward(params, batch), np.float64)
            count = min(self.cfg.batch_size, len(ids) - done)
            for s in range(size):
                where = np.arange(done + s, done + count, size)
                out[where] = pred[s, : len(where)]
            done += count
        return np.asarray(out * self.scale + self.offset[ids])

    def mae(self, ids: Array, params: Any = None) -> float:
        return float(np.abs(self.predict(ids, params) - self.mols.energy[ids]).mean())


def run(cfg: Config, root: Path, out: Path, budget_s: float = float("inf")) -> dict[str, Any]:
    """Train, keep the weights with the best validation error, then score the test set once."""
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    mols = data.load(root)
    train, val, test = data.split(len(mols), cfg.n_train, cfg.n_val, cfg.split_seed)
    t = Trainer(cfg, mols, train)
    n_params = sum(int(p.size) for p in jax.tree.leaves(t.params))
    print(
        f"{n_params:,} parameters, {jax.device_count()} x {jax.devices()[0].device_kind}, "
        f"set up in {time.time() - start:.0f}s",
        flush=True,
    )
    best, best_epoch, best_params, finished = float("inf"), -1, t.ema, 0
    train_start = time.time()
    with (out / "log.jsonl").open("w") as log:
        for number in range(cfg.epochs):
            began = time.time()
            train_mae = t.epoch(number)
            train_s = time.time() - began
            val_mae = t.mae(val)
            finished = number + 1
            if val_mae < best:
                best, best_epoch, best_params = val_mae, number, t.ema
            row = {
                "epoch": number,
                "train_mae_ev": train_mae,
                "val_mae_ev": val_mae,
                "train_s": round(train_s, 2),
                "elapsed_s": round(time.time() - start, 1),
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            if not np.isfinite(train_mae):
                raise FloatingPointError("training diverged")
            if time.time() - start > budget_s:
                print("time budget reached; the learning-rate schedule was cut short", flush=True)
                break
    train_total = time.time() - train_start
    pred = t.predict(test, best_params)
    error = np.abs(pred - mols.energy[test])
    result: dict[str, Any] = {
        "config": asdict(cfg),
        "epochs_finished": finished,
        "best_epoch": best_epoch,
        "val_mae_ev": best,
        "test_mae_ev": float(error.mean()),
        "test_median_ae_ev": float(np.median(error)),
        "test_p95_ae_ev": float(np.percentile(error, 95)),
        "test_max_ae_ev": float(error.max()),
        "n_test": len(test),
        "parameters": n_params,
        "train_and_validate_s": round(train_total, 1),
        "devices": f"{jax.device_count()} x {jax.devices()[0].device_kind}",
        "jax": jax.__version__,
        "baselines_test_mae_ev": run_baselines(mols, train, val, test),
    }
    np.savez(
        out / "test_predictions.npz",
        index=mols.index[test],
        energy=mols.energy[test],
        predicted=pred,
    )
    meta = {"config": asdict(cfg), "scale_ev": t.scale, "per_element_ev": t.per_element.tolist()}
    result["checkpoint_sha256"] = save(out / "model.safetensors", flatten(best_params), meta)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/qm9"))
    p.add_argument("--out", type=Path, default=Path("results/raw/qm9"))
    p.add_argument("--budget-s", type=float, default=float("inf"))
    for f in fields(Config):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    a = p.parse_args()
    cfg = Config(**{f.name: getattr(a, f.name) for f in fields(Config)})
    print(json.dumps(run(cfg, a.data, a.out, a.budget_s), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
