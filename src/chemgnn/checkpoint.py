"""Checkpoints as safetensors: plain arrays and a JSON header, so loading one cannot run code."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jax
import numpy as np
from flax import nnx
from safetensors import safe_open
from safetensors.numpy import save_file

from chemgnn.data import Array


def flatten(params: Any) -> dict[str, Array]:
    """Parameter state -> {"layer/kernel": array}."""
    leaves = jax.tree_util.tree_flatten_with_path(nnx.to_pure_dict(params))[0]
    return {"/".join(str(k.key) for k in path): np.asarray(leaf) for path, leaf in leaves}


def unflatten(template: Any, arrays: dict[str, Array]) -> Any:
    """Fill a parameter state of the same model with saved arrays, refusing any mismatch."""
    expected = flatten(template)
    if {k: v.shape for k, v in expected.items()} != {k: v.shape for k, v in arrays.items()}:
        raise ValueError("checkpoint does not match the model")
    leaves, treedef = jax.tree_util.tree_flatten(template)
    values = [arrays[name] for name in expected]
    assert len(leaves) == len(values)
    return jax.tree_util.tree_unflatten(treedef, values)


def save(path: Path, arrays: dict[str, Array], meta: dict[str, Any]) -> str:
    """Write the file and return its SHA-256."""
    save_file(arrays, path, metadata={"meta": json.dumps(meta, sort_keys=True)})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> tuple[dict[str, Array], dict[str, Any]]:
    with safe_open(path, framework="numpy") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, json.loads(f.metadata()["meta"])
