"""QM9: download, parse, split, and batch molecules as padded graphs.

The target is the atomisation energy at 0 K in eV: U0 minus the energies of the free atoms. The data
is CC0 (checked against the figshare API, 2027-01-01) and comes from the original figshare deposit.
"""

from __future__ import annotations

import hashlib
import io
import re
import tarfile
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[Any]

HARTREE_TO_EV = 27.211386245988
ELEMENTS = (1, 6, 7, 8, 9)
SYMBOLS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
N_MOLECULES = 133_885
N_UNCHARACTERISED = 3_054

# name -> (figshare file id, md5 published by figshare)
FILES = {
    "dsgdb9nsd.xyz.tar.bz2": ("3195389", "ad1ebd51ee7f5b3a6e32e974e5d54012"),
    "atomref.txt": ("3195395", "2d30b2df8329d8fd805c0a4d158a0a0f"),
    "uncharacterized.txt": ("3195404", "a361887bacb427b8a0ce7903d92a53b4"),
}


@dataclass(frozen=True)
class Molecules:
    """Molecules stored end to end; molecule i owns atoms offsets[i]:offsets[i + 1]."""

    z: Array  # (atoms,) atomic numbers
    pos: Array  # (atoms, 3) angstrom
    offsets: Array  # (molecules + 1,)
    energy: Array  # (molecules,) atomisation energy, eV
    index: Array  # (molecules,) QM9's own 1-based index

    def __len__(self) -> int:
        return len(self.energy)

    @property
    def sizes(self) -> Array:
        return np.diff(self.offsets)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def download(raw: Path) -> None:
    """Fetch the three source files, refusing any whose checksum is not the published one."""
    raw.mkdir(parents=True, exist_ok=True)
    for name, (file_id, md5) in FILES.items():
        path = raw / name
        if not path.exists():
            part = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{file_id}", part)
            part.rename(path)
        if _md5(path) != md5:
            raise ValueError(f"{path} does not match its published checksum; delete it and retry")


def _number(text: str) -> float:
    return float(text.replace("*^", "e"))  # some QM9 files write 1.2*^-6 for 1.2e-6


def parse_xyz(text: str) -> tuple[int, list[int], list[list[float]], float]:
    """One QM9 file -> (index, atomic numbers, positions in angstrom, U0 in hartree)."""
    lines = text.splitlines()
    n = int(lines[0])
    props = lines[1].split()
    rows = [line.split() for line in lines[2 : 2 + n]]
    z = [SYMBOLS[r[0]] for r in rows]
    pos = [[_number(x) for x in r[1:4]] for r in rows]
    return int(props[1]), z, pos, _number(props[12])


def parse_atomref(text: str) -> dict[int, float]:
    """Free-atom U0 in hartree by atomic number."""
    rows = (line.split() for line in text.splitlines())
    return {SYMBOLS[r[0]]: float(r[2]) for r in rows if r and r[0] in SYMBOLS}


def parse_uncharacterised(text: str) -> set[int]:
    """Indices QM9's authors flag as having failed the geometry consistency check."""
    return {int(m.group(1)) for m in re.finditer(r"^ *(\d+) +\S", text, flags=re.MULTILINE)}


def build(raw: Path) -> Molecules:
    """Parse the archive, drop the flagged molecules and subtract the free-atom energies."""
    ref = parse_atomref((raw / "atomref.txt").read_text())
    skip = parse_uncharacterised((raw / "uncharacterized.txt").read_text())
    if len(skip) != N_UNCHARACTERISED:
        raise ValueError(f"expected {N_UNCHARACTERISED} flagged molecules, read {len(skip)}")
    parsed = []
    # Decompress once in memory: seeking inside a bz2 tar is what makes this slow.
    with tarfile.open(raw / "dsgdb9nsd.xyz.tar.bz2", mode="r|bz2") as tar:
        for member in tar:
            f = tar.extractfile(member)
            if f is not None:
                parsed.append(parse_xyz(f.read().decode()))
    if len(parsed) != N_MOLECULES:
        raise ValueError(f"expected {N_MOLECULES} molecules, read {len(parsed)}")
    kept = sorted((m for m in parsed if m[0] not in skip), key=lambda m: m[0])
    return Molecules(
        z=np.concatenate([np.array(m[1], np.int32) for m in kept]),
        pos=np.concatenate([np.array(m[2], np.float32) for m in kept]),
        offsets=np.cumsum([0] + [len(m[1]) for m in kept]),
        energy=np.array([(m[3] - sum(ref[z] for z in m[1])) * HARTREE_TO_EV for m in kept]),
        index=np.array([m[0] for m in kept]),
    )


def load(root: Path) -> Molecules:
    """The processed dataset, building and caching it on first use."""
    cache = root / "qm9_u0.npz"
    if not cache.exists():
        download(root / "raw")
        mols = build(root / "raw")
        buf = io.BytesIO()
        np.savez(buf, **vars(mols))
        cache.write_bytes(buf.getvalue())
    with np.load(cache) as f:
        return Molecules(**{k: f[k] for k in f.files})


def split(n: int, n_train: int, n_val: int, seed: int) -> tuple[Array, Array, Array]:
    """Random disjoint train, validation and test indices; test is everything left over."""
    if n_train + n_val >= n:
        raise ValueError("nothing left for the test set")
    order = np.random.default_rng(seed).permutation(n)
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def composition(mols: Molecules) -> Array:
    """(molecules, 5) atom counts per element."""
    starts = mols.offsets[:-1]
    return np.stack(
        [np.add.reduceat((mols.z == e).astype(np.float64), starts) for e in ELEMENTS], axis=1
    )


@dataclass(frozen=True)
class Edges:
    """Directed neighbour pairs, stored end to end like the atoms, numbered within the molecule."""

    src: Array
    dst: Array
    offsets: Array


def neighbours(mols: Molecules, cutoff: float, chunk: int = 4096) -> Edges:
    """All ordered pairs of distinct atoms closer than the cutoff."""
    counts = np.zeros(len(mols), np.int64)
    found: list[tuple[Array, Array, Array]] = []
    for n in np.unique(mols.sizes):  # same-size molecules stack into one dense array
        same = np.flatnonzero(mols.sizes == n)
        for start in range(0, len(same), chunk):
            ids = same[start : start + chunk]
            pos = mols.pos[mols.offsets[ids][:, None] + np.arange(n)]
            dist = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=-1)
            near = (dist < cutoff) & ~np.eye(n, dtype=bool)
            mol, dst, src = np.nonzero(near)
            counts[ids] = near.sum(axis=(1, 2))
            found.append((ids[mol], src.astype(np.int32), dst.astype(np.int32)))
    owner = np.concatenate([f[0] for f in found])
    order = np.argsort(owner, kind="stable")
    return Edges(
        src=np.concatenate([f[1] for f in found])[order],
        dst=np.concatenate([f[2] for f in found])[order],
        offsets=np.concatenate([[0], np.cumsum(counts)]),
    )


class Batch(NamedTuple):
    """Several molecules as one graph, padded to a fixed size so XLA compiles once.

    Padding atoms belong to an extra last molecule, and padding edges join the last atom to itself
    with edge_mask 0, so neither can touch a real molecule.
    """

    z: Any  # (nodes,)
    pos: Any  # (nodes, 3)
    mol: Any  # (nodes,) which molecule each atom belongs to
    src: Any  # (edges,)
    dst: Any  # (edges,)
    edge_mask: Any  # (edges,)
    energy: Any  # (molecules + 1,)
    mol_mask: Any  # (molecules + 1,)


def _ranges(starts: Array, lengths: Array) -> Array:
    """Concatenated arange(start, start + length) for every pair."""
    ends = np.cumsum(lengths)
    return np.repeat(starts - ends + lengths, lengths) + np.arange(ends[-1] if len(ends) else 0)


def collate(
    mols: Molecules, edges: Edges, ids: Array, n_mols: int, n_nodes: int, n_edges: int
) -> Batch:
    """Pad the chosen molecules into one batch. Raises if they do not fit."""
    sizes = mols.sizes[ids]
    n_e = np.diff(edges.offsets)[ids]
    atoms, pairs = int(sizes.sum()), int(n_e.sum())
    if len(ids) > n_mols or atoms >= n_nodes or pairs > n_edges:
        raise ValueError(f"{len(ids)} molecules, {atoms} atoms, {pairs} edges do not fit")
    take = _ranges(mols.offsets[ids], sizes)
    take_e = _ranges(edges.offsets[ids], n_e)
    shift = np.repeat(np.cumsum(sizes) - sizes, n_e)
    z = np.zeros(n_nodes, np.int32)
    pos = np.zeros((n_nodes, 3), np.float32)
    mol = np.full(n_nodes, n_mols, np.int32)
    src = np.full(n_edges, n_nodes - 1, np.int32)
    dst = np.full(n_edges, n_nodes - 1, np.int32)
    energy = np.zeros(n_mols + 1, np.float32)
    z[:atoms], pos[:atoms] = mols.z[take], mols.pos[take]
    mol[:atoms] = np.repeat(np.arange(len(ids)), sizes)
    src[:pairs], dst[:pairs] = edges.src[take_e] + shift, edges.dst[take_e] + shift
    energy[: len(ids)] = mols.energy[ids]
    return Batch(
        z=z,
        pos=pos,
        mol=mol,
        src=src,
        dst=dst,
        edge_mask=(np.arange(n_edges) < pairs).astype(np.float32),
        energy=energy,
        mol_mask=(np.arange(n_mols + 1) < len(ids)).astype(np.float32),
    )


@dataclass(frozen=True)
class Batcher:
    """Turns lists of molecule indices into batches shaped (shards, ...), one shard per device.

    Budgets start at a size that almost every random shard fits. A shard that does not fit gets a
    bigger budget in fixed steps, so a handful of shapes are ever compiled.
    """

    mols: Molecules
    edges: Edges
    shards: int
    per_shard: int

    def _budget(self, totals: Array, per_item: Array, step: int) -> int:
        typical = self.per_shard * per_item.mean() + 4 * per_item.std() * self.per_shard**0.5
        need = max(float(typical), float(totals.max()) + 1)
        return int(np.ceil(need / step)) * step

    def __call__(self, ids: Array) -> Batch:
        parts = [ids[i :: self.shards] for i in range(self.shards)]
        sizes, n_e = self.mols.sizes, np.diff(self.edges.offsets)
        nodes = self._budget(np.array([sizes[p].sum() for p in parts]), sizes, 64)
        pairs = self._budget(np.array([n_e[p].sum() for p in parts]), n_e, 1024)
        made = [collate(self.mols, self.edges, p, self.per_shard, nodes, pairs) for p in parts]
        return Batch(*(np.stack(leaves) for leaves in zip(*made, strict=True)))

    def epoch(self, ids: Array, seed: int | None = None) -> Iterator[Array]:
        """Index lists covering `ids`. With a seed: shuffled, and a short last batch is dropped."""
        size = self.shards * self.per_shard
        if seed is not None:
            ids = np.random.default_rng(seed).permutation(ids)
            ids = ids[: len(ids) // size * size]
        for start in range(0, len(ids), size):
            yield ids[start : start + size]
