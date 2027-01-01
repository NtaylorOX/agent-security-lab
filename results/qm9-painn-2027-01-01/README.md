# Energy model on QM9, 2027-01-01

The surrogate model for track B: an equivariant graph network
([PaiNN](https://arxiv.org/abs/2102.03150)) in JAX and Flax that predicts a small molecule's
atomisation energy (U0, at 0 K) from its atoms and 3D positions. One run, one seed, one random split.

| Predictor | Test mean absolute error |
|---|---|
| Training-set mean | 8,217 meV |
| Composition only (an energy per atom of each element) | 866 meV |
| Composition and all pair distances, linear | 160 meV |
| **This model** (577,537 parameters) | **5.6 meV** |
| PaiNN as published, average of three splits | 5.85 meV |

So the implementation reproduces the published accuracy. It is not evidence of beating it: the split is
different and this is a single run.

- **Tail:** the median error is 3.1 meV, the 95th percentile 16.5 meV and the worst 867 meV. 99.3% of
  test molecules are within 1 kcal/mol (43 meV). One of the five worst, molecule 59827, is on the
  QM9 authors' own list of geometries that were difficult to converge.
- **Overfitting:** training error ended at 1.0 meV against 5.9 meV on validation.
- **Baseline check:** the pair-distance ridge strength was chosen on validation and landed on the
  smallest value tried. A rerun allowing smaller ones gave 164 meV, so the grid is not what limits it.

## How it was run

QM9 without the 3,054 molecules its authors flag as inconsistent, which leaves 130,831: 110,000 to
train, 10,000 to validate, 10,831 to test. The weights with the best validation error (epoch 578 of
600) were scored on the test set once. Training took 1.9 hours on two Tesla T4s on Kaggle, free,
with the batch of 128 split over both.

```bash
python -m scripts.kaggle_qm9 --owner KAGGLE_USER --accelerator gpu --budget-s 14400 \
    --out build/qm9-gpu -- --seed 1
kaggle kernels push -p build/qm9-gpu --accelerator NvidiaTeslaT4 -t 16200
```

`result.json` has the configuration and scores, `log.jsonl` the error per epoch, `versions.txt` the
packages. The checkpoint is not in git. Its SHA-256 is in `result.json`, and reloading it on a CPU
reproduced the first 1,500 test predictions to within 0.003 meV.

The TPU option of the same script is written but has not run: the job never left Kaggle's queue.

**Data:** Ramakrishnan, Dral, Rupp and von Lilienfeld, *Scientific Data* 1, 140022 (2014),
[doi:10.1038/sdata.2014.22](https://doi.org/10.1038/sdata.2014.22), CC0.
