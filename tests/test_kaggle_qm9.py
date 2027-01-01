import base64
import io
import json
import tarfile

from scripts import kaggle_grid, kaggle_qm9


def test_qm9_kernel_compiles_and_carries_the_model(tmp_path):
    for accelerator in ("gpu", "tpu"):
        kaggle_qm9.stage("someone", tmp_path, accelerator, 3600, 10, ["--seed", "1"])
        source = (tmp_path / "run.py").read_text()
        compile(source, "run.py", "exec")
        assert f"jax[{kaggle_qm9.JAX_EXTRA[accelerator]}]" in source
        meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
        assert meta["is_private"] and meta["enable_gpu"] == (accelerator == "gpu")
    blob = base64.b64decode(kaggle_grid.payload(kaggle_qm9.PACKAGE))
    names = tarfile.open(fileobj=io.BytesIO(blob)).getnames()
    assert "chemgnn/train.py" in names and "chemgnn/model.py" in names
