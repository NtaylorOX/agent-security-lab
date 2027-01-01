"""Stage a QM9 training run as a private Kaggle script kernel, on two T4s or a TPU v5e-8.

    python -m scripts.kaggle_qm9 --owner KAGGLE_USER --accelerator tpu --out build/qm9-tpu
    kaggle kernels push -p build/qm9-tpu --accelerator TpuV5E8 -t 18000

The kernel times two epochs first, then picks the number of epochs that fits the time budget,
because the learning-rate schedule has to know its length in advance. Code travels inside the script
and the data comes from figshare, so nothing private has to be uploaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.kaggle_grid import payload

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "chemgnn"
PUSH_NAME = {"gpu": "NvidiaTeslaT4", "tpu": "TpuV5E8"}
JAX_PLATFORM = {"gpu": "cuda", "tpu": "tpu"}
JAX_EXTRA = {"gpu": "cuda12", "tpu": "tpu"}

KERNEL = """\
import base64, io, json, os, subprocess, sys, tarfile, time

BUDGET_S, MAX_EPOCHS, ARGS = {budget_s}, {max_epochs}, {args!r}
OUT, VENV, SRC = "/kaggle/working", "/tmp/venv", "/tmp/src"
start = time.time()


def sh(*cmd, **kw):
    print(f"[{{time.time() - start:6.0f}}s]", *cmd, flush=True)
    subprocess.run(cmd, check=True, **kw)


os.makedirs(SRC, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode({payload!r}))).extractall(SRC, filter="data")
# A clean environment: Kaggle's own image pins versions that clash with current JAX.
sh(sys.executable, "-m", "pip", "install", "-q", "uv")
sh("uv", "venv", "-q", "--python", "3.12", VENV)
sh("uv", "pip", "install", "-q", "--python", VENV, *{requirements!r})
freeze = subprocess.run(["uv", "pip", "freeze", "--python", VENV], capture_output=True, text=True)
open(f"{{OUT}}/versions.txt", "w").write(freeze.stdout)
env = {{**os.environ, "PYTHONPATH": SRC}}
# Keep the path to the NVIDIA driver, which only this variable knows, but not the image's own CUDA.
paths = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if "nvidia" in p]
env["LD_LIBRARY_PATH"] = ":".join(["/usr/local/nvidia/lib64", *paths])
env["JAX_PLATFORMS"] = {platform!r}  # fail at once rather than fall back to the CPU for hours
sh(f"{{VENV}}/bin/python", "-c", "import jax; print(jax.devices(), flush=True)", env=env)


def train(out, epochs, *extra):
    sh(f"{{VENV}}/bin/python", "-u", "-m", "chemgnn.train", "--data", "/tmp/qm9", "--out", out,
       "--epochs", str(epochs), *ARGS, *extra, env=env)


train("/tmp/pilot", 2)
rows = [json.loads(line) for line in open("/tmp/pilot/log.jsonl")]
per_epoch = rows[1]["elapsed_s"] - rows[0]["elapsed_s"]  # the first one includes compiling
left = BUDGET_S - (time.time() - start) - 300
epochs = min(MAX_EPOCHS, int(left / (1.1 * per_epoch)))
print(f"{{per_epoch:.1f}}s per epoch, so {{epochs}} epochs", flush=True)
train(OUT, epochs, "--budget-s", str(left))
print("done", flush=True)
"""


def stage(
    owner: str,
    out: Path,
    accelerator: str,
    budget_s: int,
    max_epochs: int,
    args: list[str],
    jax: str = "0.12.1",
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    requirements = [
        f"jax[{JAX_EXTRA[accelerator]}]=={jax}",
        "flax==0.12.12",
        "optax==0.2.9",
        "safetensors==0.8.0",
    ]
    (out / "run.py").write_text(
        KERNEL.format(
            budget_s=budget_s,
            max_epochs=max_epochs,
            args=args,
            requirements=requirements,
            platform=JAX_PLATFORM[accelerator],
            payload=payload(PACKAGE),
        )
    )
    slug = f"qm9-painn-{accelerator}"
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accelerator == "gpu",
        "enable_tpu": accelerator == "tpu",
        "enable_internet": True,
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", required=True, help="Kaggle username, not the GitHub one")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--accelerator", choices=sorted(PUSH_NAME), default="gpu")
    p.add_argument("--budget-s", type=int, default=4 * 3600, help="whole kernel, setup included")
    p.add_argument("--max-epochs", type=int, default=600)
    p.add_argument("train_args", nargs="*", help="after --: passed on to chemgnn.train")
    a = p.parse_args()
    stage(a.owner, a.out, a.accelerator, a.budget_s, a.max_epochs, a.train_args)
    name = PUSH_NAME[a.accelerator]
    print(f"kaggle kernels push -p {a.out} --accelerator {name} -t {a.budget_s + 1800}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
