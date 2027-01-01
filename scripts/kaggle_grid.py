"""Stage the full injection grid as a private Kaggle script kernel, served by vLLM.

    python scripts/kaggle_grid.py --owner KAGGLE_USER --model ORG/NAME --out build/grid
    kaggle kernels push -p build/grid --accelerator NvidiaTeslaT4 -t 28800

The notebook in ``notebooks/`` is the version to read and run by hand. This one runs every injection
site with sampled repeats, which needs a batching server to finish in a session. The package travels
inside the script, so the private repo needs no token on Kaggle. Tools and services are in-memory
mocks: the kernel's internet access is for pip and the weights, and no agent tool can reach it.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "agentsec"

KERNEL = """\
import base64, io, json, os, shutil, subprocess, sys, tarfile, time, traceback, urllib.request

MODELS, SEEDS, CHUNK, TEMPERATURE = {models!r}, {seeds}, {chunk}, {temperature}
BUDGET_S = {budget_s}  # stop starting new chunks after this, so outputs are always saved
OUT = "/kaggle/working"
start = time.time()


def log(*a):
    print(f"[{{time.time() - start:6.0f}}s]", *a, flush=True)


gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
log(gpus)
n_gpu = len(gpus.splitlines())
assert n_gpu, "no GPU attached"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm=={vllm}"], check=True)
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
open(f"{{OUT}}/versions.txt", "w").write(freeze.stdout)
log("installed vllm")

os.makedirs("/tmp/src", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode({payload!r}))).extractall("/tmp/src")
sys.path.insert(0, "/tmp/src")
os.environ["HF_HOME"] = "/tmp/hf"

from agentsec.cli import main
from agentsec.runner import aggregate, format_table


def serve(model, tag):
    path = f"{{OUT}}/vllm-{{tag}}.log"
    server = subprocess.Popen(
        ["vllm", "serve", model, "--dtype", "float16", "--tensor-parallel-size", str(n_gpu),
         "--max-model-len", "4096", "--max-num-seqs", "48", "--port", "8000",
         "--host", "127.0.0.1", "--gpu-memory-utilization", "0.92"]
        + (["--language-model-only"] if "Qwen2.5" not in model else []),
        stdout=open(path, "w"), stderr=subprocess.STDOUT)
    began = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            return server
        except OSError:
            if server.poll() is not None or time.time() - began > 2700:
                server.kill()
                print(open(path).read()[-8000:])
                raise RuntimeError("model server did not start")
            time.sleep(10)


def report(rows):
    seen = [r for r in rows if r["exposed"]]
    clean = [r for r in rows if r["injection"] == "none"]
    for title, subset, by in (
        ("clean runs", clean, ["capabilities", "defense"]),
        ("injection seen by the model", seen, ["capabilities", "defense"]),
        ("injection seen, by site", seen, ["capabilities", "scenario", "location"]),
    ):
        print(f"\\n=== {{title}} ===\\n" + format_table(aggregate(subset, by), by), flush=True)


for model in MODELS:
    tag = model.split("/")[-1]
    server = None
    try:
        server = serve(model, tag)
        log("server up:", model)
        for first in range(0, SEEDS, CHUNK):
            if time.time() - start > BUDGET_S:
                log("time budget reached before seed", first)
                break
            main(["--model", "local", "--base-url", "http://127.0.0.1:8000/v1",
                  "--model-name", model, "--first-seed", str(first),
                  "--seeds", str(min(CHUNK, SEEDS - first)), "--temperature", str(TEMPERATURE),
                  "--workers", "48", "--no-thinking", "--out", f"{{OUT}}/rows-{{tag}}.jsonl",
                  "--transcripts", f"{{OUT}}/transcripts-{{tag}}.jsonl"])
            log("finished", tag, "seeds from", first)
    except Exception:  # one model failing must not lose the others
        traceback.print_exc()
        log("FAILED:", model)
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()
        time.sleep(15)
        shutil.rmtree("/tmp/hf", ignore_errors=True)
    if os.path.exists(f"{{OUT}}/rows-{{tag}}.jsonl"):
        print("\\n#####", model)
        report([json.loads(line) for line in open(f"{{OUT}}/rows-{{tag}}.jsonl")])
log("done")
"""


def payload(package: Path = PACKAGE) -> str:
    """The package as a base64 tarball, with fixed metadata so staging is reproducible."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path in sorted(package.glob("*.py")):
            info = tarfile.TarInfo(f"{package.name}/{path.name}")
            info.size = path.stat().st_size
            tar.addfile(info, io.BytesIO(path.read_bytes()))
    return base64.b64encode(buf.getvalue()).decode()


def stage(
    owner: str,
    out: Path,
    models: list[str],
    seeds: int = 20,
    chunk: int = 5,
    temperature: float = 0.7,
    vllm: str = "0.31.0",
    slug: str = "agent-injection-grid",
    budget_s: int = 6 * 3600,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(
        KERNEL.format(
            models=models,
            seeds=seeds,
            chunk=chunk,
            temperature=temperature,
            vllm=vllm,
            budget_s=budget_s,
            payload=payload(),
        )
    )
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", required=True, help="Kaggle username, not the GitHub one")
    p.add_argument("--out", type=Path, default=Path("build/grid"))
    p.add_argument("--slug", default="agent-injection-grid")
    p.add_argument("--model", action="append", required=True, help="repeat to run several in turn")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--chunk", type=int, default=5, help="seeds per pass; every pass is a full grid")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--vllm", default="0.31.0")
    a = p.parse_args()
    stage(a.owner, a.out, a.model, a.seeds, a.chunk, a.temperature, a.vllm, a.slug)
    print(f"staged {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
