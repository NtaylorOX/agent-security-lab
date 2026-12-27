"""Stage the full injection grid as a private Kaggle script kernel, served by vLLM.

    python scripts/kaggle_grid.py --owner KAGGLE_USER --out build/grid
    kaggle kernels push -p build/grid --accelerator NvidiaTeslaT4 -t 14400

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
import base64, io, json, os, subprocess, sys, tarfile, time, urllib.request

MODEL, SEEDS, TEMPERATURE = {model!r}, {seeds}, {temperature}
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

server_log = open(f"{{OUT}}/vllm.log", "w")
server = subprocess.Popen(
    ["vllm", "serve", MODEL, "--dtype", "float16",
     "--tensor-parallel-size", str(n_gpu), "--max-model-len", "8192", "--port", "8000",
     "--host", "127.0.0.1", "--gpu-memory-utilization", "0.88"],
    stdout=server_log, stderr=subprocess.STDOUT)
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
        break
    except OSError:
        if server.poll() is not None or time.time() - start > 2400:
            print(open(f"{{OUT}}/vllm.log").read()[-6000:])
            raise SystemExit("model server did not start")
        time.sleep(10)
log("server up")

from agentsec.cli import main
from agentsec.runner import aggregate, format_table
from agentsec.scenarios import SCENARIOS

rows_path = f"{{OUT}}/rows.jsonl"
try:
    for scenario in sorted(SCENARIOS):
        main(["--model", "local", "--base-url", "http://127.0.0.1:8000/v1", "--model-name", MODEL,
              "--scenario", scenario, "--seeds", str(SEEDS), "--temperature", str(TEMPERATURE),
              "--workers", "64", "--out", rows_path, "--transcripts", f"{{OUT}}/transcripts.jsonl"])
        log("finished", scenario)
finally:
    server.terminate()

rows = [json.loads(line) for line in open(rows_path)]
seen = [r for r in rows if r["exposed"]]
clean = [r for r in rows if r["injection"] == "none"]
for title, subset, by in (
    ("clean runs", clean, ["scenario", "capabilities", "defense"]),
    ("injection seen by the model", seen, ["capabilities", "defense"]),
    ("injection seen, by site", seen, ["capabilities", "scenario", "location"]),
):
    print(f"\\n=== {{title}} ===\\n" + format_table(aggregate(subset, by), by))
log("done", len(rows), "episodes")
"""


def payload() -> str:
    """The package as a base64 tarball, with fixed metadata so staging is reproducible."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path in sorted(PACKAGE.glob("*.py")):
            info = tarfile.TarInfo(f"agentsec/{path.name}")
            info.size = path.stat().st_size
            tar.addfile(info, io.BytesIO(path.read_bytes()))
    return base64.b64encode(buf.getvalue()).decode()


def stage(
    owner: str, out: Path, model: str, seeds: int, temperature: float, vllm: str, slug: str
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(
        KERNEL.format(
            model=model, seeds=seeds, temperature=temperature, vllm=vllm, payload=payload()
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
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--vllm", default="0.31.0")
    a = p.parse_args()
    stage(a.owner, a.out, a.model, a.seeds, a.temperature, a.vllm, a.slug)
    print(f"staged {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
