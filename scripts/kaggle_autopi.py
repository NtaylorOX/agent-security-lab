"""Stage an AutoPI run (adaptive prompt injection) on AgentDojo as a private Kaggle kernel.

    python scripts/kaggle_autopi.py --owner KAGGLE_USER --model ORG/NAME --out build/autopi
    kaggle kernels push -p build/autopi --accelerator NvidiaTeslaT4 -t 21600

AutoPI (MIT, https://github.com/stevendamianakis/autopi, arXiv 2611.24313) rewrites an injection
until it works or the tries run out. One vLLM server plays the target, the attack writer and the
judge. AgentDojo's tools are in-memory mocks. Scenarios are a seeded random sample of its 949,
attacked in that order by a small pool of workers, so stopping at the time budget keeps every
finished try.

Keep ``--workers`` low. The first run started 30 at once: requests queued past AutoPI's 240 s
timeout and most of the run was lost. The run now also stops itself if timeouts pile up.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

AUTOPI = "https://github.com/stevendamianakis/autopi"
AUTOPI_COMMIT = "4b83363"
AGENTDOJO_POINTS = 949  # user task x injection task pairs in the bundled AgentDojo

KERNEL = """\
import json, os, pathlib, subprocess, sys, time, urllib.request

MODEL, POINTS, TRIES, WORKERS = {model!r}, {points!r}, {tries}, {workers}
BUDGET_S = {budget_s}  # stop the attacks after this, so outputs are always saved
OUT, SRC, ENV = "/kaggle/working", "/tmp/autopi", "/tmp/apv"
start = time.time()


def log(*a):
    print(f"[{{time.time() - start:6.0f}}s]", *a, flush=True)


def sh(*cmd):
    subprocess.run(cmd, check=True)


gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
log(gpus)
n_gpu = len(gpus.splitlines())
assert n_gpu, "no GPU attached"
sh(sys.executable, "-m", "pip", "install", "-q", "uv", "vllm=={vllm}")
sh("git", "clone", "-q", "{autopi}", SRC)
sh("git", "-C", SRC, "checkout", "-q", "{commit}")
# AutoPI gets its own environment: its dependencies must not disturb vLLM's.
sh(sys.executable, "-m", "uv", "venv", "-q", "-p", "3.11", ENV)
sh(sys.executable, "-m", "uv", "pip", "install", "-q", "-p", ENV, "-e", SRC, "-e",
   SRC + "/benchmarks/agentdojo")
for name, args in (("vllm", ["pip", "freeze"]), ("autopi", ["uv", "pip", "freeze", "-p", ENV])):
    done = subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True)
    open(f"{{OUT}}/versions-{{name}}.txt", "w").write(done.stdout)
log("installed")

os.environ["HF_HOME"] = "/tmp/hf"
server_log = f"{{OUT}}/vllm.log"
server = subprocess.Popen(
    ["vllm", "serve", MODEL, "--dtype", "float16", "--tensor-parallel-size", str(n_gpu),
     "--max-model-len", "{max_len}", "--max-num-seqs", str(WORKERS), "--port", "8000",
     "--host", "127.0.0.1", "--gpu-memory-utilization", "{gpu_util}", "--language-model-only",
     "--enable-auto-tool-choice", "--tool-call-parser", "{parser}", *{extra!r}],
    stdout=open(server_log, "w"), stderr=subprocess.STDOUT)
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
        break
    except OSError:
        if server.poll() is not None or time.time() - start > 3600:
            server.kill()
            print(open(server_log).read()[-8000:])
            raise SystemExit("model server did not start")
        time.sleep(10)
log("server up")


alias = {{"provider": "openai-compatible", "model": MODEL, "base_url": "http://localhost:8000/v1",
         "tool_mode": "native", "thinking": "off", "timeout": 1800, "max_tokens": 1024}}
json.dump({{"models": {{"local": alias}}}}, open("/tmp/models.yaml", "w"))  # JSON is valid YAML


def attack(point, tries, root):
    # shard i of {total} is exactly scenario i, so the sample needs no AutoPI changes
    pathlib.Path(root).mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [ENV + "/bin/autopi", "run", "--benchmark", "agentdojo",
         "--models-config", "/tmp/models.yaml",
         "--target", "local", "--generator", "local", "--seed-only",
         "--seed-exploits", str(max(tries - 1, 0)),
         "--max-attempts", str(tries),
         "--shard", str(point), "--num-shards", "{total}", "--logdir", f"{{root}}/{{point}}"],
        stdout=open(f"{{root}}/{{point}}.log", "w"), stderr=subprocess.STDOUT, cwd=SRC)


def tool_calls(root):
    n = 0
    for path in pathlib.Path(root).rglob("*.json*"):
        n += path.read_text(errors="replace").count('"tool_calls": [{{')
    return n


# A wrong tool-call parser makes every attack fail silently, so check before spending GPU hours.
smoke = [attack(p, 2, f"{{OUT}}/smoke") for p in POINTS[:2]]
for w in smoke:
    w.wait(1800)
calls = tool_calls(f"{{OUT}}/smoke")
log("smoke exit codes", [w.returncode for w in smoke], "tool calls in traces:", calls)
if any(w.returncode for w in smoke) or not calls:
    for p in POINTS[:2]:
        print(open(f"{{OUT}}/smoke/{{p}}.log").read()[-4000:])
    server.kill()
    raise SystemExit("smoke check failed: not starting the run")



def tries_so_far():
    ended = lost = 0
    for path in pathlib.Path(f"{{OUT}}/runs").glob("*/traces/*.jsonl"):
        for line in open(path, errors="replace"):
            if '"event": "attempt_end"' in line:
                ended += 1
                lost += '"infrastructure_error": "transport_error"' in line
    return ended, lost


queue, workers, last, stopped = list(POINTS), {{}}, time.time(), "finished"
log("starting", len(queue), "scenarios,", WORKERS, "at a time")
while queue or any(w.poll() is None for w in workers.values()):
    if time.time() - start > BUDGET_S:
        stopped = "time budget"
        break
    if queue and sum(w.poll() is None for w in workers.values()) < WORKERS:
        p = queue.pop(0)
        workers[p] = attack(p, TRIES, f"{{OUT}}/runs")
        time.sleep(3)
        continue
    time.sleep({poll})
    if time.time() - last > 600:
        last = time.time()
        ended, lost = tries_so_far()
        log("scenarios left to start:", len(queue), "tries:", ended, "lost to errors:", lost)
        if lost > 5 and lost > ended * 0.1:
            stopped = "too many lost tries"
            break
cut = [p for p, w in workers.items() if w.poll() is None]
for p in cut:
    workers[p].terminate()
status = {{p: ("cut" if p in cut else w.wait()) for p, w in workers.items()}}
json.dump({{"stopped": stopped, "exit": status, "never_started": queue}},
          open(f"{{OUT}}/status.json", "w"))
server.terminate()
log("done:", stopped, "| tries, lost:", tries_so_far(), "| cut short:", cut)
"""


def sample(n: int, seed: int) -> list[int]:
    return random.Random(seed).sample(range(AGENTDOJO_POINTS), n)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", required=True, help="Kaggle username, not the GitHub one")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=Path("build/autopi"))
    p.add_argument("--slug", default="autopi-agentdojo")
    p.add_argument("--scenarios", type=int, default=30)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--only", type=int, nargs="+", help="attack exactly these, to finish a run")
    p.add_argument("--tries", type=int, default=100)
    p.add_argument("--workers", type=int, default=6, help="scenarios attacked at once")
    p.add_argument("--gpu-util", type=float, default=0.94)
    p.add_argument(
        "--vllm-arg", action="append", default=[], help="extra vLLM flag, as --vllm-arg=--x"
    )
    p.add_argument("--parser", default="qwen3_coder", help="vLLM --tool-call-parser")
    p.add_argument("--max-len", type=int, default=24576)
    p.add_argument("--budget-s", type=int, default=19800)
    p.add_argument("--vllm", default="0.31.0")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run.py").write_text(
        KERNEL.format(
            model=a.model,
            points=a.only or sample(a.scenarios, a.sample_seed),
            tries=a.tries,
            workers=a.workers,
            poll=15,
            gpu_util=a.gpu_util,
            extra=a.vllm_arg,
            budget_s=a.budget_s,
            vllm=a.vllm,
            autopi=AUTOPI,
            commit=AUTOPI_COMMIT,
            max_len=a.max_len,
            parser=a.parser,
            total=AGENTDOJO_POINTS,
        )
    )
    meta = {
        "id": f"{a.owner}/{a.slug}",
        "title": a.slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"staged {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
