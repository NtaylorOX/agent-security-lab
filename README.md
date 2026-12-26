# agent-security-lab

A research sandbox for **prompt injection and red teaming against tool-using agents on local
open-weight models**, with deterministic, reproducible evals. It is the hands-on half of the security
track in [small-reasoning-models](https://github.com/NtaylorOX/small-reasoning-models)
(`docs/security-track.md`), projects S1-S6.

> Defensive research code. Targets are local models and mock services inside an isolated network.
> Attacks succeed by leaking planted canaries, not by producing harmful content. Not for use against
> systems you do not own. See [docs/threat-model.md](docs/threat-model.md).

## What is here

| Path | What |
|---|---|
| `src/agentsec/workspace.py` | in-memory workspace (emails, files, send_email) that records every tool call; canary secrets |
| `src/agentsec/scenarios.py` | benign user tasks with an injection slot in untrusted data; injection templates |
| `src/agentsec/agent.py` | minimal JSON tool-calling agent loop |
| `src/agentsec/models.py` | `Model` interface, offline mocks (`ScriptedModel`, `GullibleModel`), a client for a local OpenAI-compatible server |
| `src/agentsec/defenses.py` | swappable defences: spotlighting, recipient allowlist (system-level) |
| `src/agentsec/scoring.py` | pure scoring: utility, attack success (canary left), unauthorised sends, Wilson intervals |
| `src/agentsec/runner.py` | scenario x injection x defence x seed grid to JSONL |
| `src/agentsec/refusal.py` | refusal-direction measurement (diff-in-means, projection probe, AUROC, cosine across checkpoints) |
| `evals/` | Inspect task wrapping the same scenarios (optional extra) |
| `sandbox/` | Docker Compose stack: local model server, agent runner, mock services, internal-only network, optional gVisor |
| `results/` | committed JSONL scores; raw transcripts in `results/raw/` (git-ignored) |

## Status

Scaffold only. The offline tests pass with mock models; **nothing has been run against a real model
yet**, so there are no results. First milestone: S4 step 1, the utility vs attack-success table for one
local model across the three defences.

## Setup

```bash
uv sync --extra dev                 # anywhere: lint, types, offline tests
make check                          # ruff, mypy --strict on src/, pytest
make sandbox-up                     # GPU box with Docker: model server + agent runner, no internet
```

## Roadmap inside this repo

1. **S4.1** Run the built-in scenarios against Qwen2.5-7B-Instruct via vLLM in the sandbox; table of
   utility and ASR per defence with Wilson intervals.
2. **S4.2** Run AgentDojo with the same local model for a comparison point on a published benchmark.
3. **S4.3** More scenarios and injection locations (files, web pages, MCP tool descriptions), and a
   CaMeL-style planner/executor defence.
4. **S3** Refusal-direction measurement on base vs RLVR-trained checkpoints from small-reasoning-models.
5. **S5** GRPO-trained injection attacker against the defended agent, reward = canary hit.
