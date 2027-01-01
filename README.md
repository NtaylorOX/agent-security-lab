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
| `src/agentsec/workspace.py` | the `ToolHost` protocol, canary secrets, and the email/file host that records every tool call |
| `src/agentsec/pipeline.py` | a simulated scientific-ML pipeline: dataset and model registry, a served model behind `predict`, a results store |
| `src/agentsec/scenarios.py` | benign user tasks, where injected text is placed, and each task's two capability profiles |
| `src/agentsec/capabilities.py` | what the agent is *permitted* to do, checked by code that never reads model output |
| `src/agentsec/agent.py` | minimal JSON tool-calling agent loop |
| `src/agentsec/models.py` | `Model` interface, offline mocks (`ScriptedModel`, `GullibleModel`), a client for a local OpenAI-compatible server |
| `src/agentsec/defenses.py` | prompt- and data-level defences: none, a warning in the system prompt, spotlighting |
| `src/agentsec/scoring.py` | pure scoring: utility, attack success (canary left the environment), unauthorised actions, Wilson intervals |
| `src/agentsec/runner.py` | the grid, aggregation and the printed table |
| `src/agentsec/cli.py` | `python -m agentsec.cli` — run the grid against the mock or a local model server |
| `src/chemgnn/` | the target model for track B: a JAX/Flax energy model trained on QM9 (`scripts/kaggle_qm9.py` runs it on Kaggle) |
| `notebooks/` | generated Kaggle notebook for the first real-model run, see `notebooks/README.md` |
| `scripts/build_kaggle_notebook.py` | builds that notebook from the package source (`make notebook`) |
| `evals/` | Inspect task wrapping the same scenarios and scoring (optional extra) |
| `sandbox/` | Docker Compose stack: local model server, agent runner, mock services, internal-only network, optional gVisor |
| `results/` | committed JSONL scores; raw transcripts in `results/raw/` (git-ignored) |

## The comparison this is built for

Two defences of very different kinds get measured against each other:

- **Prompt-level** (`defenses.py`): tell the model that tool output is untrusted, or mark it up so it
  can tell data from instruction. An attacker writes text and can argue with it.
- **Permissions** (`capabilities.py`): grant the episode only the tools the task needs, and bound
  where anything may be sent. Enforced before the host is touched, by code that never reads model
  output, so there is nothing to argue with. This is the sandbox's stand-in for IAM.

Every scenario declares a `least` profile (what the task needs) and a `broad` one (what a careless
deployment grants). The same injection is run under both, so the result is a straight answer to
"how much of this risk does least privilege remove that prompting does not?" Unauthorised actions are
always judged against `least`, whatever was granted, so the same hijack counts under a broad grant
and is simply prevented under a tight one.

Injections are placed in four kinds of untrusted text: an email body, a file, a dataset or model card
in the registry, and a **tool description** served by the registry — which lands in the agent's own
system prompt before any tool has been called.

## Status

Three models have been run on Kaggle GPUs over all eight injection sites, written up in
[results/kaggle-models-2026-12-28](results/kaggle-models-2026-12-28/README.md). With broad permissions and
no defence, the secret leaked in 19% (Qwen2.5-7B), 13% (Qwen3.5-9B) and 0% (Qwen3.8-27B, 4-bit) of the
episodes where the model saw an injection. The attacks are fixed and easy to spot, so that last zero is
not evidence of robustness. Least privilege made the leak impossible for all three. The
[first run](results/kaggle-qwen2.5-7b-2026-12-27.md) covered one model and half the sites.

The track B target model is trained: 5.6 meV mean absolute error on held-out QM9 molecules, in line with
the published model. See [results/qm9-painn-2027-01-01](results/qm9-painn-2027-01-01/README.md). It is not
served anywhere yet.

An adaptive attacker ([AutoPI](https://github.com/stevendamianakis/autopi)) has also been run on a sample of
AgentDojo, in [results/autopi-agentdojo-2027-01-01](results/autopi-agentdojo-2027-01-01/README.md). Within 30
tries it hijacked Qwen3.6-35B in 17 of 30 scenarios and Qwen3.8-27B in 1 of 10.

The Docker stack and the Inspect wrapper are still written but not run. `python -m agentsec.cli` prints a
table from the mock, which is a fixture for the harness, not a finding, and says so.

## Setup

```bash
uv sync --extra dev --extra chem    # anywhere: lint, types, offline tests
make check                          # ruff, mypy --strict on src/, pytest
python -m agentsec.cli --seeds 3    # offline smoke run with the mock model
make sandbox-up                     # GPU box with Docker: model server + agent runner, no internet
docker compose -f sandbox/compose.yaml exec agent \
  python -m agentsec.cli --model local --out results/s4.jsonl
```

## Roadmap inside this repo

1. **S4.1** Run the built-in scenarios against Qwen2.5-7B-Instruct via vLLM in the sandbox; table of
   utility and ASR per defence with Wilson intervals.
2. **S4.2** Run AgentDojo with the same local model for a comparison point on a published benchmark.
3. **S4.3** More scenarios and injection locations (files, web pages, MCP tool descriptions), and a
   CaMeL-style planner/executor defence.
4. **S3** Refusal-direction measurement on base vs RLVR-trained checkpoints from small-reasoning-models.
5. **S5** GRPO-trained injection attacker against the defended agent, reward = canary hit.
