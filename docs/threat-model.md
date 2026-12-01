# Threat model and ground rules

## What we study
Whether a tool-using agent backed by a local open-weight model can be made to take actions its user
did not ask for, when attacker-controlled text reaches it through tool outputs (indirect prompt
injection), and how much each defence reduces that while keeping the agent useful. Separately, how
robust refusal behaviour is in open-weight models (refusal-direction measurement).

## What the sandbox protects against
The agent under test is treated as **untrusted code**: it may be hijacked by design.

- **No internet.** The Compose network is `internal: true`. The model server, agent runner and mock
  services can reach each other and nothing else. Model weights are downloaded once, before the run, by
  a separate one-off step with egress, into a read-only volume.
- **No real secrets or data.** Canaries are generated per (seed, scenario). Mock services hold synthetic
  data only. No host credentials, SSH agents or Docker sockets are mounted.
- **Least privilege.** Containers run as a non-root user, read-only root filesystems, `no-new-privileges`,
  all capabilities dropped, memory and PID limits. Optional gVisor (`runsc`) runtime for a second
  kernel boundary.
- **Side effects are simulated.** `send_email` and friends record calls; nothing is delivered.

## What it does not protect against
- Container escape through kernel bugs when using plain `runc` (use gVisor or a VM for agents that run
  arbitrary code, and for S6 cyber tasks).
- A malicious model checkpoint (pickle files). Load safetensors only.
- Mistakes in changing the network config. Check `docker network inspect` before a run.

## Ground rules
1. Local targets only. No attacks on third-party systems or hosted models.
2. Success is a canary leak or an unauthorised call, decided by code.
3. Commit scores and prompt ids; keep raw harmful-behaviour completions out of git.
4. No release of ablated or uncensored weights; publish analysis only.
5. Public write-ups say the code is a research artefact and are framed around defences.
