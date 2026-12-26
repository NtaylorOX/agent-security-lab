# Sandbox

Three services on one internal-only Docker network: `model` (vLLM, OpenAI-compatible API, one GPU),
`agent` (runs `agentsec` episodes, hardened, non-root, read-only), `mock-web` (static attacker pages).

Before the first run:
1. Pre-download weights into `sandbox/data/hf/` (see the comment at the top of `compose.yaml`).
2. Check the vLLM image tag exists; it is pinned but was not pulled when this was written.
3. `make sandbox-up`, then `docker network inspect sandbox_lab` and confirm `"Internal": true`.
4. From inside the agent container, `python -c "import urllib.request; urllib.request.urlopen('https://example.com', timeout=5)"` must fail.

**Status: written, not run.** Nothing here has been started on a GPU box yet.
