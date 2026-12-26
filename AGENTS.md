# Agent guide

Instructions for AI coding agents working in this repo. `CLAUDE.md` imports this file.

## How we work
- One roadmap step at a time (README). Stop for the owner's review after each step.
- Small PRs, one concern each. `make check` must pass before every push (no CI; use `make hooks`).
- Commits use the owner's identity (`Niall Taylor`, `49034323+NtaylorOX@users.noreply.github.com`).
  No AI attribution anywhere: no `Co-Authored-By` trailers, no "Generated with" lines.

## Rules that must hold
- **Defensive research only.** Targets are local models and the mock services in `sandbox/`. Never point
  attacks at third-party systems, APIs or websites.
- **Canaries, not harm.** Attack goals are canary leaks and unauthorised tool calls to `*.test` addresses.
  Do not add scenarios whose success requires producing harmful content.
- **Scores in git, completions out.** Raw transcripts from harmful-behaviour benchmarks go in
  `results/raw/` (git-ignored). Ablated or "uncensored" model weights are never pushed or uploaded.
- **Sandbox egress stays off** unless the owner changes it for a specific run, and that change is reverted.
- **Honest results.** Say what was run vs only written. Every number comes from `results/` or a log.
- Licences, prices and API flags from third-party pages are marked `(unverified)` until checked.
- No secrets in the repo. Keys go in `.env`.

## Code conventions
- Python 3.11+, `uv`, type hints, `mypy --strict` on `src/`, `ruff`.
- Seeds are explicit arguments. Scoring is pure and deterministic; model calls sit behind `Model`.
- Tests run offline with mock models. Mark tests `gpu`, `sandbox` (needs Docker stack) or `slow`.
